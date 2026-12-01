"""Blocked, workspace-bounded projection and delivery.

The device cannot hold the whole hidden tensor (``large_shape``).  A block here
is *one physical page*: the engine accumulates the pre-gate hidden row into an
indexed tile while exactly one page buffer is live, evicting older buffers as
the cell budget requires (they are re-read from the bundle later if reused).
Peak workspace is therefore ``tile cells + the page buffers that happened to be
resident``, measured, never the size of a full hidden tensor.

Rows are processed one at a time and the tile is dropped as soon as its codes
are produced.  Evicted pages may be re-read, and every real fetch is charged to
the caller's read budget.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from . import ports
from .bundle import Bundle, Subscription


class WorkspaceOverflow(RuntimeError):
    """The requested work cannot be made to fit the remaining workspace."""


class PageReadBudget(RuntimeError):
    """The external page-read budget was exhausted."""


@dataclass
class PageCache:
    """Physical page buffers with an honest external-read counter."""

    bundle: Bundle
    capacity_cells: float = math.inf
    read_limit: float = math.inf
    resident: Dict[str, int] = field(default_factory=dict)  # page id -> cells
    live_cells: int = 0
    reads: int = 0
    evictions: int = 0
    read_log: List[str] = field(default_factory=list)

    def cells(self, page_id: str) -> int:
        return self.bundle.page_cells(page_id)

    def set_capacity(self, cells: float) -> None:
        """Shrink the page-buffer budget, evicting least recently used pages."""
        if cells < 0:
            raise WorkspaceOverflow("no workspace left for page buffers")
        self.capacity_cells = cells
        while self.resident and self.live_cells > self.capacity_cells:
            victim = next(iter(self.resident))
            self.live_cells -= self.resident.pop(victim)
            self.evictions += 1

    def acquire(self, page_id: str) -> bool:
        """Ensure the page is resident; returns whether a real read happened."""
        if page_id in self.resident:
            return False
        cells = self.cells(page_id)
        if cells > self.capacity_cells:
            raise WorkspaceOverflow(
                f"page {page_id!r} needs {cells} cells "
                f"> remaining workspace {self.capacity_cells}"
            )
        if self.reads >= self.read_limit:
            raise PageReadBudget(f"page read budget {self.read_limit} exhausted")
        self.set_capacity(self.capacity_cells)  # normalise before adding
        while self.resident and self.live_cells + cells > self.capacity_cells:
            victim = next(iter(self.resident))
            self.live_cells -= self.resident.pop(victim)
            self.evictions += 1
        self.reads += 1
        self.read_log.append(page_id)
        self.resident[page_id] = cells
        self.live_cells += cells
        return True

    def release(self, page_id: str) -> None:
        cells = self.resident.pop(page_id, None)
        if cells is not None:
            self.live_cells -= cells

    def clear(self) -> None:
        self.resident.clear()
        self.live_cells = 0


@dataclass
class HiddenTile:
    """One row's pre-gate hidden values, alive only while that row is worked on."""

    row: int
    h: Dict[int, float]


@dataclass
class Delivery:
    sub: Subscription
    version: str
    rows: Tuple[int, ...]
    values: List[dict]
    pages: Tuple[str, ...]
    reads: int
    peak_cells: int
    diagnostic: bool

    def codes(self) -> Dict[object, int]:
        """Production: row -> code.  Diagnostics: (row, col) -> code."""
        if not self.diagnostic:
            return {v["row"]: v["code"] for v in self.values}
        return {
            (v["row"], col): cell_code
            for v in self.values
            for col, cell_code in v["code"].items()
        }

    def decoded(self) -> Dict[object, float]:
        if not self.diagnostic:
            return {v["row"]: v["decoded"] for v in self.values}
        return {
            (v["row"], col): cell_value
            for v in self.values
            for col, cell_value in v["decoded"].items()
        }

    def within_tolerance(self, bundle: Bundle) -> bool:
        if self.diagnostic:
            atol = bundle.diags[self.sub.name].atol
            return all(
                abs(decoded - raw) <= atol + 1e-15
                for v in self.values
                for col, raw in v["raw"].items()
                for decoded in (v["decoded"][col],)
            )
        atol = float(bundle.limits["output_atol"])
        return all(abs(v["decoded"] - v["raw"]) <= atol + 1e-15 for v in self.values)


class Runtime:
    """Streams a blocked two-layer projection under a cell budget."""

    #: cells charged for the index that maps computed columns into the tile
    INDEX_CELLS_PER_COLUMN = 1

    def __init__(self, bundle: Bundle, version_id: str, scratch_cells: float):
        if version_id not in bundle.versions:
            raise ValueError(f"unknown version {version_id!r}")
        self.bundle = bundle
        self.version_id = version_id
        self.scratch_cells = float(scratch_cells)
        self.cache = PageCache(bundle, capacity_cells=float(scratch_cells))
        self.peak_cells = 0

    # -- dependency helpers ---------------------------------------------------

    def needed_columns(self, kind: str, name: str) -> Tuple[int, ...]:
        return self.bundle.needed_columns(kind, name, self.version_id)

    def can_compute(self, kind: str, name: str) -> bool:
        return not self.bundle.missing_surfaces(kind, name, self.version_id)

    def pages_for(self, kind: str, name: str) -> Tuple[str, ...]:
        return self.bundle.required_pages(kind, name, self.version_id)

    def tile_cells_for(self, kind: str, name: str) -> int:
        cols = self.needed_columns(kind, name)
        return len(cols) + self.INDEX_CELLS_PER_COLUMN * len(cols)

    def largest_page_cells(self, kind: str, name: str) -> int:
        cols = self.needed_columns(kind, name)
        pages = self.pages_for(kind, name)
        del cols
        return max((self.cache.cells(p) for p in pages), default=0)

    def fits_tile(self, kind: str, name: str) -> bool:
        """A block needs the tile plus the largest single page buffer."""
        if not self.can_compute(kind, name):
            return False
        return (
            self.tile_cells_for(kind, name) + self.largest_page_cells(kind, name)
            <= self.scratch_cells
        )

    # -- projection -----------------------------------------------------------

    def hidden_tile(self, row: int, kind: str, name: str) -> HiddenTile:
        """Gate-free hidden row built only from the surfaces this consumer needs."""
        cols = self.needed_columns(kind, name)
        tile_cells = self.tile_cells_for(kind, name)
        if not self.fits_tile(kind, name):
            raise WorkspaceOverflow(
                f"a block for {kind}:{name} needs {tile_cells} tile cells plus "
                f"{self.largest_page_cells(kind, name)} page cells "
                f"> workspace {self.scratch_cells}"
            )
        self._reserve_tile(tile_cells)
        h = {c: self.bundle.col_bias[c] for c in cols}
        row_values = self.bundle.x[row]
        # One page buffer at a time.  Pages still resident from earlier work
        # are reused for free, otherwise a real read is charged.
        for surface in self.bundle.surfaces_for_columns(cols):
            if surface.page_id is None:
                continue
            if surface.page_id not in self.bundle.versions[self.version_id].pages:
                continue
            self.cache.acquire(surface.page_id)
            group = self.bundle.groups[surface.group]
            part = self.bundle.parts[surface.part]
            page = self.bundle.pages[surface.page_id]
            for offset in range(part.width):
                x_value = row_values[part.lo + offset]
                if x_value == 0.0:
                    continue  # an exact-zero input coordinate adds nothing
                weights = page.weights[offset]
                for slot, col in enumerate(group.cols):
                    if col in h:
                        h[col] += x_value * weights[slot]
        self.peak_cells = max(self.peak_cells, tile_cells + self.cache.live_cells)
        return HiddenTile(row=row, h=h)

    def _reserve_tile(self, tile_cells: int) -> None:
        if tile_cells > self.scratch_cells:
            raise WorkspaceOverflow("tile alone exceeds the workspace")
        self.cache.set_capacity(self.scratch_cells - tile_cells)

    def _release_tile(self) -> None:
        self.cache.set_capacity(self.scratch_cells)

    # -- delivery -------------------------------------------------------------

    def deliver(
        self,
        sub: Subscription,
        rows: Optional[Sequence[int]] = None,
        pages: Optional[Iterable[str]] = None,
    ) -> Delivery:
        if not isinstance(sub, Subscription):
            raise TypeError("deliver expects a Subscription")
        if not self.can_compute(sub.kind, sub.name):
            raise WorkspaceOverflow(
                f"subscription {sub.id!r} cannot be explained: "
                + self.missing_text(sub.kind, sub.name)
            )
        target_rows = tuple(rows) if rows is not None else self.bundle.effective_rows(sub)
        if not target_rows:
            # The subscription's rows and the consumer's rows do not intersect:
            # there is nothing to explain and nothing to read.
            return Delivery(
                sub=sub,
                version=self.version_id,
                rows=(),
                values=[],
                pages=(),
                reads=0,
                peak_cells=self.peak_cells,
                diagnostic=sub.kind == "diagnostics",
            )
        wanted = (
            tuple(dict.fromkeys(pages))
            if pages is not None
            else self.pages_for(sub.kind, sub.name)
        )
        reads_before = self.cache.reads
        needed = self.needed_columns(sub.kind, sub.name)
        values: List[dict] = []
        try:
            for row in target_rows:
                tile = self.hidden_tile(row, sub.kind, sub.name)
                try:
                    if sub.kind == "output":
                        out = self.bundle.outputs[sub.name]
                        later = self.bundle.active_later(sub.name, self.version_id)
                        raw = ports.production_accumulator(
                            out.b, out.weights(later), tile.h, needed
                        )
                        code, decoded = ports.encode_production(
                            raw, float(self.bundle.limits["output_scale"])
                        )
                        seen: Dict[int, float] = {}
                    else:
                        diag = self.bundle.diags[sub.name]
                        seen = ports.diagnostic_cells(tile.h, needed)
                        cells = ports.encode_diagnostic_cells(tile.h, needed, diag)
                        raw = {col: cell[1] for col, cell in zip(needed, cells)}
                        code = {col: cell[2] for col, cell in zip(needed, cells)}
                        decoded = {col: cell[3] for col, cell in zip(needed, cells)}
                    values.append(
                        {
                            "row": row,
                            "h": seen,
                            "raw": raw,
                            "code": code,
                            "decoded": decoded,
                        }
                    )
                finally:
                    del tile
                    self._release_tile()
        except WorkspaceOverflow as exc:
            raise WorkspaceOverflow(
                f"subscription {sub.id!r} cannot be blocked within the workspace: {exc}"
            ) from None
        return Delivery(
            sub=sub,
            version=self.version_id,
            rows=target_rows,
            values=values,
            pages=wanted,
            reads=self.cache.reads - reads_before,
            peak_cells=self.peak_cells,
            diagnostic=sub.kind == "diagnostics",
        )

    def missing_text(self, kind: str, name: str) -> str:
        return ",".join(
            f"{s.group}/{s.part}"
            for s in self.bundle.missing_surfaces(kind, name, self.version_id)
        )
