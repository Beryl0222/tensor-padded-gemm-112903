"""Parsing and logical/physical dependency queries for the exchange bundle.

The bundle (see ``交换格式.md``) separates *logical* hidden columns from
*physical* weight pages: a page covers one hidden group's slots for one input
segment.  All dependency questions in this module are answered in those terms,
so a column that is missing even one valid input segment is treated as
unusable rather than silently half-computed.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Set, Tuple


@dataclass(frozen=True)
class InputPart:
    id: str
    lo: int
    hi: int

    @property
    def width(self) -> int:
        return self.hi - self.lo


@dataclass(frozen=True)
class HiddenGroup:
    id: str
    cols: Tuple[int, ...]  # logical column ids; empty for padding
    b: Tuple[float, ...]
    width: int  # physical slots per row

    @property
    def is_padding(self) -> bool:
        return not self.cols


@dataclass(frozen=True)
class Output:
    id: str
    w: Tuple[float, ...]
    b: float
    later: Optional[Tuple[float, ...]]

    def weights(self, later: bool) -> Tuple[float, ...]:
        return self.later if (later and self.later is not None) else self.w

    def depends_on_col(self, col: int, later: bool) -> bool:
        # An exact zero weight makes the gated contribution identically zero;
        # production then neither needs the column nor its weight page.
        return self.weights(later)[col] != 0.0


@dataclass(frozen=True)
class Diag:
    id: str
    cols: Tuple[int, ...]
    rows: Optional[Tuple[int, ...]]  # None means every row
    atol: float
    scale: float
    encoding: str

    def covers(self, row: int) -> bool:
        return self.rows is None or row in self.rows


@dataclass(frozen=True)
class WeightPage:
    id: str
    group: str
    input: str
    weights: Tuple[Tuple[float, ...], ...]  # [input offset][group slot]


@dataclass(frozen=True)
class Version:
    id: str
    later: bool
    pages: FrozenSet[str]  # only these physical pages are readable


@dataclass(frozen=True)
class Subscription:
    id: str
    kind: str  # "output" | "diagnostics"
    name: str
    priority: int
    rows: Tuple[int, ...]

    @property
    def rank_key(self) -> Tuple[int, str]:
        return (-self.priority, self.id)


@dataclass(frozen=True)
class Surface:
    """One physical page labelled by its semantic surface."""

    group: str
    part: str
    page_id: Optional[str]  # None when the bundle never carried the page


class Bundle:
    """Parsed exchange bundle with dependency and variant helpers."""

    def __init__(self, raw: Mapping):
        self.raw = copy.deepcopy(dict(raw))
        self.x = tuple(tuple(float(v) for v in row) for row in self.raw["x"])
        self.n_rows = len(self.x)
        self.n_inputs = len(self.x[0]) if self.x else 0

        self.hidden: Tuple[HiddenGroup, ...] = tuple(
            HiddenGroup(
                id=g["id"],
                cols=tuple(g.get("cols", ())),
                b=tuple(float(v) for v in g.get("b", ())),
                width=int(g.get("width", len(g.get("cols", ()))))
            )
            for g in self.raw["hidden"]
        )
        self.groups = {g.id: g for g in self.hidden}
        self.group_order = [g.id for g in self.hidden]
        self.cols: Tuple[int, ...] = tuple(c for g in self.hidden for c in g.cols)
        self.n_cols = len(self.cols)
        self.col_bias: Dict[int, float] = {
            c: g.b[i]
            for g in self.hidden
            if not g.is_padding
            for i, c in enumerate(g.cols)
        }
        self.col_group: Dict[int, str] = {
            c: g.id
            for g in self.hidden
            if not g.is_padding
            for c in g.cols
        }

        self.outputs = {
            o["id"]: Output(
                id=o["id"],
                w=tuple(float(v) for v in o["w"]),
                b=float(o["b"]),
                later=tuple(float(v) for v in o["later"]) if "later" in o else None,
            )
            for o in self.raw["output"]
        }
        self.diags = {
            d["id"]: Diag(
                id=d["id"],
                cols=tuple(int(c) for c in d["cols"]),
                rows=tuple(int(r) for r in d["rows"]) if "rows" in d else None,
                atol=float(d["atol"]),
                scale=float(d["scale"]),
                encoding=d["encoding"],
            )
            for d in self.raw["diags"]
        }
        self.parts = {
            p["id"]: InputPart(p["id"], int(p["range"][0]), int(p["range"][1]))
            for p in self.raw["input_parts"]
        }
        self.pages = {
            p["id"]: WeightPage(
                id=p["id"],
                group=p["group"],
                input=p["input"],
                weights=tuple(tuple(float(v) for v in row) for row in p["weights"]),
            )
            for p in self.raw["weight_pages"]
        }
        self.versions = {
            v["id"]: Version(
                v["id"], bool(v.get("later", False)), frozenset(v["pages"])
            )
            for v in self.raw["versions"]
        }
        self.subscriptions = {
            s["id"]: Subscription(
                id=s["id"],
                kind=s["kind"],
                name=s["name"],
                priority=int(s["priority"]),
                rows=tuple(int(r) for r in s["rows"]),
            )
            for s in self.raw["subscriptions"]
        }
        self.limits = dict(self.raw.get("limits", {}))
        self._validate()

    # -- construction ----------------------------------------------------------

    @classmethod
    def from_dict(cls, raw: Mapping) -> "Bundle":
        return cls(raw)

    def variant(
        self,
        *,
        x: Optional[Sequence[Sequence[float]]] = None,
        padding_width: Optional[int] = None,
        subscriptions: Optional[Sequence[Mapping]] = None,
        versions: Optional[Sequence[Mapping]] = None,
        limits: Optional[Mapping] = None,
    ) -> "Bundle":
        """Rerun helper: replace input rows, loading-slot width, subscriptions…

        The returned bundle is fresh and fully revalidated; page tables and
        hidden column ids stay untouched unless explicitly replaced.
        """
        raw = copy.deepcopy(self.raw)
        if x is not None:
            raw["x"] = [list(row) for row in x]
        if padding_width is not None:
            for g in raw["hidden"]:
                if not g.get("cols"):
                    g["width"] = int(padding_width)
        if subscriptions is not None:
            raw["subscriptions"] = copy.deepcopy(list(subscriptions))
        if versions is not None:
            raw["versions"] = copy.deepcopy(list(versions))
        if limits is not None:
            raw["limits"] = copy.deepcopy(dict(limits))
        return Bundle(raw)

    # -- validation ------------------------------------------------------------

    def _validate(self) -> None:
        self._validate_parts()
        self._validate_hidden()
        self._validate_outputs()
        self._validate_diags()
        self._validate_pages()
        self._validate_versions()
        self._validate_subscriptions()

    def _validate_parts(self) -> None:
        covered: Set[int] = set()
        for part in self.parts.values():
            if part.hi <= part.lo:
                raise ValueError(f"input part {part.id!r} has an empty range")
            if part.hi > self.n_inputs:
                raise ValueError(f"input part {part.id!r} runs past the input width")
            span = set(range(part.lo, part.hi))
            if covered & span:
                raise ValueError(f"input part {part.id!r} overlaps another part")
            covered |= span
        if sorted(covered) != list(range(self.n_inputs)):
            raise ValueError("input parts must cover every input coordinate exactly once")

    def _validate_hidden(self) -> None:
        seen: Set[int] = set()
        for group in self.hidden:
            if group.is_padding:
                if group.width < 0:
                    raise ValueError(f"padding group {group.id!r} has negative width")
                if group.b:
                    raise ValueError(f"padding group {group.id!r} must not carry bias")
                continue
            if group.width != len(group.cols):
                raise ValueError(
                    f"group {group.id!r} width {group.width} != {len(group.cols)} columns"
                )
            if len(group.b) != len(group.cols):
                raise ValueError(f"group {group.id!r} bias length does not match columns")
            dup = seen & set(group.cols)
            if dup:
                raise ValueError(f"columns {sorted(dup)} appear in more than one group")
            seen |= set(group.cols)

    def _validate_outputs(self) -> None:
        for out in self.outputs.values():
            if len(out.w) != self.n_cols:
                raise ValueError(f"output {out.id!r} weight length != hidden columns")
            if out.later is not None and len(out.later) != self.n_cols:
                raise ValueError(f"output {out.id!r} later length != hidden columns")

    def _validate_diags(self) -> None:
        for diag in self.diags.values():
            if any(c not in self.col_group for c in diag.cols):
                raise ValueError(f"diagnostic {diag.id!r} names an unknown column")
            if diag.encoding not in ("i8", "i16"):
                raise ValueError(f"diagnostic {diag.id!r} has unknown encoding")
            if diag.scale <= 0 or diag.atol < 0:
                raise ValueError(f"diagnostic {diag.id!r} has invalid scale/tolerance")
            if diag.rows is not None and any(
                r < 0 or r >= self.n_rows for r in diag.rows
            ):
                raise ValueError(f"diagnostic {diag.id!r} names an unknown row")

    def _validate_pages(self) -> None:
        seen: Set[Tuple[str, str]] = set()
        for page in self.pages.values():
            group = self.groups.get(page.group)
            part = self.parts.get(page.input)
            if group is None:
                raise ValueError(f"page {page.id!r} references an unknown group")
            if part is None:
                raise ValueError(f"page {page.id!r} references an unknown input part")
            if len(page.weights) != part.width:
                raise ValueError(
                    f"page {page.id!r} rows {len(page.weights)} != part width {part.width}"
                )
            for row in page.weights:
                if len(row) != group.width:
                    raise ValueError(
                        f"page {page.id!r} slot width {len(row)} != group width {group.width}"
                    )
            key = (page.group, page.input)
            if key in seen:
                raise ValueError(
                    f"more than one page for group {page.group!r}, input {page.input!r}"
                )
            seen.add(key)

    def _validate_versions(self) -> None:
        for version in self.versions.values():
            unknown = version.pages - set(self.pages)
            if unknown:
                raise ValueError(f"version {version.id!r} lists unknown pages {sorted(unknown)}")

    def _validate_subscriptions(self) -> None:
        for sub in self.subscriptions.values():
            if sub.kind not in ("output", "diagnostics"):
                raise ValueError(f"subscription {sub.id!r} has unknown kind {sub.kind!r}")
            table = self.outputs if sub.kind == "output" else self.diags
            if sub.name not in table:
                raise ValueError(
                    f"subscription {sub.id!r} names unknown {sub.kind} {sub.name!r}"
                )
            if any(r < 0 or r >= self.n_rows for r in sub.rows):
                raise ValueError(f"subscription {sub.id!r} names an unknown row")

    # -- semantic queries ------------------------------------------------------

    def active_later(self, output_id: str, version_id: str) -> bool:
        """Replacement weights apply only when the version opts in and the
        output actually carries a ``later`` vector."""
        return self.versions[version_id].later and self.outputs[output_id].later is not None

    def effective_rows(self, sub: Subscription) -> Tuple[int, ...]:
        if sub.kind == "diagnostics":
            diag = self.diags[sub.name]
            return tuple(r for r in sub.rows if diag.covers(r))
        return sub.rows

    def needed_columns(self, kind: str, name: str, version_id: str) -> Tuple[int, ...]:
        """Columns whose hidden values must be known for this consumer.

        Production omits second-layer exact-zero columns (their gated product
        is zero for every hidden value).  Diagnostics need exactly the columns
        they name, including any column production skipped.
        """
        if kind == "output":
            out = self.outputs[name]
            later = self.active_later(name, version_id)
            weights = out.weights(later)
            return tuple(c for c in self.cols if weights[c] != 0.0)
        return tuple(c for c in self.diags[name].cols)

    def surfaces_for_columns(self, cols: Iterable[int]) -> Tuple[Surface, ...]:
        """Physical (group, input segment) surfaces a full column set rests on."""
        unique = set(cols)
        out: List[Surface] = []
        for group_id in self.group_order:
            group = self.groups[group_id]
            if group.is_padding:
                continue
            if not (unique & set(group.cols)):
                continue
            for part_id in self.parts:
                page = self.page_for(group_id, part_id)
                out.append(Surface(group_id, part_id, None if page is None else page.id))
        return tuple(out)

    def page_for(self, group: str, part: str) -> Optional[WeightPage]:
        page = self.pages.get(f"{group}-{part}")
        if page is not None:
            return page
        # Fall back to structural lookup in case page ids are not conventional.
        for candidate in self.pages.values():
            if candidate.group == group and candidate.input == part:
                return candidate
        return None

    def required_surfaces(
        self, kind: str, name: str, version_id: str
    ) -> Tuple[Surface, ...]:
        return self.surfaces_for_columns(self.needed_columns(kind, name, version_id))

    def required_pages(self, kind: str, name: str, version_id: str) -> Tuple[str, ...]:
        """Readable pages that must be fetched to explain this consumer."""
        readable = self.versions[version_id].pages
        return tuple(
            s.page_id
            for s in self.required_surfaces(kind, name, version_id)
            if s.page_id is not None and s.page_id in readable
        )

    def missing_surfaces(
        self, kind: str, name: str, version_id: str
    ) -> Tuple[Surface, ...]:
        """Surfaces the consumer needs but this version cannot serve."""
        readable = self.versions[version_id].pages
        return tuple(
            s
            for s in self.required_surfaces(kind, name, version_id)
            if s.page_id is None or s.page_id not in readable
        )

    def incomplete_groups(
        self, kind: str, name: str, version_id: str
    ) -> Dict[str, Dict[str, List[str]]]:
        """Present/missing input segments per needed group, for repair reports."""
        readable = self.versions[version_id].pages
        needed = set(self.needed_columns(kind, name, version_id))
        report: Dict[str, Dict[str, List[str]]] = {}
        for surface in self.surfaces_for_columns(needed):
            entry = report.setdefault(surface.group, {"present": [], "missing": []})
            bucket = (
                "present"
                if surface.page_id is not None and surface.page_id in readable
                else "missing"
            )
            entry[bucket].append(surface.part)
        return report

    def page_cells(self, page_id: str) -> int:
        page = self.pages[page_id]
        return len(page.weights) * (len(page.weights[0]) if page.weights else 0)

    def page_columns(self, page_id: str) -> int:
        page = self.pages[page_id]
        return len(page.weights[0]) if page.weights else 0

    def evidence_fingerprint(
        self,
        kind: str,
        name: str,
        version_id: str,
        rows: Sequence[int],
    ) -> str:
        """Digest of the exact evidence a consumer's value rests on.

        Two runs with the same digest may reuse old delivered evidence; any
        change to the readable pages, their weights, the input rows or the
        weight version changes it.  Rounded diagnostic codes are deliberately
        not part of the digest.
        """
        later = self.active_later(name, version_id) if kind == "output" else False
        needed = self.needed_columns(kind, name, version_id)
        # Deliberately excludes the version *name*: evidence stays valid across
        # a version transition as long as the pages, weights, inputs and column
        # set it rests on are unchanged.  This is what lets an unrelated,
        # already-delivered diagnostic be re-looked-up after a repair.
        payload: List[object] = [
            kind,
            name,
            bool(later),
            list(needed),
            list(rows),
        ]
        for surface in self.surfaces_for_columns(needed):
            payload.append([surface.group, surface.part, surface.page_id])
            if surface.page_id is not None:
                payload.append(self.pages[surface.page_id].weights)
        for row in rows:
            payload.append(list(self.x[row]))
        return hashlib.sha256(repr(payload).encode("utf-8")).hexdigest()


def load_bundle(path: str | Path) -> Bundle:
    return Bundle(json.loads(Path(path).read_text(encoding="utf-8")))
