"""Priority-ordered subscription planning under read and workspace budgets.

The caller asks for several production and diagnostic subscriptions over
different input rows in one pass.  Two budgets interact:

* real physical page reads (``page_reads``); a page used jointly by production
  and diagnostics is charged once and never to ``diagnostic_extra_reads``;
* workspace cells (``scratch_cells``), which bound how much stays live at once.

The unit of judgement is a *combination* of subscriptions, not one concrete
execution order.  ``evaluate`` searches several valid orders and only rejects a
combination when no order fits.  A single order's eviction or transient
overflow therefore never vetoes a combination another order can serve.

Subscriptions are considered in ``(-priority, id)`` order.  A higher-ranked
feasible subscription is guaranteed before lower ones, and a low-priority
diagnostic may never displace a higher-priority production read: the
diagnostic's extra pages are charged against whatever remains after
production's pages are reserved.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Set, Tuple

from .bundle import Bundle, Subscription
from .runtime import PageCache, PageReadBudget, Runtime, WorkspaceOverflow


@dataclass
class PlanOption:
    """What a subscription would cost and whether it can be explained at all."""

    subscription_id: str
    priority: int
    role: str  # "production" | "diagnostic"
    deliverable: bool
    reason: str
    required_pages: Tuple[str, ...] = ()
    missing: Tuple[Tuple[str, str], ...] = ()
    shared_pages: Tuple[str, ...] = ()
    extra_pages: Tuple[str, ...] = ()
    rows: Tuple[int, ...] = ()
    workspace_cells: int = 0

    def as_dict(self) -> dict:
        return {
            "id": self.subscription_id,
            "priority": self.priority,
            "kind": self.role,
            "deliverable": self.deliverable,
            "reason": self.reason,
            "required_pages": list(self.required_pages),
            "shared_pages": list(self.shared_pages),
            "extra_pages": list(self.extra_pages),
            "missing_surfaces": [f"{g}/{p}" for g, p in self.missing],
            "rows": list(self.rows),
            "workspace_cells": self.workspace_cells,
        }


@dataclass
class Execution:
    """Measured result of one concrete ordering."""

    order: Tuple[str, ...]
    reads: int
    extra_reads: int
    peak_cells: int
    delivered: Dict[str, dict] = field(default_factory=dict)
    cached: Tuple[str, ...] = ()

    def codes(self, sub_id: str) -> Dict[int, int]:
        entry = self.delivered.get(sub_id)
        return {} if entry is None else entry["codes"]

    def decoded(self, sub_id: str) -> Dict[int, float]:
        entry = self.delivered.get(sub_id)
        return {} if entry is None else entry["decoded"]


@dataclass
class Plan:
    version: str
    order: Tuple[str, ...]  # rank order of every candidate
    selected: Tuple[str, ...]
    skipped: Tuple[str, ...]
    options: Dict[str, PlanOption]
    execution: Optional[Execution]

    @property
    def reads(self) -> int:
        return self.execution.reads if self.execution else 0

    @property
    def extra_reads(self) -> int:
        return self.execution.extra_reads if self.execution else 0

    @property
    def peak_cells(self) -> int:
        return self.execution.peak_cells if self.execution else 0

    def codes(self, sub_id: str) -> Dict[int, int]:
        if not self.execution:
            return {}
        return self.execution.codes(sub_id)

    def decoded(self, sub_id: str) -> Dict[int, float]:
        if not self.execution:
            return {}
        return self.execution.decoded(sub_id)

    def as_dict(self) -> dict:
        return {
            "version": self.version,
            "order": list(self.order),
            "selected": list(self.selected),
            "skipped": list(self.skipped),
            "reads": self.reads,
            "extra_reads": self.extra_reads,
            "peak_cells": self.peak_cells,
            "options": {k: v.as_dict() for k, v in self.options.items()},
            "actual_order": list(self.execution.order) if self.execution else [],
        }


def _rank(sub: Subscription) -> Tuple[int, str]:
    return (-sub.priority, sub.id)


class Planner:
    """Finds the best orderable combination of subscriptions for one version."""

    def __init__(
        self,
        bundle: Bundle,
        version: str,
        scratch_cells: Optional[float] = None,
        page_reads: Optional[float] = None,
        diagnostic_extra_reads: Optional[float] = None,
        selection: str = "lexicographic",
    ):
        if version not in bundle.versions:
            raise ValueError(f"unknown version {version!r}")
        if selection not in ("lexicographic", "best-effort"):
            raise ValueError(f"unknown selection policy {selection!r}")
        self.bundle = bundle
        self.version = version
        limits = bundle.limits
        self.scratch_cells = float(
            scratch_cells if scratch_cells is not None else limits.get("scratch_cells", math.inf)
        )
        self.page_reads = float(
            page_reads if page_reads is not None else limits.get("page_reads", math.inf)
        )
        self.diag_extra = float(
            diagnostic_extra_reads
            if diagnostic_extra_reads is not None
            else limits.get("diagnostic_extra_reads", math.inf)
        )
        self.selection = selection
        self.last_failures: Dict[str, str] = {}
        self._blocked: Dict[str, str] = {}

    # -- options -------------------------------------------------------------

    def option(self, sub: Subscription, pinned_production: Sequence[str] = ()) -> PlanOption:
        """Explainability, pages, shared/extra split, and tile cost of one subscription."""
        missing = self.bundle.missing_surfaces(sub.kind, sub.name, self.version)
        pages = self.bundle.required_pages(sub.kind, sub.name, self.version)
        unknown = [s for s in missing if s.page_id is None]
        if missing:
            if unknown:
                reason = "bundle carries no page for " + ",".join(
                    f"{s.group}/{s.part}" for s in unknown
                )
            else:
                reason = "version does not serve " + ",".join(
                    f"{s.group}/{s.part}" for s in missing
                )
            return PlanOption(
                subscription_id=sub.id,
                priority=sub.priority,
                role="production" if sub.kind == "output" else "diagnostic",
                deliverable=False,
                reason=reason,
                required_pages=tuple(pages),
                missing=tuple((s.group, s.part) for s in missing),
                rows=self.bundle.effective_rows(sub),
            )
        shared: Tuple[str, ...] = ()
        extra: Tuple[str, ...] = ()
        if sub.kind == "diagnostics":
            pinned = set(pinned_production)
            shared = tuple(p for p in pages if p in pinned)
            extra = tuple(p for p in pages if p not in pinned)
        runtime = Runtime(self.bundle, self.version, self.scratch_cells)
        fits = runtime.fits_tile(sub.kind, sub.name)
        block = runtime.tile_cells_for(sub.kind, sub.name) + runtime.largest_page_cells(
            sub.kind, sub.name
        )
        return PlanOption(
            subscription_id=sub.id,
            priority=sub.priority,
            role="production" if sub.kind == "output" else "diagnostic",
            deliverable=fits,
            reason="all required surfaces readable" if fits else "tile does not fit the workspace",
            required_pages=tuple(pages),
            shared_pages=shared,
            extra_pages=extra,
            rows=self.bundle.effective_rows(sub),
            workspace_cells=block,
        )

    # -- ordering ------------------------------------------------------------

    _MAX_PERMUTATIONS = 5

    def candidate_orders(self, subs: Sequence[Subscription]) -> List[Tuple[str, ...]]:
        """Orders worth trying; production first keeps shared pages warm."""
        ranked = tuple(s.id for s in sorted(subs, key=_rank))
        prod_first = tuple(
            s.id
            for s in sorted(subs, key=lambda s: (s.kind != "output",) + _rank(s))
        )
        diag_first = tuple(
            s.id
            for s in sorted(subs, key=lambda s: (s.kind != "diagnostics",) + _rank(s))
        )
        orders = [ranked, prod_first, diag_first, tuple(reversed(ranked))]
        if len(subs) <= self._MAX_PERMUTATIONS:
            orders.extend(tuple(p) for p in itertools.permutations(ranked))
        seen: List[Tuple[str, ...]] = []
        for order in orders:
            if order not in seen:
                seen.append(order)
        return seen

    # -- measured execution ---------------------------------------------------

    def execute(
        self, ids: Sequence[str], reuse: Optional[Set[str]] = None
    ) -> Optional[Execution]:
        """Best measured execution for this combination, or ``None`` if none fits.

        Every candidate order is *actually* run: page residency, eviction,
        re-reads and workspace all come out of the same accounting code, so the
        reported cost is what the device would spend.  ``reuse`` names members
        whose evidence is already valid; they contribute no reads or tiles.
        """
        subs = [self.bundle.subscriptions[i] for i in ids]
        best: Optional[Execution] = None
        first_failure: Dict[str, str] = {}
        self.last_failures = {}
        for order in self.candidate_orders(subs):
            run = self._run_order(
                [self.bundle.subscriptions[i] for i in order], reuse=reuse or set()
            )
            if run is None:
                for key, value in self.last_failures.items():
                    first_failure.setdefault(key, value)
                continue
            if best is None or (run.reads, run.extra_reads) < (
                best.reads,
                best.extra_reads,
            ):
                best = run
        if best is None:
            self.last_failures = first_failure
        return best

    def failure_reason(self, ids: Sequence[str]) -> str:
        """Why no order for this combination fit (first blocking member)."""
        for sub_id in ids:
            if sub_id in self.last_failures:
                return self.last_failures[sub_id]
        return "no execution order fits the budgets"

    def _run_order(
        self,
        subs: Sequence[Subscription],
        reuse: Optional[Set[str]] = None,
    ) -> Optional[Execution]:
        cache = PageCache(
            self.bundle,
            capacity_cells=self.scratch_cells,
            read_limit=self.page_reads,
        )
        runtime = Runtime(self.bundle, self.version, self.scratch_cells)
        runtime.cache = cache
        production_pages: Set[str] = set()
        extra_reads = 0
        delivered: Dict[str, dict] = {}
        peak = 0
        reuse = reuse or set()
        for sub in subs:
            if sub.id in reuse:
                # Evidence from an earlier delivery still matches the pages,
                # weights and rows; no page is re-read and no tile is built.
                delivered[sub.id] = {
                    "codes": {},
                    "decoded": {},
                    "rows": self.bundle.effective_rows(sub),
                    "reads": 0,
                }
                continue
            if not runtime.can_compute(sub.kind, sub.name):
                self.last_failures[sub.id] = "missing " + ",".join(
                    f"{s.group}/{s.part}"
                    for s in self.bundle.missing_surfaces(
                        sub.kind, sub.name, self.version
                    )
                )
                return None
            if not runtime.fits_tile(sub.kind, sub.name):
                self.last_failures[sub.id] = (
                    "its block does not fit the workspace (needs "
                    f"{runtime.tile_cells_for(sub.kind, sub.name)} tile cells + "
                    f"{runtime.largest_page_cells(sub.kind, sub.name)} page cells)"
                )
                return None
            pages = self.bundle.required_pages(sub.kind, sub.name, self.version)
            fresh = [p for p in pages if p not in cache.resident]
            # Diagnostic pages already made resident by production are shared,
            # not extra.  Only production pages count as pre-reserved.
            if sub.kind == "diagnostics":
                fresh_extra = [
                    p for p in fresh if p not in production_pages
                ]
                if extra_reads + len(fresh_extra) > self.diag_extra:
                    self.last_failures[sub.id] = (
                        f"needs {extra_reads + len(fresh_extra)} page reads beyond "
                        "production's resident pages; diagnostic extra allowance "
                        f"is {self.diag_extra:g}"
                    )
                    return None
            if cache.reads + len(fresh) > self.page_reads:
                self.last_failures[sub.id] = (
                    f"page read budget ({self.page_reads:g}) exhausted"
                )
                return None
            try:
                delivery = runtime.deliver(sub, pages=pages)
            except PageReadBudget as exc:
                self.last_failures[sub.id] = str(exc)
                return None
            except (WorkspaceOverflow, RuntimeError) as exc:
                self.last_failures[sub.id] = str(exc)
                return None
            delivered[sub.id] = {
                "codes": delivery.codes(),
                "decoded": delivery.decoded(),
                "rows": delivery.rows,
                "reads": delivery.reads,
            }
            if sub.kind == "diagnostics":
                extra_reads += len(
                    [p for p in fresh if p not in production_pages]
                )
            else:
                production_pages.update(pages)
            peak = max(peak, runtime.peak_cells)
        return Execution(
            order=tuple(s.id for s in subs),
            reads=cache.reads,
            extra_reads=extra_reads,
            peak_cells=peak,
            delivered=delivered,
            cached=tuple(cache.resident),
        )

    # -- selection ------------------------------------------------------------

    def plan(
        self,
        ids: Optional[Sequence[str]] = None,
        reusable: Optional[Set[str]] = None,
    ) -> Plan:
        self._blocked = {}
        subs = sorted(
            [
                self.bundle.subscriptions[i]
                for i in (ids if ids is not None else self.bundle.subscriptions)
            ],
            key=_rank,
        )
        order = tuple(s.id for s in subs)
        options: Dict[str, PlanOption] = {}

        # Production pages are reserved first so the shared/extra split is
        # stable no matter which diagnostic is considered.  Only production
        # that can actually be explained reserves pages.
        for sub in subs:
            options[sub.id] = self.option(sub)
        pinned: Tuple[str, ...] = ()
        for sub in subs:
            if sub.kind != "output" or not options[sub.id].deliverable:
                continue
            pinned = tuple(
                dict.fromkeys(
                    pinned
                    + self.bundle.required_pages(sub.kind, sub.name, self.version)
                )
            )
        for sub in subs:
            if sub.kind == "diagnostics":
                options[sub.id] = self.option(sub, pinned)

        reusable = set(reusable or ())
        chosen = (
            self._lexicographic(subs, options, reusable)
            if self.selection == "lexicographic"
            else self._best_effort(subs, options, reusable)
        )
        execution = self.execute(chosen, reuse=reusable) if chosen else None
        if chosen and execution is None:
            # Enumeration said feasible but no measured order fit: shrink rather
            # than declare the whole set impossible.  Drop the lowest-ranked
            # member that is still a diagnostic, then any other member.
            for victim in self._drop_order(chosen, subs):
                trial = [i for i in chosen if i != victim]
                execution = self.execute(trial, reuse=reusable) if trial else None
                if trial and execution is not None:
                    chosen = trial
                    break
            else:
                chosen, execution = [], None

        self._annotate_skips(options, order, chosen, execution)
        return Plan(
            version=self.version,
            order=order,
            selected=tuple(chosen),
            skipped=tuple(sid for sid in order if sid not in chosen),
            options=options,
            execution=execution,
        )

    def _drop_order(self, chosen: Sequence[str], subs: Sequence[Subscription]) -> List[str]:
        diagnostics = [
            s.id for s in subs if s.id in chosen and s.kind == "diagnostics"
        ]
        others = [s.id for s in subs if s.id in chosen and s.kind != "diagnostics"]
        return list(reversed(diagnostics)) + list(reversed(others))

    def _annotate_skips(
        self,
        options: Mapping[str, PlanOption],
        order: Sequence[str],
        chosen: Sequence[str],
        execution: Optional[Execution],
    ) -> None:
        for sid in order:
            if sid in chosen:
                continue
            option = options[sid]
            if not option.deliverable:
                continue
            blocked = self._blocked.get(sid)
            if blocked:
                option.reason = blocked
            elif execution:
                option.reason = "higher-priority subscriptions spent the budget"
            else:
                option.reason = "no execution order fits the budgets"

    def _lexicographic(
        self,
        subs: Sequence[Subscription],
        options: Mapping[str, PlanOption],
        reusable: Optional[Set[str]] = None,
    ) -> List[str]:
        """Guarantee the highest feasible rank prefix, never reordering rank."""
        reusable = reusable or set()
        chosen: List[str] = []
        for sub in subs:
            if not options[sub.id].deliverable:
                continue
            trial = chosen + [sub.id]
            if self.execute(trial, reuse=reusable) is not None:
                chosen = trial
            else:
                self._blocked[sub.id] = self.failure_reason(trial)
        return chosen

    def _best_effort(
        self,
        subs: Sequence[Subscription],
        options: Mapping[str, PlanOption],
        reusable: Optional[Set[str]] = None,
    ) -> List[str]:
        """Greedy in rank order, then retry blocked items in leftover budget.

        Unlike the lexicographic pass, a member that lost at its own rank may
        still be appended later if the earlier members left room.
        """
        reusable = reusable or set()
        chosen: List[str] = []
        blocked: List[str] = []
        for sub in subs:
            if not options[sub.id].deliverable:
                continue
            trial = chosen + [sub.id]
            if self.execute(trial, reuse=reusable) is not None:
                chosen = trial
            else:
                blocked.append(sub.id)
                self._blocked[sub.id] = self.failure_reason(trial)
        for sub_id in blocked:
            trial = chosen + [sub_id]
            if self.execute(trial, reuse=reusable) is not None:
                chosen = trial
                self._blocked.pop(sub_id, None)
        return chosen
