"""Embeddable facade: the whole pipeline in one CPU-friendly entry point.

``run`` parses a bundle, plans the requested subscriptions for one weight
version under the bundle's budgets, executes the best order it found, and
returns the production/diagnostic codes plus the measured cost.  It never holds
a full hidden tensor, never rebuilds a production value from a rounded
diagnostic code, and reports exactly which subscription waits on which input
segment.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .bundle import Bundle, load_bundle
from .ledger import Evidence, Ledger, Shortfall, all_shortfalls, shortfalls
from .scheduler import Plan, Planner


@dataclass
class SubscriptionResult:
    id: str
    kind: str
    name: str
    delivered: bool
    priority: int
    rows: Tuple[int, ...]
    codes: Dict[int, int]
    decoded: Dict[int, float]
    reason: str
    required_pages: Tuple[str, ...]
    workspace_cells: int
    reused: bool = False

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "name": self.name,
            "delivered": self.delivered,
            "priority": self.priority,
            "rows": list(self.rows),
            "codes": {str(k): v for k, v in sorted(self.codes.items())},
            "decoded": {str(k): v for k, v in sorted(self.decoded.items())},
            "reason": self.reason,
            "required_pages": list(self.required_pages),
            "workspace_cells": self.workspace_cells,
            "reused": self.reused,
        }


@dataclass
class RunResult:
    version: str
    plan: Plan
    subscriptions: List[SubscriptionResult]
    shortfalls: List[Shortfall]
    ledger: Optional[Ledger] = None

    # -- measured cost --------------------------------------------------------

    @property
    def reads(self) -> int:
        return self.plan.reads

    @property
    def diagnostic_extra_reads(self) -> int:
        return self.plan.extra_reads

    @property
    def peak_cells(self) -> int:
        return self.plan.peak_cells

    def codes(self, sub_id: str) -> Dict[int, int]:
        for result in self.subscriptions:
            if result.id == sub_id:
                return result.codes
        return {}

    def decoded(self, sub_id: str) -> Dict[int, float]:
        for result in self.subscriptions:
            if result.id == sub_id:
                return result.decoded
        return {}

    def as_dict(self) -> dict:
        return {
            "version": self.version,
            "reads": self.reads,
            "diagnostic_extra_reads": self.diagnostic_extra_reads,
            "peak_cells": self.peak_cells,
            "actual_order": list(self.plan.execution.order) if self.plan.execution else [],
            "subscriptions": [s.as_dict() for s in self.subscriptions],
            "shortfalls": [s.as_dict() for s in self.shortfalls],
        }


def run(
    bundle: Bundle | str | Path,
    version: str,
    subscriptions: Optional[Sequence[str]] = None,
    *,
    scratch_cells: Optional[float] = None,
    page_reads: Optional[float] = None,
    diagnostic_extra_reads: Optional[float] = None,
    selection: str = "lexicographic",
    ledger: Optional[Ledger] = None,
    record: bool = True,
) -> RunResult:
    """Plan and execute one batch; optionally reuse and update an evidence ledger."""
    if not isinstance(bundle, Bundle):
        bundle = load_bundle(bundle)
    planner = Planner(
        bundle,
        version,
        scratch_cells=scratch_cells,
        page_reads=page_reads,
        diagnostic_extra_reads=diagnostic_extra_reads,
        selection=selection,
    )
    reusable: Set[str] = set()
    found: Dict[str, Evidence] = {}
    if ledger is not None:
        # Reused evidence costs no pages and no tiles, so planning must know it
        # up front; otherwise a repair run would be charged twice for work it
        # already owns.
        candidate_ids = (
            list(subscriptions) if subscriptions is not None else list(bundle.subscriptions)
        )
        for sub_id in candidate_ids:
            sub = bundle.subscriptions[sub_id]
            if not bundle.missing_surfaces(sub.kind, sub.name, version):
                hit = ledger.lookup(sub_id, version, bundle=bundle)
                if hit is not None:
                    reusable.add(sub_id)
                    found[sub_id] = hit
    plan = planner.plan(subscriptions, reusable=reusable)
    execution = plan.execution
    results: List[SubscriptionResult] = []
    for sub_id in plan.order:
        sub = bundle.subscriptions[sub_id]
        option = plan.options[sub_id]
        reuse = found.get(sub_id)
        if reuse is not None:
            results.append(
                SubscriptionResult(
                    id=sub_id,
                    kind=sub.kind,
                    name=sub.name,
                    delivered=True,
                    priority=sub.priority,
                    rows=reuse.rows,
                    codes=dict(reuse.codes),
                    decoded=dict(reuse.decoded),
                    reason="reused existing evidence",
                    required_pages=option.required_pages,
                    workspace_cells=option.workspace_cells,
                    reused=True,
                )
            )
            continue
        if execution is None or sub_id not in execution.delivered:
            results.append(
                SubscriptionResult(
                    id=sub_id,
                    kind=sub.kind,
                    name=sub.name,
                    delivered=False,
                    priority=sub.priority,
                    rows=(),
                    codes={},
                    decoded={},
                    reason=option.reason,
                    required_pages=option.required_pages,
                    workspace_cells=option.workspace_cells,
                )
            )
            continue
        view = execution.delivered[sub_id]
        results.append(
            SubscriptionResult(
                id=sub_id,
                kind=sub.kind,
                name=sub.name,
                delivered=True,
                priority=sub.priority,
                rows=tuple(view["rows"]),
                codes=dict(view["codes"]),
                decoded=dict(view["decoded"]),
                reason="delivered",
                required_pages=option.required_pages,
                workspace_cells=option.workspace_cells,
            )
        )

    if ledger is not None and record:
        ledger.record(plan, bundle)

    short = []
    for sub in bundle.subscriptions.values():
        if sub.id in plan.selected:
            continue
        short.extend(shortfalls(bundle, sub.id, version))

    return RunResult(
        version=version,
        plan=plan,
        subscriptions=results,
        shortfalls=short,
        ledger=ledger,
    )


def repair_view(
    bundle: Bundle | str | Path, version: str
) -> List[dict]:
    """Which subscriptions still await which input segment in this version."""
    if not isinstance(bundle, Bundle):
        bundle = load_bundle(bundle)
    return [s.as_dict() for s in all_shortfalls(bundle, version)]
