"""Evidence ledger: reuse earlier deliveries, and name what a repair still lacks.

Entries are keyed by ``(subscription id, consumer, fingerprint)``.  The
fingerprint covers the pages, their weights, the input rows and the needed
column set, but not the version name, so an unrelated diagnostic delivered in
an older version stays reusable after a page swap.  Rounded codes are stored for
audit only; nothing reads them back into a computation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .bundle import Bundle


@dataclass
class Evidence:
    subscription_id: str
    kind: str
    name: str
    version: str
    fingerprint: str
    rows: Tuple[int, ...]
    codes: Dict[int, int]
    decoded: Dict[int, float]

    @property
    def key(self) -> Tuple[str, str, str]:
        return (self.subscription_id, self.name, self.fingerprint)


@dataclass
class Shortfall:
    """Exactly which subscription is waiting on which input segment."""

    subscription_id: str
    kind: str
    name: str
    version: str
    group: str
    part: str
    page_id: str
    message: str

    def as_dict(self) -> dict:
        return {
            "subscription": self.subscription_id,
            "kind": self.kind,
            "name": self.name,
            "version": self.version,
            "group": self.group,
            "input_part": self.part,
            "page": self.page_id,
            "message": self.message,
        }


class Ledger:
    """In-memory store of delivered evidence plus lookups used by repair flows."""

    def __init__(self, bundle: Bundle):
        self.bundle = bundle
        self.entries: Dict[Tuple[str, str, str], Evidence] = {}

    def fingerprint(
        self,
        kind: str,
        name: str,
        version: str,
        rows: Sequence[int],
        bundle: Optional[Bundle] = None,
    ) -> str:
        # Always fingerprint against the bundle of the *current* run: an old
        # ledger may have been built while the input rows were different.
        active = self.bundle if bundle is None else bundle
        return active.evidence_fingerprint(kind, name, version, rows)

    def record(self, plan, bundle: Optional[Bundle] = None) -> List[Evidence]:
        """Store everything a successful plan actually delivered."""
        if plan.execution is None:
            return []
        stored: List[Evidence] = []
        for sub_id in plan.selected:
            sub = self.bundle.subscriptions[sub_id]
            view = plan.execution.delivered.get(sub_id)
            if view is None:
                continue
            rows = tuple(view["rows"])
            entry = Evidence(
                subscription_id=sub_id,
                kind=sub.kind,
                name=sub.name,
                version=plan.version,
                fingerprint=self.fingerprint(
                    sub.kind, sub.name, plan.version, rows, bundle
                ),
                rows=rows,
                codes=dict(view["codes"]),
                decoded=dict(view["decoded"]),
            )
            self.entries[entry.key] = entry
            stored.append(entry)
        return stored

    def lookup(
        self,
        sub_id: str,
        version: str,
        rows: Optional[Sequence[int]] = None,
        bundle: Optional[Bundle] = None,
    ) -> Optional[Evidence]:
        """Find already-delivered evidence valid for the current inputs.

        When ``rows`` is given the entry must cover exactly those rows.  The
        fingerprint is recomputed against ``bundle`` (the current run's input),
        so changed rows or changed page weights invalidate the entry.
        """
        active = self.bundle if bundle is None else bundle
        sub = active.subscriptions[sub_id]
        target_rows = tuple(rows) if rows is not None else active.effective_rows(sub)
        fp = self.fingerprint(sub.kind, sub.name, version, target_rows, active)
        return self.entries.get((sub_id, sub.name, fp))

    def reusable(self, plan, bundle: Optional[Bundle] = None) -> Dict[str, Evidence]:
        """Split plan members into already-delivered vs freshly needed."""
        active = self.bundle if bundle is None else bundle
        found: Dict[str, Evidence] = {}
        for sub_id in plan.selected:
            hit = self.lookup(sub_id, plan.version, bundle=active)
            if hit is not None:
                found[sub_id] = hit
        return found


def shortfalls(bundle: Bundle, sub_id: str, version: str) -> List[Shortfall]:
    """Everything one subscription is waiting on that ``version`` cannot serve.

    A subscription that lost its second-layer page first gains a new hidden
    column dependency; a different input segment may still be outstanding even
    though the group was previously fully served.  Each shortfall names the
    subscription, group, segment and page.
    """
    sub = bundle.subscriptions[sub_id]
    out: List[Shortfall] = []
    for surface in bundle.missing_surfaces(sub.kind, sub.name, version):
        page = (
            bundle.page_for(surface.group, surface.part)
            if surface.page_id is None
            else bundle.pages[surface.page_id]
        )
        page_id = surface.page_id or (
            f"{surface.group}-{surface.part}" if page is None else page.id
        )
        if surface.page_id is None:
            message = (
                f"subscription {sub_id!r} needs group {surface.group!r} input segment "
                f"{surface.part!r}; the bundle has no such page"
            )
        else:
            message = (
                f"subscription {sub_id!r} needs input segment {surface.part!r} of group "
                f"{surface.group!r} (page {surface.page_id!r} not readable in {version!r})"
            )
        out.append(
            Shortfall(
                subscription_id=sub_id,
                kind=sub.kind,
                name=sub.name,
                version=version,
                group=surface.group,
                part=surface.part,
                page_id=page_id,
                message=message,
            )
        )
    return out


def all_shortfalls(bundle: Bundle, version: str) -> List[Shortfall]:
    out: List[Shortfall] = []
    for sub_id in sorted(bundle.subscriptions):
        out.extend(shortfalls(bundle, sub_id, version))
    return out
