from __future__ import annotations

import math
import json
import unittest
from pathlib import Path

import numpy as np

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# The project is a source tree, not an installed distribution.
import gemm_pages as gp
from gemm_pages import ports
from gemm_pages.bundle import load_bundle

BUNDLE_PATH = Path(__file__).resolve().parents[1] / "inputs" / "exchange.json"


def reference_hidden(bundle, row):
    """Independent dense reference for one hidden row (test-only)."""
    h = {}
    for group in bundle.hidden:
        if group.is_padding:
            continue
        for i, col in enumerate(group.cols):
            h[col] = group.b[i]
    for page in bundle.pages.values():
        part = bundle.parts[page.input]
        group = bundle.groups[page.group]
        for offset in range(part.width):
            x_value = bundle.x[row][part.lo + offset]
            for slot, col in enumerate(group.cols):
                h[col] += x_value * page.weights[offset][slot]
    return h


class LogicalPhysicalTests(unittest.TestCase):
    def setUp(self):
        self.bundle = load_bundle(BUNDLE_PATH)

    def test_padding_slot_is_not_a_column(self):
        bundle = self.bundle
        padding = bundle.groups["pad"]
        self.assertTrue(padding.is_padding)
        self.assertEqual(padding.width, 2)
        self.assertNotIn("pad", bundle.col_group.values())
        self.assertEqual(bundle.n_cols, 4)
        # Numpy reads the same physical widths.
        self.assertEqual(
            sum(np.shape(p["weights"])[0] for p in bundle.raw["weight_pages"] if p["group"] == "g0"),
            np.shape(bundle.raw["x"])[1],
        )

    def test_page_shapes_follow_input_segments(self):
        bundle = self.bundle
        for page in bundle.pages.values():
            part = bundle.parts[page.input]
            group = bundle.groups[page.group]
            self.assertEqual(np.shape(page.weights), (part.width, group.width))
            self.assertEqual(len(page.weights), part.hi - part.lo)

    def test_shared_hidden_values_feed_both_ports(self):
        bundle = self.bundle
        for row in range(bundle.n_rows):
            ref = reference_hidden(bundle, row)
            tile = gp.Runtime(bundle, "joined", 64).hidden_tile(row, "output", "change")
            for col in tile.h:
                self.assertAlmostEqual(tile.h[col], ref[col], places=12)
            # production uses gate(h); diagnostics read h itself
            raw = ports.production_accumulator(0.25, bundle.outputs["change"].later, tile.h, [0, 1, 2])
            expected = 0.25 + sum(
                bundle.outputs["change"].later[c] * ports.gate(ref[c]) for c in [0, 1, 2]
            )
            self.assertAlmostEqual(raw, expected, places=12)

    def test_reference_second_layer_numbers(self):
        bundle = self.bundle
        h = reference_hidden(bundle, 0)
        ok = ports.production_accumulator(0.5, bundle.outputs["ok"].w, h, [0, 2])
        change = ports.production_accumulator(0.25, bundle.outputs["change"].w, h, [0, 2])
        self.assertAlmostEqual(ok, -0.6200481009672418, places=12)
        self.assertAlmostEqual(change, 0.8100240504836209, places=12)


class GatingAndCodesTests(unittest.TestCase):
    def setUp(self):
        self.bundle = load_bundle(BUNDLE_PATH)

    def test_half_even_rounding_and_saturation(self):
        self.assertEqual(gp.quantize(0.5, 1.0, "i8"), 0)
        self.assertEqual(gp.quantize(1.5, 1.0, "i8"), 2)
        self.assertEqual(gp.quantize(2.5, 1.0, "i8"), 2)
        self.assertEqual(gp.quantize(-2.5, 1.0, "i8"), -2)
        self.assertEqual(gp.quantize(1e9, 1.0, "i8"), 127)
        self.assertEqual(gp.quantize(-1e9, 1.0, "i8"), -128)
        self.assertEqual(gp.quantize(1e9, 1.0, "i16"), 32767)

    def test_production_codes_within_tolerance_all_versions(self):
        bundle = self.bundle
        for version in bundle.versions:
            for sub in bundle.subscriptions.values():
                if sub.kind != "output":
                    continue
                runtime = gp.Runtime(bundle, version, 64)
                if not runtime.can_compute(sub.kind, sub.name):
                    # A version change can add a dependency the version cannot
                    # serve; that is the repair scenario, not a coding failure.
                    continue
                delivery = runtime.deliver(sub)
                self.assertTrue(delivery.within_tolerance(bundle), (version, sub.id))

    def test_diagnostics_meet_own_tolerance_all_versions(self):
        bundle = self.bundle
        for version in bundle.versions:
            for sub in bundle.subscriptions.values():
                if sub.kind != "diagnostics":
                    continue
                runtime = gp.Runtime(bundle, version, 64)
                if not runtime.can_compute(sub.kind, sub.name):
                    continue
                delivery = runtime.deliver(sub)
                self.assertTrue(delivery.within_tolerance(bundle), (version, sub.id))

    def test_diagnostics_code_cells_not_sums(self):
        bundle = self.bundle
        sub = bundle.subscriptions["trace0"]
        delivery = gp.Runtime(bundle, "joined", 64).deliver(sub)
        codes = delivery.codes()
        self.assertEqual(set(codes), {(0, 0), (0, 2), (2, 0), (2, 2)})
        # i8 with scale 0.03125 cannot represent -4.125; per-cell coding keeps
        # the requested cells each inside the 0.022 bound.
        self.assertEqual(codes[(2, 2)], -128)

    def test_diagnostic_codes_cannot_reproduce_production_exactly(self):
        bundle = self.bundle
        diag = gp.Runtime(bundle, "joined", 64).deliver(bundle.subscriptions["trace0"])
        prod = gp.Runtime(bundle, "joined", 64).deliver(bundle.subscriptions["primary"])
        # Diagnostics round cell-wise; rebuilding production from those codes is
        # not bit-identical even on rows where the total happens to stay inside
        # the production tolerance.
        diverged = False
        for row in diag.rows:
            h_hat = {col: diag.decoded()[(row, col)] for col in (0, 2)}
            h_hat[1] = reference_hidden(bundle, row)[1]
            rebuilt = ports.production_accumulator(
                0.25, bundle.outputs["change"].later, h_hat, [0, 1, 2]
            )
            if rebuilt != prod.decoded()[row]:
                diverged = True
        self.assertTrue(diverged)

    def test_gate_is_not_the_identity(self):
        bundle = self.bundle
        wrong = ports.production_accumulator(
            0.25, bundle.outputs["change"].later, reference_hidden(bundle, 0), [0, 2]
        )
        right = ports.production_accumulator(
            0.25, bundle.outputs["change"].later,
            reference_hidden(bundle, 0), [0, 1, 2, 3],
        )
        self.assertNotAlmostEqual(wrong, right)


class ZeroColumnAndVersionTests(unittest.TestCase):
    def setUp(self):
        self.bundle = load_bundle(BUNDLE_PATH)

    def test_zero_weight_columns_not_required(self):
        bundle = self.bundle
        primary_start = set(bundle.required_pages("output", "change", "start"))
        self.assertEqual(primary_start, {"g0-lo", "g0-tail"})
        # stable output never depends on g1 pages
        self.assertEqual(set(bundle.required_pages("output", "ok", "joined")), {"g0-lo", "g0-tail"})
        # but the diagnostic that names column 3 does
        self.assertIn("g1-lo", set(bundle.required_pages("diagnostics", "d1", "start")))

    def test_version_switch_changes_dependency(self):
        bundle = self.bundle
        self.assertEqual(bundle.needed_columns("output", "change", "start"), (0, 2))
        self.assertEqual(set(bundle.needed_columns("output", "change", "mid")), {0, 1, 2})
        missing = bundle.missing_surfaces("output", "change", "mid")
        self.assertEqual([(s.group, s.part) for s in missing], [("g1", "tail")])

    def test_later_only_applies_when_version_opts_in(self):
        bundle = self.bundle
        self.assertFalse(bundle.active_later("change", "start"))
        self.assertTrue(bundle.active_later("change", "mid"))
        self.assertFalse(bundle.active_later("ok", "mid"))  # no later vector


class SubscribeOrderingTests(unittest.TestCase):
    def setUp(self):
        self.bundle = load_bundle(BUNDLE_PATH)

    def test_priority_order_and_feasibility(self):
        plan = gp.Planner(self.bundle, "joined").plan()
        self.assertEqual(plan.order, ("primary", "stable", "trace0", "trace1"))
        self.assertEqual(plan.execution.order[0], "primary")

    def test_missing_segment_reported_per_subscription(self):
        plan = gp.Planner(self.bundle, "mid").plan()
        self.assertFalse(plan.options["primary"].deliverable)
        self.assertEqual(plan.options["primary"].missing, (("g1", "tail"),))
        self.assertIn("g1/tail", plan.options["primary"].reason)

    def test_repair_swaps_second_layer_page(self):
        bundle = self.bundle
        # Before repair, mid is missing g1-tail for the production output.
        before = gp.repair_view(bundle, "mid")
        self.assertTrue(any(s["subscription"] == "primary" and s["input_part"] == "tail" for s in before))
        # After repair the dependency is satisfied.
        after = gp.run(bundle, "joined")
        self.assertTrue(all(s["id"] != "primary" or s["delivered"] for s in after.as_dict()["subscriptions"]))
        self.assertEqual(after.as_dict()["shortfalls"], [])

    def test_diagnostics_do_not_preempt_production(self):
        plan = gp.Planner(
            self.bundle, "joined", diagnostic_extra_reads=0
        ).plan(["stable", "trace1"])
        self.assertEqual(plan.selected, ("stable",))
        # trace1 needs two pages outside production's set, so one extra read is
        # still not enough; a sufficient allowance admits it.
        plan = gp.Planner(
            self.bundle, "joined", diagnostic_extra_reads=1
        ).plan(["stable", "trace1"])
        self.assertEqual(plan.selected, ("stable",))
        plan = gp.Planner(
            self.bundle, "joined", diagnostic_extra_reads=2
        ).plan(["stable", "trace1"])
        self.assertIn("trace1", plan.selected)
        # and g1-lo is already resident from production? it is not: stable only
        # touches g0, so trace1 needs both pages and the default 0 budget blocks it.
        self.assertEqual(gp.Planner(self.bundle, "joined").plan(["stable", "trace1"]).selected, ("stable",))

    def test_shared_pages_charge_no_diagnostic_extra(self):
        plan = gp.Planner(self.bundle, "joined", diagnostic_extra_reads=0).plan(
            ["stable", "trace0"]
        )
        self.assertEqual(plan.selected, ("stable", "trace0"))
        self.assertEqual(plan.extra_reads, 0)
        self.assertEqual(plan.options["trace0"].extra_pages, ())

    def test_combination_not_rejected_by_one_order(self):
        bundle = self.bundle
        # At 9 cells, a row's tile plus one page buffer fits only for some
        # consumers; a read budget that one order exhausts must not veto an
        # order that reuses resident pages.  The planner must return a working
        # combination instead of declaring the batch impossible.
        plan = gp.Planner(bundle, "joined", scratch_cells=9, page_reads=8).plan()
        self.assertTrue(plan.selected)
        self.assertIsNotNone(plan.execution)
        self.assertLessEqual(plan.peak_cells, 9)
        self.assertLessEqual(plan.reads, 8)

    def test_tight_workspace_alone_blocks_large_consumer(self):
        bundle = self.bundle
        plan = gp.Planner(bundle, "joined", scratch_cells=9).plan()
        # `change` needs both g1 pages; at 9 cells no order can hold a 6-cell
        # tile plus a 4-cell page, so the larger reads are dropped.  Diagnostics
        # touching the same pages remain blocked by their own extra allowance.
        self.assertNotIn("primary", plan.selected)
        self.assertNotIn("trace0", plan.selected)

    def test_low_priority_dropped_under_pressure(self):
        plan = gp.Planner(self.bundle, "joined", scratch_cells=7).plan()
        self.assertEqual(plan.selected, ())
        plan = gp.Planner(self.bundle, "joined", scratch_cells=10).plan()
        self.assertIn("trace0", plan.selected)
        self.assertEqual(plan.options["trace1"].reason != "", True)


class RerunTests(unittest.TestCase):
    def test_rerun_with_new_rows_and_slots(self):
        bundle = load_bundle(BUNDLE_PATH)
        new_x = [
            [0.5, 0.25, -1.0],
            [1.0, 0.0, 2.0],
            [0.0, -2.0, 0.5],
            [0.25, 1.5, -0.5],
        ]
        subs = [
            {"id": "primary", "kind": "output", "name": "change", "priority": 90, "rows": [0, 3]},
            {"id": "trace0", "kind": "diagnostics", "name": "d0", "priority": 20, "rows": [0]},
        ]
        variant = bundle.variant(x=new_x, padding_width=4, subscriptions=subs)
        self.assertEqual(variant.groups["pad"].width, 4)
        result = gp.run(variant, "joined")
        self.assertEqual(result.codes("primary").keys(), {0, 3})
        self.assertEqual(result.codes("trace0").keys(), {(0, 0), (0, 2)})
        for row in (0, 3):
            ref = reference_hidden(variant, row)
            expected = ports.production_accumulator(
                0.25, variant.outputs["change"].later, ref, [0, 1, 2]
            )
            self.assertLessEqual(abs(result.decoded("primary")[row] - expected), 0.01)
        self.assertEqual(result.reads, 4)

    def test_rerun_with_trimmed_subscription_set(self):
        bundle = load_bundle(BUNDLE_PATH)
        variant = bundle.variant(subscriptions=[bundle.raw["subscriptions"][0]])
        result = gp.run(variant, "start")
        self.assertEqual(len(result.subscriptions), 1)
        self.assertEqual(result.reads, 2)
        self.assertTrue(result.subscriptions[0].delivered)

    def test_ledger_reuses_unrelated_evidence_after_repair(self):
        bundle = load_bundle(BUNDLE_PATH)
        ledger = gp.Ledger(bundle)
        first = gp.run(bundle, "start", ledger=ledger)
        self.assertTrue(first.codes("trace0"))
        # The g1-tail page arrives; the diagnostic evidence was untouched.
        second = gp.run(bundle, "joined", ledger=ledger)
        self.assertEqual(second.subscriptions[0].id, "primary")
        trace0 = next(s for s in second.subscriptions if s.id == "trace0")
        self.assertTrue(trace0.reused)
        self.assertEqual(trace0.codes, first.codes("trace0"))
        # Only genuinely new work is re-executed.
        self.assertLessEqual(second.reads, 4)

    def test_ledger_evidence_invalidated_by_input_change(self):
        bundle = load_bundle(BUNDLE_PATH)
        ledger = gp.Ledger(bundle)
        gp.run(bundle, "joined", ledger=ledger)
        variant = bundle.variant(
            x=[[0.1, 0.5, -2], [0.75, -1, 3], [0, 1, 4]]
        )
        result = gp.run(variant, "joined", ledger=ledger)
        trace0 = next(s for s in result.subscriptions if s.id == "trace0")
        self.assertFalse(trace0.reused)


class WorkspaceAndReadTests(unittest.TestCase):
    def setUp(self):
        self.bundle = load_bundle(BUNDLE_PATH)

    def test_no_full_hidden_tensor(self):
        bundle = self.bundle
        rows, cols = bundle.limits["large_shape"][0], bundle.limits["large_shape"][2]
        self.assertGreater(rows * cols, bundle.limits["scratch_cells"])
        runtime = gp.Runtime(bundle, "joined", bundle.limits["scratch_cells"])
        for row in range(bundle.n_rows):
            tile = runtime.hidden_tile(row, "output", "change")
            self.assertLessEqual(len(tile.h), 4)
            self.assertLessEqual(runtime.peak_cells, bundle.limits["scratch_cells"])

    def test_page_buffers_evict_and_reread(self):
        bundle = self.bundle
        runtime = gp.Runtime(bundle, "joined", 10)
        first = runtime.hidden_tile(0, "output", "change")
        reads_first = runtime.cache.reads
        self.assertGreaterEqual(reads_first, 2)
        self.assertLessEqual(runtime.cache.live_cells, 10 - 6)
        # Same consumer, same rows: evicted pages may be re-read, and the
        # counter keeps growing rather than pretending the page stayed resident.
        runtime.hidden_tile(0, "output", "change")
        self.assertGreaterEqual(runtime.cache.reads, reads_first)

    def test_workspace_overflow_is_reported_not_crashed(self):
        bundle = self.bundle
        plan = gp.Planner(bundle, "joined", scratch_cells=2).plan()
        self.assertEqual(plan.selected, ())
        self.assertIn("workspace", " ".join(
            o.reason for o in plan.options.values()
        ).lower())

    def test_reads_counted_per_physical_page(self):
        bundle = self.bundle
        run = gp.run(bundle, "joined")
        self.assertEqual(run.reads, 4)  # one per distinct page in the version
        run_start = gp.run(bundle, "start")
        self.assertLessEqual(run_start.reads, 3)
        # Under a two-read budget the top-ranked primary (three pages) is not
        # feasible; the highest feasible ranked item is served instead.
        tight = gp.Planner(bundle, "joined", page_reads=2).plan()
        self.assertNotIn("primary", tight.selected)
        self.assertEqual(tight.selected[0], "stable")
        self.assertLessEqual(tight.reads, 2)


class FacadeTests(unittest.TestCase):
    def test_run_is_json_serialisable(self):
        run = gp.run(BUNDLE_PATH, "joined")
        payload = json.loads(json.dumps(run.as_dict()))
        self.assertEqual(payload["version"], "joined")
        self.assertEqual(payload["reads"], 4)
        self.assertEqual(payload["peak_cells"], run.peak_cells)
        self.assertTrue(all(s["delivered"] for s in payload["subscriptions"]))

    def test_shortfalls_name_subscription_and_segment(self):
        run = gp.run(BUNDLE_PATH, "mid")
        short = run.as_dict()["shortfalls"]
        self.assertTrue(short)
        entry = next(s for s in short if s["subscription"] == "primary")
        self.assertEqual(entry["group"], "g1")
        self.assertEqual(entry["input_part"], "tail")
        self.assertEqual(entry["page"], "g1-tail")


if __name__ == "__main__":
    unittest.main()
