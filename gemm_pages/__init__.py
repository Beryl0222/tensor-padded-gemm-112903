"""Blocked two-layer gated projection over logical hidden columns and pages."""

from .api import RunResult, SubscriptionResult, repair_view, run
from .bundle import (
    Bundle,
    Diag,
    HiddenGroup,
    InputPart,
    Output,
    Subscription,
    Surface,
    Version,
    WeightPage,
    load_bundle,
)
from .codes import code_limits, dequantize, quantize
from .ledger import Evidence, Ledger, Shortfall, all_shortfalls, shortfalls
from .ports import (
    diagnostic_cells,
    diagnostic_uncertainty,
    encode_diagnostic,
    encode_production,
    gate,
    gate_derivative,
    production_accumulator,
)
from .runtime import Delivery, HiddenTile, PageCache, Runtime, WorkspaceOverflow
from .scheduler import Execution, Plan, PlanOption, Planner

__all__ = [
    "Bundle",
    "Delivery",
    "Diag",
    "Evidence",
    "Execution",
    "HiddenGroup",
    "HiddenTile",
    "InputPart",
    "Ledger",
    "Output",
    "PageCache",
    "Plan",
    "PlanOption",
    "Planner",
    "RunResult",
    "Runtime",
    "Shortfall",
    "Subscription",
    "SubscriptionResult",
    "Surface",
    "Version",
    "WeightPage",
    "WorkspaceOverflow",
    "all_shortfalls",
    "code_limits",
    "dequantize",
    "diagnostic_cells",
    "diagnostic_uncertainty",
    "encode_diagnostic",
    "encode_production",
    "gate",
    "gate_derivative",
    "load_bundle",
    "production_accumulator",
    "quantize",
    "repair_view",
    "run",
    "shortfalls",
]
