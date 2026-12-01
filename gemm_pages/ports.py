"""Two read ports over the *same* biased hidden value.

``gated(h) = h * sigmoid(h)`` is what the first-layer output feeds to the
second-layer weights; diagnostics stop at the pre-gate ``h``.  The sample
bundle's one-row check (``x[0]``, all pages) gives::

    h   = [0.3000, 0.1000, 2.7500, 5.2000]      (bias + weight*x)
    ok  = 0.5*? ... = -0.6200481009...           (gated)
    chg = 0.25 + (-0.5)*gate(0.3) + 0.25*gate(2.75) = 0.8231485301...

Nothing in here accepts a rounded code as an input to the production path:
production always multiplies the gate of the *same* ``h`` the diagnostic port
reads, so a diagnostic code can never leak into a production value.
"""

from __future__ import annotations

import math
from typing import Iterable, Mapping, Sequence, Tuple

from .codes import dequantize, quantize


def gate(h: float) -> float:
    """h * logistic(h)."""
    return h * (0.5 + 0.5 * math.tanh(0.5 * h))


def gate_derivative(h: float) -> float:
    s = 0.5 + 0.5 * math.tanh(0.5 * h)
    return s + h * 0.5 * s * (1.0 - s)


def gate_interval(h_lo: float, h_hi: float) -> Tuple[float, float]:
    """Gated range for a pre-gate uncertainty interval (gate is increasing)."""
    return gate(h_lo), gate(h_hi)


def diagnostic_uncertainty(h: float, atol: float) -> float:
    """How much a production value could move if built from a diagnostic code.

    A diagnostic code only pins ``h`` to ``[h-atol, h+atol]``; gating that band
    leaves at least ``atol * gate'`` uncertainty, which is why production is
    never reconstructed from diag codes.
    """
    lo, hi = gate_interval(h - atol, h + atol)
    return hi - lo


def encode_production(value: float, scale: float, encoding: str = "i16") -> Tuple[int, float]:
    """(code, decoded) for a production value."""
    code = quantize(value, scale, encoding)
    return code, dequantize(code, scale)


def encode_diagnostic(value: float, diag) -> Tuple[int, float]:
    code = quantize(value, diag.scale, diag.encoding)
    return code, dequantize(code, diag.scale)


def production_accumulator(
    bias: float,
    weights: Sequence[float],
    h: Mapping[int, float],
    needed_cols: Iterable[int],
) -> float:
    """Second layer over gated hidden values; exact-zero columns contribute 0."""
    acc = float(bias)
    for col in needed_cols:
        w = weights[col]
        if w != 0.0:
            acc += w * gate(h[col])
    return acc


def diagnostic_cells(h: Mapping[int, float], cols: Iterable[int]) -> dict[int, float]:
    """The diagnostic port sees exactly these pre-gate values, cell by cell."""
    return {c: h[c] for c in cols}


def encode_diagnostic_cells(h, cols, diag):
    """Per-cell (col, raw, code, decoded) rows in the diagnostic's own format.

    A diagnostic requests individual hidden cells, and each requested value must
    meet that diagnostic's absolute error bound.  Coding the cells separately
    keeps the rounding error local; one saturated cell cannot corrupt the rest.
    """
    rows = []
    for col in cols:
        raw = h[col]
        code, decoded = encode_diagnostic(raw, diag)
        rows.append((col, raw, code, decoded))
    return rows


__all__ = [
    "gate",
    "gate_derivative",
    "gate_interval",
    "diagnostic_uncertainty",
    "encode_production",
    "encode_diagnostic",
    "production_accumulator",
    "diagnostic_cells",
    "encode_diagnostic_cells",
]
