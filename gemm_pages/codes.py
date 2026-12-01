"""Signed fixed-point codes shared by the production and diagnostic ports.

Both ports read the same biased hidden value but keep different formats:
production uses signed 16-bit codes at ``output_scale``; diagnostics use their
own ``encoding``/``scale``.  Rounding is half-even and saturation is explicit.
"""

from __future__ import annotations

_CODE_LIMITS = {"i8": (-128, 127), "i16": (-32768, 32767)}


def code_limits(encoding: str) -> tuple[int, int]:
    try:
        return _CODE_LIMITS[encoding]
    except KeyError:
        raise ValueError(f"unknown code encoding {encoding!r}") from None


def quantize(value: float, scale: float, encoding: str) -> int:
    """Round half-even then saturate onto the signed integer grid."""
    if scale <= 0:
        raise ValueError("code scale must be positive")
    lo, hi = code_limits(encoding)
    # Python's round() is half-even on the exact binary value, so no hidden
    # intermediate rounding can change the tie behaviour.
    code = round(float(value) / float(scale))
    return max(lo, min(hi, int(code)))


def dequantize(code: int, scale: float) -> float:
    return float(code) * float(scale)


def quantize_error_bound(scale: float, encoding: str) -> float:
    """Largest error a value inside the code range can incur from rounding."""
    return 0.5 * float(scale)


__all__ = [
    "code_limits",
    "quantize",
    "dequantize",
    "quantize_error_bound",
]
