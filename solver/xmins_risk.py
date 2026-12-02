"""Shared floor-anchored Capped xMins Risk Ramp helpers (ADR 0074)."""

from __future__ import annotations

DEFAULT_STARTER_XMINS_FLOOR: float = 65.0
DEFAULT_STARTER_XMINS_PENALTY: float = 10.0
DEFAULT_BENCH_COVER_MIN: int = 12
DEFAULT_BENCH_COVER_XMINS: float = 65.0
DEFAULT_BENCH_COVER_PENALTY: float = 1.5
DEFAULT_XMINS_RAMP_WIDTH: float = 30.0


def outfield_starter_risk_penalty(
    xmins: float,
    *,
    floor: float = DEFAULT_STARTER_XMINS_FLOOR,
    penalty: float = DEFAULT_STARTER_XMINS_PENALTY,
    ramp_width: float = DEFAULT_XMINS_RAMP_WIDTH,
    is_outfield: bool = True,
) -> float:
    """Return capped linear starter risk penalty below `floor` (or binary step when `ramp_width <= 0`)."""
    if not is_outfield or penalty <= 0.0:
        return 0.0
    m = float(xmins)
    f = float(floor)
    pen = float(penalty)
    w = float(ramp_width)
    if w <= 0.0:
        return pen if m < f else 0.0
    return pen * min(1.0, max(0.0, (f - m) / w))


def bench_cover_contribution(
    xmins: float,
    *,
    bench_cover_xmins: float = DEFAULT_BENCH_COVER_XMINS,
    ramp_width: float = DEFAULT_XMINS_RAMP_WIDTH,
) -> float:
    """Return soft bench-cover contribution in [0, 1] anchored at `bench_cover_xmins`."""
    m = float(xmins)
    b = float(bench_cover_xmins)
    w = float(ramp_width)
    if w <= 0.0:
        return 1.0 if m >= b else 0.0
    lower = b - w
    return min(1.0, max(0.0, (m - lower) / w))
