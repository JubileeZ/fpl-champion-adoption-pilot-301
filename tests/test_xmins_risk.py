"""Unit tests for shared Capped xMins Risk Ramp helpers (ADR 0074)."""

from __future__ import annotations

import pytest

from solver.xmins_risk import (
    DEFAULT_BENCH_COVER_MIN,
    DEFAULT_BENCH_COVER_PENALTY,
    DEFAULT_BENCH_COVER_XMINS,
    DEFAULT_STARTER_XMINS_FLOOR,
    DEFAULT_STARTER_XMINS_PENALTY,
    DEFAULT_XMINS_RAMP_WIDTH,
    bench_cover_contribution,
    outfield_starter_risk_penalty,
)


def test_default_constants_match_adr_0074() -> None:
    assert DEFAULT_STARTER_XMINS_FLOOR == 65.0
    assert DEFAULT_STARTER_XMINS_PENALTY == 10.0
    assert DEFAULT_BENCH_COVER_MIN == 12
    assert DEFAULT_BENCH_COVER_XMINS == 65.0
    assert DEFAULT_BENCH_COVER_PENALTY == 1.5
    assert DEFAULT_XMINS_RAMP_WIDTH == 30.0


@pytest.mark.parametrize(
    ("xmins", "expected"),
    [
        (0.0, 10.0),
        (35.0, 10.0),
        (45.0, 20.0 / 3.0),
        (50.0, 5.0),
        (60.0, 5.0 / 3.0),
        (65.0, 0.0),
        (90.0, 0.0),
    ],
)
def test_outfield_starter_risk_penalty_default_ramp(xmins: float, expected: float) -> None:
    assert outfield_starter_risk_penalty(xmins) == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_outfield_starter_risk_penalty_guards_and_legacy_binary_step() -> None:
    # GKs are always exempt
    assert outfield_starter_risk_penalty(0.0, is_outfield=False) == 0.0
    assert outfield_starter_risk_penalty(45.0, is_outfield=False) == 0.0

    # Zero or negative penalty yields 0.0
    assert outfield_starter_risk_penalty(20.0, penalty=0.0) == 0.0
    assert outfield_starter_risk_penalty(20.0, penalty=-2.0) == 0.0

    # Legacy binary step when ramp_width == 0.0 or negative
    assert outfield_starter_risk_penalty(64.99, ramp_width=0.0) == pytest.approx(10.0)
    assert outfield_starter_risk_penalty(65.0, ramp_width=0.0) == 0.0
    assert outfield_starter_risk_penalty(64.99, ramp_width=-5.0) == pytest.approx(10.0)
    assert outfield_starter_risk_penalty(65.0, ramp_width=-5.0) == 0.0

    # Custom floor & ramp_width
    assert outfield_starter_risk_penalty(60.0, floor=70.0, penalty=12.0, ramp_width=20.0) == pytest.approx(6.0)
    assert outfield_starter_risk_penalty(50.0, floor=70.0, penalty=12.0, ramp_width=20.0) == pytest.approx(12.0)
    assert outfield_starter_risk_penalty(70.0, floor=70.0, penalty=12.0, ramp_width=20.0) == 0.0


@pytest.mark.parametrize(
    ("xmins", "expected"),
    [
        (0.0, 0.0),
        (35.0, 0.0),
        (45.0, 1.0 / 3.0),
        (50.0, 0.5),
        (60.0, 5.0 / 6.0),
        (65.0, 1.0),
        (90.0, 1.0),
    ],
)
def test_bench_cover_contribution_default_ramp(xmins: float, expected: float) -> None:
    assert bench_cover_contribution(xmins) == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_bench_cover_contribution_legacy_binary_and_custom_bounds() -> None:
    # Legacy binary step when ramp_width <= 0.0
    assert bench_cover_contribution(64.99, ramp_width=0.0) == 0.0
    assert bench_cover_contribution(65.0, ramp_width=0.0) == 1.0
    assert bench_cover_contribution(64.99, ramp_width=-1.0) == 0.0
    assert bench_cover_contribution(65.0, ramp_width=-1.0) == 1.0

    # Custom bench_cover_xmins < ramp_width stays monotonic in [0.0, 1.0]
    vals = [
        bench_cover_contribution(m, bench_cover_xmins=20.0, ramp_width=30.0)
        for m in (0.0, 5.0, 10.0, 20.0, 60.0)
    ]
    assert vals[0] == pytest.approx(1.0 / 3.0)
    assert vals[1] == pytest.approx(0.5)
    assert vals[2] == pytest.approx(2.0 / 3.0)
    assert vals[3] == 1.0
    assert vals[4] == 1.0
    assert all(0.0 <= a <= b <= 1.0 for a, b in zip(vals, vals[1:]))
