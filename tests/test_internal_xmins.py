"""Unit tests for modular internal xMins baseline engine."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from features.internal_xmins import (
    SOFT_CURVE_MAX_STEP,
    SOFT_DOUBTFUL_CURVES,
    SOFT_GKP_DOUBTFUL_CURVES,
    SOFT_SUSPENDED_N_CURVE,
    SOFT_UNKNOWN_CURVE,
    InternalMinutesV2Config,
    InternalXminsConfig,
    _fit_baseline_and_tenure,
    apply_downward_overflow_cap,
    build_documented_return_recovery,
    build_fit_starter_floor,
    build_frozen_internal_minutes_baseline,
    build_internal_minutes_baseline,
    build_soft_shield_layers,
    build_sparse_gkp_baseline,
    compute_internal_xmins_from_tables,
    filter_depressed_post_return,
    soft_doubtful_multiplier,
)


def _sample_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    players = pd.DataFrame([
        # Club 1: 2 GKPs + 4 outfield
        {"id": 1, "web_name": "GK1", "club_id": 1, "position_id": 1, "now_cost": 55, "status": "a", "chance_of_playing_next_round": 100.0, "news": "", "code": 101},
        {"id": 2, "web_name": "GK2", "club_id": 1, "position_id": 1, "now_cost": 40, "status": "a", "chance_of_playing_next_round": 100.0, "news": "", "code": 102},
        {"id": 3, "web_name": "StarterA", "club_id": 1, "position_id": 2, "now_cost": 55, "status": "a", "chance_of_playing_next_round": 100.0, "news": "", "code": 103},
        {"id": 4, "web_name": "BenchSub", "club_id": 1, "position_id": 3, "now_cost": 45, "status": "a", "chance_of_playing_next_round": 100.0, "news": "", "code": 104},
        {"id": 5, "web_name": "InjuredMid", "club_id": 1, "position_id": 3, "now_cost": 70, "status": "i", "chance_of_playing_next_round": 0.0, "news": "Knee injury - Expected back 19 Oct", "code": 105},
        {"id": 6, "web_name": "SuspDef", "club_id": 1, "position_id": 2, "now_cost": 50, "status": "s", "chance_of_playing_next_round": 0.0, "news": "Suspended until 12 Oct", "code": 106},
        {"id": 7, "web_name": "DoubtFwd", "club_id": 1, "position_id": 4, "now_cost": 80, "status": "d", "chance_of_playing_next_round": 50.0, "news": "Knock - 50% chance of playing", "code": 107},
        {"id": 8, "web_name": "InjuredFringe", "club_id": 1, "position_id": 3, "now_cost": 50, "status": "i", "chance_of_playing_next_round": 0.0, "news": "Ankle injury - Expected back 12 Oct", "code": 108},
    ])
    fixtures = pd.DataFrame([
        {"id": 1, "gameweek_id": 1, "home_club_id": 1, "away_club_id": 2, "kickoff_time": "2025-08-16T14:00:00Z"},
        {"id": 2, "gameweek_id": 2, "home_club_id": 1, "away_club_id": 2, "kickoff_time": "2025-08-23T14:00:00Z"},
        {"id": 3, "gameweek_id": 3, "home_club_id": 1, "away_club_id": 2, "kickoff_time": "2025-08-30T14:00:00Z"},
        {"id": 4, "gameweek_id": 4, "home_club_id": 1, "away_club_id": 2, "kickoff_time": "2025-09-13T14:00:00Z"},
        {"id": 5, "gameweek_id": 5, "home_club_id": 1, "away_club_id": 2, "kickoff_time": "2025-09-20T14:00:00Z"},
        {"id": 6, "gameweek_id": 6, "home_club_id": 1, "away_club_id": 2, "kickoff_time": "2025-10-04T14:00:00Z"},
        {"id": 7, "gameweek_id": 7, "home_club_id": 1, "away_club_id": 2, "kickoff_time": "2025-10-12T14:00:00Z"},
        {"id": 8, "gameweek_id": 8, "home_club_id": 1, "away_club_id": 2, "kickoff_time": "2025-10-19T14:00:00Z"},
        {"id": 9, "gameweek_id": 9, "home_club_id": 1, "away_club_id": 2, "kickoff_time": "2025-10-26T14:00:00Z"},
        {"id": 10, "gameweek_id": 10, "home_club_id": 1, "away_club_id": 2, "kickoff_time": "2025-11-02T14:00:00Z"},
    ])
    perf_rows = []
    for gw in range(1, 7):
        # GK1 started 1..6; GK2 0m
        perf_rows.append({"player_id": 1, "fixture_id": gw, "gameweek_id": gw, "minutes": 90, "starts": 1})
        perf_rows.append({"player_id": 2, "fixture_id": gw, "gameweek_id": gw, "minutes": 0, "starts": 0})
        # StarterA started GW1..5 (85m), missed GW6 with 0m
        perf_rows.append({"player_id": 3, "fixture_id": gw, "gameweek_id": gw, "minutes": 85 if gw < 6 else 0, "starts": 1 if gw < 6 else 0})
        # BenchSub started GW1..4, came off bench GW5-6 (15m cameo -> fit benching)
        perf_rows.append({"player_id": 4, "fixture_id": gw, "gameweek_id": gw, "minutes": 80 if gw < 5 else 15, "starts": 1 if gw < 5 else 0})
        # InjuredMid started GW1..4 (80m), injured GW5..6
        perf_rows.append({"player_id": 5, "fixture_id": gw, "gameweek_id": gw, "minutes": 80 if gw < 5 else 0, "starts": 1 if gw < 5 else 0})
        # SuspDef started GW1..5 (88m)
        perf_rows.append({"player_id": 6, "fixture_id": gw, "gameweek_id": gw, "minutes": 88 if gw < 6 else 0, "starts": 1 if gw < 6 else 0})
        # DoubtFwd started GW1..6 (82m)
        perf_rows.append({"player_id": 7, "fixture_id": gw, "gameweek_id": gw, "minutes": 82, "starts": 1})
        # InjuredFringe: 0 starts, 5m cameo GW1
        perf_rows.append({"player_id": 8, "fixture_id": gw, "gameweek_id": gw, "minutes": 5 if gw == 1 else 0, "starts": 0})
    return players, fixtures, pd.DataFrame(perf_rows)


def test_zero_lookahead_leakage() -> None:
    players, fixtures, perfs = _sample_tables()
    native = {(pid, gw): 50.0 for pid in range(1, 9) for gw in range(7, 11)}
    res1 = compute_internal_xmins_from_tables(
        players, fixtures, perfs, 7, 4, native_mins_map=native, reference_date=date(2025, 10, 10)
    )
    future_noise = pd.DataFrame([
        {"player_id": 1, "fixture_id": 7, "gameweek_id": 7, "minutes": 0, "starts": 0},
        {"player_id": 2, "fixture_id": 7, "gameweek_id": 7, "minutes": 90, "starts": 1},
    ])
    res2 = compute_internal_xmins_from_tables(
        players, fixtures, pd.concat([perfs, future_noise], ignore_index=True),
        7, 4, native_mins_map=native, reference_date=date(2025, 10, 10),
    )
    assert res1 == res2


def test_m1_gkp_handover_and_doubtful_split() -> None:
    players, fixtures, perfs = _sample_tables()
    cfg = InternalXminsConfig(enable_gkp_role=True, enable_starter_recovery=False, enable_availability_ramp=True, enable_club_reconciliation=False)
    res = compute_internal_xmins_from_tables(players, fixtures, perfs, 7, 2, reference_date=date(2025, 10, 10), config=cfg)
    assert res[(1, 7)] == pytest.approx(89.0)
    assert res[(2, 7)] == pytest.approx(1.0)

    # Doubtful #1 (50% -> 0.27) splits minutes with #2
    p_doubt = players.copy()
    p_doubt.loc[p_doubt["id"] == 1, ["status", "chance_of_playing_next_round"]] = ["d", 50.0]
    res_d = compute_internal_xmins_from_tables(p_doubt, fixtures, perfs, 7, 1, reference_date=date(2025, 10, 10), config=cfg)
    assert res_d[(1, 7)] == pytest.approx(89.0 * 0.27)
    assert res_d[(2, 7)] > 50.0

    # Two-start available-rival handover promotes GK2
    p_swap = perfs.copy()
    p_swap.loc[(p_swap["player_id"] == 1) & (p_swap["gameweek_id"].isin([5, 6])), ["minutes", "starts"]] = [0, 0]
    p_swap.loc[(p_swap["player_id"] == 2) & (p_swap["gameweek_id"].isin([5, 6])), ["minutes", "starts"]] = [90, 1]
    res_sw = compute_internal_xmins_from_tables(players, fixtures, p_swap, 7, 1, reference_date=date(2025, 10, 10), config=cfg)
    assert res_sw[(2, 7)] == pytest.approx(89.0)
    assert res_sw[(1, 7)] == pytest.approx(1.0)


def test_m2_recovery_excludes_fit_bench_cameo() -> None:
    players, fixtures, perfs = _sample_tables()
    cfg = InternalXminsConfig(enable_gkp_role=False, enable_starter_recovery=True, enable_availability_ramp=False, enable_club_reconciliation=False)
    native = {(3, 7): 12.0, (4, 7): 15.0}
    res = compute_internal_xmins_from_tables(players, fixtures, perfs, 7, 1, native_mins_map=native, config=cfg)
    assert res[(3, 7)] == pytest.approx(85.0 * cfg.recovery_1gw_weight)
    assert res[(4, 7)] == pytest.approx(15.0)


def test_m3_availability_ramps_and_tenure_gate() -> None:
    players, fixtures, perfs = _sample_tables()
    cfg = InternalXminsConfig(enable_gkp_role=False, enable_starter_recovery=False, enable_availability_ramp=True, enable_club_reconciliation=False)
    native = {(pid, gw): 60.0 for pid in range(1, 9) for gw in range(7, 11)}
    native.update({(8, gw): 4.0 for gw in range(7, 11)})
    res = compute_internal_xmins_from_tables(players, fixtures, perfs, 7, 4, native_mins_map=native, reference_date=date(2025, 10, 10), config=cfg)

    # InjuredMid return_gw=8 (19 Oct): 0m GW7 -> 20m GW8 -> 65m GW9 -> 80m GW10
    assert res[(5, 7)] == pytest.approx(0.0)
    assert res[(5, 8)] == pytest.approx(20.0)
    assert res[(5, 9)] == pytest.approx(65.0)
    assert res[(5, 10)] == pytest.approx(80.0)

    # SuspDef return_gw=7 (12 Oct): immediate steady-state restoration
    assert res[(6, 7)] == pytest.approx(86.0)

    # DoubtFwd 50% scales at t=0 (0.27) and decays toward 1.0 over t=1,2
    assert res[(7, 7)] == pytest.approx(60.0 * 0.27)
    assert res[(7, 8)] > res[(7, 7)]

    # InjuredFringe has 0 starts -> post-return t=+2 stays near native 4.0m (not 70-80m)
    assert res[(8, 9)] == pytest.approx(4.0)


def test_m4_reconciliation_dgw_bgw_and_injury_guard() -> None:
    players, fixtures, perfs = _sample_tables()
    # Add Blank GW8 and Double GW9 for club 1
    fixtures_dgw = fixtures[fixtures["gameweek_id"] != 8].copy()
    fixtures_dgw = pd.concat([
        fixtures_dgw,
        pd.DataFrame([{"id": 99, "gameweek_id": 9, "home_club_id": 1, "away_club_id": 3, "kickoff_time": "2025-10-28T19:45:00Z"}]),
    ], ignore_index=True)
    # Give club 1 10 healthy starters + InjuredMid
    extra = [
        {"id": 100 + i, "web_name": f"Out{i}", "club_id": 1, "position_id": 2 if i < 4 else 3, "now_cost": 50, "status": "a", "chance_of_playing_next_round": 100.0, "news": "", "code": 200 + i}
        for i in range(8)
    ]
    p_all = pd.concat([players, pd.DataFrame(extra)], ignore_index=True)
    native = {(pid, gw): 65.0 for pid in p_all["id"] for gw in (7, 8, 9)}
    native.update({(5, gw): 0.0 for gw in (7, 8, 9)})
    cfg = InternalXminsConfig(enable_club_reconciliation=True)
    res = compute_internal_xmins_from_tables(
        p_all, fixtures_dgw, perfs, 7, 3, native_mins_map=native, reference_date=date(2025, 10, 10), config=cfg
    )
    assert res[(5, 7)] == 0.0  # Injured stays 0.0
    assert res[(3, 8)] == 0.0  # BGW8 is 0.0
    assert res[(3, 9)] > 120.0  # DGW9 sums two fixtures


def test_build_soft_shield_layers_all_statuses() -> None:
    players, fixtures, perfs = _sample_tables()
    extra = pd.DataFrame([
        {"id": 9, "web_name": "LeftClub", "club_id": 1, "position_id": 3, "now_cost": 55, "status": "u", "chance_of_playing_next_round": 0.0, "news": "Transferred", "code": 109},
        {"id": 10, "web_name": "LoanParent", "club_id": 1, "position_id": 2, "now_cost": 45, "status": "n", "chance_of_playing_next_round": 0.0, "news": "Ineligible to face parent club", "code": 110},
        {"id": 11, "web_name": "IneligOther", "club_id": 1, "position_id": 3, "now_cost": 50, "status": "n", "chance_of_playing_next_round": 0.0, "news": "Not available", "code": 111},
        {"id": 12, "web_name": "UnknownInj", "club_id": 1, "position_id": 3, "now_cost": 75, "status": "i", "chance_of_playing_next_round": 0.0, "news": "Knee injury - Unknown return date", "code": 112},
        {"id": 13, "web_name": "Doubt75", "club_id": 1, "position_id": 4, "now_cost": 70, "status": "d", "chance_of_playing_next_round": 75.0, "news": "Knock - 75% chance of playing", "code": 113},
    ])
    p_all = pd.concat([players, extra], ignore_index=True)
    # Give UnknownInj, LoanParent, IneligOther, Doubt75 native minutes of 80m
    native = {(pid, gw): 80.0 for pid in p_all["id"] for gw in range(7, 13)}
    native[(8, 7)] = native[(8, 8)] = native[(8, 9)] = native[(8, 10)] = 4.0

    # Extend fixtures through GW12 so t=0..5 exist
    more_fix = pd.DataFrame([
        {"id": 11, "gameweek_id": 11, "home_club_id": 1, "away_club_id": 2, "kickoff_time": "2025-11-09T14:00:00Z"},
        {"id": 12, "gameweek_id": 12, "home_club_id": 1, "away_club_id": 2, "kickoff_time": "2025-11-22T14:00:00Z"},
    ])
    fix_all = pd.concat([fixtures, more_fix], ignore_index=True)

    hard_guard, soft_curve, post_fallback = build_soft_shield_layers(
        p_all, fix_all, perfs, target_gw=7, horizon=6, native_mins_map=native, reference_date=date(2025, 10, 10)
    )

    # Healthy outfielder (3) absent from all 3 dicts
    for gw in range(7, 13):
        assert (3, gw) not in hard_guard
        assert (3, gw) not in soft_curve
        assert (3, gw) not in post_fallback

    # status='u' (9): 0.0 in hard_guard across entire horizon
    for gw in range(7, 13):
        assert hard_guard[(9, gw)] == 0.0

    # status='n' parent club (10): 0.0 in hard_guard at t=0 (GW7) only, omitted at t>=1
    assert hard_guard[(10, 7)] == 0.0
    for gw in range(8, 13):
        assert (10, gw) not in hard_guard
        assert (10, gw) not in soft_curve

    # status='n' non-parent-club (11): 0.0 in hard_guard at t=0, SOFT_SUSPENDED_N_CURVE at t=1..4 in soft_curve
    assert hard_guard[(11, 7)] == 0.0
    for step in range(1, 5):
        assert soft_curve[(11, 7 + step)] == pytest.approx(80.0 * SOFT_SUSPENDED_N_CURVE[step])
    assert (11, 12) not in soft_curve  # step 5 multiplier == 1.00 -> omitted

    # Unknown return date (12): 0.0 at t=0 in hard_guard, SOFT_UNKNOWN_CURVE at t=1..5 in soft_curve
    assert hard_guard[(12, 7)] == 0.0
    for step in range(1, 6):
        assert soft_curve[(12, 7 + step)] == pytest.approx(80.0 * SOFT_UNKNOWN_CURVE[step])

    # Known return_gw=8 Injury (5): 0.0 pre-return, 20m return, 65m return+1, baseline fallback return+2
    assert hard_guard[(5, 7)] == 0.0
    assert hard_guard[(5, 8)] == pytest.approx(20.0)
    assert hard_guard[(5, 9)] == pytest.approx(65.0)
    assert post_fallback[(5, 10)] >= 60.0

    # Suspension returning GW7 (6): baseline in post_fallback on GW7+
    assert post_fallback[(6, 7)] >= 60.0
    assert (6, 7) not in hard_guard

    # Doubtful 75% (13): SOFT_DOUBTFUL_CURVES[75] for steps with mult < 0.99, omitted at t>=3 (mult == 1.00)
    d75 = dict(SOFT_DOUBTFUL_CURVES)[75]
    assert soft_curve[(13, 7)] == pytest.approx(80.0 * d75[0])
    assert soft_curve[(13, 8)] == pytest.approx(80.0 * d75[1])
    assert soft_curve[(13, 9)] == pytest.approx(80.0 * d75[2])
    assert (13, 10) not in soft_curve


def test_build_sparse_gkp_baseline_and_zero_leakage() -> None:
    players, fixtures, perfs = _sample_tables()
    # Outfielders strictly excluded
    gk_only = build_sparse_gkp_baseline(players, fixtures, perfs, 7, 3)
    assert all(pid in {1, 2} for (pid, _gw) in gk_only)
    assert gk_only[(1, 7)] == pytest.approx(89.0)
    assert gk_only[(2, 7)] == pytest.approx(1.0)

    # Injured #1 (0.0 in soft_overrides) shifts 89.0 to #2
    gk_inj = build_sparse_gkp_baseline(players, fixtures, perfs, 7, 2, soft_overrides={(1, 7): 0.0})
    assert gk_inj[(1, 7)] == 0.0
    assert gk_inj[(2, 7)] == pytest.approx(89.0)

    # Doubtful #1 (0.32 * 89) shifts remaining to #2 cleanly
    gk_doubt = build_sparse_gkp_baseline(players, fixtures, perfs, 7, 1, soft_overrides={(1, 7): 89.0 * 0.32})
    assert gk_doubt[(1, 7)] == pytest.approx(89.0 * 0.32)
    assert gk_doubt[(2, 7)] == pytest.approx(90.0 - 89.0 * 0.32)

    # Double GW scales by n_fix and Blank GW gets 0.0 (or omitted cleanly)
    fix_dgw_bgw = fixtures[fixtures["gameweek_id"] != 8].copy()
    fix_dgw_bgw = pd.concat([
        fix_dgw_bgw,
        pd.DataFrame([{"id": 99, "gameweek_id": 9, "home_club_id": 1, "away_club_id": 3, "kickoff_time": "2025-10-28T19:45:00Z"}]),
    ], ignore_index=True)
    gk_dgw = build_sparse_gkp_baseline(players, fix_dgw_bgw, perfs, 7, 3)
    assert gk_dgw.get((1, 8), 0.0) == 0.0
    assert gk_dgw[(1, 9)] == pytest.approx(178.0)

    # Strict zero lookahead leakage on frozen combined baseline
    native = {(pid, gw): 60.0 for pid in players["id"] for gw in range(7, 11)}
    r1 = build_frozen_internal_minutes_baseline(
        players, fixtures, perfs, 7, 4, native_mins_map=native, reference_date=date(2025, 10, 10)
    )
    future_noise = pd.DataFrame([
        {"player_id": 1, "fixture_id": 7, "gameweek_id": 7, "minutes": 0, "starts": 0},
        {"player_id": 2, "fixture_id": 7, "gameweek_id": 7, "minutes": 90, "starts": 1},
    ])
    r2 = build_frozen_internal_minutes_baseline(
        players, fixtures, pd.concat([perfs, future_noise], ignore_index=True),
        7, 4, native_mins_map=native, reference_date=date(2025, 10, 10),
    )
    assert r1 == r2
    # Healthy outfielder (3) stays absent so Native Champion states stay untouched
    assert (3, 7) not in r1


def test_empty_columnless_fixtures_and_perfs_handled_safely() -> None:
    players, _, _ = _sample_tables()
    empty = pd.DataFrame()
    h, s, p = build_soft_shield_layers(players, empty, empty, 7, 2, reference_date=date(2025, 10, 10))
    assert h == {} and s == {} and p == {}
    assert build_sparse_gkp_baseline(players, empty, empty, 7, 2) == {}
    assert compute_internal_xmins_from_tables(players, empty, empty, 7, 2, reference_date=date(2025, 10, 10)) == {}


def test_soft_curve_bounded_to_calibrated_steps_while_hard_guards_and_gkp_span_horizon() -> None:
    assert SOFT_CURVE_MAX_STEP == 5
    players, fixtures, perfs = _sample_tables()
    extra = pd.DataFrame([
        {"id": 9, "web_name": "LeftClub", "club_id": 1, "position_id": 3, "now_cost": 55, "status": "u", "chance_of_playing_next_round": 0.0, "news": "Transferred", "code": 109},
        {"id": 11, "web_name": "IneligOther", "club_id": 1, "position_id": 3, "now_cost": 50, "status": "n", "chance_of_playing_next_round": 0.0, "news": "Not available", "code": 111},
        {"id": 12, "web_name": "UnknownInj", "club_id": 1, "position_id": 3, "now_cost": 75, "status": "i", "chance_of_playing_next_round": 0.0, "news": "Knee injury - Unknown return date", "code": 112},
        {"id": 13, "web_name": "Doubt25", "club_id": 1, "position_id": 4, "now_cost": 70, "status": "d", "chance_of_playing_next_round": 25.0, "news": "Knock - 25% chance", "code": 113},
    ])
    p_all = pd.concat([players, extra], ignore_index=True)
    more_fix = pd.DataFrame([
        {"id": gw, "gameweek_id": gw, "home_club_id": 1, "away_club_id": 2, "kickoff_time": f"2025-11-{gw:02d}T14:00:00Z"}
        for gw in range(11, 19)
    ])
    fix_all = pd.concat([fixtures, more_fix], ignore_index=True)
    native = {(pid, gw): 80.0 for pid in p_all["id"] for gw in range(7, 19)}

    hard_guard, soft_curve, post_fallback = build_soft_shield_layers(
        p_all, fix_all, perfs, target_gw=7, horizon=12, native_mins_map=native, reference_date=date(2025, 10, 10)
    )
    # Unknown-return 'i' (12) and Doubt25 (13) emit soft_curve at steps 1..5 / 0..5 and revert to native (omitted) at steps 6..11
    assert hard_guard[(12, 7)] == 0.0
    for step in range(1, 6):
        assert (12, 7 + step) in soft_curve
    for step in range(0, 6):
        assert (13, 7 + step) in soft_curve
    for gw in range(13, 19):
        assert (12, gw) not in soft_curve
        assert (12, gw) not in hard_guard
        assert (13, gw) not in soft_curve
        assert (11, gw) not in soft_curve
        assert hard_guard[(9, gw)] == 0.0  # status='u' stays 0 across full horizon
        assert post_fallback[(5, gw)] >= 60.0  # parsed return_gw stays active across full horizon

    frozen = build_frozen_internal_minutes_baseline(
        p_all, fix_all, perfs, target_gw=7, horizon=12, native_mins_map=native, reference_date=date(2025, 10, 10)
    )
    for gw in range(13, 19):
        assert frozen[(1, gw)] == pytest.approx(89.0)
        assert frozen[(2, gw)] == pytest.approx(1.0)
        assert (12, gw) not in frozen
        assert (13, gw) not in frozen


def test_bucket_c1_soft_curve_preserves_outfield_native_and_protects_tenured_gkp() -> None:
    players, fixtures, perfs = _sample_tables()
    p_gk_doubt = players.copy()
    p_gk_doubt.loc[p_gk_doubt["id"] == 1, ["status", "chance_of_playing_next_round", "news"]] = [
        "d",
        75.0,
        "Knock - 75% chance",
    ]
    # Depressed Layer 1 native_mins_map (e.g. from prior injury drop)
    native = {(pid, gw): 35.0 for pid in p_gk_doubt["id"] for gw in range(7, 11)}
    native[(8, 7)] = 4.0

    _, soft_curve, _ = build_soft_shield_layers(
        p_gk_doubt, fixtures, perfs, target_gw=7, horizon=4, native_mins_map=native, reference_date=date(2025, 10, 10)
    )
    d50 = dict(SOFT_DOUBTFUL_CURVES)[50]
    gkp_d75 = dict(SOFT_GKP_DOUBTFUL_CURVES)[75]
    # GKP (1) scales 89m with GKP curve, avoiding double-penalty even when native_mins_map is depressed
    assert soft_curve[(1, 7)] == pytest.approx(89.0 * gkp_d75[0])
    # Outfield soft_curve preserves native_mins_map (preventing false-start inflation on recovering players)
    assert soft_curve[(7, 7)] == pytest.approx(35.0 * d50[0])


def test_bucket_c2_filter_depressed_post_return_guards_45m_threshold() -> None:
    players, fixtures, _ = _sample_tables()
    # Add DGW at GW8 for club 1
    fix_dgw = pd.concat([
        fixtures,
        pd.DataFrame([{"id": 99, "gameweek_id": 8, "home_club_id": 1, "away_club_id": 2, "kickoff_time": "2025-10-21T19:45:00Z"}]),
    ], ignore_index=True)
    post_fallback = {
        (5, 7): 85.0,   # SGW: cutoff = 45.0
        (5, 8): 170.0,  # DGW: cutoff = 90.0
        (6, 7): 85.0,   # SGW: cutoff = 45.0
    }
    native = {
        (5, 7): 30.0,   # < 45.0 -> genuinely depressed, must be retained
        (5, 8): 75.0,   # < 90.0 -> genuinely depressed on DGW, must be retained
        (6, 7): 63.0,   # >= 45.0 -> Layer 1 healthy enough, must be filtered out (prevents 1-GW mirage)
    }
    filtered = filter_depressed_post_return(players, fix_dgw, [7, 8], post_fallback, native)
    assert (5, 7) in filtered
    assert (5, 8) in filtered
    assert (6, 7) not in filtered


def test_bucket_c3_gkp_doubtful_curves_and_allocation() -> None:
    assert soft_doubtful_multiplier(75.0, 0) == pytest.approx(dict(SOFT_DOUBTFUL_CURVES)[75][0])
    gkp_75_t0 = dict(SOFT_GKP_DOUBTFUL_CURVES)[75][0]
    assert soft_doubtful_multiplier(75.0, 0, position_id=1) == pytest.approx(gkp_75_t0)
    assert gkp_75_t0 > soft_doubtful_multiplier(75.0, 0, position_id=3)

    players, fixtures, perfs = _sample_tables()
    p_gk = players.copy()
    p_gk.loc[p_gk["id"] == 1, ["status", "chance_of_playing_next_round", "news"]] = ["d", 75.0, "Knock - 75% chance"]
    # Depressed native_mins_map for GK1 should NOT double-penalize tenured #1 GKP
    native = {(pid, gw): 40.0 for pid in p_gk["id"] for gw in range(7, 11)}
    frozen = build_frozen_internal_minutes_baseline(
        p_gk, fixtures, perfs, target_gw=7, horizon=2, native_mins_map=native, reference_date=date(2025, 10, 10)
    )
    assert frozen[(1, 7)] == pytest.approx(89.0 * gkp_75_t0)
    assert frozen[(2, 7)] == pytest.approx(90.0 - 89.0 * gkp_75_t0)


def test_bucket_c4_suspension_start_rate_gate_and_causal_availability_history(tmp_path: Path) -> None:
    players, fixtures, perfs = _sample_tables()
    # Add rotation player (15) with 2 starts in 6 club fixtures (GW1..6) returning from suspension in GW7
    rot_player = pd.DataFrame([
        {"id": 15, "web_name": "RotSusp", "club_id": 1, "position_id": 2, "now_cost": 45, "status": "s", "chance_of_playing_next_round": 0.0, "news": "Suspended until 12 Oct", "code": 115},
    ])
    p_all = pd.concat([players, rot_player], ignore_index=True)
    rot_perfs = pd.DataFrame([
        {"player_id": 15, "fixture_id": gw, "gameweek_id": gw, "minutes": 85 if gw <= 2 else 0, "starts": 1 if gw <= 2 else 0}
        for gw in range(1, 7)
    ])
    perfs_all = pd.concat([perfs, rot_perfs], ignore_index=True)
    native = {(pid, gw): 10.0 for pid in p_all["id"] for gw in range(7, 11)}

    _, _, post_no_hist = build_soft_shield_layers(
        p_all, fixtures, perfs_all, target_gw=7, horizon=2, native_mins_map=native, reference_date=date(2025, 10, 10)
    )
    # Without causal history: 2/6 starts -> start_rate = 1/3, fit_mins = 85 -> ~28.33m (NOT 85m!)
    assert post_no_hist[(15, 7)] == pytest.approx((2.0 / 6.0) * 85.0, abs=0.1)

    # With causal availability history showing player 15 was injured (status='i') in GW3..5 (3 missed injured GWs):
    # Healthy denominator shrinks from 6 to 3 -> start_rate = 2/3 >= 0.65 -> restores full fit_mins = 85.0m.
    # Future rows (gameweek_id >= 7) MUST be strictly ignored!
    avail_hist = pd.DataFrame([
        {"player_id": 15, "gameweek_id": 1, "status": "a", "chance_of_playing_next_round": 100.0, "news": ""},
        {"player_id": 15, "gameweek_id": 2, "status": "a", "chance_of_playing_next_round": 100.0, "news": ""},
        {"player_id": 15, "gameweek_id": 3, "status": "i", "chance_of_playing_next_round": 0.0, "news": "Injured"},
        {"player_id": 15, "gameweek_id": 4, "status": "i", "chance_of_playing_next_round": 0.0, "news": "Injured"},
        {"player_id": 15, "gameweek_id": 5, "status": "i", "chance_of_playing_next_round": 0.0, "news": "Injured"},
        {"player_id": 15, "gameweek_id": 6, "status": "a", "chance_of_playing_next_round": 100.0, "news": ""},
        {"player_id": 15, "gameweek_id": 7, "status": "i", "chance_of_playing_next_round": 0.0, "news": "Future leak"},
    ])
    _, _, post_with_hist = build_soft_shield_layers(
        p_all,
        fixtures,
        perfs_all,
        target_gw=7,
        horizon=2,
        native_mins_map=native,
        reference_date=date(2025, 10, 10),
        availability_history=avail_hist,
    )
    assert post_with_hist[(15, 7)] == pytest.approx(85.0, abs=0.1)

    # Strict zero-lookahead check vs clean <7 history
    _, _, post_clean_hist = build_soft_shield_layers(
        p_all,
        fixtures,
        perfs_all,
        target_gw=7,
        horizon=2,
        native_mins_map=native,
        reference_date=date(2025, 10, 10),
        availability_history=avail_hist[avail_hist["gameweek_id"] < 7],
    )
    assert post_with_hist == post_clean_hist

    # Graceful fallback when availability_history.parquet is absent in processed_dir
    proc_dir = tmp_path / "processed"
    proc_dir.mkdir()
    p_all.to_parquet(proc_dir / "players.parquet", index=False)
    fixtures.to_parquet(proc_dir / "fixtures.parquet", index=False)
    perfs_all.to_parquet(proc_dir / "player_performances.parquet", index=False)
    res_fallback = build_internal_minutes_baseline(
        proc_dir, target_gw=7, horizon=2, native_mins_map=native, reference_date=date(2025, 10, 10)
    )
    assert res_fallback[(15, 7)] == pytest.approx((2.0 / 6.0) * 85.0, abs=0.1)


def test_outlier_robust_fit_mins_excludes_early_exits_with_safe_fallback() -> None:
    players = pd.DataFrame([
        {"id": 1, "web_name": "EarlyExitStarter", "club_id": 1, "position_id": 3, "now_cost": 70, "status": "i", "chance_of_playing_next_round": 0.0, "news": "Injury - Expected back 5 Oct", "code": 301},
        {"id": 2, "web_name": "OnlyShortStart", "club_id": 1, "position_id": 3, "now_cost": 55, "status": "i", "chance_of_playing_next_round": 0.0, "news": "Injury - Expected back 5 Oct", "code": 302},
    ])
    perfs = pd.DataFrame([
        {"player_id": 1, "fixture_id": 1, "gameweek_id": 1, "minutes": 90, "starts": 1},
        {"player_id": 1, "fixture_id": 2, "gameweek_id": 2, "minutes": 88, "starts": 1},
        {"player_id": 1, "fixture_id": 3, "gameweek_id": 3, "minutes": 22, "starts": 1},
        {"player_id": 2, "fixture_id": 1, "gameweek_id": 1, "minutes": 30, "starts": 1},
    ])
    # Track A default preserves raw started median (88.0) for Shield parity
    fit_default, _, _, _, _ = _fit_baseline_and_tenure(players, perfs, None, None, exclude_early_exits=False)
    assert fit_default[1] == pytest.approx(88.0)
    # Opt-in robust fit_mins excludes 22m early exit -> median(90, 88) = 89.0
    fit_robust, _, _, _, _ = _fit_baseline_and_tenure(players, perfs, None, None, exclude_early_exits=True)
    assert fit_robust[1] == pytest.approx(89.0)
    # Player 2 only has 30m start -> safe fallback clipped to >= 60.0 (no NaN)
    assert fit_robust[2] == pytest.approx(60.0)


def test_bucket_a_fit_starter_floor_selective_dgw_bgw_and_causal() -> None:
    players, fixtures, perfs = _sample_tables()
    extra = pd.DataFrame([
        {"id": 20, "web_name": "NailedOut", "club_id": 1, "position_id": 3, "now_cost": 85, "status": "a", "chance_of_playing_next_round": 100.0, "news": "", "code": 120},
        {"id": 21, "web_name": "RotOut", "club_id": 1, "position_id": 3, "now_cost": 60, "status": "a", "chance_of_playing_next_round": 100.0, "news": "", "code": 121},
        {"id": 22, "web_name": "EarlySeedStar", "club_id": 1, "position_id": 4, "now_cost": 95, "status": "a", "chance_of_playing_next_round": 100.0, "news": "", "code": 122},
    ])
    p_all = pd.concat([players, extra], ignore_index=True)
    extra_perfs = pd.DataFrame([
        *[
            {"player_id": 20, "fixture_id": gw, "gameweek_id": gw, "minutes": 88, "starts": 1}
            for gw in range(1, 7)
        ],
        *[
            {"player_id": 21, "fixture_id": gw, "gameweek_id": gw, "minutes": 75 if gw <= 3 else 0, "starts": 1 if gw <= 3 else 0}
            for gw in range(1, 7)
        ],
    ])
    perfs_all = pd.concat([perfs, extra_perfs], ignore_index=True)
    fix_dgw_bgw = fixtures[fixtures["gameweek_id"] != 8].copy()
    fix_dgw_bgw = pd.concat([
        fix_dgw_bgw,
        pd.DataFrame([{"id": 99, "gameweek_id": 9, "home_club_id": 1, "away_club_id": 3, "kickoff_time": "2025-10-28T19:45:00Z"}]),
    ], ignore_index=True)

    native = {(pid, gw): 40.0 for pid in p_all["id"] for gw in (7, 9, 10)}
    native[(20, 7)] = 85.0
    native[(20, 9)] = 110.0

    # Production default keeps Bucket A disabled (Track A parity)
    assert build_fit_starter_floor(p_all, fix_dgw_bgw, perfs_all, target_gw=7, horizon=4, native_mins_map=native) == {}
    frozen_default = build_frozen_internal_minutes_baseline(
        p_all, fix_dgw_bgw, perfs_all, target_gw=7, horizon=4, native_mins_map=native, reference_date=date(2025, 10, 10)
    )
    for gw in (7, 9, 10):
        assert (20, gw) not in frozen_default

    cfg_a = InternalMinutesV2Config(enable_bucket_a=True)
    floor_map = build_fit_starter_floor(
        p_all, fix_dgw_bgw, perfs_all, target_gw=7, horizon=4, native_mins_map=native, config=cfg_a
    )
    assert (20, 7) not in floor_map
    assert (20, 8) not in floor_map  # BGW omitted
    assert (20, 10) in floor_map and floor_map[(20, 10)] > 65.0
    assert (20, 9) in floor_map and floor_map[(20, 9)] > 140.0
    for gw in (7, 9, 10):
        assert (21, gw) not in floor_map
        assert (4, gw) not in floor_map
        assert (5, gw) not in floor_map
        assert (7, gw) not in floor_map
        assert (1, gw) not in floor_map

    future_perfs = pd.concat([
        perfs_all,
        pd.DataFrame([{"player_id": 20, "fixture_id": 7, "gameweek_id": 7, "minutes": 0, "starts": 0}]),
    ], ignore_index=True)
    future_avail = pd.DataFrame([
        {"player_id": 20, "gameweek_id": 7, "status": "i", "chance_of_playing_next_round": 0.0, "news": "Leak"},
    ])
    floor_future = build_fit_starter_floor(
        p_all,
        fix_dgw_bgw,
        future_perfs,
        target_gw=7,
        horizon=4,
        native_mins_map=native,
        availability_history=future_avail,
        config=cfg_a,
    )
    assert floor_map == floor_future


def test_bucket_b_documented_return_recovery_anti_m2_and_ramps() -> None:
    players, fixtures, perfs = _sample_tables()
    extra = pd.DataFrame([
        {"id": 30, "web_name": "ClearUnflagged", "club_id": 1, "position_id": 3, "now_cost": 75, "status": "a", "chance_of_playing_next_round": 100.0, "news": "", "code": 130},
        {"id": 31, "web_name": "SuspReturn", "club_id": 1, "position_id": 2, "now_cost": 55, "status": "a", "chance_of_playing_next_round": 100.0, "news": "", "code": 131},
        {"id": 32, "web_name": "InjFreshReturn", "club_id": 1, "position_id": 3, "now_cost": 80, "status": "a", "chance_of_playing_next_round": 100.0, "news": "", "code": 132},
        {"id": 33, "web_name": "InjComeback", "club_id": 1, "position_id": 2, "now_cost": 60, "status": "a", "chance_of_playing_next_round": 100.0, "news": "", "code": 133},
        {"id": 34, "web_name": "SilentSetback", "club_id": 1, "position_id": 3, "now_cost": 65, "status": "a", "chance_of_playing_next_round": 100.0, "news": "", "code": 134},
        {"id": 35, "web_name": "DoubtMissed", "club_id": 1, "position_id": 4, "now_cost": 70, "status": "a", "chance_of_playing_next_round": 100.0, "news": "", "code": 135},
        {"id": 36, "web_name": "LongTermSeed", "club_id": 1, "position_id": 2, "now_cost": 60, "status": "a", "chance_of_playing_next_round": 100.0, "news": "", "code": 136},
        {"id": 37, "web_name": "UnavailPrevU", "club_id": 1, "position_id": 3, "now_cost": 60, "status": "a", "chance_of_playing_next_round": 100.0, "news": "", "code": 137},
    ])
    p_all = pd.concat([players, extra], ignore_index=True)
    new_perfs = []
    for gw in range(1, 7):
        new_perfs.append({"player_id": 30, "fixture_id": gw, "gameweek_id": gw, "minutes": 85 if gw < 6 else 0, "starts": 1 if gw < 6 else 0})
        new_perfs.append({"player_id": 31, "fixture_id": gw, "gameweek_id": gw, "minutes": 88 if gw < 6 else 0, "starts": 1 if gw < 6 else 0})
        new_perfs.append({"player_id": 32, "fixture_id": gw, "gameweek_id": gw, "minutes": 84 if gw < 6 else 0, "starts": 1 if gw < 6 else 0})
        new_perfs.append({"player_id": 33, "fixture_id": gw, "gameweek_id": gw, "minutes": 86 if gw <= 4 else (0 if gw == 5 else 25), "starts": 1 if gw <= 4 else 0})
        new_perfs.append({"player_id": 34, "fixture_id": gw, "gameweek_id": gw, "minutes": 86 if gw <= 4 else 0, "starts": 1 if gw <= 4 else 0})
        new_perfs.append({"player_id": 35, "fixture_id": gw, "gameweek_id": gw, "minutes": 80 if gw < 6 else 0, "starts": 1 if gw < 6 else 0})
        new_perfs.append({"player_id": 36, "fixture_id": gw, "gameweek_id": gw, "minutes": 0, "starts": 0})
        new_perfs.append({"player_id": 37, "fixture_id": gw, "gameweek_id": gw, "minutes": 80 if gw < 6 else 0, "starts": 1 if gw < 6 else 0})
    perfs_all = pd.concat([perfs, pd.DataFrame(new_perfs)], ignore_index=True)

    seed_players = pd.DataFrame([{"id": 936, "code": 136, "position_id": 2}])
    seed_perfs = pd.DataFrame([
        {"player_id": 936, "fixture_id": 1000 + g, "gameweek_id": g, "minutes": 88, "starts": 1}
        for g in range(1, 21)
    ])

    native = {(pid, gw): 20.0 for pid in p_all["id"] for gw in range(7, 11)}
    cfg_b = InternalMinutesV2Config(enable_bucket_b=True)
    # Empty availability_history -> strictly zero triggers (anti-M2)
    assert build_documented_return_recovery(p_all, fixtures, perfs_all, 7, 4, native_mins_map=native, availability_history=None, config=cfg_b) == {}

    avail_rows = []
    for gw in range(1, 7):
        avail_rows.append({"player_id": 30, "gameweek_id": gw, "status": "a", "chance_of_playing_next_round": 100.0, "news": ""})
        avail_rows.append({"player_id": 31, "gameweek_id": gw, "status": "s" if gw == 6 else "a", "chance_of_playing_next_round": 0.0 if gw == 6 else 100.0, "news": ""})
        avail_rows.append({"player_id": 32, "gameweek_id": gw, "status": "i" if gw == 6 else "a", "chance_of_playing_next_round": 0.0 if gw == 6 else 100.0, "news": ""})
        avail_rows.append({"player_id": 33, "gameweek_id": gw, "status": "i" if gw == 5 else "a", "chance_of_playing_next_round": 0.0 if gw == 5 else 100.0, "news": ""})
        avail_rows.append({"player_id": 34, "gameweek_id": gw, "status": "i" if gw == 5 else "a", "chance_of_playing_next_round": 0.0 if gw == 5 else 100.0, "news": ""})
        avail_rows.append({"player_id": 35, "gameweek_id": gw, "status": "d" if gw == 6 else "a", "chance_of_playing_next_round": 50.0 if gw == 6 else 100.0, "news": ""})
        avail_rows.append({"player_id": 36, "gameweek_id": gw, "status": "i" if gw <= 6 else "a", "chance_of_playing_next_round": 0.0 if gw <= 6 else 100.0, "news": ""})
        avail_rows.append({"player_id": 37, "gameweek_id": gw, "status": "u" if gw == 6 else "a", "chance_of_playing_next_round": 0.0 if gw == 6 else 100.0, "news": ""})
    avail_rows.append({"player_id": 30, "gameweek_id": 7, "status": "i", "chance_of_playing_next_round": 0.0, "news": "Leak"})
    avail_df = pd.DataFrame(avail_rows)
    # Mixed-case/whitespace status in raw availability_history must still normalize cleanly
    avail_df.loc[(avail_df["player_id"] == 31) & (avail_df["gameweek_id"] == 6), "status"] = " S "

    rec = build_documented_return_recovery(
        p_all, fixtures, perfs_all, 7, 4,
        native_mins_map=native, seed_perfs=seed_perfs, seed_players=seed_players, availability_history=avail_df, config=cfg_b,
    )
    assert all((30, gw) not in rec for gw in range(7, 11))
    assert all((34, gw) not in rec for gw in range(7, 11))
    assert all((37, gw) not in rec for gw in range(7, 11))  # status='u' with chance=0.0 never treated as 'd'
    assert rec[(31, 7)] == pytest.approx(0.85 * 88.0)
    assert rec[(32, 7)] == pytest.approx(0.60 * 84.0)
    assert rec[(32, 8)] == pytest.approx(0.68 * 84.0)
    assert rec[(32, 9)] > rec[(32, 8)]
    assert rec[(33, 7)] == pytest.approx(0.73 * 86.0)
    assert (35, 7) not in rec
    assert rec[(35, 8)] == pytest.approx(0.64 * 80.0)
    assert rec[(36, 7)] == pytest.approx(0.60 * 88.0)


def test_bucket_d_lite_downward_overflow_cap_only_trims_surplus() -> None:
    fixtures = pd.DataFrame([
        {"id": 7, "gameweek_id": 7, "home_club_id": 1, "away_club_id": 2, "kickoff_time": "2025-10-12T14:00:00Z"},
    ])
    # Club 1: 10 established starters (85m each = 850m) + 2 MID stand-ins (55m each = 110m) -> total 960m (> 900m)
    rows = [
        {"id": i, "web_name": f"TenDef{i}", "club_id": 1, "position_id": 2, "now_cost": 55, "status": "a", "chance_of_playing_next_round": 100.0, "news": ""}
        for i in range(1, 5)
    ] + [
        {"id": i, "web_name": f"TenMid{i}", "club_id": 1, "position_id": 3, "now_cost": 70, "status": "a", "chance_of_playing_next_round": 100.0, "news": ""}
        for i in range(5, 11)
    ] + [
        {"id": 11, "web_name": "StandIn1", "club_id": 1, "position_id": 3, "now_cost": 45, "status": "a", "chance_of_playing_next_round": 100.0, "news": ""},
        {"id": 12, "web_name": "StandIn2", "club_id": 1, "position_id": 3, "now_cost": 45, "status": "a", "chance_of_playing_next_round": 100.0, "news": ""},
    ]
    players = pd.DataFrame(rows)
    past_fix = pd.DataFrame([
        {"id": g, "gameweek_id": g, "home_club_id": 1, "away_club_id": 2, "kickoff_time": f"2025-09-{g:02d}T14:00:00Z"}
        for g in range(1, 7)
    ])
    all_fix = pd.concat([past_fix, fixtures], ignore_index=True)
    perf_rows = []
    for g in range(1, 7):
        for pid in range(1, 11):
            perf_rows.append({"player_id": pid, "fixture_id": g, "gameweek_id": g, "minutes": 85, "starts": 1})
        for pid in (11, 12):
            perf_rows.append({"player_id": pid, "fixture_id": g, "gameweek_id": g, "minutes": 55 if g >= 5 else 0, "starts": 1 if g >= 5 else 0})
    perfs = pd.DataFrame(perf_rows)

    native = {(pid, 7): 85.0 for pid in range(1, 11)}
    native[(11, 7)] = 55.0
    native[(12, 7)] = 55.0

    # Default config keeps Bucket D-lite disabled
    assert apply_downward_overflow_cap(players, all_fix, perfs, 7, 1, {}, native_mins_map=native) == {}

    cfg_d = InternalMinutesV2Config(enable_downward_overflow_cap=True)
    # Under 900m cap -> strictly untouched
    under_native = dict(native)
    under_native[(11, 7)] = 10.0
    under_native[(12, 7)] = 10.0
    assert apply_downward_overflow_cap(players, all_fix, perfs, 7, 1, {}, native_mins_map=under_native, config=cfg_d) == {}

    # Over 900m (960m -> 60m surplus): trims ONLY the 60m surplus from same-position stand-ins 11 & 12
    trimmed = apply_downward_overflow_cap(players, all_fix, perfs, 7, 1, {}, native_mins_map=native, config=cfg_d)
    assert set(trimmed.keys()) == {(11, 7), (12, 7)}
    assert trimmed[(11, 7)] + trimmed[(12, 7)] == pytest.approx(50.0)
    assert all(trimmed[k] < native[k] for k in trimmed)

    # Hard-locked keys (e.g. Shield soft_curve / post_return_fallback) are never trimmed
    trimmed_locked = apply_downward_overflow_cap(
        players, all_fix, perfs, 7, 1, {}, native_mins_map=native, hard_locked_keys={(11, 7)}, config=cfg_d
    )
    assert set(trimmed_locked.keys()) == {(12, 7)}
    assert trimmed_locked[(12, 7)] == pytest.approx(0.0)


def test_unfinished_gw_ignored_and_nan_whitespace_status_normalized() -> None:
    players = pd.DataFrame([
        {"id": 1, "web_name": "NailedNan", "club_id": 1, "position_id": 3, "now_cost": 80, "status": float("nan"), "chance_of_playing_next_round": 100.0, "news": "", "code": 401},
        {"id": 2, "web_name": "ClearedSpace", "club_id": 1, "position_id": 2, "now_cost": 60, "status": " A ", "chance_of_playing_next_round": 100.0, "news": "", "code": 402},
    ])
    # GW1..4 finished, GW5 unfinished (target_gw=6, e.g. pre-GW5-play snapshot at GW6)
    fixtures = pd.DataFrame([
        {"id": g, "gameweek_id": g, "home_club_id": 1, "away_club_id": 2, "kickoff_time": f"2025-10-{g:02d}T14:00:00Z", "finished": g <= 4}
        for g in range(1, 8)
    ])
    perfs = pd.DataFrame([
        *[
            {"player_id": 1, "fixture_id": g, "gameweek_id": g, "minutes": 88, "starts": 1}
            for g in range(1, 5)
        ],
        *[
            {"player_id": 2, "fixture_id": g, "gameweek_id": g, "minutes": 85 if g < 4 else 0, "starts": 1 if g < 4 else 0}
            for g in range(1, 5)
        ],
    ])
    avail = pd.DataFrame([
        {"player_id": 2, "gameweek_id": 4, "status": "i", "chance_of_playing_next_round": 0.0, "news": "Knock"},
    ])
    native = {(pid, 6): 30.0 for pid in (1, 2)}

    floor_a = build_fit_starter_floor(
        players, fixtures, perfs, target_gw=6, horizon=1, native_mins_map=native,
        config=InternalMinutesV2Config(enable_bucket_a=True),
    )
    assert (1, 6) in floor_a and floor_a[(1, 6)] > 70.0

    rec_b = build_documented_return_recovery(
        players, fixtures, perfs, target_gw=6, horizon=1, native_mins_map=native, availability_history=avail,
        config=InternalMinutesV2Config(enable_bucket_b=True),
    )
    assert (2, 6) in rec_b and rec_b[(2, 6)] == pytest.approx(0.60 * 85.0)


def test_established_seed_skips_midseason_injured_and_bucket_b_excludes_bucket_a_t0() -> None:
    players = pd.DataFrame([
        {"id": 1, "web_name": "LongInjCleared", "club_id": 1, "position_id": 3, "now_cost": 80, "status": "a", "chance_of_playing_next_round": 100.0, "news": "", "code": 501},
        {"id": 2, "web_name": "DoubtMissedRet", "club_id": 1, "position_id": 3, "now_cost": 80, "status": "a", "chance_of_playing_next_round": 100.0, "news": "", "code": 502},
    ])
    fixtures = pd.DataFrame([
        {"id": g, "gameweek_id": g, "home_club_id": 1, "away_club_id": 2, "kickoff_time": f"2025-10-{g:02d}T14:00:00Z", "finished": g <= 5}
        for g in range(1, 8)
    ])
    # Player 1 had seed starts but 0 healthy GWs out of 5 club fixtures (mid-season returner, not GW1-4 seed bridge).
    # Player 2 was healthy & starting GW1..4, missed GW5 with d@50% (0m), now cleared at GW6.
    perfs = pd.DataFrame([
        *[
            {"player_id": 1, "fixture_id": g, "gameweek_id": g, "minutes": 0, "starts": 0}
            for g in range(1, 6)
        ],
        *[
            {"player_id": 2, "fixture_id": g, "gameweek_id": g, "minutes": 85 if g <= 4 else 0, "starts": 1 if g <= 4 else 0}
            for g in range(1, 6)
        ],
    ])
    seed_players = pd.DataFrame([
        {"id": 1, "code": 501, "position_id": 3},
        {"id": 2, "code": 502, "position_id": 3},
    ])
    seed_perfs = pd.DataFrame([
        {"player_id": 1, "fixture_id": 100 + g, "gameweek_id": g, "minutes": 85, "starts": 1}
        for g in range(1, 21)
    ])
    avail = pd.DataFrame([
        *[{"player_id": 1, "gameweek_id": g, "status": "i", "chance_of_playing_next_round": 0.0, "news": "Knee"} for g in range(1, 6)],
        {"player_id": 2, "gameweek_id": 5, "status": "d", "chance_of_playing_next_round": 50.0, "news": "Knock"},
    ])
    native = {(pid, g): 40.0 for pid in (1, 2) for g in (6, 7)}

    floor_a = build_fit_starter_floor(
        players, fixtures, perfs, target_gw=6, horizon=2,
        native_mins_map=native, seed_perfs=seed_perfs, seed_players=seed_players, availability_history=avail,
        config=InternalMinutesV2Config(enable_bucket_a=True),
    )
    # Player 1 has n_healthy=0 in a 5-GW club window -> established_seed must NOT trigger mid-season.
    assert (1, 6) not in floor_a and (1, 7) not in floor_a

    # With doubt_missed_curve[0]=0.0, Bucket B omits t=0 (GW6) while Bucket A must not override GW6 for pid 2.
    combined = build_frozen_internal_minutes_baseline(
        players, fixtures, perfs, target_gw=6, horizon=2,
        native_mins_map=native, seed_perfs=seed_perfs, seed_players=seed_players, availability_history=avail,
        v2_config=InternalMinutesV2Config(
            enable_bucket_a=True,
            enable_bucket_b=True,
            bucket_b_doubt_missed_curve=(0.0, 0.90, 0.95, 1.0, 1.0, 1.0),
        ),
    )
    assert (2, 6) not in combined
    assert combined[(2, 7)] == pytest.approx(0.90 * 85.0)


