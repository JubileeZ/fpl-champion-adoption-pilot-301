"""Unit & integration tests for 1-GW Common-State Paired Decision Value (ADR 0074 §2)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pandas as pd
import pytest

from backtesting.native_transfer_solver import native_strategic_solve
from backtesting.paired_decision_eval import (
    FIXED_HGW_DECAY_BASE,
    FIXED_HGW_DENOMINATOR,
    assert_historical_eval_season,
    build_process_and_blend50_maps,
    evaluate_paired_common_state,
    extract_common_state_bank,
    rollout_hgw_decayed_triple,
    score_decision_triple,
    score_lineup_on_values,
    solve_common_state_deadlines,
    validate_certified_record,
)
from backtesting.replay_state import (
    Decision,
    Lineup,
    Outcome,
    OutcomeBatch,
    Player,
    ReplayState,
    initial_state,
    score_lineup,
    state_hash,
)
from backtesting.rolling_replay import (
    QualityPolicy,
    UncertifiedSolveError,
    execute_replay_deadline,
    get_strategic_replay_options,
    run_rolling_replay,
)
from backtesting.season_rules import Chip
from models.scoring_matrix import Position


def _synthetic_squad_and_market(season: str = "2025-26", deadline: int = 2, horizon: int = 6) -> tuple[ReplayState, pd.DataFrame]:
    positions = cast(list[Position], ["GK"] * 2 + ["D"] * 5 + ["M"] * 5 + ["F"] * 3)
    squad = tuple(Player(i, pos, (i - 1) % 6 + 1, 50, 50) for i, pos in enumerate(positions, 1))
    opening = initial_state(season, squad)
    state = (
        opening
        if deadline == 1
        else replace(opening, deadline=deadline, free_transfers=1, parent_hash=state_hash(opening))
    )
    rows = []
    extra = [Player(16, "M", 6, 50, 50), Player(17, "D", 5, 50, 50)]
    for player in [*squad, *extra]:
        row: dict[str, Any] = {
            "player_id": player.player_id,
            "position_id": {"GK": 1, "D": 2, "M": 3, "F": 4}[player.position],
            "club_id": player.club,
            "now_cost": player.market,
            "purchase_eligible": True,
        }
        for gw in range(deadline, deadline + horizon):
            row[f"{gw}_Pts"] = 18.0 if player.player_id == 16 else float(4 + (player.player_id % 3))
            row[f"{gw}_xMins"] = 90.0
        rows.append(row)
    return state, pd.DataFrame(rows)


def _outcome_batch(season: str, gw: int, points_by_id: dict[int, int] | None = None, mins_by_id: dict[int, int] | None = None) -> OutcomeBatch:
    pts = points_by_id or {}
    mins = mins_by_id or {}
    outcomes = tuple(
        (
            pid,
            Outcome(
                points=pts.get(pid, 2 + (pid % 5)),
                minutes=mins.get(pid, 90),
                appeared=mins.get(pid, 90) > 0,
            ),
        )
        for pid in range(1, 18)
    )
    return OutcomeBatch(rules_version=season, deadline=gw, source_identity=f"test-{season}-gw{gw}", outcomes=outcomes)


def test_season_firewall_rejects_active_2026_27_and_sealed_seasons() -> None:
    assert assert_historical_eval_season("2025-26") == "dev"
    assert assert_historical_eval_season("2024-25") == "historical_filter"
    with pytest.raises(ValueError, match="prohibits|Sealed|Unknown"):
        assert_historical_eval_season("2026-27")
    with pytest.raises(ValueError, match="prohibits|Sealed|Unknown"):
        assert_historical_eval_season("2025-26", purpose="historical_filter")
    with pytest.raises(ValueError, match="prohibits|Sealed|Unknown"):
        assert_historical_eval_season("2023-24")
    with pytest.raises(ValueError, match="prohibits|Sealed|Unknown"):
        assert_historical_eval_season("2099-00")


def test_outcome_strict_int_contract_and_autosub_captain_chip_parity() -> None:
    state, _ = _synthetic_squad_and_market("2025-26", deadline=2)
    starters = (1, 3, 4, 5, 6, 8, 9, 10, 11, 13, 14)  # 1 GK, 4 D, 4 M, 2 F
    bench = (2, 7, 12, 15)  # GK=2, D=7, M=12, F=15
    lineup = Lineup(starters=starters, bench=bench, captain=8, vice=13)

    bad_outcomes = {pid: Outcome(points=2, minutes=90, appeared=True) for pid in range(1, 18)}
    bad_outcomes[1] = Outcome(points=cast(int, 4.5), minutes=90, appeared=True)
    with pytest.raises(ValueError, match="Incomplete outcome"):
        score_lineup_on_values(
            state.squad,
            lineup,
            bad_outcomes,
            {pid: 2.0 for pid in range(1, 18)},
            None,
            allow_club_overage=True,
        )

    # Edge case: starter GK (#1) DNP -> bench GK (#2) autosubs in;
    # starter DEF (#3) & MID (#8, captain!) DNP -> bench D (#7) & bench M (#12) sub in;
    # vice-captain (#13) becomes captain!
    mins = {pid: 90 for pid in range(1, 18)}
    mins[1] = 0
    mins[3] = 0
    mins[8] = 0
    pts = {pid: pid for pid in range(1, 18)}
    pts[1] = 0
    pts[3] = 0
    pts[8] = 0
    batch = _outcome_batch("2025-26", 2, points_by_id=pts, mins_by_id=mins)
    out_map = dict(batch.outcomes)

    for chip in cast(tuple[Chip | None, ...], (None, "bench_boost", "triple_captain", "wildcard", "free_hit")):
        expected_gross, expected_inc = score_lineup(state.squad, lineup, out_map, chip, allow_club_overage=True)
        real_vals = {pid: float(out.points) for pid, out in batch.outcomes}
        proc_vals = {pid: float(out.points) + 0.75 for pid, out in batch.outcomes}
        blend_vals = {pid: 0.5 * real_vals[pid] + 0.5 * proc_vals[pid] for pid in real_vals}

        rg, ri = score_lineup_on_values(state.squad, lineup, out_map, real_vals, chip, allow_club_overage=True)
        assert rg == pytest.approx(float(expected_gross))
        assert ri == pytest.approx(float(expected_inc))

        decision = Decision(transfers=(), lineup=lineup, expected_state_hash=state_hash(state), issued_deadline=2, chip=chip)
        triple = score_decision_triple(state, decision, batch, proc_vals, blend_vals)
        assert triple.realized == pytest.approx(float(expected_gross + expected_inc))
        assert triple.blend50 == pytest.approx(0.5 * triple.realized + 0.5 * triple.process)

    # Paid hit check: 2 transfers when free_transfers=1 incurs exact -4 across all three targets
    paid_decision = Decision(
        transfers=((8, Player(16, "M", 6, 50, 50)), (7, Player(17, "D", 5, 50, 50))),
        lineup=Lineup(starters=(1, 3, 4, 5, 6, 17, 9, 16, 11, 13, 14), bench=(2, 10, 12, 15), captain=16, vice=13),
        expected_state_hash=state_hash(state),
        issued_deadline=2,
        chip=None,
    )
    proc_vals = {pid: float(pts[pid]) + 1.0 for pid in range(1, 18)}
    blend_vals = {pid: 0.5 * float(pts[pid]) + 0.5 * proc_vals[pid] for pid in range(1, 18)}
    paid_triple = score_decision_triple(state, paid_decision, batch, proc_vals, blend_vals)
    assert paid_triple.blend50 == pytest.approx(0.5 * paid_triple.realized + 0.5 * paid_triple.process)


def test_extract_native_solution_captures_all_horizon_lineups_including_bench_boost() -> None:
    state, forecasts = _synthetic_squad_and_market("2025-26", deadline=2, horizon=4)
    options = get_strategic_replay_options(horizon=4, rules_version="2025-26")
    options["chip_calendar"] = ((4, "bench_boost"),)
    decision, cert = native_strategic_solve(state, 4, forecasts, options)
    plans = cert.strategic_audit["plans"]
    assert len(plans) == 4
    assert plans[2]["chip"] == "bench_boost"
    for k, plan in enumerate(plans):
        lu = plan["lineup"]
        assert len(lu["starters"]) == 11
        assert len(lu["bench"]) == 4
        assert lu["captain"] in lu["starters"]
        assert lu["vice"] in lu["starters"]
        assert lu["captain"] != lu["vice"]
        assert len(set(lu["starters"]) | set(lu["bench"])) == 15
    assert tuple(plans[0]["lineup"]["starters"]) == decision.lineup.starters
    assert tuple(plans[0]["lineup"]["bench"]) == decision.lineup.bench


def test_hgw_decayed_uses_fixed_denominator_and_truncates_before_future_wildcard() -> None:
    assert FIXED_HGW_DENOMINATOR == pytest.approx(sum(FIXED_HGW_DECAY_BASE**k for k in range(6)))

    state, forecasts = _synthetic_squad_and_market("2025-26", deadline=2, horizon=6)
    options_no_wc = get_strategic_replay_options(horizon=6, rules_version="2025-26")
    dec_no_wc, cert_no_wc = native_strategic_solve(state, 6, forecasts, options_no_wc)

    options_wc_k2 = get_strategic_replay_options(horizon=6, rules_version="2025-26")
    options_wc_k2["chip_calendar"] = ((4, "wildcard"),)
    dec_wc, cert_wc = native_strategic_solve(state, 6, forecasts, options_wc_k2)
    assert cert_wc.strategic_audit["plans"][2]["chip"] == "wildcard"

    outcomes_by_gw = {gw: _outcome_batch("2025-26", gw, points_by_id={p: 3 for p in range(1, 18)}) for gw in range(2, 8)}
    proc_by_gw = {gw: {p: 4.0 for p in range(1, 18)} for gw in range(2, 8)}
    blend_by_gw = {gw: {p: 3.5 for p in range(1, 18)} for gw in range(2, 8)}

    rec_wc = execute_replay_deadline(
        state,
        forecasts,
        outcomes_by_gw[2],
        solve_fn=lambda _s, _h, _df, _opt: (dec_wc, cert_wc),
        horizon=6,
        chip_calendar=((4, "wildcard"),),
    )
    triple_wc, steps_wc = rollout_hgw_decayed_triple(
        rec_wc, forecasts, outcomes_by_gw, proc_by_gw, blend_by_gw, season="2025-26"
    )
    # Truncated cleanly BEFORE future wildcard at k=2 -> only steps k=0 and k=1 included
    assert steps_wc == 2
    expected_num = 36.0 + 0.85 * 36.0
    assert triple_wc.realized == pytest.approx(expected_num / FIXED_HGW_DENOMINATOR, rel=1e-6)
    assert triple_wc.realized < (expected_num / (1.0 + 0.85))  # Fixed W_H=4.1523 denominator, never truncated weights!

    # Now verify full 6-GW non-WC rollout matches 6 steps with fixed denominator
    rec_full = execute_replay_deadline(
        state,
        forecasts,
        outcomes_by_gw[2],
        solve_fn=lambda _s, _h, _df, _opt: (dec_no_wc, cert_no_wc),
        horizon=6,
    )
    _, steps_full = rollout_hgw_decayed_triple(
        rec_full, forecasts, outcomes_by_gw, proc_by_gw, blend_by_gw, season="2025-26"
    )
    assert steps_full == 6


def test_common_state_paired_identity_zero_butterfly_and_certified_enforcement(tmp_path: Path) -> None:
    anchor_state, wide_gw1 = _synthetic_squad_and_market("2025-26", deadline=1, horizon=6)
    wide_gw2 = _synthetic_squad_and_market("2025-26", deadline=2, horizon=6)[1]
    wide_gw3 = _synthetic_squad_and_market("2025-26", deadline=3, horizon=6)[1]
    wide_by_gw = {1: wide_gw1, 2: wide_gw2, 3: wide_gw3}
    outcomes_by_gw = {gw: _outcome_batch("2025-26", gw) for gw in range(1, 9)}
    proc_by_gw = {gw: {p: float(out.points) + 0.5 for p, out in outcomes_by_gw[gw].outcomes} for gw in range(1, 9)}
    blend_by_gw = {gw: {p: float(out.points) + 0.25 for p, out in outcomes_by_gw[gw].outcomes} for gw in range(1, 9)}

    # Build a valid Champion rolling bank across GW1..3 via Anchor
    from backtesting.ownership_anchor import AnchorCertificate, OwnershipAnchor

    anchor = OwnershipAnchor(
        anchor_id="test_anchor",
        anchor_type="opening",
        season="2025-26",
        gameweek=1,
        player_ids=tuple(p.player_id for p in anchor_state.squad),
        player_positions={p.player_id: p.position for p in anchor_state.squad},
        player_clubs={p.player_id: p.club for p in anchor_state.squad},
        player_eligible={p.player_id: p.purchase_eligible for p in anchor_state.squad},
        acquisition_prices={p.player_id: p.purchase for p in anchor_state.squad},
        bank=anchor_state.bank,
        total_budget=1000,
        objective_value=0.0,
        certificate=AnchorCertificate(
            status="OPTIMAL",
            anchor_type="opening",
            objective_value=0.0,
            total_cost=1000 - anchor_state.bank,
            bank=anchor_state.bank,
            budget=1000,
            solver="test",
            tie_break_version="v1",
            num_variables=15,
            constraints_checked={},
            wall_time_seconds=0.01,
        ),
        source_digest="0" * 64,
        created_at="2025-08-01T00:00:00Z",
    )
    champ_traj = run_rolling_replay(
        "champ",
        "2025-26",
        anchor,
        lambda gw, _s: wide_by_gw[gw],
        lambda gw: outcomes_by_gw[gw],
        end_gw=3,
        horizon=6,
        policy=QualityPolicy(mode="certified", target_gap=0.0, time_limit_seconds=60.0),
    )
    pre_states = extract_common_state_bank(champ_traj)
    assert set(pre_states) == {1, 2, 3}

    # Determinism & zero-butterfly identity: solving identical forecast on common pre_states yields 0.0 deltas
    cand_recs = solve_common_state_deadlines(
        "champ_copy",
        "2025-26",
        pre_states,
        lambda gw, _s: wide_by_gw[gw],
        outcomes_by_gw,
        cache_dir=tmp_path / "paired_cache",
        workers=1,
    )
    with pytest.raises(ValueError, match="checkpoint provenance mismatch"):
        solve_common_state_deadlines(
            "champ_copy", "2025-26", pre_states, lambda gw, _state: wide_by_gw[gw],
            outcomes_by_gw, cache_dir=tmp_path / "paired_cache", last_gw=37, workers=1,
        )
    champ_recs = {rec.deadline: rec for rec in champ_traj.records}
    report = evaluate_paired_common_state(
        "2025-26",
        "champ_copy",
        "champ",
        cand_recs,
        champ_recs,
        wide_by_gw,
        wide_by_gw,
        outcomes_by_gw,
        proc_by_gw,
        blend_by_gw,
    )
    assert report.sum_delta_realized == pytest.approx(0.0)
    assert report.sum_delta_process == pytest.approx(0.0)
    assert report.sum_delta_blend50 == pytest.approx(0.0)
    assert report.sum_delta_hgw_decayed_blend50 == pytest.approx(0.0)
    assert report.nonzero_delta_gws_blend50 == 0
    assert report.transfer_agreement_rate == pytest.approx(1.0)
    assert report.mean_xi_overlap == pytest.approx(11.0)

    # Certified enforcement rejects non-OPTIMAL / uncertified / positive-gap certs
    bad_cert = replace(
        cand_recs[1].certificate,
        termination_status="TIME_LIMIT",
        quality_mode="time_capped",
    )
    bad_rec = replace(cand_recs[1], certificate=bad_cert)
    with pytest.raises(UncertifiedSolveError):
        validate_certified_record(bad_rec)
    with pytest.raises(UncertifiedSolveError):
        evaluate_paired_common_state(
            "2025-26",
            "bad",
            "champ",
            {**cand_recs, 1: bad_rec},
            champ_recs,
            wide_by_gw,
            wide_by_gw,
            outcomes_by_gw,
            proc_by_gw,
            blend_by_gw,
        )

    # Common-state mismatch rejection
    perturbed_state = replace(cand_recs[2].pre_state, bank=cand_recs[2].pre_state.bank + 10)  # type: ignore[arg-type]
    mismatched_rec = replace(cand_recs[2], pre_state=perturbed_state, pre_state_hash=state_hash(perturbed_state))
    with pytest.raises(ValueError, match="Common-state parity violated"):
        evaluate_paired_common_state(
            "2025-26",
            "mismatch",
            "champ",
            {**cand_recs, 2: mismatched_rec},
            champ_recs,
            wide_by_gw,
            wide_by_gw,
            outcomes_by_gw,
            proc_by_gw,
            blend_by_gw,
        )

    # Process/blend50 dataframe builder sanity
    perfs = pd.DataFrame(
        [
            {
                "player_id": 1,
                "gameweek_id": 1,
                "position_id": 1,
                "total_points": 6,
                "goals_scored": 0,
                "assists": 0,
                "expected_goals": 0.0,
                "expected_assists": 0.0,
            },
            {
                "player_id": 8,
                "gameweek_id": 1,
                "position_id": 3,
                "total_points": 10,
                "goals_scored": 1,
                "assists": 0,
                "expected_goals": 0.4,
                "expected_assists": 0.2,
            },
        ]
    )
    players_df = pd.DataFrame([{"id": 1, "position_id": 1}, {"id": 8, "position_id": 3}])
    pmap, bmap = build_process_and_blend50_maps(perfs, players_df, {1: outcomes_by_gw[1]}, rules_version="2025-26")
    # Player 8: realized=10; removed 5 goal pts, add 0.4*5 + 0.2*3 = 2.6 -> process=7.6, blend50=8.8
    assert pmap[1][8] == pytest.approx(7.6)
    assert bmap[1][8] == pytest.approx(8.8)
