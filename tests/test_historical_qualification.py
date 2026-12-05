"""Unit & runner-smoke tests for ADR 0074 historical qualification gates & K=3 guardrail."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import replace
from decimal import Decimal
from importlib import import_module
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from backtesting.evidence_statistics import run_kendall_pw_hac_test
from backtesting.historical_qualification import (
    HARD_CORE_GUARD_NAMES,
    MICRO_EVENT_TAIL_GUARD_NAMES,
    Layer2Stage1Metrics,
    PairedPodiumCandidate,
    evaluate_layer2_stage1,
    evaluate_layer2_stage2,
    evaluate_multi_calendar_guardrail,
    evaluate_s1_dev_gate,
    evaluate_s2_filter_gate,
    evaluate_tiered_projection_guards,
    get_guardrail_calendars,
    guard_applicability_for_season,
    rank_historical_podium,
)
from backtesting.paired_decision_eval import PairedCommonStateReport
from backtesting.projection_guards import GuardOutput
from backtesting.promotion_evidence import GUARD_SEMANTICS
from backtesting.season_rules import get_rules, validate_chip_calendar
from models.selection import ModelSelection


def _guard(name: str, status: str = "PASS", *, ci_upper: float | None = None) -> GuardOutput:
    resolved_ci_upper = (
        ci_upper if ci_upper is not None else (0.1 if status == "PASS" else 0.3)
    )
    return GuardOutput(
        metric_name=name,
        passed=(status == "PASS"),
        status=status,  # type: ignore[arg-type]
        estimate=0.0 if status == "PASS" else 0.5,
        margin=0.2,
        standard_error=0.05,
        ci_lower=-0.1,
        ci_upper=resolved_ci_upper,
        coverage=1.0,
        sample_size=100,
        direction="lower_is_better",
        reason=f"test_{status}",
    )


def _all_guards(
    season: str,
    overrides: dict[str, str] | None = None,
    *,
    points_mse_ci_upper: float | None = None,
) -> list[GuardOutput]:
    ov = overrides or {}
    app = guard_applicability_for_season(season)
    return [
        _guard(
            name,
            ov.get(name, "PASS"),
            ci_upper=(points_mse_ci_upper if name == "points_mse" else None),
        )
        for name, mode in app.items()
        if mode == "required"
    ]


def _paired_report(
    season: str,
    candidate_name: str,
    *,
    sum_blend50: float,
    sum_realized: float,
    nonzero_gws: int = 12,
    p_sup: float = 0.04,
    t_blend50: float | None = None,
    t_realized: float | None = None,
    se_blend50: float | None = None,
    se_realized: float | None = None,
) -> PairedCommonStateReport:
    # Construct a minimal finite HAC object via real run_kendall_pw_hac_test
    deltas = [1.0 if i < nonzero_gws else 0.0 for i in range(38)]
    base_hac = replace(run_kendall_pw_hac_test(deltas, alpha=0.10), p_value_superiority=p_sup)
    hac_blend = replace(
        base_hac,
        t_statistic=(t_blend50 if t_blend50 is not None else base_hac.t_statistic),
        standard_error=(se_blend50 if se_blend50 is not None else base_hac.standard_error),
    )
    hac_real = replace(
        base_hac,
        t_statistic=(t_realized if t_realized is not None else base_hac.t_statistic),
        standard_error=(se_realized if se_realized is not None else base_hac.standard_error),
    )
    return PairedCommonStateReport(
        season=season,
        purpose="dev" if season == "2025-26" else "historical_filter",
        candidate_name=candidate_name,
        champion_name="def_xg_shrink_challenger",
        gameweeks=tuple(range(1, 39)),
        comparisons=(),
        sum_delta_realized=sum_realized,
        sum_delta_process=2.0 * sum_blend50 - sum_realized,
        sum_delta_blend50=sum_blend50,
        sum_delta_hgw_decayed_realized=sum_realized,
        sum_delta_hgw_decayed_process=sum_blend50,
        sum_delta_hgw_decayed_blend50=sum_blend50,
        nonzero_delta_gws_blend50=nonzero_gws,
        nonzero_delta_gws_realized=nonzero_gws,
        hac_blend50=hac_blend,
        hac_realized=hac_real,
        hac_process=base_hac,
        transfer_agreement_rate=0.90,
        mean_xi_overlap=10.5,
        captain_agreement_rate=0.95,
    )


def test_projection_guard_tiers_partition_applicability_and_blocking() -> None:
    assert len(HARD_CORE_GUARD_NAMES) == 10
    assert len(MICRO_EVENT_TAIL_GUARD_NAMES) == 5
    assert HARD_CORE_GUARD_NAMES | MICRO_EVENT_TAIL_GUARD_NAMES == frozenset(GUARD_SEMANTICS)
    assert HARD_CORE_GUARD_NAMES.isdisjoint(MICRO_EVENT_TAIL_GUARD_NAMES)

    # Dynamic rule-driven applicability (get_rules(season).defensive_contributions)
    assert guard_applicability_for_season("2025-26")["defcon_points_mse"] == "required"
    assert guard_applicability_for_season("2024-25")["defcon_points_mse"] == "inapplicable_season"
    assert guard_applicability_for_season("2023-24")["defcon_points_mse"] == "inapplicable_season"

    # Baseline all PASS passes both 2025-26 (10+5) and 2024-25 (9+5 + inapplicable defcon)
    res_s1 = evaluate_tiered_projection_guards("2025-26", _all_guards("2025-26"))
    assert res_s1.passed
    assert res_s1.hard_core_statuses["defcon_points_mse"] == "PASS"

    res_s2 = evaluate_tiered_projection_guards("2024-25", _all_guards("2024-25"))
    assert res_s2.passed
    assert res_s2.hard_core_statuses["defcon_points_mse"] == "inapplicable_season"

    # Hard Core INCONCLUSIVE blocks!
    res_hc_inc = evaluate_tiered_projection_guards("2025-26", _all_guards("2025-26", {"saves_points_mse": "INCONCLUSIVE"}))
    assert not res_hc_inc.passed
    assert not res_hc_inc.hard_core_passed
    assert "hard_core:saves_points_mse=INCONCLUSIVE" in res_hc_inc.blocking_reasons

    # Micro-Event Tail INCONCLUSIVE does NOT block and logs diagnostic note!
    res_tail_inc = evaluate_tiered_projection_guards(
        "2025-26",
        _all_guards("2025-26", {"yellow_cards_points_mse": "INCONCLUSIVE", "red_cards_points_mse": "INCONCLUSIVE"}),
    )
    assert res_tail_inc.passed
    assert res_tail_inc.micro_event_tail_passed
    assert any("yellow_cards_points_mse: INCONCLUSIVE" in n for n in res_tail_inc.diagnostic_notes)

    # Micro-Event Tail FAIL or UNASSESSED blocks!
    res_tail_fail = evaluate_tiered_projection_guards("2025-26", _all_guards("2025-26", {"own_goals_points_mse": "FAIL"}))
    assert not res_tail_fail.passed
    assert not res_tail_fail.micro_event_tail_passed
    assert "tail:own_goals_points_mse=FAIL" in res_tail_fail.blocking_reasons
    res_tail_unassessed = evaluate_tiered_projection_guards(
        "2025-26", _all_guards("2025-26", {"penalties_missed_points_mse": "UNASSESSED"})
    )
    assert not res_tail_unassessed.passed
    assert "tail:penalties_missed_points_mse=UNASSESSED" in res_tail_unassessed.blocking_reasons


def test_k3_multi_calendar_calendars_and_data_driven_harm_triggers() -> None:
    for season, expected_len in (("2025-26", 8), ("2024-25", 5)):
        rules = get_rules(season)
        cals = get_guardrail_calendars(season)
        assert set(cals) == {"early_wildcard", "mid_wildcard", "late_wildcard"}
        for cal in cals.values():
            assert len(cal) == expected_len
            validate_chip_calendar(rules, cal)
            assert (4, "wildcard") not in cal

    # Zero delta => trivial pass
    zero_res = evaluate_multi_calendar_guardrail(
        "2025-26",
        {name: [0.0] * 38 for name in ("early_wildcard", "mid_wildcard", "late_wildcard")},
    )
    assert zero_res.passed
    assert zero_res.se_season_hac == pytest.approx(0.0)

    # ADR 0074 specifies a trivial pass when the estimated standard error is zero.
    const_neg = evaluate_multi_calendar_guardrail(
        "2025-26",
        {name: [-1.0] * 38 for name in ("early_wildcard", "mid_wildcard", "late_wildcard")},
    )
    assert const_neg.se_season_hac == 0.0
    assert const_neg.passed

    # Benign variance near zero => passes
    rng = np.random.default_rng(7)
    benign = list(rng.normal(loc=0.5, scale=2.0, size=38))
    benign_res = evaluate_multi_calendar_guardrail(
        "2024-25",
        {name: benign for name in ("early_wildcard", "mid_wildcard", "late_wildcard")},
    )
    assert benign_res.passed

    # Full-season harm trigger (t < -1.50)
    harm_series = [-2.0 + (0.5 if i % 2 == 0 else -0.5) for i in range(38)]
    harm_res = evaluate_multi_calendar_guardrail(
        "2025-26",
        {name: harm_series for name in ("early_wildcard", "mid_wildcard", "late_wildcard")},
    )
    assert not harm_res.passed
    assert harm_res.full_season_triggered

    # Cold start trigger ONLY (GW1..4 deeply negative, rest strongly positive so full-season passes)
    cold_series = [-15.0] * 4 + [2.5 if i % 2 == 0 else 0.5 for i in range(4, 38)]
    cold_res = evaluate_multi_calendar_guardrail(
        "2025-26",
        {name: cold_series for name in ("early_wildcard", "mid_wildcard", "late_wildcard")},
    )
    assert not cold_res.passed
    assert cold_res.segment_triggered["cold_start"]
    assert not cold_res.full_season_triggered

    # Early-mid trigger ONLY (GW5..19 alternating negative shocks without persistent trend inflation, rest zero/positive)
    early_mid_series = [1.0, -1.0] * 2 + [-6.0 if i % 2 else -1.0 for i in range(4, 19)] + [3.0 if i % 2 else 0.0 for i in range(19, 38)]
    em_res = evaluate_multi_calendar_guardrail(
        "2025-26",
        {name: early_mid_series for name in ("early_wildcard", "mid_wildcard", "late_wildcard")},
    )
    assert not em_res.passed
    assert em_res.segment_triggered["early_mid"]

    # Late trigger ONLY (GW20..38 alternating negative shocks without persistent block inflation)
    late_series = [3.0 if i % 2 else 0.0 for i in range(19)] + [-6.0 if i % 2 else -1.0 for i in range(19, 38)]
    late_res = evaluate_multi_calendar_guardrail(
        "2025-26",
        {name: late_series for name in ("early_wildcard", "mid_wildcard", "late_wildcard")},
    )
    assert not late_res.passed
    assert late_res.segment_triggered["late"]


def test_layer1_gates_bundle_pool_and_decimal_podium_ranking() -> None:
    s1_guards = evaluate_tiered_projection_guards("2025-26", _all_guards("2025-26"))
    s2_guards = evaluate_tiered_projection_guards("2024-25", _all_guards("2024-25"))
    pass_k3_s1 = evaluate_multi_calendar_guardrail(
        "2025-26", {n: [0.0] * 38 for n in ("early_wildcard", "mid_wildcard", "late_wildcard")}
    )
    pass_k3_s2 = evaluate_multi_calendar_guardrail(
        "2024-25", {n: [0.0] * 38 for n in ("early_wildcard", "mid_wildcard", "late_wildcard")}
    )

    # Finalist eligible
    fin_s1 = _paired_report("2025-26", "cand_a", sum_blend50=14.0, sum_realized=3.0, nonzero_gws=8, p_sup=0.05)
    assert evaluate_s1_dev_gate(fin_s1, s1_guards).status == "finalist_eligible"

    # Below MPES -> bundle_pool_eligible (spends no S-2 look)
    pool_s1 = _paired_report("2025-26", "cand_pool", sum_blend50=6.5, sum_realized=1.0, nonzero_gws=4, p_sup=0.20)
    assert evaluate_s1_dev_gate(pool_s1, s1_guards).status == "bundle_pool_eligible"

    # Negative realized -> reject even with high blend50
    neg_real = _paired_report("2025-26", "cand_neg_r", sum_blend50=15.0, sum_realized=-0.5)
    assert evaluate_s1_dev_gate(neg_real, s1_guards).status == "reject"

    # Insufficient support GWs -> reject (below MPES threshold requires 0 < blend50 < 10 for bundle pool)
    low_sup = _paired_report("2025-26", "cand_low_sup", sum_blend50=15.0, sum_realized=2.0, nonzero_gws=5, p_sup=0.05)
    assert evaluate_s1_dev_gate(low_sup, s1_guards).status == "reject"

    # S-2 filter requires blend50 > 0 and realized >= 0
    assert evaluate_s2_filter_gate(_paired_report("2024-25", "cand_a", sum_blend50=5.0, sum_realized=0.0), s2_guards).passed
    assert not evaluate_s2_filter_gate(_paired_report("2024-25", "cand_a", sum_blend50=0.0, sum_realized=2.0), s2_guards).passed
    assert not evaluate_s2_filter_gate(_paired_report("2024-25", "cand_a", sum_blend50=5.0, sum_realized=-0.1), s2_guards).passed

    # Exact Decimal podium ranking: cand_tie1 vs cand_tie2 with equal weighted blend50 (0.3*20 + 0.7*10 = 13.0)
    # Tie-break prefers higher S-2 realized!
    sel = ModelSelection(champion="def_xg_shrink_challenger", candidates=(), promotion_status="active")
    c_tie1 = PairedPodiumCandidate(
        "cand_tie1",
        "def_xg_shrink_challenger",
        _paired_report("2025-26", "cand_tie1", sum_blend50=20.0, sum_realized=4.0),
        _paired_report("2024-25", "cand_tie1", sum_blend50=10.0, sum_realized=2.0),
        s1_guards,
        s2_guards,
        pass_k3_s1,
        pass_k3_s2,
    )
    c_tie2 = PairedPodiumCandidate(
        "cand_tie2",
        "def_xg_shrink_challenger",
        _paired_report("2025-26", "cand_tie2", sum_blend50=20.0, sum_realized=1.0),
        _paired_report("2024-25", "cand_tie2", sum_blend50=10.0, sum_realized=7.0),
        s1_guards,
        s2_guards,
        pass_k3_s1,
        pass_k3_s2,
    )
    c_top = PairedPodiumCandidate(
        "cand_top",
        "def_xg_shrink_challenger",
        _paired_report("2025-26", "cand_top", sum_blend50=12.0, sum_realized=1.0),
        _paired_report("2024-25", "cand_top", sum_blend50=20.0, sum_realized=5.0),
        s1_guards,
        s2_guards,
        pass_k3_s1,
        pass_k3_s2,
    )
    assert Decimal("0.3") * Decimal("12.0") + Decimal("0.7") * Decimal("20.0") == Decimal("17.6")

    podium1 = rank_historical_podium([c_tie1, c_tie2, c_top], current_selection=sel, active_season="2026-27")
    assert podium1.podium == ("cand_top",)
    assert podium1.displaced_candidates == ("cand_tie2", "cand_tie1")

    podium2 = rank_historical_podium(
        [c_tie1, c_tie2, c_top], current_selection=sel, active_season="2026-27", max_finalists=2, seal_slate=True
    )
    assert podium2.podium == ("cand_top", "cand_tie2")
    assert podium2.updated_selection.podium_sealed

    with pytest.raises(ValueError, match="sealed"):
        rank_historical_podium([c_top], current_selection=podium2.updated_selection, active_season="2026-27")


def test_adr0076_s2_two_path_gate_and_podium_ranking() -> None:
    s1_guards = evaluate_tiered_projection_guards("2025-26", _all_guards("2025-26"))
    s2_guards_neutral = evaluate_tiered_projection_guards(
        "2024-25", _all_guards("2024-25", points_mse_ci_upper=0.05)
    )
    s2_guards_fidelity = evaluate_tiered_projection_guards(
        "2024-25", _all_guards("2024-25", points_mse_ci_upper=-0.012)
    )
    assert s2_guards_neutral.points_mse_ci_upper == pytest.approx(0.05)
    assert s2_guards_fidelity.points_mse_ci_upper == pytest.approx(-0.012)

    # Guard fail suppresses points_mse_ci_upper
    s2_guards_mse_fail = evaluate_tiered_projection_guards(
        "2024-25", _all_guards("2024-25", {"points_mse": "FAIL"}, points_mse_ci_upper=-0.01)
    )
    assert s2_guards_mse_fail.points_mse_ci_upper is None

    # 1. Path 1 (superiority): passes even when points_mse ci_upper >= 0
    p1 = evaluate_s2_filter_gate(
        _paired_report("2024-25", "cand_p1", sum_blend50=4.0, sum_realized=0.0, t_blend50=1.1, t_realized=0.2),
        s2_guards_neutral,
    )
    assert p1.passed
    assert p1.qualification_path == "superiority"
    assert not p1.harm_breached

    # 2. Path 2 (non_inferiority_fidelity): negative blend50/realized with t >= -1.50 & ci_upper < 0 -> PASS
    p2 = evaluate_s2_filter_gate(
        _paired_report("2024-25", "cand_p2", sum_blend50=-9.425, sum_realized=-10.0, t_blend50=-0.50, t_realized=-0.45),
        s2_guards_fidelity,
    )
    assert p2.passed
    assert p2.qualification_path == "non_inferiority_fidelity"
    assert p2.points_mse_strictly_improved
    assert not p2.harm_breached

    # 3. Path 2 miss without harm -> inconclusive (passed=False, harm_breached=False)
    miss_no_harm = evaluate_s2_filter_gate(
        _paired_report("2024-25", "cand_miss", sum_blend50=-4.0, sum_realized=-3.0, t_blend50=-0.40, t_realized=-0.30),
        s2_guards_neutral,
    )
    assert not miss_no_harm.passed
    assert miss_no_harm.qualification_path == "none"
    assert not miss_no_harm.harm_breached

    # 4. Harm breach on blend50 OR realized (t < -1.50) blocks even with improved points_mse
    harm_blend = evaluate_s2_filter_gate(
        _paired_report("2024-25", "cand_harm_b", sum_blend50=-25.0, sum_realized=-5.0, t_blend50=-1.60, t_realized=-0.40),
        s2_guards_fidelity,
    )
    assert not harm_blend.passed
    assert harm_blend.harm_breached

    harm_real = evaluate_s2_filter_gate(
        _paired_report("2024-25", "cand_harm_r", sum_blend50=-5.0, sum_realized=-25.0, t_blend50=-0.40, t_realized=-1.55),
        s2_guards_fidelity,
    )
    assert not harm_real.passed
    assert harm_real.harm_breached

    # 5. SE == 0 edge cases: sum_delta == 0 non-inferior; sum_delta < 0 with SE == 0 breaches harm
    se0_tie = evaluate_s2_filter_gate(
        _paired_report(
            "2024-25", "cand_se0_tie", sum_blend50=0.0, sum_realized=0.0,
            t_blend50=0.0, t_realized=0.0, se_blend50=0.0, se_realized=0.0,
        ),
        s2_guards_fidelity,
    )
    assert se0_tie.passed
    assert se0_tie.qualification_path == "non_inferiority_fidelity"
    assert not se0_tie.harm_breached

    se0_neg = evaluate_s2_filter_gate(
        _paired_report(
            "2024-25", "cand_se0_neg", sum_blend50=-1.0, sum_realized=0.0,
            t_blend50=0.0, t_realized=0.0, se_blend50=0.0, se_realized=1.0,
        ),
        s2_guards_fidelity,
    )
    assert not se0_neg.passed
    assert se0_neg.harm_breached

    # 6. Podium admits Path 2 qualifier and ranks Path 1 above Path 2 via 0.3*S1 + 0.7*S2
    pass_k3_s1 = evaluate_multi_calendar_guardrail(
        "2025-26", {n: [0.0] * 38 for n in ("early_wildcard", "mid_wildcard", "late_wildcard")}
    )
    pass_k3_s2 = evaluate_multi_calendar_guardrail(
        "2024-25", {n: [0.0] * 38 for n in ("early_wildcard", "mid_wildcard", "late_wildcard")}
    )
    cand_path2 = PairedPodiumCandidate(
        "cand_path2",
        "def_xg_shrink_challenger",
        _paired_report("2025-26", "cand_path2", sum_blend50=18.0, sum_realized=18.0, nonzero_gws=10, p_sup=0.08),
        _paired_report("2024-25", "cand_path2", sum_blend50=-9.425, sum_realized=-10.0, t_blend50=-0.50, t_realized=-0.45),
        s1_guards,
        s2_guards_fidelity,
        pass_k3_s1,
        pass_k3_s2,
    )
    cand_path1 = PairedPodiumCandidate(
        "cand_path1",
        "def_xg_shrink_challenger",
        _paired_report("2025-26", "cand_path1", sum_blend50=15.0, sum_realized=5.0, nonzero_gws=10, p_sup=0.05),
        _paired_report("2024-25", "cand_path1", sum_blend50=4.0, sum_realized=1.0, t_blend50=0.80, t_realized=0.30),
        s1_guards,
        s2_guards_neutral,
        pass_k3_s1,
        pass_k3_s2,
    )
    sel = ModelSelection(champion="def_xg_shrink_challenger", candidates=(), promotion_status="active")
    podium_p2 = rank_historical_podium([cand_path2], current_selection=sel, active_season="2026-27")
    assert podium_p2.podium == ("cand_path2",)
    podium_both = rank_historical_podium(
        [cand_path2, cand_path1], current_selection=sel, active_season="2026-27", max_finalists=2
    )
    assert podium_both.podium == ("cand_path1", "cand_path2")


def test_layer2_stage1_proper_scoring_and_stage2_dual_win_gate() -> None:
    base = Layer2Stage1Metrics(
        t0_active_mae=20.0,
        t05_active_mae=22.0,
        t0_brier=0.150,
        t0_xp_rmse=3.100,
        t0_false_start_pct=5.00,
        t05_false_start_pct=6.00,
        t0_xp_mae=1.800,
    )
    # Candidate improves active MAE, brier, and RMSE while t0_xp_mae gets WORSE (e.g. bucket_a_only) -> PASS!
    cand_pass = Layer2Stage1Metrics(
        t0_active_mae=19.5,
        t05_active_mae=21.2,
        t0_brier=0.148,
        t0_xp_rmse=3.080,
        t0_false_start_pct=5.20,  # within +0.25 pp slack
        t05_false_start_pct=5.90,
        t0_xp_mae=1.850,
    )
    res_s1 = evaluate_layer2_stage1(cand_pass, base)
    assert res_s1.passed
    assert res_s1.diagnostic_t0_xp_mae_delta == pytest.approx(0.050)

    # Exceeding +0.25 pp t0 false start slack blocks
    cand_bad_fs = replace(cand_pass, t0_false_start_pct=5.30)
    assert not evaluate_layer2_stage1(cand_bad_fs, base).passed

    # Degrading t0_xp_rmse blocks
    cand_bad_rmse = replace(cand_pass, t0_xp_rmse=3.120)
    assert not evaluate_layer2_stage1(cand_bad_rmse, base).passed

    # Stage 2 dual-win
    s1_p = _paired_report("2025-26", "layer2_cand", sum_blend50=5.0, sum_realized=0.0)
    s2_p = _paired_report("2024-25", "layer2_cand", sum_blend50=3.0, sum_realized=1.0)
    pass_k3_s1 = evaluate_multi_calendar_guardrail(
        "2025-26", {n: [0.0] * 38 for n in ("early_wildcard", "mid_wildcard", "late_wildcard")}
    )
    pass_k3_s2 = evaluate_multi_calendar_guardrail(
        "2024-25", {n: [0.0] * 38 for n in ("early_wildcard", "mid_wildcard", "late_wildcard")}
    )
    assert evaluate_layer2_stage2(s1_p, s2_p, pass_k3_s1, pass_k3_s2).passed

    harm_k3 = evaluate_multi_calendar_guardrail(
        "2025-26", {n: [-1.0, -2.0] * 19 for n in ("early_wildcard", "mid_wildcard", "late_wildcard")}
    )
    assert not evaluate_layer2_stage2(s1_p, s2_p, harm_k3, pass_k3_s2).passed


def test_minutes_runner_rejects_sealed_season_before_preparing_arms(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    topic = Path(__file__).resolve().parents[1] / "docs/research/internal-minutes-baseline"
    monkeypatch.syspath_prepend(str(topic))
    runner = import_module("track_a_v2_runner")

    def prepare_arm(*args: object, **kwargs: object) -> dict[str, object]:
        pytest.fail("Historical input preparation must wait for season authorization")

    with pytest.raises(ValueError, match="2026-27.*prohibits dev access"):
        runner.execute_minutes_runner(
            seasons=["2025-26", "2026-27"], arms=["candidate"], baseline_arm="baseline",
            eval_mode="rolling", use_avail_history=False, stage1_only=True,
            cache_root=tmp_path, model_version_prefix="test", prepare_arm_fn=prepare_arm,
        )


def test_filter_reservation_requires_current_paired_development_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    topic = Path(__file__).resolve().parents[1] / "docs/research/candidate-ideation"
    monkeypatch.syspath_prepend(str(topic))
    runner = import_module("run_s2_filter")
    rolling_only = {"model": "candidate", "delta_net": 100, "projection_guards_ok": True, "segment_guards_ok": True}
    with pytest.raises(ValueError, match="requires paired S-1"):
        runner.select_development_finalist([rolling_only])

    paired = {
        **rolling_only, "s1_dev_gate_status": "finalist_eligible", "delta_blend50": 10,
        "delta_realized_paired": 0, "paired_nonzero_gws_blend50": 6,
        "paired_p_sup_blend50": 0.10, "paired_projection_guards_ok": True,
    }
    with pytest.raises(ValueError, match="requires a passing S-1 K=3"):
        runner.select_development_finalist([paired])
    with pytest.raises(ValueError, match="Invalid ADR 0074 S-1 Dev gate"):
        runner.select_development_finalist([{**paired, "delta_blend50": 9, "guardrail_passed": True}])
    assert runner.select_development_finalist([{**paired, "guardrail_passed": True}])["model"] == "candidate"
    assert runner.select_development_finalist([
        {**paired, "model": "leader", "delta_blend50": 20, "guardrail_passed": False},
        {**paired, "guardrail_passed": True},
    ])["model"] == "candidate"


def test_historical_filter_reservation_is_idempotent_and_preserves_first_payload(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    topic = Path(__file__).resolve().parents[1] / "docs/research/candidate-ideation"
    monkeypatch.syspath_prepend(str(topic))
    runner = import_module("run_s2_filter")
    reservation = tmp_path / "attempt.json"
    first = {"candidate": "chosen", "season": "2024-25"}

    runner._reserve_json(reservation, first)
    runner._reserve_json(reservation, {"season": "2024-25", "candidate": "chosen"})
    with pytest.raises(ValueError, match="Incompatible S-2 look already reserved"):
        runner._reserve_json(reservation, {**first, "candidate": "different"})

    assert json.loads(reservation.read_bytes()) == first
    assert list(tmp_path.iterdir()) == [reservation]


def test_historical_run_locks_reject_concurrent_process_and_allow_resume(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    repo = Path(__file__).resolve().parents[1]
    topic = repo / "docs/research/candidate-ideation"
    monkeypatch.syspath_prepend(str(topic))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(repo), str(topic))))
    runner = import_module("run_s2_filter")
    paths = [tmp_path / name for name in (".arm.lock", ".lock")]
    contender = [sys.executable, "-c", """
from pathlib import Path
import sys
from run_s2_filter import historical_run_lock

for lock_path in sys.argv[1:]:
    try:
        with historical_run_lock(Path(lock_path)):
            print("acquired")
    except OSError:
        print("busy")
""", *map(str, paths)]

    with ExitStack() as owners:
        for path in paths:
            if os.name == "nt":
                owners.enter_context(runner.historical_run_lock(path))
            else:
                import fcntl

                legacy_handle = owners.enter_context(path.open("a"))
                fcntl.flock(legacy_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        blocked = subprocess.run(contender, capture_output=True, text=True, check=True, timeout=60)

    resumed = subprocess.run(contender, capture_output=True, text=True, check=True, timeout=60)
    assert blocked.stdout.splitlines() == ["busy", "busy"]
    assert resumed.stdout.splitlines() == ["acquired", "acquired"]
    assert all(path.is_file() for path in paths)


def test_guardrail_rejects_relabeling_one_replay_as_three_calendars(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    topic = Path(__file__).resolve().parents[1] / "docs/research/candidate-ideation"
    monkeypatch.syspath_prepend(str(topic))
    runner = import_module("compare_historical_replays")
    season = "2025-26"
    calendars = get_guardrail_calendars(season)
    chips = dict(calendars["early_wildcard"])
    fixture = tmp_path / "guardrail.json"
    fixture.write_text(json.dumps({name: {"champion_dir": "champion", "candidate_dir": "candidate"} for name in calendars}))
    scores = {
        model: pd.DataFrame([dict(model=model, anchor_id="anchor", protocol_hash="protocol",
                                  model_version_hash=f"version-{model}", source_sha256=f"source-{model}")])
        for model in ("champion", "candidate")
    }
    trajectory = SimpleNamespace(records=[
        SimpleNamespace(deadline=gw, decision=SimpleNamespace(chip=chips.get(gw)), outcomes=(), pre_state="same", net_points=0)
        for gw in range(1, 39)
    ])

    def load_verified_run(path: Path, *args: object) -> tuple[str, pd.DataFrame, SimpleNamespace, list[object]]:
        return path.name, scores[path.name], trajectory, []

    monkeypatch.setattr(runner, "_load_run", load_verified_run)
    with pytest.raises(ValueError, match="declared calendar and model provenance: mid_wildcard"):
        runner._load_guardrail(
            fixture, season, set(), {}, scores["champion"], {"candidate": scores["candidate"]},
            dict.fromkeys(range(1, 39), ()),
        )


def test_research_runners_cli_help_and_imports_clean() -> None:
    repo = Path(__file__).resolve().parents[1]
    runners = (
        repo / "docs/research/candidate-ideation/run_s1_replay.py",
        repo / "docs/research/candidate-ideation/run_s2_filter.py",
        repo / "docs/research/candidate-ideation/run_s2_incumbent_diagnostic.py",
        repo / "docs/research/candidate-ideation/compare_historical_replays.py",
        repo / "docs/research/candidate-ideation/audit_historical_prefix.py",
        repo / "docs/research/internal-minutes-baseline/track_a_v2_runner.py",
        repo / "docs/research/internal-minutes-baseline/track_b_v2_runner.py",
    )
    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo}{os.pathsep}{existing_pp}" if existing_pp else str(repo)
    for script in runners:
        proc = subprocess.run(
            [sys.executable, str(script), "--help"],
            cwd=repo,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{script.name} --help failed: {proc.stderr}"


def test_track_a_compute_stage1_points_mse_guard(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    topic = Path(__file__).resolve().parents[1] / "docs/research/internal-minutes-baseline"
    monkeypatch.syspath_prepend(str(topic))
    runner = import_module("track_a_v2_runner")
    monkeypatch.setattr(runner, "ROOT", tmp_path)

    proc = tmp_path / "data/archive/2025-26/processed"
    proc.mkdir(parents=True)
    pd.DataFrame(
        [{"gameweek_id": gw, "home_club_id": 1, "away_club_id": 2} for gw in range(1, 39)]
    ).to_parquet(proc / "fixtures.parquet", index=False)
    pd.DataFrame(
        [
            {"player_id": pid, "gameweek_id": gw, "total_points": float(pid + (gw % 3))}
            for gw in range(1, 39)
            for pid in (10, 20)
        ]
    ).to_parquet(proc / "player_performances.parquet", index=False)

    cache_root = tmp_path / "cache"
    for arm, offset in (("base", 1.0), ("cand", 1.01)):
        arm_dir = cache_root / "2025-26" / f"wide_{arm}"
        arm_dir.mkdir(parents=True)
        for gw in range(1, 39):
            pd.DataFrame([
                {"player_id": 10, "club_id": 1, f"{gw}_Pts": 10.0 + (gw % 3) + offset},
                {"player_id": 20, "club_id": 2, f"{gw}_Pts": 20.0 + (gw % 3) + offset},
            ]).to_parquet(arm_dir / f"gw{gw:02d}.parquet", index=False)

    guard = runner.compute_stage1_points_mse_guard("2025-26", "cand", "base", cache_root=cache_root)
    assert guard.metric_name == "points_mse"
    assert guard.sample_size == 38
    assert guard.status == "PASS"
    assert guard.passed is True
