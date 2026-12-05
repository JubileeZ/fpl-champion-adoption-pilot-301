"""Historical S-1/S-2 qualification gates, K=3 guardrail, and tiered guards (ADR 0074).

Consumes read-only contracts from ``backtesting.promotion_evidence``,
``backtesting.projection_guards``, and ``backtesting.evidence_statistics`` without
modifying any hashed ``EVALUATOR_REVISION_PATHS`` file.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
import math
from typing import Literal

from backtesting.evidence_statistics import (
    KendallPwHacResult,
    run_kendall_pw_hac_test,
)
from backtesting.paired_decision_eval import (
    PairedCommonStateReport,
    assert_historical_eval_season,
)
from backtesting.projection_guards import GuardOutput
from backtesting.promotion_evidence import (
    GUARD_SEMANTICS,
    PodiumFreezeResult,
)
from backtesting.season_rules import Chip, get_rules, validate_chip_calendar
from models.selection import ModelSelection

S1_MPES_BLEND50_THRESHOLD: float = 10.0
S1_MIN_NONZERO_GWS: int = 6
S1_MAX_P_SUPERIORITY: float = 0.10
S2_NON_INFERIORITY_T_THRESHOLD: float = -1.50

PODIUM_S1_WEIGHT: Decimal = Decimal("0.3")
PODIUM_S2_WEIGHT: Decimal = Decimal("0.7")

HARD_CORE_GUARD_NAMES: frozenset[str] = frozenset(
    {
        "points_mse",
        "minutes_mae",
        "minutes_points_mse",
        "goals_points_mse",
        "assists_points_mse",
        "clean_sheet_points_mse",
        "conceded_points_mse",
        "saves_points_mse",
        "bonus_points_mse",
        "defcon_points_mse",
    }
)
MICRO_EVENT_TAIL_GUARD_NAMES: frozenset[str] = frozenset(
    {
        "yellow_cards_points_mse",
        "red_cards_points_mse",
        "penalties_saved_points_mse",
        "penalties_missed_points_mse",
        "own_goals_points_mse",
    }
)
assert HARD_CORE_GUARD_NAMES | MICRO_EVENT_TAIL_GUARD_NAMES == frozenset(GUARD_SEMANTICS)
assert HARD_CORE_GUARD_NAMES.isdisjoint(MICRO_EVENT_TAIL_GUARD_NAMES)

PREDECLARED_GUARDRAIL_CALENDARS_TWO_CHIP_SETS: dict[str, tuple[tuple[int, Chip], ...]] = {
    "early_wildcard": (
        (2, "triple_captain"),
        (5, "wildcard"),
        (8, "bench_boost"),
        (12, "free_hit"),
        (21, "triple_captain"),
        (24, "wildcard"),
        (28, "free_hit"),
        (30, "bench_boost"),
    ),
    "mid_wildcard": (
        (3, "triple_captain"),
        (9, "wildcard"),
        (13, "bench_boost"),
        (17, "free_hit"),
        (23, "wildcard"),
        (26, "bench_boost"),
        (31, "triple_captain"),
        (34, "free_hit"),
    ),
    "late_wildcard": (
        (4, "triple_captain"),
        (10, "free_hit"),
        (14, "wildcard"),
        (18, "bench_boost"),
        (25, "triple_captain"),
        (29, "free_hit"),
        (33, "wildcard"),
        (37, "bench_boost"),
    ),
}

PREDECLARED_GUARDRAIL_CALENDARS_ONE_CHIP_SET: dict[str, tuple[tuple[int, Chip], ...]] = {
    "early_wildcard": (
        (5, "wildcard"),
        (12, "triple_captain"),
        (24, "wildcard"),
        (28, "free_hit"),
        (31, "bench_boost"),
    ),
    "mid_wildcard": (
        (9, "wildcard"),
        (17, "free_hit"),
        (29, "wildcard"),
        (32, "bench_boost"),
        (35, "triple_captain"),
    ),
    "late_wildcard": (
        (14, "wildcard"),
        (18, "bench_boost"),
        (25, "triple_captain"),
        (33, "wildcard"),
        (37, "free_hit"),
    ),
}


@dataclass(frozen=True)
class TieredProjectionGuardAssessment:
    """Two-tier ADR 0074 §5 projection guard assessment (10/9 Hard Core + 5 Tail)."""

    season: str
    passed: bool
    hard_core_passed: bool
    micro_event_tail_passed: bool
    hard_core_statuses: dict[str, str]
    micro_event_tail_statuses: dict[str, str]
    blocking_reasons: tuple[str, ...]
    diagnostic_notes: tuple[str, ...]
    points_mse_ci_upper: float | None = None


@dataclass(frozen=True)
class MultiCalendarGuardrailResult:
    """Data-driven K=3 non-GW4-WC rolling guardrail verdict (ADR 0074 §4)."""

    season: str
    calendar_names: tuple[str, ...]
    passed: bool
    mean_season_delta: float
    mean_gw_delta: float
    se_season_hac: float
    sigma_eff: float
    hac_result: KendallPwHacResult
    full_season_triggered: bool
    segment_means: dict[str, float]
    segment_thresholds: dict[str, float]
    segment_triggered: dict[str, bool]
    calendar_net_deltas: dict[str, float]
    reasons: tuple[str, ...]


S1DevDisposition = Literal["finalist_eligible", "bundle_pool_eligible", "reject"]


@dataclass(frozen=True)
class S1DevGateResult:
    """Layer 1 S-1 Dev qualification verdict and constituent check flags."""

    status: S1DevDisposition
    sum_delta_blend50: float
    sum_delta_realized: float
    nonzero_delta_gws_blend50: int
    p_value_superiority_blend50: float
    guards_passed: bool
    meets_mpes: bool
    meets_support: bool
    meets_significance: bool
    meets_realized_noninferiority: bool
    reasons: tuple[str, ...]


S2QualificationPath = Literal["superiority", "non_inferiority_fidelity", "none"]


@dataclass(frozen=True)
class S2FilterGateResult:
    """Layer 1 single-look untuned S-2 Filter qualification verdict (ADR 0074 / ADR 0076)."""

    passed: bool
    sum_delta_blend50: float
    sum_delta_realized: float
    guards_passed: bool
    reasons: tuple[str, ...]
    qualification_path: S2QualificationPath = "none"
    t_stat_blend50: float = 0.0
    t_stat_realized: float = 0.0
    points_mse_strictly_improved: bool = False
    harm_breached: bool = False


@dataclass(frozen=True)
class PairedPodiumCandidate:
    """Historical S-1 + S-2 candidate evidence for ADR 0074 podium ranking."""

    candidate_name: str
    champion_name: str
    s1_paired: PairedCommonStateReport
    s2_paired: PairedCommonStateReport
    s1_guards: TieredProjectionGuardAssessment
    s2_guards: TieredProjectionGuardAssessment
    s1_guardrail: MultiCalendarGuardrailResult
    s2_guardrail: MultiCalendarGuardrailResult


@dataclass(frozen=True)
class Layer2Stage1Metrics:
    """Stage 1 xMins and proper scoring metrics for Layer 2 (ADR 0074 §3)."""

    t0_active_mae: float
    t05_active_mae: float
    t0_brier: float
    t0_xp_rmse: float
    t0_false_start_pct: float
    t05_false_start_pct: float
    t0_xp_mae: float | None = None  # Diagnostic-only per ADR 0074 §3


@dataclass(frozen=True)
class Layer2Stage1Result:
    """Layer 2 Stage 1 qualification verdict."""

    passed: bool
    checks: dict[str, bool]
    diagnostic_t0_xp_mae_delta: float | None
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class Layer2Stage2Result:
    """Layer 2 Stage 2 unified decoupled MILP & K=3 guardrail verdict."""

    passed: bool
    s1_blend50_delta: float
    s1_realized_delta: float
    s2_blend50_delta: float
    s2_realized_delta: float
    s1_guardrail_passed: bool
    s2_guardrail_passed: bool
    reasons: tuple[str, ...]


def _validate_finite(value: float, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"Boolean is invalid for {label}")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"Non-finite value for {label}: {value!r}")
    return num


def guard_applicability_for_season(season: str) -> dict[str, Literal["required", "inapplicable_season"]]:
    """Return rule-driven projection guard applicability using ``get_rules(season)``."""
    rules = get_rules(season)
    return {
        name: (
            "inapplicable_season"
            if name == "defcon_points_mse" and not rules.defensive_contributions
            else "required"
        )
        for name in GUARD_SEMANTICS
    }


def evaluate_tiered_projection_guards(
    season: str,
    guards: Sequence[GuardOutput],
) -> TieredProjectionGuardAssessment:
    """Apply ADR 0074 §5 10/9 Hard Core + 5 Micro-Event Tail projection guard tiers."""
    applicability = guard_applicability_for_season(season)
    by_name: dict[str, GuardOutput] = {}
    for guard in guards:
        if guard.metric_name in by_name:
            raise ValueError(f"Duplicate GuardOutput for metric {guard.metric_name!r}")
        by_name[guard.metric_name] = guard

    hard_statuses: dict[str, str] = {}
    tail_statuses: dict[str, str] = {}
    hard_blocking: list[str] = []
    tail_blocking: list[str] = []
    diagnostics: list[str] = []

    for name in sorted(HARD_CORE_GUARD_NAMES):
        if applicability[name] == "inapplicable_season":
            hard_statuses[name] = "inapplicable_season"
            diagnostics.append(f"{name}: inapplicable_season (rules={season})")
            continue
        guard = by_name.get(name)
        if guard is None:
            hard_statuses[name] = "MISSING"
            hard_blocking.append(f"hard_core:{name}=MISSING")
            continue
        hard_statuses[name] = guard.status
        if guard.status != "PASS" or not guard.passed:
            hard_blocking.append(f"hard_core:{name}={guard.status}")

    for name in sorted(MICRO_EVENT_TAIL_GUARD_NAMES):
        guard = by_name.get(name)
        if guard is None:
            tail_statuses[name] = "MISSING"
            tail_blocking.append(f"tail:{name}=MISSING")
            continue
        tail_statuses[name] = guard.status
        if guard.status == "INCONCLUSIVE":
            diagnostics.append(f"{name}: INCONCLUSIVE (non-blocking tail diagnostic)")
        elif guard.status != "PASS" or not guard.passed:
            tail_blocking.append(f"tail:{name}={guard.status}")

    points_mse_guard = by_name.get("points_mse")
    points_mse_ci_upper = (
        float(points_mse_guard.ci_upper)
        if (
            points_mse_guard is not None
            and points_mse_guard.status == "PASS"
            and points_mse_guard.passed
            and points_mse_guard.ci_upper is not None
            and math.isfinite(float(points_mse_guard.ci_upper))
        )
        else None
    )

    blocking = (*hard_blocking, *tail_blocking)
    return TieredProjectionGuardAssessment(
        season=season,
        passed=not blocking,
        hard_core_passed=not hard_blocking,
        micro_event_tail_passed=not tail_blocking,
        hard_core_statuses=hard_statuses,
        micro_event_tail_statuses=tail_statuses,
        blocking_reasons=blocking,
        diagnostic_notes=tuple(diagnostics),
        points_mse_ci_upper=points_mse_ci_upper,
    )


def get_guardrail_calendars(season: str) -> dict[str, tuple[tuple[int, Chip], ...]]:
    """Return and validate the K=3 predeclared non-GW4-WC calendars for ``season`` rules."""
    rules = get_rules(season)
    raw = (
        PREDECLARED_GUARDRAIL_CALENDARS_TWO_CHIP_SETS
        if rules.two_chip_sets
        else PREDECLARED_GUARDRAIL_CALENDARS_ONE_CHIP_SET
    )
    validated: dict[str, tuple[tuple[int, Chip], ...]] = {}
    for name, cal in raw.items():
        if any(gw == 4 and chip == "wildcard" for gw, chip in cal):
            raise ValueError(f"Guardrail calendar {name!r} violates non-GW4-WC rule")
        validate_chip_calendar(rules, cal)
        validated[name] = cal
    return validated


def evaluate_multi_calendar_guardrail(
    season: str,
    calendar_weekly_deltas: Mapping[str, Sequence[float]],
    *,
    full_season_t_threshold: float = -1.50,
    cold_start_z: float = -2.5,
    early_mid_z: float = -2.0,
    late_z: float = -2.0,
) -> MultiCalendarGuardrailResult:
    """Evaluate ADR 0074 §4 data-driven K=3 multi-calendar Realized net delta guardrail."""
    assert_historical_eval_season(season)
    expected_calendars = get_guardrail_calendars(season)
    if set(calendar_weekly_deltas) != set(expected_calendars):
        raise ValueError(
            f"Multi-calendar guardrail requires exact keys {sorted(expected_calendars)}, "
            f"got {sorted(calendar_weekly_deltas)}"
        )

    ordered_names = tuple(expected_calendars)
    series_len = 38
    matrix: list[list[float]] = []
    cal_totals: dict[str, float] = {}
    for name in ordered_names:
        raw_seq = calendar_weekly_deltas[name]
        if len(raw_seq) != series_len:
            raise ValueError(f"Calendar {name!r} must have {series_len} weekly deltas, got {len(raw_seq)}")
        vals = [_validate_finite(v, f"{name}[{idx}]") for idx, v in enumerate(raw_seq)]
        matrix.append(vals)
        cal_totals[name] = float(sum(vals))

    d_bar = [float(sum(matrix[k][gw_idx] for k in range(len(ordered_names))) / len(ordered_names)) for gw_idx in range(series_len)]
    hac = run_kendall_pw_hac_test(d_bar)
    se_season = float(series_len) * hac.standard_error
    sigma_eff = math.sqrt(float(series_len)) * hac.standard_error
    mean_gw = float(sum(d_bar) / float(series_len))
    mean_season = float(sum(d_bar))

    seg_slices = {
        "cold_start": d_bar[0:4],
        "early_mid": d_bar[4:19],
        "late": d_bar[19:38],
    }
    seg_z = {
        "cold_start": cold_start_z,
        "early_mid": early_mid_z,
        "late": late_z,
    }
    seg_means = {seg: float(sum(vals) / float(len(vals))) for seg, vals in seg_slices.items()}
    seg_thresholds = {
        seg: float(seg_z[seg] * sigma_eff / math.sqrt(float(len(vals))))
        for seg, vals in seg_slices.items()
    }

    reasons: list[str] = []
    if se_season == 0.0:
        full_triggered = False
        seg_triggered = dict.fromkeys(seg_slices, False)
    else:
        full_triggered = hac.t_statistic < full_season_t_threshold
        if full_triggered:
            reasons.append(f"full_season: hac_t={hac.t_statistic:.4f} < {full_season_t_threshold:.4f}")
        seg_triggered = {}
        for seg, seg_mean in seg_means.items():
            thresh = seg_thresholds[seg]
            hit = seg_mean < thresh
            seg_triggered[seg] = hit
            if hit:
                reasons.append(f"{seg}: mean={seg_mean:.4f} < threshold={thresh:.4f}")

    return MultiCalendarGuardrailResult(
        season=season,
        calendar_names=ordered_names,
        passed=not (full_triggered or any(seg_triggered.values())),
        mean_season_delta=mean_season,
        mean_gw_delta=mean_gw,
        se_season_hac=se_season,
        sigma_eff=sigma_eff,
        hac_result=hac,
        full_season_triggered=full_triggered,
        segment_means=seg_means,
        segment_thresholds=seg_thresholds,
        segment_triggered=seg_triggered,
        calendar_net_deltas=cal_totals,
        reasons=tuple(reasons),
    )


def evaluate_s1_dev_gate(
    paired: PairedCommonStateReport,
    guards: TieredProjectionGuardAssessment,
    *,
    mpes_threshold: float = S1_MPES_BLEND50_THRESHOLD,
    min_nonzero_gws: int = S1_MIN_NONZERO_GWS,
    max_p_sup: float = S1_MAX_P_SUPERIORITY,
) -> S1DevGateResult:
    """Classify S-1 Dev candidate into finalist_eligible, bundle_pool_eligible, or reject."""
    assert_historical_eval_season(paired.season, purpose="dev")
    if guards.season != paired.season:
        raise ValueError(f"Guard season {guards.season} != paired season {paired.season}")

    meets_mpes = paired.sum_delta_blend50 >= mpes_threshold
    meets_support = paired.nonzero_delta_gws_blend50 >= min_nonzero_gws
    meets_sig = paired.hac_blend50.p_value_superiority <= max_p_sup
    meets_real = paired.sum_delta_realized >= 0.0

    reasons: list[str] = []
    if not guards.passed:
        reasons.extend(guards.blocking_reasons)
    if not meets_real:
        reasons.append(f"realized sum_delta={paired.sum_delta_realized:.3f} < 0.0")
    if not meets_mpes:
        reasons.append(f"blend50 sum_delta={paired.sum_delta_blend50:.3f} < MPES={mpes_threshold:.1f}")
    if not meets_support:
        reasons.append(f"nonzero_gws_blend50={paired.nonzero_delta_gws_blend50} < {min_nonzero_gws}")
    if not meets_sig:
        reasons.append(f"p_sup_blend50={paired.hac_blend50.p_value_superiority:.4f} > {max_p_sup:.2f}")

    if guards.passed and meets_real and meets_mpes and meets_support and meets_sig:
        status: S1DevDisposition = "finalist_eligible"
    elif guards.passed and meets_real and 0.0 < paired.sum_delta_blend50 < mpes_threshold:
        status = "bundle_pool_eligible"
    else:
        status = "reject"

    return S1DevGateResult(
        status=status,
        sum_delta_blend50=paired.sum_delta_blend50,
        sum_delta_realized=paired.sum_delta_realized,
        nonzero_delta_gws_blend50=paired.nonzero_delta_gws_blend50,
        p_value_superiority_blend50=paired.hac_blend50.p_value_superiority,
        guards_passed=guards.passed,
        meets_mpes=meets_mpes,
        meets_support=meets_support,
        meets_significance=meets_sig,
        meets_realized_noninferiority=meets_real,
        reasons=tuple(reasons),
    )


def _is_non_inferior(sum_delta: float, standard_error: float, t_statistic: float, t_threshold: float) -> bool:
    if standard_error == 0.0:
        return sum_delta >= 0.0
    return t_statistic >= t_threshold


def evaluate_s2_filter_gate(
    paired: PairedCommonStateReport,
    guards: TieredProjectionGuardAssessment,
    *,
    t_threshold: float = S2_NON_INFERIORITY_T_THRESHOLD,
) -> S2FilterGateResult:
    """Evaluate single-look untuned S-2 Filter qualification (ADR 0074 §3 / ADR 0076)."""
    assert_historical_eval_season(paired.season, purpose="historical_filter")
    if guards.season != paired.season:
        raise ValueError(f"Guard season {guards.season} != paired season {paired.season}")

    path1_superiority = paired.sum_delta_blend50 > 0.0 and paired.sum_delta_realized >= 0.0
    blend_ni = _is_non_inferior(
        paired.sum_delta_blend50,
        paired.hac_blend50.standard_error,
        paired.hac_blend50.t_statistic,
        t_threshold,
    )
    realized_ni = _is_non_inferior(
        paired.sum_delta_realized,
        paired.hac_realized.standard_error,
        paired.hac_realized.t_statistic,
        t_threshold,
    )
    points_mse_improved = (
        guards.points_mse_ci_upper is not None and guards.points_mse_ci_upper < 0.0
    )
    path2_fidelity = blend_ni and realized_ni and points_mse_improved
    guard_fail = any(
        status == "FAIL"
        for status in (*guards.hard_core_statuses.values(), *guards.micro_event_tail_statuses.values())
    )
    harm_breached = (not blend_ni) or (not realized_ni) or guard_fail

    reasons: list[str] = []
    if not guards.passed:
        reasons.extend(guards.blocking_reasons)
    if not (path1_superiority or path2_fidelity):
        if paired.sum_delta_blend50 <= 0.0:
            reasons.append(f"blend50 sum_delta={paired.sum_delta_blend50:.3f} <= 0.0")
        if paired.sum_delta_realized < 0.0:
            reasons.append(f"realized sum_delta={paired.sum_delta_realized:.3f} < 0.0")
        if not blend_ni:
            reasons.append(
                f"blend50 non-inferiority failed (t={paired.hac_blend50.t_statistic:.3f}, se={paired.hac_blend50.standard_error:.3f})"
            )
        if not realized_ni:
            reasons.append(
                f"realized non-inferiority failed (t={paired.hac_realized.t_statistic:.3f}, se={paired.hac_realized.standard_error:.3f})"
            )
        if not points_mse_improved:
            reasons.append(f"points_mse 95% ci_upper={guards.points_mse_ci_upper!r} not < 0.0")

    qualification_path: S2QualificationPath = "none"
    if guards.passed:
        if path1_superiority:
            qualification_path = "superiority"
        elif path2_fidelity:
            qualification_path = "non_inferiority_fidelity"

    return S2FilterGateResult(
        passed=(guards.passed and (path1_superiority or path2_fidelity)),
        sum_delta_blend50=paired.sum_delta_blend50,
        sum_delta_realized=paired.sum_delta_realized,
        guards_passed=guards.passed,
        reasons=tuple(reasons),
        qualification_path=qualification_path,
        t_stat_blend50=paired.hac_blend50.t_statistic,
        t_stat_realized=paired.hac_realized.t_statistic,
        points_mse_strictly_improved=points_mse_improved,
        harm_breached=harm_breached,
    )


def _podium_decimal(s1_blend50: float, s2_blend50: float) -> Decimal:
    return (
        PODIUM_S1_WEIGHT * Decimal(str(_validate_finite(s1_blend50, "delta_s1_blend50")))
        + PODIUM_S2_WEIGHT * Decimal(str(_validate_finite(s2_blend50, "delta_s2_blend50")))
    )


def rank_historical_podium(
    candidates: Sequence[PairedPodiumCandidate],
    *,
    current_selection: ModelSelection,
    active_season: str,
    seal_slate: bool = False,
    max_finalists: int = 1,
    protocol_hash: str | None = None,
    certification_digest: str | None = None,
) -> PodiumFreezeResult:
    """Rank ADR 0074 S-1+S-2 qualified finalists by ``0.3*S1_blend50 + 0.7*S2_blend50``."""
    if current_selection.podium_sealed and current_selection.podium_frozen_season == active_season:
        raise ValueError(
            f"Podium slate is sealed for active validation season {active_season}; "
            "M<=2 cap prohibits mid-season finalist additions or displacement"
        )
    if isinstance(max_finalists, bool) or not isinstance(max_finalists, int) or max_finalists not in (1, 2):
        raise ValueError(f"max_finalists must be 1 or 2, got {max_finalists!r}")

    qualified: list[PairedPodiumCandidate] = []
    rejected: list[str] = []
    for cand in candidates:
        if (
            cand.champion_name != current_selection.champion
            or cand.candidate_name == current_selection.champion
            or cand.s1_paired.candidate_name != cand.candidate_name
            or cand.s2_paired.candidate_name != cand.candidate_name
            or cand.s1_paired.champion_name != cand.champion_name
            or cand.s2_paired.champion_name != cand.champion_name
        ):
            rejected.append(cand.candidate_name)
            continue
        s1_gate = evaluate_s1_dev_gate(cand.s1_paired, cand.s1_guards)
        s2_gate = evaluate_s2_filter_gate(cand.s2_paired, cand.s2_guards)
        if (
            cand.s1_guardrail.season != cand.s1_paired.season
            or cand.s2_guardrail.season != cand.s2_paired.season
        ):
            raise ValueError("Guardrail season must match paired report season")
        ok = (
            s1_gate.status == "finalist_eligible"
            and s2_gate.passed
            and cand.s1_guardrail.passed
            and cand.s2_guardrail.passed
        )
        if ok:
            qualified.append(cand)
        else:
            rejected.append(cand.candidate_name)

    ranked = sorted(
        qualified,
        key=lambda c: (
            -_podium_decimal(c.s1_paired.sum_delta_blend50, c.s2_paired.sum_delta_blend50),
            -Decimal(str(_validate_finite(c.s2_paired.sum_delta_realized, "delta_s2_realized"))),
            c.candidate_name,
        ),
    )
    selected = ranked[:max_finalists]
    displaced = tuple(c.candidate_name for c in ranked[max_finalists:])
    podium = tuple(c.candidate_name for c in selected)
    provisional_active = podium[0] if podium else None
    backup = podium[1] if len(podium) > 1 else None
    updated = ModelSelection(
        champion=current_selection.champion,
        candidates=podium,
        promotion_status=current_selection.promotion_status,
        schema_version=current_selection.schema_version,
        provisional_active=provisional_active,
        podium_frozen_season=active_season if (seal_slate and podium) else None,
        podium_sealed=bool(seal_slate and podium),
        frozen_protocol_hash=protocol_hash if (seal_slate and podium) else None,
        frozen_certification_digest=certification_digest if (seal_slate and podium) else None,
    )
    return PodiumFreezeResult(
        podium=podium,
        provisional_active=provisional_active,
        backup_finalist=backup,
        displaced_candidates=displaced,
        rejected_candidates=tuple(rejected),
        updated_selection=updated,
    )


def evaluate_layer2_stage1(
    candidate: Layer2Stage1Metrics,
    baseline: Layer2Stage1Metrics,
    *,
    t0_false_start_slack_pp: float = 0.25,
    t0_xp_rmse_guard: GuardOutput | None = None,
) -> Layer2Stage1Result:
    """Evaluate ADR 0074 §3 Layer 2 Stage 1 gate (amending ADR 0073 §2; t0_xp_mae diagnostic-only)."""
    if t0_xp_rmse_guard is not None:
        xp_rmse_ok = t0_xp_rmse_guard.status == "PASS" and bool(t0_xp_rmse_guard.passed)
    else:
        xp_rmse_ok = candidate.t0_xp_rmse <= baseline.t0_xp_rmse + 1e-12

    checks = {
        "t0_active_mae_improved": candidate.t0_active_mae < baseline.t0_active_mae,
        "t05_active_mae_improved": candidate.t05_active_mae < baseline.t05_active_mae,
        "t0_brier_non_degraded": candidate.t0_brier <= baseline.t0_brier + 1e-12,
        "t0_xp_rmse_non_inferior": xp_rmse_ok,
        "t0_false_start_pct_bounded": (
            candidate.t0_false_start_pct <= baseline.t0_false_start_pct + t0_false_start_slack_pp + 1e-12
        ),
        "t05_false_start_pct_non_degraded": candidate.t05_false_start_pct <= baseline.t05_false_start_pct + 1e-12,
    }
    reasons = tuple(
        f"{name}=False"
        for name, ok in checks.items()
        if not ok
    )
    diag_mae_delta = (
        float(candidate.t0_xp_mae - baseline.t0_xp_mae)
        if candidate.t0_xp_mae is not None and baseline.t0_xp_mae is not None
        else None
    )
    return Layer2Stage1Result(
        passed=all(checks.values()),
        checks=checks,
        diagnostic_t0_xp_mae_delta=diag_mae_delta,
        reasons=reasons,
    )


def evaluate_layer2_stage2(
    s1_paired: PairedCommonStateReport,
    s2_paired: PairedCommonStateReport,
    s1_guardrail: MultiCalendarGuardrailResult,
    s2_guardrail: MultiCalendarGuardrailResult,
    *,
    s1_guards: TieredProjectionGuardAssessment | None = None,
    s2_guards: TieredProjectionGuardAssessment | None = None,
) -> Layer2Stage2Result:
    """Evaluate ADR 0074 §3 Layer 2 Stage 2 dual-season paired + K=3 guardrail gate."""
    assert_historical_eval_season(s1_paired.season, purpose="dev")
    assert_historical_eval_season(s2_paired.season, purpose="historical_filter")
    if s1_guardrail.season != s1_paired.season or s2_guardrail.season != s2_paired.season:
        raise ValueError("Guardrail seasons must match S-1/S-2 paired reports")

    reasons: list[str] = []
    if s1_paired.sum_delta_blend50 <= 0.0:
        reasons.append(f"s1_blend50={s1_paired.sum_delta_blend50:.3f} <= 0.0")
    if s1_paired.sum_delta_realized < 0.0:
        reasons.append(f"s1_realized={s1_paired.sum_delta_realized:.3f} < 0.0")
    if s2_paired.sum_delta_blend50 <= 0.0:
        reasons.append(f"s2_blend50={s2_paired.sum_delta_blend50:.3f} <= 0.0")
    if s2_paired.sum_delta_realized < 0.0:
        reasons.append(f"s2_realized={s2_paired.sum_delta_realized:.3f} < 0.0")
    if not s1_guardrail.passed:
        reasons.extend(f"s1_guardrail:{r}" for r in s1_guardrail.reasons)
    if not s2_guardrail.passed:
        reasons.extend(f"s2_guardrail:{r}" for r in s2_guardrail.reasons)
    if s1_guards is not None and not s1_guards.passed:
        reasons.extend(f"s1_guards:{r}" for r in s1_guards.blocking_reasons)
    if s2_guards is not None and not s2_guards.passed:
        reasons.extend(f"s2_guards:{r}" for r in s2_guards.blocking_reasons)

    return Layer2Stage2Result(
        passed=not reasons,
        s1_blend50_delta=s1_paired.sum_delta_blend50,
        s1_realized_delta=s1_paired.sum_delta_realized,
        s2_blend50_delta=s2_paired.sum_delta_blend50,
        s2_realized_delta=s2_paired.sum_delta_realized,
        s1_guardrail_passed=s1_guardrail.passed,
        s2_guardrail_passed=s2_guardrail.passed,
        reasons=tuple(reasons),
    )
