"""Primary historical estimand: 1-GW Common-State Paired Decision Value (ADR 0074).

Evaluates Candidate vs Confirmed Champion from identical verified causal pre-states
using the decoupled Strategic MILP, exact ``replay_state.transition`` transitions,
50/50 Blended (``0.5 * Realized + 0.5 * Process``) primary scoring with mandatory
Realized co-check, and fixed-denominator ``hgw_decayed`` multi-week diagnostic.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path
from typing import Any, Literal, cast

import pandas as pd

from backtesting.evidence_statistics import (
    KendallPwHacResult,
    run_kendall_pw_hac_test,
)
from backtesting.process_points import aggregate_process_points, blended_points
from backtesting.replay_state import (
    Decision,
    Lineup,
    Outcome,
    OutcomeBatch,
    Player,
    ReplayState,
    resolve_lineup_scoring_slots,
    score_lineup,
    state_hash,
    transfer_squad,
    transition,
)
from backtesting.rolling_replay import (
    DEFAULT_CERTIFIED_TIME_LIMIT_SECONDS,
    DEFAULT_HORIZON,
    QualityPolicy,
    ReplayDeadlineRecord,
    ReplayTrajectory,
    SolverCertificate,
    UncertifiedSolveError,
    checkpoint_hash,
    content_hash,
    execute_replay_deadline,
    forecast_content_hash,
    record_from_dict,
    refresh_replay_market,
    replay_evaluation_identity,
    replay_solver_identity,
    solve_lineup_milp,
    validate_solver_certificate_consistency,
    verify_replay_record,
    write_record_atomic,
)
from backtesting.season_rules import (
    Chip,
    get_rules,
    load_season_lifecycle,
    next_free_transfers,
)
from models.scoring_matrix import Position
from solver.parallelism import recommended_backtest_workers

FIXED_HGW_DECAY_BASE: float = 0.85
FIXED_HGW_HORIZON: int = DEFAULT_HORIZON
FIXED_HGW_DENOMINATOR: float = sum(FIXED_HGW_DECAY_BASE**k for k in range(FIXED_HGW_HORIZON))

_POS_MAP: dict[int, Position] = {1: "GK", 2: "D", 3: "M", 4: "F"}

SolveFn = Callable[
    [ReplayState, int, pd.DataFrame, dict[str, Any]],
    tuple[Decision, SolverCertificate],
]


@dataclass(frozen=True)
class DecisionScoreTriple:
    """Realized, Process, and 50/50 Blended net FPL point triplet."""

    realized: float
    process: float
    blend50: float

    def __sub__(self, other: "DecisionScoreTriple") -> "DecisionScoreTriple":
        return DecisionScoreTriple(
            realized=float(self.realized - other.realized),
            process=float(self.process - other.process),
            blend50=float(self.blend50 - other.blend50),
        )


@dataclass(frozen=True)
class PairedDeadlineComparison:
    """Single-deadline common-state paired Candidate vs Champion comparison."""

    season: str
    gameweek: int
    pre_state_hash: str
    chip: Chip | None
    candidate_1gw: DecisionScoreTriple
    champion_1gw: DecisionScoreTriple
    delta_1gw: DecisionScoreTriple
    candidate_hgw_decayed: DecisionScoreTriple
    champion_hgw_decayed: DecisionScoreTriple
    delta_hgw_decayed: DecisionScoreTriple
    hgw_steps_included: int
    candidate_transfers_count: int
    champion_transfers_count: int
    transfers_identical: bool
    xi_overlap_count: int
    captain_identical: bool
    candidate_certificate: SolverCertificate
    champion_certificate: SolverCertificate


@dataclass(frozen=True)
class PairedCommonStateReport:
    """Season-level 1-GW Common-State Paired Decision Value report (ADR 0074 §2)."""

    season: str
    purpose: Literal["dev", "historical_filter"]
    candidate_name: str
    champion_name: str
    gameweeks: tuple[int, ...]
    comparisons: tuple[PairedDeadlineComparison, ...]
    sum_delta_realized: float
    sum_delta_process: float
    sum_delta_blend50: float
    sum_delta_hgw_decayed_realized: float
    sum_delta_hgw_decayed_process: float
    sum_delta_hgw_decayed_blend50: float
    nonzero_delta_gws_blend50: int
    nonzero_delta_gws_realized: int
    hac_blend50: KendallPwHacResult
    hac_realized: KendallPwHacResult
    hac_process: KendallPwHacResult
    transfer_agreement_rate: float
    mean_xi_overlap: float
    captain_agreement_rate: float


def assert_historical_eval_season(
    season: str,
    *,
    purpose: Literal["dev", "historical_filter"] | None = None,
    gameweek: int | None = None,
) -> Literal["dev", "historical_filter"]:
    """Enforce season lifecycle firewall; reject ``2026-27`` (active) and ``sealed`` scopes."""
    lifecycle = load_season_lifecycle()
    resolved_purpose: Literal["dev", "historical_filter"]
    if purpose is not None:
        if purpose not in ("dev", "historical_filter"):
            raise ValueError(f"Historical eval purpose must be 'dev' or 'historical_filter', got {purpose!r}")
        resolved_purpose = purpose
    else:
        role = lifecycle.role_of(season)
        if role == "development":
            resolved_purpose = "dev"
        elif role == "historical_filter":
            resolved_purpose = "historical_filter"
        else:
            # Triggers canonical lifecycle access error for active_validation / sealed / prior_seed_only
            lifecycle.assert_access(season, gw=gameweek, purpose="dev", allow_test=False)
            raise ValueError(f"Season {season} ({role}) is excluded from historical evaluation")
    lifecycle.assert_access(season, gw=gameweek, purpose=resolved_purpose, allow_test=False)
    return resolved_purpose


def validate_certified_record(record: ReplayDeadlineRecord, *, expected_max_gap: float = 1e-8) -> None:
    """Enforce certified OPTIMAL threads=1 provenance on a paired/replay record."""
    cert = record.certificate
    validate_solver_certificate_consistency(cert)
    if (
        record.execution_status != "SUCCESS"
        or not cert.feasible
        or cert.quality_mode != "certified"
        or cert.termination_status != "OPTIMAL"
        or cert.threads != 1
        or cert.relative_gap > expected_max_gap
    ):
        raise UncertifiedSolveError(
            f"Deadline GW{record.deadline} failed certified optimality check "
            f"(status={record.execution_status}/{cert.termination_status}, mode={cert.quality_mode}, "
            f"gap={cert.relative_gap}, threads={cert.threads})"
        )


def build_process_and_blend50_maps(
    performances_df: pd.DataFrame,
    players_df: pd.DataFrame,
    outcomes_by_gw: Mapping[int, OutcomeBatch],
    *,
    rules_version: str,
    blend_weight: float = 0.5,
) -> tuple[dict[int, dict[int, float]], dict[int, dict[int, float]]]:
    """Build per-GW player Process Points and 50/50 Blended target lookups."""
    id_col = "id" if "id" in players_df.columns else "player_id"
    pos_map = players_df.set_index(id_col)["position_id"].astype(int).to_dict()
    perfs = performances_df.copy()
    if "position_id" not in perfs.columns:
        perfs["position_id"] = perfs["player_id"].astype(int).map(pos_map)
    non_mgr = perfs[perfs["position_id"].isin((1, 2, 3, 4))].copy()
    proc_agg = aggregate_process_points(non_mgr, rules_version=rules_version)
    real_agg = non_mgr.groupby(["player_id", "gameweek_id"], as_index=False).agg(
        realized=("total_points", "sum"),
    )
    merged = real_agg.merge(proc_agg, on=["player_id", "gameweek_id"], how="inner")
    merged["blend50"] = blended_points(
        merged["realized"].astype(float),
        merged["process_points"].astype(float),
        weight=blend_weight,
    )

    process_by_gw: dict[int, dict[int, float]] = {}
    blend50_by_gw: dict[int, dict[int, float]] = {}
    for gw, batch in outcomes_by_gw.items():
        sub = merged[merged["gameweek_id"] == gw]
        pmap = {int(r["player_id"]): float(r["process_points"]) for _, r in sub.iterrows()}
        bmap = {int(r["player_id"]): float(r["blend50"]) for _, r in sub.iterrows()}
        for pid, out in batch.outcomes:
            if pid not in pmap:
                pmap[pid] = float(out.points)
            if pid not in bmap:
                bmap[pid] = float(out.points)
        process_by_gw[gw] = pmap
        blend50_by_gw[gw] = bmap
    return process_by_gw, blend50_by_gw


def score_lineup_on_values(
    squad: tuple[Player, ...],
    lineup: Lineup,
    outcomes: Mapping[int, Outcome],
    values: Mapping[int, float],
    chip: Chip | None,
    *,
    allow_club_overage: bool = False,
) -> tuple[float, float]:
    """Score lineup against float player values using exact FPL auto-sub & captain rules."""
    out_dict = dict(outcomes)
    scoring, cap_pid, cap_mult = resolve_lineup_scoring_slots(
        squad, lineup, out_dict, chip, allow_club_overage=allow_club_overage
    )
    for player in squad:
        if player.player_id not in values:
            raise ValueError(f"Missing evaluation value for squad player {player.player_id}")
        val = float(values[player.player_id])
        if not math.isfinite(val):
            raise ValueError(f"Non-finite evaluation value for squad player {player.player_id}: {val!r}")

    gross = float(sum(float(values[pid]) for pid in scoring))
    increment = float(values[cap_pid]) * float(cap_mult) if cap_pid is not None else 0.0
    return gross, increment


def score_decision_triple(
    pre_state: ReplayState,
    decision: Decision,
    outcomes_batch: OutcomeBatch,
    process_values: Mapping[int, float],
    blend50_values: Mapping[int, float],
) -> DecisionScoreTriple:
    """Compute Realized, Process, and 50/50 Blended net scores for a single-GW decision."""
    t_res = transition(pre_state, decision, outcomes_batch)
    realized_net = float(t_res.net)

    post_squad, _ = transfer_squad(
        pre_state.squad,
        pre_state.bank,
        decision.transfers,
        allow_pre_transfer_club_overage=pre_state.deadline > 1,
    )
    allow_overage = pre_state.deadline > 1 and not decision.transfers and decision.chip != "free_hit"
    out_map = dict(outcomes_batch.outcomes)
    hit = float(t_res.hit)

    proc_gross, proc_inc = score_lineup_on_values(
        post_squad,
        decision.lineup,
        out_map,
        process_values,
        decision.chip,
        allow_club_overage=allow_overage,
    )
    blend_gross, blend_inc = score_lineup_on_values(
        post_squad,
        decision.lineup,
        out_map,
        blend50_values,
        decision.chip,
        allow_club_overage=allow_overage,
    )
    return DecisionScoreTriple(
        realized=realized_net,
        process=float(proc_gross + proc_inc - hit),
        blend50=float(blend_gross + blend_inc - hit),
    )


def _lineup_from_plan_entry(
    plan: Mapping[str, Any],
    squad: tuple[Player, ...],
    target_xp: dict[int, float],
    *,
    allow_overage: bool,
) -> Lineup:
    raw = plan.get("lineup")
    if isinstance(raw, Mapping):
        return Lineup(
            starters=tuple(int(p) for p in raw["starters"]),
            bench=tuple(int(p) for p in raw["bench"]),
            captain=int(raw["captain"]),
            vice=int(raw["vice"]),
        )
    return solve_lineup_milp(squad, target_xp, allow_club_overage=allow_overage)


def rollout_hgw_decayed_triple(
    record: ReplayDeadlineRecord,
    wide_origin: pd.DataFrame,
    outcomes_by_gw: Mapping[int, OutcomeBatch],
    process_by_gw: Mapping[int, Mapping[int, float]],
    blend50_by_gw: Mapping[int, Mapping[int, float]],
    *,
    season: str,
    decay_base: float = FIXED_HGW_DECAY_BASE,
    fixed_denominator: float = FIXED_HGW_DENOMINATOR,
) -> tuple[DecisionScoreTriple, int]:
    """Compute fixed-denominator ``W_H`` hgw_decayed rollout truncated before any future wildcard."""
    if record.pre_state is None:
        raise ValueError("hgw_decayed rollout requires stored pre_state on ReplayDeadlineRecord")
    if fixed_denominator <= 0.0 or not math.isfinite(fixed_denominator):
        raise ValueError(f"fixed_denominator must be positive finite, got {fixed_denominator!r}")

    rules = get_rules(season)
    plans = record.certificate.strategic_audit.get("plans", ())
    if not plans:
        raise ValueError(f"Missing strategic_audit['plans'] at GW{record.deadline}")

    origin_gw = record.deadline
    wide_idx = wide_origin.set_index("player_id")
    triple_0 = score_decision_triple(
        record.pre_state,
        record.decision,
        outcomes_by_gw[origin_gw],
        process_by_gw[origin_gw],
        blend50_by_gw[origin_gw],
    )
    real_vals = [triple_0.realized]
    proc_vals = [triple_0.process]
    blend_vals = [triple_0.blend50]

    state_k = record.transition_result.state
    ft_k = state_k.free_transfers
    squad_k = state_k.squad
    bank_k = state_k.bank

    for k in range(1, len(plans)):
        plan = plans[k]
        chip_k = cast(Chip | None, plan.get("chip"))
        # ADR 0074 §2: truncate rollout before any future (k >= 1) wildcard
        if chip_k == "wildcard":
            break
        t = int(plan["gw"])
        if t != origin_gw + k:
            raise ValueError(f"Expected plan GW {origin_gw + k}, got {t}")
        t_out = [int(pid) for pid in plan.get("transfers_out", ())]
        t_in = [int(pid) for pid in plan.get("transfers_in", ())]
        transfers_k = tuple(
            (
                sout,
                Player(
                    player_id=sin,
                    position=_POS_MAP[int(wide_idx.loc[sin, "position_id"])],
                    club=int(wide_idx.loc[sin, "club_id"]),
                    purchase=int(wide_idx.loc[sin, "now_cost"]),
                    market=int(wide_idx.loc[sin, "now_cost"]),
                    purchase_eligible=bool(wide_idx.loc[sin, "purchase_eligible"]),
                ),
            )
            for sout, sin in zip(t_out, t_in, strict=True)
        )
        refreshed_squad = tuple(
            replace(
                p,
                position=_POS_MAP[int(wide_idx.loc[p.player_id, "position_id"])],
                club=int(wide_idx.loc[p.player_id, "club_id"]),
                market=int(wide_idx.loc[p.player_id, "now_cost"]),
                purchase_eligible=bool(wide_idx.loc[p.player_id, "purchase_eligible"]),
            )
            for p in squad_k
        )
        updated_squad, updated_bank = transfer_squad(
            refreshed_squad,
            bank_k,
            transfers_k,
            allow_pre_transfer_club_overage=(t > 1),
        )
        allow_overage = t > 1 and not transfers_k and chip_k != "free_hit"
        target_col = f"{t}_Pts"
        target_xp = (
            {int(pid): float(wide_idx.loc[pid, target_col]) for pid in wide_idx.index}
            if target_col in wide_idx.columns
            else {int(pid): 0.0 for pid in wide_idx.index}
        )
        lineup_k = _lineup_from_plan_entry(plan, updated_squad, target_xp, allow_overage=allow_overage)
        out_map = dict(outcomes_by_gw[t].outcomes)
        rgross, rinc = score_lineup(updated_squad, lineup_k, out_map, chip_k, allow_club_overage=allow_overage)
        pgross, pinc = score_lineup_on_values(
            updated_squad, lineup_k, out_map, process_by_gw[t], chip_k, allow_club_overage=allow_overage
        )
        bgross, binc = score_lineup_on_values(
            updated_squad, lineup_k, out_map, blend50_by_gw[t], chip_k, allow_club_overage=allow_overage
        )
        hit_k = 0.0 if chip_k == "free_hit" else float(4 * max(len(transfers_k) - ft_k, 0))
        real_vals.append(float(rgross + rinc - hit_k))
        proc_vals.append(float(pgross + pinc - hit_k))
        blend_vals.append(float(bgross + binc - hit_k))

        ft_k = next_free_transfers(rules, ft_k, len(transfers_k), chip_k, t)
        if chip_k != "free_hit":
            squad_k, bank_k = updated_squad, updated_bank

    weights = [decay_base**k for k in range(len(real_vals))]
    triple = DecisionScoreTriple(
        realized=float(sum(w * v for w, v in zip(weights, real_vals, strict=True)) / fixed_denominator),
        process=float(sum(w * v for w, v in zip(weights, proc_vals, strict=True)) / fixed_denominator),
        blend50=float(sum(w * v for w, v in zip(weights, blend_vals, strict=True)) / fixed_denominator),
    )
    return triple, len(real_vals)


def extract_common_state_bank(champion_trajectory: ReplayTrajectory) -> dict[int, ReplayState]:
    """Extract and verify Champion's causal pre-state bank across all replayed deadlines."""
    champion_trajectory.audit_reconstructed_net_score()
    bank: dict[int, ReplayState] = {}
    for rec in champion_trajectory.records:
        validate_certified_record(rec)
        if rec.pre_state is None:
            raise ValueError(f"Champion checkpoint missing pre_state at GW{rec.deadline}")
        bank[rec.deadline] = rec.pre_state
    return bank


@dataclass(frozen=True)
class _CommonStateSolveTask:
    model_name: str
    gw: int
    pre_state: ReplayState
    forecast_df: pd.DataFrame
    outcomes: OutcomeBatch
    horizon: int
    last_gw: int
    policy: QualityPolicy
    chip_calendar: tuple[tuple[int, Chip], ...]
    model_version_hash: str
    protocol_hash: str
    cache_dir: Path | None


def _solve_single_common_state_task(task: _CommonStateSolveTask) -> tuple[int, ReplayDeadlineRecord]:
    from backtesting.native_transfer_solver import native_strategic_solve

    return task.gw, _solve_one_common_state(
        model_name=task.model_name,
        pre_state=task.pre_state,
        forecast_df=task.forecast_df,
        outcomes=task.outcomes,
        solve_fn=native_strategic_solve,
        horizon=task.horizon,
        last_gw=task.last_gw,
        policy=task.policy,
        chip_calendar=task.chip_calendar,
        model_version_hash=task.model_version_hash,
        protocol_hash=task.protocol_hash,
        cache_dir=task.cache_dir,
    )


def _solve_one_common_state(
    *,
    model_name: str,
    pre_state: ReplayState,
    forecast_df: pd.DataFrame,
    outcomes: OutcomeBatch,
    solve_fn: SolveFn | None,
    horizon: int,
    last_gw: int,
    policy: QualityPolicy,
    chip_calendar: tuple[tuple[int, Chip], ...],
    model_version_hash: str,
    protocol_hash: str,
    cache_dir: Path | None,
) -> ReplayDeadlineRecord:
    if solve_fn is None:
        from backtesting.native_transfer_solver import native_strategic_solve

        solve_fn = native_strategic_solve
    effective_state = (
        refresh_replay_market(pre_state, forecast_df)
        if solve_fn.__module__ == "backtesting.native_transfer_solver"
        else pre_state
    )
    pre_h = state_hash(effective_state)
    evaluation_identity = replay_evaluation_identity(
        model_name=model_name, model_version_hash=model_version_hash, protocol_hash=protocol_hash,
        season=effective_state.rules_version, anchor_id="paired-common-state", horizon=horizon, last_gw=last_gw,
        policy=policy, chip_calendar=chip_calendar, solver_identity=replay_solver_identity(solve_fn),
    )
    cache_file = cache_dir / f"paired_gw_{effective_state.deadline}_{pre_h}.json" if cache_dir is not None else None
    if cache_file is not None and cache_file.is_file():
        rec = record_from_dict(json.loads(cache_file.read_text(encoding="utf-8")))
        if (
            rec.model_name != model_name
            or rec.model_version_hash != model_version_hash
            or rec.protocol_hash != protocol_hash
            or rec.evaluation_identity != evaluation_identity
            or rec.forecast_hash != forecast_content_hash(forecast_df)
            or rec.outcome_hash != content_hash(asdict(outcomes))
        ):
            raise ValueError(f"Paired checkpoint provenance mismatch at GW{effective_state.deadline}")
        verify_replay_record(
            rec,
            effective_state,
            model_name=model_name,
            parent_checkpoint_id=effective_state.parent_hash,
        )
        validate_certified_record(rec, expected_max_gap=policy.target_gap + 1e-8)
        return rec

    rec = execute_replay_deadline(
        effective_state,
        forecast_df,
        outcomes,
        solve_fn=solve_fn,
        horizon=horizon,
        last_gw=last_gw,
        policy=policy,
        chip_calendar=chip_calendar,
    )
    validate_certified_record(rec, expected_max_gap=policy.target_gap + 1e-8)
    rec = replace(
        rec,
        model_name=model_name,
        parent_checkpoint_id=effective_state.parent_hash,
        model_version_hash=model_version_hash,
        protocol_hash=protocol_hash,
        evaluation_identity=evaluation_identity,
    )
    rec = replace(rec, checkpoint_id=checkpoint_hash(rec))
    if cache_file is not None:
        write_record_atomic(cache_file, rec)
    return rec


def solve_common_state_deadlines(
    model_name: str,
    season: str,
    pre_states: Mapping[int, ReplayState],
    forecast_provider: Callable[[int, ReplayState], pd.DataFrame],
    outcomes_by_gw: Mapping[int, OutcomeBatch],
    *,
    chip_calendar: tuple[tuple[int, Chip], ...] = (),
    solve_fn: SolveFn | None = None,
    policy: QualityPolicy | None = None,
    horizon: int = DEFAULT_HORIZON,
    last_gw: int = 38,
    purpose: Literal["dev", "historical_filter"] | None = None,
    workers: int | None = None,
    cache_dir: Path | None = None,
    model_version_hash: str = "",
    protocol_hash: str = "",
) -> dict[int, ReplayDeadlineRecord]:
    """Solve all common-state deadlines independently from the shared Champion ``pre_state`` bank."""
    assert_historical_eval_season(season, purpose=purpose)
    if not pre_states:
        raise ValueError("pre_states must be non-empty")
    resolved_policy = policy or QualityPolicy(
        mode="certified",
        target_gap=0.0,
        time_limit_seconds=DEFAULT_CERTIFIED_TIME_LIMIT_SECONDS,
    )
    if resolved_policy.mode != "certified" or resolved_policy.target_gap != 0.0:
        raise UncertifiedSolveError("ADR 0074 common-state paired evaluation requires certified gap=0.0 policy")

    from backtesting.native_transfer_solver import native_strategic_solve

    sorted_gws = sorted(pre_states)
    can_parallelize = solve_fn is None or solve_fn is native_strategic_solve
    if can_parallelize and (horizon != DEFAULT_HORIZON or resolved_policy.time_limit_seconds != DEFAULT_CERTIFIED_TIME_LIMIT_SECONDS):
        raise UncertifiedSolveError("ADR 0074 native common-state evaluation requires H=6 and the 600s certified cap")
    worker_count = workers if workers is not None else recommended_backtest_workers(heavy=True)
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)

    staged = []
    for gw in sorted_gws:
        state = pre_states[gw]
        if state.rules_version != season or state.deadline != gw:
            raise ValueError(f"Pre-state scope mismatch at GW{gw}: {state.rules_version} / GW{state.deadline}")
        if gw not in outcomes_by_gw:
            raise ValueError(f"Missing outcomes batch for GW{gw}")
        forecast_df = forecast_provider(gw, state)
        staged.append((gw, state, forecast_df, outcomes_by_gw[gw]))

    results: dict[int, ReplayDeadlineRecord] = {}
    if can_parallelize and worker_count > 1 and len(staged) > 1:
        tasks = [
            _CommonStateSolveTask(
                model_name=model_name,
                gw=gw,
                pre_state=state,
                forecast_df=forecast_df,
                outcomes=outcomes,
                horizon=horizon,
                last_gw=last_gw,
                policy=resolved_policy,
                chip_calendar=chip_calendar,
                model_version_hash=model_version_hash,
                protocol_hash=protocol_hash,
                cache_dir=cache_dir,
            )
            for gw, state, forecast_df, outcomes in staged
        ]
        with ProcessPoolExecutor(max_workers=min(worker_count, len(tasks))) as executor:
            futs = [executor.submit(_solve_single_common_state_task, t) for t in tasks]
            for fut in as_completed(futs):
                gw_done, rec = fut.result()
                results[gw_done] = rec
    else:
        for gw, state, forecast_df, outcomes in staged:
            results[gw] = _solve_one_common_state(
                model_name=model_name,
                pre_state=state,
                forecast_df=forecast_df,
                outcomes=outcomes,
                solve_fn=solve_fn,
                horizon=horizon,
                last_gw=last_gw,
                policy=resolved_policy,
                chip_calendar=chip_calendar,
                model_version_hash=model_version_hash,
                protocol_hash=protocol_hash,
                cache_dir=cache_dir,
            )
    return {gw: results[gw] for gw in sorted_gws}


def evaluate_paired_common_state(
    season: str,
    candidate_name: str,
    champion_name: str,
    candidate_records: Mapping[int, ReplayDeadlineRecord],
    champion_records: Mapping[int, ReplayDeadlineRecord],
    candidate_wide_by_gw: Mapping[int, pd.DataFrame],
    champion_wide_by_gw: Mapping[int, pd.DataFrame],
    outcomes_by_gw: Mapping[int, OutcomeBatch],
    process_by_gw: Mapping[int, Mapping[int, float]],
    blend50_by_gw: Mapping[int, Mapping[int, float]],
    *,
    purpose: Literal["dev", "historical_filter"] | None = None,
    alpha: float = 0.10,
) -> PairedCommonStateReport:
    """Compute paired 1-GW primary metrics and fixed-W_H hgw_decayed diagnostics across GWs."""
    resolved_purpose = assert_historical_eval_season(season, purpose=purpose)
    if not candidate_records or set(candidate_records) != set(champion_records):
        raise ValueError("Candidate and Champion paired records must cover identical non-empty gameweek sets")

    gws = tuple(sorted(candidate_records))
    if len(gws) < 2:
        raise ValueError("Paired common-state evaluation requires at least 2 gameweeks for HAC testing")

    comparisons: list[PairedDeadlineComparison] = []
    delta_real_series: list[float] = []
    delta_proc_series: list[float] = []
    delta_blend_series: list[float] = []
    hgw_real_sum = 0.0
    hgw_proc_sum = 0.0
    hgw_blend_sum = 0.0

    for gw in gws:
        cand_rec = candidate_records[gw]
        champ_rec = champion_records[gw]
        validate_certified_record(cand_rec)
        validate_certified_record(champ_rec)
        if cand_rec.deadline != gw or champ_rec.deadline != gw:
            raise ValueError(f"Deadline mismatch at GW{gw}")
        if cand_rec.pre_state is None or champ_rec.pre_state is None:
            raise ValueError(f"Paired comparison requires stored pre_state at GW{gw}")
        if cand_rec.pre_state_hash != champ_rec.pre_state_hash or state_hash(cand_rec.pre_state) != state_hash(champ_rec.pre_state):
            raise ValueError(f"Common-state parity violated at GW{gw}: pre_state hashes differ")
        if cand_rec.decision.chip != champ_rec.decision.chip:
            raise ValueError(f"Shared chip calendar violated at GW{gw}")
        if cand_rec.outcomes != champ_rec.outcomes or cand_rec.outcomes != outcomes_by_gw[gw]:
            raise ValueError(f"Paired outcomes mismatch at GW{gw}")

        cand_1gw = score_decision_triple(
            cand_rec.pre_state, cand_rec.decision, outcomes_by_gw[gw], process_by_gw[gw], blend50_by_gw[gw]
        )
        champ_1gw = score_decision_triple(
            champ_rec.pre_state, champ_rec.decision, outcomes_by_gw[gw], process_by_gw[gw], blend50_by_gw[gw]
        )
        delta_1gw = cand_1gw - champ_1gw

        cand_hgw, cand_steps = rollout_hgw_decayed_triple(
            cand_rec, candidate_wide_by_gw[gw], outcomes_by_gw, process_by_gw, blend50_by_gw, season=season
        )
        champ_hgw, champ_steps = rollout_hgw_decayed_triple(
            champ_rec, champion_wide_by_gw[gw], outcomes_by_gw, process_by_gw, blend50_by_gw, season=season
        )
        delta_hgw = cand_hgw - champ_hgw
        if cand_rec.decision == champ_rec.decision and (
            abs(delta_1gw.realized) > 1e-12 or abs(delta_1gw.process) > 1e-12 or abs(delta_1gw.blend50) > 1e-12
        ):
            raise AssertionError(f"Zero-butterfly identity violated on identical decision at GW{gw}")

        cand_tx = frozenset((sout, bought.player_id) for sout, bought in cand_rec.decision.transfers)
        champ_tx = frozenset((sout, bought.player_id) for sout, bought in champ_rec.decision.transfers)
        xi_overlap = len(set(cand_rec.decision.lineup.starters) & set(champ_rec.decision.lineup.starters))
        comp = PairedDeadlineComparison(
            season=season,
            gameweek=gw,
            pre_state_hash=champ_rec.pre_state_hash,
            chip=champ_rec.decision.chip,
            candidate_1gw=cand_1gw,
            champion_1gw=champ_1gw,
            delta_1gw=delta_1gw,
            candidate_hgw_decayed=cand_hgw,
            champion_hgw_decayed=champ_hgw,
            delta_hgw_decayed=delta_hgw,
            hgw_steps_included=min(cand_steps, champ_steps),
            candidate_transfers_count=len(cand_rec.decision.transfers),
            champion_transfers_count=len(champ_rec.decision.transfers),
            transfers_identical=(cand_tx == champ_tx),
            xi_overlap_count=xi_overlap,
            captain_identical=(cand_rec.decision.lineup.captain == champ_rec.decision.lineup.captain),
            candidate_certificate=cand_rec.certificate,
            champion_certificate=champ_rec.certificate,
        )
        comparisons.append(comp)
        delta_real_series.append(delta_1gw.realized)
        delta_proc_series.append(delta_1gw.process)
        delta_blend_series.append(delta_1gw.blend50)
        hgw_real_sum += delta_hgw.realized
        hgw_proc_sum += delta_hgw.process
        hgw_blend_sum += delta_hgw.blend50

    n = float(len(comparisons))
    return PairedCommonStateReport(
        season=season,
        purpose=resolved_purpose,
        candidate_name=candidate_name,
        champion_name=champion_name,
        gameweeks=gws,
        comparisons=tuple(comparisons),
        sum_delta_realized=float(sum(delta_real_series)),
        sum_delta_process=float(sum(delta_proc_series)),
        sum_delta_blend50=float(sum(delta_blend_series)),
        sum_delta_hgw_decayed_realized=float(hgw_real_sum),
        sum_delta_hgw_decayed_process=float(hgw_proc_sum),
        sum_delta_hgw_decayed_blend50=float(hgw_blend_sum),
        nonzero_delta_gws_blend50=sum(1 for d in delta_blend_series if abs(d) > 1e-9),
        nonzero_delta_gws_realized=sum(1 for d in delta_real_series if abs(d) > 1e-9),
        hac_blend50=run_kendall_pw_hac_test(delta_blend_series, alpha=alpha),
        hac_realized=run_kendall_pw_hac_test(delta_real_series, alpha=alpha),
        hac_process=run_kendall_pw_hac_test(delta_proc_series, alpha=alpha),
        transfer_agreement_rate=sum(1 for c in comparisons if c.transfers_identical) / n,
        mean_xi_overlap=sum(c.xi_overlap_count for c in comparisons) / n,
        captain_agreement_rate=sum(1 for c in comparisons if c.captain_identical) / n,
    )
