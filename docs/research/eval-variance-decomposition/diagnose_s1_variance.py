"""Read-only S-1 (2025-26) evaluation variance decomposition & solver decoupling diagnostic ([D1] #264).

Zero 2026-27 or 2024-25 access; zero production code edits.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from itertools import permutations
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, cast

import highspy
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
IDEATION_DIR = ROOT / "docs/research/candidate-ideation"
MINUTES_DIR = ROOT / "docs/research/internal-minutes-baseline"
for _p in (ROOT, IDEATION_DIR, MINUTES_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import track_b_v2_runner as tb  # noqa: E402
from backtesting.evidence_statistics import (  # noqa: E402
    PairedGameweekScore,
    StatisticalProtocolConfig,
    assign_gameweek_segment,
    run_kendall_pw_hac_test,
    run_stored_score_bootstrap,
)
from backtesting.native_transfer_solver import (  # noqa: E402
    _HEURISTIC_SEED_GAP,
    _LP_KERNEL_GAP,
    _LP_KERNEL_TOP_EV,
    _LP_KERNEL_TOP_RC_PER_POS,
    _LP_TIME_CAP,
    _LP_TIME_FRACTION,
    _SEED_AFTER_LP_CAP,
    _SEED_AFTER_LP_FRACTION,
    _SEED_AFTER_LP_MIN,
    _SEED_MIN_BUDGET_SECONDS,
    _SEED_MIN_CANDIDATES,
    _SEED_TIME_CAP,
    _SEED_TIME_FRACTION,
    _SEED_TOP_EV,
    _SEED_TOP_NAILED,
    _forecast_universe,
    _inject_mip_start,
    _set_highs_heuristics,
    extract_native_solution,
)
from backtesting.ownership_anchor import OwnershipAnchor  # noqa: E402
from backtesting.process_points import aggregate_process_points, blended_points  # noqa: E402
from backtesting.replay_state import (  # noqa: E402
    Decision,
    Lineup,
    Outcome,
    OutcomeBatch,
    Player,
    ReplayState,
    state_hash,
    transfer_squad,
    transition,
)
from backtesting.rolling_replay import (  # noqa: E402
    DEFAULT_CERTIFIED_TIME_LIMIT_SECONDS,
    DEFAULT_HORIZON,
    QualityPolicy,
    ReplayDeadlineRecord,
    ReplayTrajectory,
    SolverCertificate,
    UncertifiedSolveError,
    clipped_replay_horizon,
    get_strategic_replay_options,
    record_from_dict,
    record_to_dict,
    replay_solver_binary_sha256,
    run_rolling_replay,
    solve_lineup_milp,
)
from backtesting.season_rules import (  # noqa: E402
    Chip,
    get_rules,
    load_season_lifecycle,
    next_free_transfers,
    selling_price,
    validate_chip_calendar,
)
from commands.run_stage_a_and_b import _outcomes_for_gw  # noqa: E402
from models.def_xg_shrink_challenger import DefXgShrinkChallengerModel  # noqa: E402
from models.scoring_matrix import Position  # noqa: E402
from solver.scenarios import DEFAULT_STRATEGIC_SPARE_FT_HOLD_WEIGHT  # noqa: E402
from track_a_v2_runner import _normalize_pred_for_minutes_eval, _wide_from_long  # noqa: E402

SEASON = "2025-26"
OUT_DIR = Path(__file__).resolve().parent
CACHE = ROOT / ".tmp/agent/eval-variance-decomposition"
TRACK_B_DIR = tb.CACHE_ROOT / SEASON

BASE_ARM = "track_b_restored_default"
CAND_ARMS: tuple[str, ...] = ("bucket_a_only", "bucket_ab", "bucket_b_cons")
ALL_FOUR_ARMS: tuple[str, ...] = (BASE_ARM, *CAND_ARMS)
RETAINED_TRACK_B_NET: dict[str, int] = {
    "track_b_restored_default": 2207,
    "bucket_a_only": 2199,
    "bucket_ab": 2165,
    "bucket_b_cons": 2118,
}
PROTOCOL_HASH = "d1-s1-strategic-h6-v1"

RISK_ARMS: tuple[str, ...] = ("L1_native", "SP_Soft_Shield_M1", "bucket_ab")
RISK_VARIANTS: tuple[str, ...] = (
    "native_65",
    "ramp_soft",
    "ramp_5band",
    "step_68",
    "step_70",
    "step_72",
    "prob_risk",
)
CHECK4B_VARIANTS: tuple[str, ...] = ("floor_ramp_35_65", "floor_ramp_40_65")
RISK_PANEL_GWS: tuple[int, ...] = (1, 2, 4, 6, 10, 12, 16, 20, 24, 28, 30, 34)

ALT_CALENDARS: dict[str, tuple[tuple[int, Chip], ...]] = {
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

_POS_MAP: dict[int, Position] = {1: "GK", 2: "D", 3: "M", 4: "F"}


def _assert_s1_access() -> None:
    load_season_lifecycle().assert_access(SEASON, purpose="dev")


def _load_meta() -> tuple[OwnershipAnchor, tuple[tuple[int, Chip], ...]]:
    meta = json.loads((TRACK_B_DIR / "meta.json").read_text(encoding="utf-8"))
    anchor = OwnershipAnchor.from_dict(meta["anchor"])
    cal = tuple((int(g), cast(Chip, str(c))) for g, c in meta["chip_calendar"])
    return anchor, cal


def _arm_dirs(arm: str) -> tuple[Path, Path]:
    if arm == "L1_native":
        return CACHE / "l1_native/wide", CACHE / "l1_native/long"
    if arm == "SP_Soft_Shield_M1":
        arm_key = BASE_ARM
    else:
        arm_key = arm
    return TRACK_B_DIR / f"wide_{arm_key}", TRACK_B_DIR / f"long_{arm_key}"


def _load_wide(arm: str, gw: int) -> pd.DataFrame:
    wdir, _ = _arm_dirs(arm)
    return pd.read_parquet(wdir / f"gw{gw:02d}.parquet")


def _load_long(arm: str, gw: int) -> pd.DataFrame:
    _, ldir = _arm_dirs(arm)
    return pd.read_parquet(ldir / f"gw{gw:02d}.parquet")


def _build_l1_native_gw(gw: int) -> int:
    wpath = CACHE / f"l1_native/wide/gw{gw:02d}.parquet"
    lpath = CACHE / f"l1_native/long/gw{gw:02d}.parquet"
    if wpath.is_file() and lpath.is_file():
        return gw
    gw_dir = TRACK_B_DIR / "verified_inputs" / f"gw{gw:02d}"
    l1_dir = TRACK_B_DIR / "layer1_cache" / f"gw{gw:02d}"
    df_feat_base = pd.read_parquet(l1_dir / "df_feat_base.parquet")
    snap_players = pd.read_parquet(l1_dir / "snap_players.parquet")
    history = pd.read_parquet(gw_dir / "player_performances.parquet")
    if not history.empty:
        assert int(history["gameweek_id"].max()) < gw
    wide_base = pd.read_parquet(
        gw_dir / "market.parquet",
        columns=["player_id", "position_id", "club_id", "now_cost", "purchase_eligible"],
    )
    horizon = min(DEFAULT_HORIZON, 39 - gw)
    targets = range(gw, gw + horizon)
    model = DefXgShrinkChallengerModel()
    model.fit(history)
    pred = model.predict(df_feat_base, horizon)
    pred_norm = _normalize_pred_for_minutes_eval(pred, snap_players)
    wpath.parent.mkdir(parents=True, exist_ok=True)
    lpath.parent.mkdir(parents=True, exist_ok=True)
    _wide_from_long(wide_base, pred, targets).to_parquet(wpath, index=False)
    pred_norm.to_parquet(lpath, index=False)
    return gw


def phase_prepare(workers: int) -> None:
    _assert_s1_access()
    for arm in ALL_FOUR_ARMS:
        tb.prepare_arm(SEASON, arm, use_avail_history=True)
    missing = [gw for gw in range(1, 39) if not (CACHE / f"l1_native/wide/gw{gw:02d}.parquet").is_file()]
    if missing:
        print(f"[{SEASON} | L1_native] Building {len(missing)} GWs (workers={workers})...", flush=True)
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for fut in as_completed([ex.submit(_build_l1_native_gw, gw) for gw in missing]):
                fut.result()
    print("[prepare] S-1 inputs staged and verified.", flush=True)


def _load_outcomes_and_blends() -> tuple[dict[int, OutcomeBatch], dict[int, dict[int, float]], pd.DataFrame]:
    proc = ROOT / f"data/archive/{SEASON}/processed"
    perfs = pd.read_parquet(proc / "player_performances.parquet")
    players = pd.read_parquet(proc / "players.parquet")
    pos_map = players.set_index("id")["position_id"].astype(int).to_dict()
    perfs_pos = perfs.copy()
    perfs_pos["position_id"] = perfs_pos["player_id"].astype(int).map(pos_map)
    non_mgr = perfs_pos[perfs_pos["position_id"] != 5].copy()
    proc_agg = aggregate_process_points(non_mgr, rules_version=SEASON)
    real_agg = non_mgr.groupby(["player_id", "gameweek_id"], as_index=False).agg(
        realized=("total_points", "sum"),
        actual_mins=("minutes", "sum"),
    )
    merged = real_agg.merge(proc_agg, on=["player_id", "gameweek_id"], how="inner")
    merged["blend50"] = blended_points(merged["realized"].astype(float), merged["process_points"].astype(float), 0.5)

    outcomes_by_gw = {gw: _outcomes_for_gw(SEASON, gw) for gw in range(1, 39)}
    blend_by_gw: dict[int, dict[int, float]] = {}
    for gw in range(1, 39):
        sub = merged[merged["gameweek_id"] == gw]
        bmap = {int(r["player_id"]): float(r["blend50"]) for _, r in sub.iterrows()}
        for pid, out in outcomes_by_gw[gw].outcomes:
            if pid not in bmap:
                bmap[pid] = float(out.points)
        blend_by_gw[gw] = bmap
    return outcomes_by_gw, blend_by_gw, real_agg


def _formation_valid(ids: tuple[int, ...], players: dict[int, Player]) -> bool:
    c = Counter(players[i].position for i in ids)
    return len(ids) == 11 and c["GK"] == 1 and 3 <= c["D"] <= 5 and 2 <= c["M"] <= 5 and 1 <= c["F"] <= 3


def _score_lineup_values(
    squad: tuple[Player, ...],
    lineup: Lineup,
    outcomes: dict[int, Outcome],
    values: dict[int, float],
    chip: Chip | None,
) -> tuple[float, float]:
    """Exact auto-sub & captain resolution matching `replay_state.score_lineup`, scored on arbitrary float values."""
    players = {p.player_id: p for p in squad}
    all_ids = lineup.starters + lineup.bench
    if chip == "bench_boost":
        scoring = all_ids
    else:
        missing = tuple(i for i in lineup.starters if not outcomes[i].appeared)
        available = tuple(i for i in lineup.bench if outcomes[i].appeared)
        choices: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
        for count in range(min(len(missing), len(available)) + 1):
            for replacements in permutations(available, count):
                if tuple(sorted(replacements, key=lineup.bench.index)) != replacements:
                    continue
                for removed in permutations(missing, count):
                    chosen = tuple(i for i in lineup.starters if i not in removed) + replacements
                    if _formation_valid(chosen, players):
                        choices.append((replacements, removed))
        replacements, removed = min(choices, key=lambda item: (-len(item[0]), tuple(lineup.bench.index(i) for i in item[0])))
        scoring = tuple(i for i in lineup.starters if i not in removed) + replacements
    gross = sum(float(values[i]) for i in scoring)
    captain = lineup.captain if outcomes[lineup.captain].minutes > 0 else lineup.vice
    inc = float(values[captain]) * (2.0 if chip == "triple_captain" else 1.0) if outcomes[captain].minutes > 0 else 0.0
    return gross, inc


def _score_decision_blend50(
    pre_state: ReplayState,
    decision: Decision,
    outcomes_batch: OutcomeBatch,
    blend_values: dict[int, float],
) -> float:
    squad, _ = transfer_squad(
        pre_state.squad,
        pre_state.bank,
        decision.transfers,
        allow_pre_transfer_club_overage=pre_state.deadline > 1,
    )
    out_map = dict(outcomes_batch.outcomes)
    gross, inc = _score_lineup_values(squad, decision.lineup, out_map, blend_values, decision.chip)
    hit = 0 if decision.chip in ("wildcard", "free_hit") else 4 * max(len(decision.transfers) - pre_state.free_transfers, 0)
    return float(gross + inc - hit)


def _run_named_replay(
    replay_name: str,
    wide_by_gw: dict[int, pd.DataFrame],
    cp_dir: Path,
    calendar: tuple[tuple[int, Chip], ...],
    anchor: OwnershipAnchor,
    outcomes_by_gw: dict[int, OutcomeBatch],
    *,
    model_version_hash: str | None = None,
) -> ReplayTrajectory:
    traj = run_rolling_replay(
        replay_name,
        SEASON,
        anchor,
        lambda gw, _state: wide_by_gw[gw],
        lambda gw: outcomes_by_gw[gw],
        horizon=DEFAULT_HORIZON,
        end_gw=38,
        policy=QualityPolicy(mode="certified", target_gap=0.0, time_limit_seconds=DEFAULT_CERTIFIED_TIME_LIMIT_SECONDS),
        checkpoint_dir=cp_dir,
        model_version_hash=model_version_hash or f"d1-track-b-v1-{replay_name}",
        protocol_hash=PROTOCOL_HASH,
        chip_calendar=calendar,
    )
    traj.audit_reconstructed_net_score()
    assert len(traj.records) == 38
    assert all(r.execution_status == "SUCCESS" and r.certificate.termination_status == "OPTIMAL" for r in traj.records)
    return traj


def _run_replay_task(payload: tuple[str, dict[int, pd.DataFrame], Path, tuple[tuple[int, Chip], ...], OwnershipAnchor, dict[int, OutcomeBatch], str]) -> tuple[str, ReplayTrajectory]:
    replay_name, wide_by_gw, cp_dir, calendar, anchor, outcomes_by_gw, mvh = payload
    traj = _run_named_replay(replay_name, wide_by_gw, cp_dir, calendar, anchor, outcomes_by_gw, model_version_hash=mvh)
    return replay_name, traj


def _swap_wide(pts_arm: str, mins_arm: str) -> dict[int, pd.DataFrame]:
    out: dict[int, pd.DataFrame] = {}
    for gw in range(1, 39):
        w_pts = _load_wide(pts_arm, gw)
        w_min = _load_wide(mins_arm, gw).set_index("player_id")
        horizon = min(DEFAULT_HORIZON, 39 - gw)
        df = w_pts.copy()
        for t in range(gw, gw + horizon):
            df[f"{t}_xMins"] = df["player_id"].map(w_min[f"{t}_xMins"]).astype(float)
        out[gw] = df
    return out


def _trajectory_weekly_rows(
    label_col: str,
    label_val: str,
    traj: ReplayTrajectory,
    wide_by_gw: dict[int, pd.DataFrame],
    blend_by_gw: dict[int, dict[int, float]],
    base_traj: ReplayTrajectory | None = None,
    extra_cols: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx, rec in enumerate(traj.records):
        gw = rec.deadline
        assert rec.pre_state is not None
        wide = wide_by_gw[gw].set_index("player_id")
        starters = rec.decision.lineup.starters
        sub65 = sum(
            1
            for pid in starters
            if int(wide.loc[pid, "position_id"]) in (2, 3, 4) and float(wide.loc[pid, f"{gw}_xMins"]) < 65.0
        )
        b_nailed = sum(1 for p in rec.transition_result.state.squad if float(wide.loc[p.player_id, f"{gw}_xMins"]) >= 65.0)
        b_short = max(0, 12 - b_nailed)
        blend_net = _score_decision_blend50(rec.pre_state, rec.decision, rec.outcomes, blend_by_gw[gw])
        xi_ov = len(set(starters) & set(base_traj.records[idx].decision.lineup.starters)) if base_traj else 11
        sq_ov = (
            len({p.player_id for p in rec.transition_result.state.squad} & {p.player_id for p in base_traj.records[idx].transition_result.state.squad})
            if base_traj
            else 15
        )
        row: dict[str, Any] = {
            label_col: label_val,
            "gameweek": gw,
            "gross": rec.total_gross_points,
            "hits": rec.hit_penalty,
            "net": rec.net_points,
            "blend50_net": round(blend_net, 4),
            "transfers": len(rec.decision.transfers),
            "chip": rec.decision.chip or "",
            "status": rec.certificate.termination_status,
            "relative_gap": rec.certificate.relative_gap,
            "threads": rec.certificate.threads,
            "runtime_seconds": rec.certificate.runtime_seconds,
            "sub65_starters": sub65,
            "bench_cover_nailed": b_nailed,
            "bench_cover_shortfall": b_short,
            "xi_overlap_vs_base": xi_ov,
            "squad_overlap_vs_base": sq_ov,
        }
        if base_traj is not None:
            row["delta_net"] = rec.net_points - base_traj.records[idx].net_points
        if extra_cols:
            row.update(extra_cols)
        rows.append(row)
    return rows


def phase_check1(workers: int) -> None:
    _assert_s1_access()
    anchor, calendar = _load_meta()
    outcomes_by_gw, blend_by_gw, real_agg = _load_outcomes_and_blends()
    wides = {arm: {gw: _load_wide(arm, gw) for gw in range(1, 39)} for arm in ALL_FOUR_ARMS}

    # 1. Independent baselines (4 arms)
    ind_trajs: dict[str, ReplayTrajectory] = {}
    for arm in ALL_FOUR_ARMS:
        ind_trajs[arm] = _run_named_replay(
            arm,
            wides[arm],
            CACHE / "rolling" / arm,
            calendar,
            anchor,
            outcomes_by_gw,
        )
        assert ind_trajs[arm].cumulative_net == RETAINED_TRACK_B_NET[arm], (
            f"{arm} parity mismatch: {ind_trajs[arm].cumulative_net} != {RETAINED_TRACK_B_NET[arm]}"
        )

    base_traj = ind_trajs[BASE_ARM]
    ind_weekly: list[dict[str, Any]] = []
    ind_summary: list[dict[str, Any]] = []
    for arm in ALL_FOUR_ARMS:
        t = ind_trajs[arm]
        rows = _trajectory_weekly_rows("arm", arm, t, wides[arm], blend_by_gw, base_traj)
        ind_weekly.extend(rows)
        ind_summary.append({
            "arm": arm,
            "retained_track_b_net": RETAINED_TRACK_B_NET[arm],
            "gross": t.cumulative_gross,
            "hits": t.cumulative_hits,
            "net": t.cumulative_net,
            "delta_net": t.cumulative_net - base_traj.cumulative_net,
            "blend50_net": round(sum(r["blend50_net"] for r in rows), 2),
            "optimal_gws": 38,
            "transfer_count": sum(len(r.decision.transfers) for r in t.records),
            "total_sub65_starters": sum(r["sub65_starters"] for r in rows),
            "total_bench_shortfall": sum(r["bench_cover_shortfall"] for r in rows),
        })
    pd.DataFrame(ind_weekly).to_csv(OUT_DIR / "independent_weekly.csv", index=False)
    pd.DataFrame(ind_summary).to_csv(OUT_DIR / "independent_summary.csv", index=False)

    # 2. 2x2 cross-wired swap counterfactuals
    swap_tasks: list[tuple[str, dict[int, pd.DataFrame], Path, tuple[tuple[int, Chip], ...], OwnershipAnchor, dict[int, OutcomeBatch], str]] = []
    swap_wides: dict[str, dict[int, pd.DataFrame]] = {}
    for cand in CAND_ARMS:
        name_pb = f"{cand}__cand_pts_base_mins"
        name_bp = f"{cand}__base_pts_cand_mins"
        swap_wides[name_pb] = _swap_wide(cand, BASE_ARM)
        swap_wides[name_bp] = _swap_wide(BASE_ARM, cand)
        for nm in (name_pb, name_bp):
            swap_tasks.append((nm, swap_wides[nm], CACHE / "rolling" / nm, calendar, anchor, outcomes_by_gw, f"d1-track-b-v1-{nm}"))

    swap_trajs: dict[str, ReplayTrajectory] = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(_run_replay_task, t) for t in swap_tasks]):
            nm, tr = fut.result()
            swap_trajs[nm] = tr

    cf_weekly: list[dict[str, Any]] = []
    exposure_rows: list[dict[str, Any]] = []
    cf_summary: list[dict[str, Any]] = []

    for arm in ALL_FOUR_ARMS:
        exposure_rows.extend(_trajectory_weekly_rows("case", arm, ind_trajs[arm], wides[arm], blend_by_gw, base_traj))
    for nm, tr in sorted(swap_trajs.items()):
        rows = _trajectory_weekly_rows("replay", nm, tr, swap_wides[nm], blend_by_gw, base_traj)
        cf_weekly.extend(rows)
        exposure_rows.extend(_trajectory_weekly_rows("case", nm, tr, swap_wides[nm], blend_by_gw, base_traj))

    for cand in CAND_ARMS:
        tr_c = ind_trajs[cand]
        tr_pb = swap_trajs[f"{cand}__cand_pts_base_mins"]
        tr_bp = swap_trajs[f"{cand}__base_pts_cand_mins"]
        base_net = base_traj.cumulative_net
        cand_net = tr_c.cumulative_net
        pb_net = tr_pb.cumulative_net
        bp_net = tr_bp.cumulative_net
        full_delta = cand_net - base_net
        xp_at_base = pb_net - base_net
        xm_at_base = bp_net - base_net
        inter = full_delta - xp_at_base - xm_at_base
        xp_avg = 0.5 * ((pb_net - base_net) + (cand_net - bp_net))
        xm_avg = 0.5 * ((bp_net - base_net) + (cand_net - pb_net))

        def _first_diverge(tr: ReplayTrajectory) -> int | None:
            for r_a, r_b in zip(tr.records, base_traj.records, strict=True):
                if r_a.decision.transfers != r_b.decision.transfers or r_a.decision.lineup != r_b.decision.lineup:
                    return r_a.deadline
            return None

        cf_summary.append({
            "arm": cand,
            "base_net": base_net,
            "cand_net": cand_net,
            "cand_pts_base_mins_net": pb_net,
            "base_pts_cand_mins_net": bp_net,
            "full_delta_net": full_delta,
            "xp_delta_at_base_mins": xp_at_base,
            "xmins_delta_at_base_pts": xm_at_base,
            "interaction_net": inter,
            "xp_average_contrast": round(xp_avg, 2),
            "xmins_average_contrast": round(xm_avg, 2),
            "first_diverge_cand_gw": _first_diverge(tr_c),
            "first_diverge_pb_gw": _first_diverge(tr_pb),
            "first_diverge_bp_gw": _first_diverge(tr_bp),
            "cand_sub65_starters": sum(r["sub65_starters"] for r in exposure_rows if r["case"] == cand),
            "bp_sub65_starters": sum(r["sub65_starters"] for r in exposure_rows if r["case"] == f"{cand}__base_pts_cand_mins"),
            "pb_sub65_starters": sum(r["sub65_starters"] for r in exposure_rows if r["case"] == f"{cand}__cand_pts_base_mins"),
            "base_sub65_starters": sum(r["sub65_starters"] for r in exposure_rows if r["case"] == BASE_ARM),
        })

    pd.DataFrame(cf_weekly).to_csv(OUT_DIR / "counterfactual_weekly.csv", index=False)
    pd.DataFrame(cf_summary).to_csv(OUT_DIR / "counterfactual_summary.csv", index=False)
    pd.DataFrame(exposure_rows).to_csv(OUT_DIR / "starter_floor_exposure.csv", index=False)

    # 3. <65 <-> >=65 threshold-crossing audit
    actual_mins_map = {(int(r["player_id"]), int(r["gameweek_id"])): int(r["actual_mins"]) for _, r in real_agg.iterrows()}
    base_xi_by_gw = {r.deadline: set(r.decision.lineup.starters) for r in base_traj.records}
    cand_xi_by_gw = {arm: {r.deadline: set(r.decision.lineup.starters) for r in ind_trajs[arm].records} for arm in CAND_ARMS}

    cross_rows: list[dict[str, Any]] = []
    for cand in CAND_ARMS:
        for gw in range(1, 39):
            wb = wides[BASE_ARM][gw].set_index("player_id")
            wc = wides[cand][gw].set_index("player_id")
            outfield_pids = wb.index[wb["position_id"].isin([2, 3, 4])]
            horizon = min(DEFAULT_HORIZON, 39 - gw)
            for t in range(gw, gw + horizon):
                bm = wb.loc[outfield_pids, f"{t}_xMins"]
                cm = wc.loc[outfield_pids, f"{t}_xMins"]
                diff_mask = (bm >= 65.0) != (cm >= 65.0)
                for pid in outfield_pids[diff_mask]:
                    bval = float(bm.loc[pid])
                    cval = float(cm.loc[pid])
                    act_m = actual_mins_map.get((int(pid), t), 0)
                    cross_rows.append({
                        "arm": cand,
                        "origin_gw": gw,
                        "target_gw": t,
                        "step": t - gw,
                        "horizon_bucket": "step0" if t == gw else "step1_5",
                        "player_id": int(pid),
                        "direction": "up_into_65" if cval >= 65.0 else "down_below_65",
                        "base_xmins": bval,
                        "cand_xmins": cval,
                        "actual_mins": act_m,
                        "actual_ge60": int(act_m >= 60),
                        "actual_dnp": int(act_m == 0),
                        "selected_in_base_xi": int(t == gw and int(pid) in base_xi_by_gw[gw]),
                        "selected_in_cand_xi": int(t == gw and int(pid) in cand_xi_by_gw[cand][gw]),
                    })
    df_cross = pd.DataFrame(cross_rows)
    df_cross_sum = (
        df_cross.groupby(["arm", "direction", "horizon_bucket"], as_index=False)
        .agg(
            n_crossings=("player_id", "count"),
            mean_base_xmins=("base_xmins", "mean"),
            mean_cand_xmins=("cand_xmins", "mean"),
            mean_actual_mins=("actual_mins", "mean"),
            pct_actual_ge60=("actual_ge60", lambda s: round(100.0 * float(s.mean()), 2)),
            pct_actual_dnp=("actual_dnp", lambda s: round(100.0 * float(s.mean()), 2)),
            selected_in_base_xi=("selected_in_base_xi", "sum"),
            selected_in_cand_xi=("selected_in_cand_xi", "sum"),
        )
    )
    df_cross_sum.to_csv(OUT_DIR / "starter_floor_crossings_summary.csv", index=False)

    # 4. DGW cameo loophole audit
    cameo_rows: list[dict[str, Any]] = []
    for arm in (*ALL_FOUR_ARMS, "L1_native"):
        xi_map = (
            {r.deadline: set(r.decision.lineup.starters) for r in ind_trajs[arm].records}
            if arm in ind_trajs
            else {}
        )
        for gw in range(1, 39):
            ldf = _load_long(arm, gw)
            out_ldf = ldf[ldf["position_id"].isin([2, 3, 4])]
            grp = out_ldf.groupby(["player_id", "gameweek_id"], as_index=False).agg(
                fixture_count=("fixture_id", "count"),
                max_fixture_xmins=("projected_minutes", "max"),
                aggregate_xmins=("projected_minutes", "sum"),
            )
            dgw = grp[(grp["fixture_count"] >= 2) & (grp["max_fixture_xmins"] < 65.0) & (grp["aggregate_xmins"] >= 65.0)]
            for _, r in dgw.iterrows():
                pid = int(r["player_id"])
                tgw = int(r["gameweek_id"])
                act_m = actual_mins_map.get((pid, tgw), 0)
                cameo_rows.append({
                    "arm": arm,
                    "origin_gw": gw,
                    "target_gw": tgw,
                    "step": tgw - gw,
                    "player_id": pid,
                    "fixture_count": int(r["fixture_count"]),
                    "max_fixture_xmins": round(float(r["max_fixture_xmins"]), 2),
                    "aggregate_xmins": round(float(r["aggregate_xmins"]), 2),
                    "actual_gw_mins": act_m,
                    "started_in_step0_xi": int(tgw == gw and pid in xi_map.get(gw, set())),
                })
    pd.DataFrame(cameo_rows).to_csv(OUT_DIR / "dgw_cameo_audit.csv", index=False)
    print("[check1] Completed swap counterfactuals, threshold audit, and DGW cameo audit.", flush=True)


def _solve_paired_deadline_task(
    payload: tuple[str, str, int, ReplayState, pd.DataFrame, OutcomeBatch, tuple[tuple[int, Chip], ...], Path],
) -> tuple[str, str, int, ReplayDeadlineRecord]:
    bank_name, arm, gw, pre_state, forecast_df, outcomes, calendar, cache_dir = payload
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{bank_name}__{arm}__gw{gw:02d}.json"
    if cache_file.is_file():
        rec = record_from_dict(json.loads(cache_file.read_text(encoding="utf-8")))
        assert rec.pre_state is not None
        return bank_name, arm, gw, rec
    from backtesting.rolling_replay import execute_replay_deadline

    rec = execute_replay_deadline(
        pre_state,
        forecast_df,
        outcomes,
        horizon=DEFAULT_HORIZON,
        last_gw=38,
        policy=QualityPolicy(mode="certified", target_gap=0.0, time_limit_seconds=DEFAULT_CERTIFIED_TIME_LIMIT_SECONDS),
        chip_calendar=calendar,
    )
    rec = replace(
        rec,
        model_name=arm,
        parent_checkpoint_id=pre_state.parent_hash,
        model_version_hash=f"d1-paired-{bank_name}-{arm}",
        protocol_hash=PROTOCOL_HASH,
    )
    from backtesting.rolling_replay import _checkpoint_hash

    rec = replace(rec, checkpoint_id=_checkpoint_hash(rec))
    cache_file.write_text(json.dumps(record_to_dict(rec), sort_keys=True), encoding="utf-8")
    return bank_name, arm, gw, rec


def _rollout_fixed_plan(
    rec: ReplayDeadlineRecord,
    wide_origin: pd.DataFrame,
    outcomes_by_gw: dict[int, OutcomeBatch],
    blend_by_gw: dict[int, dict[int, float]],
    *,
    decay_base: float = 0.85,
) -> tuple[float, float, float, float]:
    """Evaluate solver's planned H-GW trajectory using origin-gw prices/forecasts against actual outcomes."""
    assert rec.pre_state is not None
    rules = get_rules(SEASON)
    plans = rec.certificate.strategic_audit.get("plans", [])
    horizon = len(plans)
    assert horizon >= 1
    wide_idx = wide_origin.set_index("player_id")
    origin_gw = rec.deadline

    # k = 0 uses exact decision
    real_0 = float(rec.net_points)
    blend_0 = _score_decision_blend50(rec.pre_state, rec.decision, outcomes_by_gw[origin_gw], blend_by_gw[origin_gw])

    weights = [decay_base**k for k in range(horizon)]
    real_vals = [real_0]
    blend_vals = [blend_0]

    # Advance from step 0 -> 1
    state_k = rec.transition_result.state
    ft_k = state_k.free_transfers
    squad_k = state_k.squad
    bank_k = state_k.bank

    for k in range(1, horizon):
        plan = plans[k]
        t = int(plan["gw"])
        assert t == origin_gw + k
        chip_k = cast(Chip | None, plan.get("chip"))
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
        # Refresh squad market prices to origin_gw prices (matching solver feasibility) while keeping purchase basis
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
        target_xp = {int(pid): float(wide_idx.loc[pid, f"{t}_Pts"]) for pid in wide_idx.index}
        allow_overage = t > 1 and not transfers_k and chip_k != "free_hit"
        lineup_k = solve_lineup_milp(updated_squad, target_xp, allow_club_overage=allow_overage)
        out_batch = outcomes_by_gw[t]
        out_map = dict(out_batch.outcomes)
        from backtesting.replay_state import score_lineup

        rgross, rinc = score_lineup(updated_squad, lineup_k, out_map, chip_k, allow_club_overage=allow_overage)
        bgross, binc = _score_lineup_values(updated_squad, lineup_k, out_map, blend_by_gw[t], chip_k)
        hit_k = 0 if chip_k in ("wildcard", "free_hit") else 4 * max(len(transfers_k) - ft_k, 0)
        real_vals.append(float(rgross + rinc - hit_k))
        blend_vals.append(float(bgross + binc - hit_k))

        ft_k = next_free_transfers(rules, ft_k, len(transfers_k), chip_k, t)
        if chip_k != "free_hit":
            squad_k, bank_k = updated_squad, updated_bank

    w_sum = sum(weights)
    r_sum = sum(w * v for w, v in zip(weights, real_vals, strict=True))
    b_sum = sum(w * v for w, v in zip(weights, blend_vals, strict=True))
    return r_sum / w_sum, b_sum / w_sum, r_sum, b_sum


def _series_stats(
    deltas: list[float],
    season: str,
    gws: list[int],
    chip_flags: list[bool],
) -> dict[str, Any]:
    arr = np.asarray(deltas, dtype=float)
    n = len(arr)
    mean = float(np.mean(arr))
    sigma = float(np.std(arr, ddof=1))
    e = arr - mean
    denom = float(np.dot(e[:-1], e[:-1]))
    phi_raw = float(np.dot(e[1:], e[:-1]) / denom) if denom > 1e-12 else 0.0
    hac = run_kendall_pw_hac_test(deltas, alpha=0.05)
    paired_scores = [
        PairedGameweekScore(
            season=season,
            gameweek=gw,
            candidate_net_points=d,
            champion_net_points=0.0,
            candidate_gross_points=d,
            champion_gross_points=0.0,
            candidate_hits_deducted=0,
            champion_hits_deducted=0,
            is_chip_gameweek=cf,
            segment=assign_gameweek_segment(gw),
        )
        for gw, d, cf in zip(gws, deltas, chip_flags, strict=True)
    ]
    mbb = run_stored_score_bootstrap(
        paired_scores,
        StatisticalProtocolConfig(bootstrap_draws=10_000, bootstrap_block_size=5, nominal_alpha=0.05),
        seed=42,
    )
    return {
        "sum_delta": round(float(np.sum(arr)), 4),
        "mean_delta_gw": round(mean, 4),
        "sigma_gw": round(sigma, 4),
        "phi_lag1": round(phi_raw, 4),
        "phi_kendall": round(hac.phi_hat, 4),
        "n_eff": round(hac.n_eff, 4),
        "se_gw_hac": round(hac.standard_error, 4),
        "se_season_hac": round(n * hac.standard_error, 4),
        "t_stat": round(hac.t_statistic, 4),
        "p_sup": round(hac.p_value_superiority, 6),
        "p_harm": round(hac.p_value_harm, 6),
        "mbb_se_season": round(n * mbb.standard_error, 4),
        "mbb_p_sup": round(mbb.p_value_superiority, 6),
    }


def phase_check2(workers: int) -> None:
    _assert_s1_access()
    anchor, calendar = _load_meta()
    outcomes_by_gw, blend_by_gw, _ = _load_outcomes_and_blends()
    wides = {arm: {gw: _load_wide(arm, gw) for gw in range(1, 39)} for arm in ALL_FOUR_ARMS}
    cal_gws = {gw for gw, _ in calendar}
    chip_flags = [gw in cal_gws for gw in range(1, 39)]

    # Load verified rolling trajectories
    rolling_trajs = {
        arm: _run_named_replay(arm, wides[arm], CACHE / "rolling" / arm, calendar, anchor, outcomes_by_gw)
        for arm in ALL_FOUR_ARMS
    }

    # Build tasks for paired solves
    paired_cache = CACHE / "paired_v2"
    tasks: list[tuple[str, str, int, ReplayState, pd.DataFrame, OutcomeBatch, tuple[tuple[int, Chip], ...], Path]] = []
    recs: dict[tuple[str, str, int], ReplayDeadlineRecord] = {}

    # Seed with existing rolling records
    for gw in range(1, 39):
        recs[("champion_states", BASE_ARM, gw)] = rolling_trajs[BASE_ARM].records[gw - 1]
        recs[("bucket_ab_states", "bucket_ab", gw)] = rolling_trajs["bucket_ab"].records[gw - 1]
        champ_state = rolling_trajs[BASE_ARM].records[gw - 1].pre_state
        ab_state = rolling_trajs["bucket_ab"].records[gw - 1].pre_state
        assert champ_state is not None and ab_state is not None
        for cand in CAND_ARMS:
            tasks.append(("champion_states", cand, gw, champ_state, wides[cand][gw], outcomes_by_gw[gw], calendar, paired_cache))
        tasks.append(("bucket_ab_states", BASE_ARM, gw, ab_state, wides[BASE_ARM][gw], outcomes_by_gw[gw], calendar, paired_cache))

    print(f"[check2] Running {len(tasks)} paired common-state solves (workers={workers})...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(_solve_paired_deadline_task, t) for t in tasks]):
            bank_name, arm, gw, rec = fut.result()
            assert rec.certificate.termination_status == "OPTIMAL" and rec.certificate.threads == 1
            recs[(bank_name, arm, gw)] = rec

    # Score 1gw and hgw_decayed (realized and blend50) + independent rolling comparison
    weekly_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    ind_ref_se: dict[str, float] = {}
    for cand in CAND_ARMS:
        for target in ("realized", "blend50"):
            c_vals: list[float] = []
            b_vals: list[float] = []
            xi_ovs: list[float] = []
            tr_ags: list[float] = []
            for gw in range(1, 39):
                rc = rolling_trajs[cand].records[gw - 1]
                rb = rolling_trajs[BASE_ARM].records[gw - 1]
                assert rc.pre_state is not None and rb.pre_state is not None
                if target == "realized":
                    cv, bv = float(rc.net_points), float(rb.net_points)
                else:
                    cv = _score_decision_blend50(rc.pre_state, rc.decision, rc.outcomes, blend_by_gw[gw])
                    bv = _score_decision_blend50(rb.pre_state, rb.decision, rb.outcomes, blend_by_gw[gw])
                c_vals.append(cv)
                b_vals.append(bv)
                xi_ovs.append(float(len(set(rc.decision.lineup.starters) & set(rb.decision.lineup.starters))))
                tr_ags.append(float(rc.decision.transfers == rb.decision.transfers))
                weekly_rows.append({
                    "arm": cand, "bank": "independent", "mode": "independent", "target": target,
                    "gw": gw, "candidate": round(cv, 4), "baseline": round(bv, 4), "delta": round(cv - bv, 4),
                    "xi_overlap": xi_ovs[-1], "transfer_agree": tr_ags[-1],
                })
            deltas = [c - b for c, b in zip(c_vals, b_vals, strict=True)]
            st = _series_stats(deltas, SEASON, list(range(1, 39)), chip_flags)
            if target == "realized":
                ind_ref_se[cand] = st["se_season_hac"]
            summary_rows.append({
                "arm": cand, "bank": "independent", "mode": "independent", "target": target,
                "sum_delta_raw_horizon": st["sum_delta"],
                **st,
                "se_ratio_vs_indep": round(st["se_season_hac"] / ind_ref_se[cand], 4),
                "var_reduction_pct": round(100.0 * (1.0 - (st["se_season_hac"] / ind_ref_se[cand]) ** 2), 2),
                "mean_xi_overlap": round(float(np.mean(xi_ovs)), 3),
                "transfer_agreement_pct": round(100.0 * float(np.mean(tr_ags)), 2),
                "sign_matches_indep_realized": True,
            })

    bank_specs = [
        ("champion_states", "bucket_a_only"),
        ("champion_states", "bucket_ab"),
        ("champion_states", "bucket_b_cons"),
        ("bucket_ab_states", "bucket_ab"),
    ]
    for bank_name, cand in bank_specs:
        precomputed: dict[tuple[str, int], tuple[float, float, float, float, float, float]] = {}
        for gw in range(1, 39):
            rc = recs[(bank_name, cand, gw)]
            rb = recs[(bank_name, BASE_ARM, gw)]
            assert rc.pre_state is not None and rb.pre_state is not None
            r1_c = float(rc.net_points)
            r1_b = float(rb.net_points)
            b1_c = _score_decision_blend50(rc.pre_state, rc.decision, rc.outcomes, blend_by_gw[gw])
            b1_b = _score_decision_blend50(rb.pre_state, rb.decision, rb.outcomes, blend_by_gw[gw])
            rh_c, bh_c, rh_sum_c, bh_sum_c = _rollout_fixed_plan(rc, wides[cand][gw], outcomes_by_gw, blend_by_gw)
            rh_b, bh_b, rh_sum_b, bh_sum_b = _rollout_fixed_plan(rb, wides[BASE_ARM][gw], outcomes_by_gw, blend_by_gw)
            precomputed[("1gw", gw)] = (r1_c, r1_b, b1_c, b1_b, r1_c - r1_b, b1_c - b1_b)
            precomputed[("hgw_decayed", gw)] = (rh_c, rh_b, bh_c, bh_b, rh_sum_c - rh_sum_b, bh_sum_c - bh_sum_b)

        for mode in ("1gw", "hgw_decayed"):
            for target in ("realized", "blend50"):
                c_vals = []
                b_vals = []
                raw_sum_diffs = []
                xi_ovs = []
                tr_ags = []
                for gw in range(1, 39):
                    rc = recs[(bank_name, cand, gw)]
                    rb = recs[(bank_name, BASE_ARM, gw)]
                    r_c, r_b, b_c, b_b, raw_r, raw_b = precomputed[(mode, gw)]
                    cv, bv = (r_c, r_b) if target == "realized" else (b_c, b_b)
                    raw_sum_diffs.append(raw_r if target == "realized" else raw_b)
                    c_vals.append(cv)
                    b_vals.append(bv)
                    xi_ovs.append(float(len(set(rc.decision.lineup.starters) & set(rb.decision.lineup.starters))))
                    tr_ags.append(float(rc.decision.transfers == rb.decision.transfers))
                    weekly_rows.append({
                        "arm": cand, "bank": bank_name, "mode": mode, "target": target,
                        "gw": gw, "candidate": round(cv, 4), "baseline": round(bv, 4), "delta": round(cv - bv, 4),
                        "xi_overlap": xi_ovs[-1], "transfer_agree": tr_ags[-1],
                    })
                deltas = [c - b for c, b in zip(c_vals, b_vals, strict=True)]
                st = _series_stats(deltas, SEASON, list(range(1, 39)), chip_flags)
                ref_se = ind_ref_se[cand]
                ratio = st["se_season_hac"] / ref_se
                ind_sign = rolling_trajs[cand].cumulative_net - rolling_trajs[BASE_ARM].cumulative_net
                summary_rows.append({
                    "arm": cand, "bank": bank_name, "mode": mode, "target": target,
                    "sum_delta_raw_horizon": round(float(sum(raw_sum_diffs)), 4),
                    **st,
                    "se_ratio_vs_indep": round(ratio, 4),
                    "var_reduction_pct": round(100.0 * (1.0 - ratio**2), 2),
                    "mean_xi_overlap": round(float(np.mean(xi_ovs)), 3),
                    "transfer_agreement_pct": round(100.0 * float(np.mean(tr_ags)), 2),
                    "sign_matches_indep_realized": bool((st["sum_delta"] < 0) == (ind_sign < 0)),
                })

    pd.DataFrame(weekly_rows).to_csv(OUT_DIR / "paired_weekly.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(OUT_DIR / "paired_summary.csv", index=False)
    print("[check2] Completed common-state paired evaluation.", flush=True)


def phase_check3(workers: int) -> None:
    _assert_s1_access()
    anchor, ref_cal = _load_meta()
    rules = get_rules(SEASON)
    validate_chip_calendar(rules, ref_cal)
    for cal_name, cal in ALT_CALENDARS.items():
        validate_chip_calendar(rules, cal)

    outcomes_by_gw, blend_by_gw, _ = _load_outcomes_and_blends()
    wides = {arm: {gw: _load_wide(arm, gw) for gw in range(1, 39)} for arm in ALL_FOUR_ARMS}

    cal_rows: list[dict[str, Any]] = []
    for gw, chip in ref_cal:
        cal_rows.append({"calendar": "track_b_reference", "gameweek": gw, "chip": chip, "included_in_k": False})
    for cal_name, cal in ALT_CALENDARS.items():
        for gw, chip in cal:
            cal_rows.append({"calendar": cal_name, "gameweek": gw, "chip": chip, "included_in_k": True})
    pd.DataFrame(cal_rows).to_csv(OUT_DIR / "chip_calendars.csv", index=False)

    tasks: list[tuple[str, dict[int, pd.DataFrame], Path, tuple[tuple[int, Chip], ...], OwnershipAnchor, dict[int, OutcomeBatch], str]] = []
    for cal_name, cal in ALT_CALENDARS.items():
        for arm in ALL_FOUR_ARMS:
            key = f"{cal_name}__{arm}"
            tasks.append((key, wides[arm], CACHE / "calendars" / key, cal, anchor, outcomes_by_gw, f"d1-cal-{key}"))

    print(f"[check3] Running {len(tasks)} multi-calendar rolling replays (workers={workers})...", flush=True)
    cal_trajs: dict[tuple[str, str], ReplayTrajectory] = {
        ("track_b_reference", arm): _run_named_replay(arm, wides[arm], CACHE / "rolling" / arm, ref_cal, anchor, outcomes_by_gw)
        for arm in ALL_FOUR_ARMS
    }
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(_run_replay_task, t) for t in tasks]):
            key, tr = fut.result()
            cal_name, arm = key.split("__", 1)
            cal_trajs[(cal_name, arm)] = tr

    weekly_rows: list[dict[str, Any]] = []
    totals_rows: list[dict[str, Any]] = []
    for cal_name in ("track_b_reference", *ALT_CALENDARS.keys()):
        base_t = cal_trajs[(cal_name, BASE_ARM)]
        for arm in ALL_FOUR_ARMS:
            tr = cal_trajs[(cal_name, arm)]
            rows = _trajectory_weekly_rows("arm", arm, tr, wides[arm], blend_by_gw, base_t, {"calendar": cal_name})
            weekly_rows.extend(rows)
            totals_rows.append({
                "calendar": cal_name,
                "arm": arm,
                "gross": tr.cumulative_gross,
                "hits": tr.cumulative_hits,
                "net": tr.cumulative_net,
                "delta_net": tr.cumulative_net - base_t.cumulative_net,
                "blend50_net": round(sum(r["blend50_net"] for r in rows), 2),
                "transfer_count": sum(len(r.decision.transfers) for r in tr.records),
                "mean_xi_overlap": round(float(np.mean([r["xi_overlap_vs_base"] for r in rows])), 3),
                "max_runtime_seconds": round(max(r["runtime_seconds"] for r in rows), 3),
            })

    df_tot = pd.DataFrame(totals_rows)
    df_week = pd.DataFrame(weekly_rows)
    df_week.to_csv(OUT_DIR / "calendar_weekly.csv", index=False)
    df_tot.to_csv(OUT_DIR / "calendar_totals.csv", index=False)

    spread_rows: list[dict[str, Any]] = []
    for arm in ALL_FOUR_ARMS:
        ref_row = df_tot[(df_tot["calendar"] == "track_b_reference") & (df_tot["arm"] == arm)].iloc[0]
        alt_df = df_tot[(df_tot["calendar"].isin(ALT_CALENDARS.keys())) & (df_tot["arm"] == arm)]
        all_df = df_tot[df_tot["arm"] == arm]
        alt_nets = alt_df["net"].astype(float).tolist()
        alt_deltas = alt_df["delta_net"].astype(float).tolist()
        all_deltas = all_df["delta_net"].astype(float).tolist()

        # Pairwise weekly delta correlation among K=3 alternatives
        series_map = {
            c: df_week[(df_week["calendar"] == c) & (df_week["arm"] == arm)].sort_values("gameweek")["delta_net"].to_numpy(dtype=float)
            for c in ALT_CALENDARS
        }
        corrs: list[float] = []
        cnames = list(ALT_CALENDARS.keys())
        for i in range(len(cnames)):
            for j in range(i + 1, len(cnames)):
                a, b = series_map[cnames[i]], series_map[cnames[j]]
                if np.std(a) > 1e-12 and np.std(b) > 1e-12:
                    corrs.append(float(np.corrcoef(a, b)[0, 1]))
        se_list = [
            38.0 * run_kendall_pw_hac_test(series_map[c].tolist(), alpha=0.05).standard_error
            for c in ALT_CALENDARS
        ]
        spread_rows.append({
            "arm": arm,
            "k_alternatives": len(ALT_CALENDARS),
            "reference_net": int(ref_row["net"]),
            "reference_delta_net": int(ref_row["delta_net"]),
            "alt_mean_net": round(float(np.mean(alt_nets)), 2),
            "alt_sd_net": round(float(np.std(alt_nets, ddof=1)), 2),
            "alt_mean_delta_net": round(float(np.mean(alt_deltas)), 2),
            "alt_sd_delta_net": round(float(np.std(alt_deltas, ddof=1)), 2),
            "alt_min_delta_net": int(min(alt_deltas)),
            "alt_max_delta_net": int(max(alt_deltas)),
            "alt_delta_range": int(max(alt_deltas) - min(alt_deltas)),
            "pooled_k4_mean_delta": round(float(np.mean(all_deltas)), 2),
            "pooled_k4_sd_delta": round(float(np.std(all_deltas, ddof=1)), 2),
            "pooled_k4_delta_range": int(max(all_deltas) - min(all_deltas)),
            "alternatives_with_win": int(sum(1 for d in alt_deltas if d > 0)),
            "alternatives_with_tie": int(sum(1 for d in alt_deltas if d == 0)),
            "alternatives_with_loss": int(sum(1 for d in alt_deltas if d < 0)),
            "mean_pairwise_weekly_delta_corr": round(float(np.mean(corrs)), 4) if corrs else np.nan,
            "alt_mean_se_season_hac": round(float(np.mean(se_list)), 2),
        })
    pd.DataFrame(spread_rows).to_csv(OUT_DIR / "calendar_spread.csv", index=False)
    print("[check3] Completed multi-calendar rolling replay variance sweep.", flush=True)


# ---------------------------------------------------------------------------
# Check 4: Research-only solver-decoupling prototypes + 0%-loss pruning parity
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RiskTerms:
    outfield_penalty: dict[tuple[int, int], float]
    bcover_contrib: dict[tuple[int, int], float]


def _extract_gw_probs(long_df: pd.DataFrame, weeks: list[int]) -> tuple[dict[tuple[int, int], float], dict[tuple[int, int], float]]:
    """Aggregate fixture-grain p_start and p_dnp to (player_id, gw)."""
    sub = long_df[long_df["gameweek_id"].isin(weeks)].copy()
    sub["p_start"] = pd.to_numeric(sub["p_start"], errors="coerce").fillna(0.0).clip(0.0, 1.0)
    sub["p_dnp"] = pd.to_numeric(sub["p_dnp"], errors="coerce").fillna(1.0).clip(0.0, 1.0)
    sub["one_minus_start"] = 1.0 - sub["p_start"]
    grp = sub.groupby(["player_id", "gameweek_id"], as_index=False).agg(
        prod_no_start=("one_minus_start", "prod"),
        prod_dnp=("p_dnp", "prod"),
    )
    p_start_map: dict[tuple[int, int], float] = {}
    p_dnp_map: dict[tuple[int, int], float] = {}
    for _, r in grp.iterrows():
        key = (int(r["player_id"]), int(r["gameweek_id"]))
        p_start_map[key] = float(1.0 - r["prod_no_start"])
        p_dnp_map[key] = float(r["prod_dnp"])
    return p_start_map, p_dnp_map


def _compute_risk_terms(
    variant: str,
    players: dict[int, Player],
    xmins: dict[tuple[int, int], float],
    weeks: list[int],
    long_df: pd.DataFrame | None = None,
) -> RiskTerms:
    out_pen: dict[tuple[int, int], float] = {}
    bc_con: dict[tuple[int, int], float] = {}
    p_start_map: dict[tuple[int, int], float] = {}
    p_dnp_map: dict[tuple[int, int], float] = {}
    if variant == "prob_risk":
        assert long_df is not None
        p_start_map, p_dnp_map = _extract_gw_probs(long_df, weeks)

    for pid, pl in players.items():
        is_outfield = pl.position != "GK"
        for gw in weeks:
            m = xmins[pid, gw]
            if variant in ("native_65", "step_68", "step_70", "step_72"):
                thr = 65.0 if variant == "native_65" else float(variant.split("_", 1)[1])
                out_pen[pid, gw] = 10.0 if (is_outfield and m < thr) else 0.0
                bc_con[pid, gw] = 1.0 if m >= thr else 0.0
            elif variant == "ramp_soft":
                m_clip = min(75.0, max(45.0, m))
                out_pen[pid, gw] = (10.0 * (75.0 - m_clip) / 30.0) if is_outfield else 0.0
                bc_con[pid, gw] = (m_clip - 45.0) / 30.0
            elif variant == "ramp_5band":
                m_clip = round(min(75.0, max(45.0, m)) / 7.5) * 7.5
                out_pen[pid, gw] = (10.0 * (75.0 - m_clip) / 30.0) if is_outfield else 0.0
                bc_con[pid, gw] = (m_clip - 45.0) / 30.0
            elif variant in ("floor_ramp_35_65", "floor_ramp_40_65"):
                width = 30.0 if variant == "floor_ramp_35_65" else 25.0
                lower = 65.0 - width
                out_pen[pid, gw] = (10.0 * min(1.0, max(0.0, (65.0 - m) / width))) if is_outfield else 0.0
                bc_con[pid, gw] = min(1.0, max(0.0, (m - lower) / width))
            elif variant == "prob_risk":
                ps = p_start_map.get((pid, gw), 0.0)
                pdnp = p_dnp_map.get((pid, gw), 1.0)
                out_pen[pid, gw] = (6.0 * max(0.0, 0.80 - ps) / 0.80 + 4.0 * pdnp) if is_outfield else 0.0
                bc_con[pid, gw] = 1.0 - pdnp
            else:
                raise ValueError(f"Unknown risk variant: {variant}")
    return RiskTerms(outfield_penalty=out_pen, bcover_contrib=bc_con)


def _dominates_variant(
    a: int,
    b: int,
    players: dict[int, Player],
    xp: dict[tuple[int, int], float],
    risk: RiskTerms,
    weeks: list[int],
) -> bool:
    if players[a].market > players[b].market:
        return False
    if any(xp[a, gw] < xp[b, gw] for gw in weeks):
        return False
    if any(risk.outfield_penalty[a, gw] > risk.outfield_penalty[b, gw] for gw in weeks):
        return False
    if any(risk.bcover_contrib[a, gw] < risk.bcover_contrib[b, gw] for gw in weeks):
        return False
    identical = (
        players[a].market == players[b].market
        and all(xp[a, gw] == xp[b, gw] for gw in weeks)
        and all(risk.outfield_penalty[a, gw] == risk.outfield_penalty[b, gw] for gw in weeks)
        and all(risk.bcover_contrib[a, gw] == risk.bcover_contrib[b, gw] for gw in weeks)
    )
    return (not identical) or (a < b)


def _exact_undominated_ids_variant(
    state: ReplayState,
    players: dict[int, Player],
    xp: dict[tuple[int, int], float],
    risk: RiskTerms,
    weeks: list[int],
) -> list[int]:
    k_by_pos: dict[Position, int] = {"GK": 2, "D": 3, "M": 3, "F": 3}
    owned_set = {p.player_id for p in state.squad}
    by_pc: dict[tuple[Position, int], list[int]] = {}
    for p, pl in players.items():
        by_pc.setdefault((pl.position, pl.club), []).append(p)
    kept: list[int] = []
    for (pos, _), group in by_pc.items():
        k = k_by_pos[pos]
        elig = sorted(p for p in group if p not in owned_set and players[p].purchase_eligible)
        for p in group:
            if p in owned_set:
                kept.append(p)
                continue
            if not players[p].purchase_eligible:
                continue
            if sum(1 for a in elig if a != p and _dominates_variant(a, p, players, xp, risk, weeks)) < k:
                kept.append(p)
    return sorted(kept)


def _seed_candidate_ids_variant(
    state: ReplayState,
    ids: list[int],
    players: dict[int, Player],
    xp: dict[tuple[int, int], float],
    risk: RiskTerms,
    weeks: list[int],
) -> list[int]:
    owned_set = {p.player_id for p in state.squad}
    tot_ev = {p: sum(xp[p, gw] for gw in weeks) for p in ids}
    nailed_cnt = {p: sum(1 for gw in weeks if risk.bcover_contrib[p, gw] >= 0.999999) for p in ids}
    all_nailed = sorted(
        (p for p in ids if nailed_cnt[p] == len(weeks)),
        key=lambda p: (players[p].market, -tot_ev[p], p),
    )[:_SEED_TOP_NAILED]
    top_ev = sorted(ids, key=lambda p: (-tot_ev[p], p))[:_SEED_TOP_EV]
    return sorted(owned_set | set(all_nailed) | set(top_ev))


def _build_research_milp(
    state: ReplayState,
    weeks: list[int],
    players: dict[int, Player],
    xp: dict[tuple[int, int], float],
    risk: RiskTerms,
    ids: list[int],
    options: dict[str, Any],
    chip_by_gw: dict[int, Chip],
    *,
    target_gap: float,
    time_limit: float,
    disable_submip: bool,
) -> tuple[highspy.Highs, dict[str, Any], float]:
    rules = get_rules(state.rules_version)
    asm_t0 = time.perf_counter()
    gks = [p for p in ids if players[p].position == "GK"]
    outfield = [p for p in ids if players[p].position != "GK"]
    owned = {p.player_id: p for p in state.squad}
    owned_ids = [p for p in ids if p in owned]

    model = highspy.Highs()
    model.setOptionValue("output_flag", False)
    model.setOptionValue("threads", 1)
    model.setOptionValue("random_seed", 42)
    model.setOptionValue("mip_rel_gap", target_gap)
    model.setOptionValue("mip_abs_gap", 1e-7)
    model.setOptionValue("time_limit", max(1e-3, time_limit))
    if disable_submip:
        _set_highs_heuristics(model, enabled=False)
    total = model.qsum

    def binary(name: str, *sets: Any) -> Any:
        return model.addVariables(*sets, lb=0, ub=1, type=highspy.HighsVarType.kInteger, name_prefix=name)

    nonfirst_bb_weeks = {gw for gw in weeks[1:] if chip_by_gw.get(gw) == "bench_boost"}
    non_bb_bench_weeks = [gw for gw in weeks if gw not in nonfirst_bb_weeks]
    start, captain, vice = binary("start_", ids, weeks), binary("captain_", ids, weeks), binary("vice_", ids, weeks)
    bench0 = binary("bench0_", gks, non_bb_bench_weeks) if non_bb_bench_weeks else {}
    bench_out = binary("bencho_", outfield, non_bb_bench_weeks, (1, 2, 3)) if non_bb_bench_weeks else {}
    old, sell_old = binary("old_", owned_ids, weeks), binary("sold_", owned_ids, weeks)
    new, buy, sell_new = binary("new_", ids, weeks), binary("buy_", ids, weeks), binary("snew_", ids, weeks)
    fh_weeks = [gw for gw in weeks if chip_by_gw.get(gw) == "free_hit"]
    active_old_fh = binary("aold_", owned_ids, fh_weeks) if fh_weeks else {}
    active_new_fh = binary("anew_", ids, fh_weeks) if fh_weeks else {}

    bank = model.addVariables(weeks, lb=0)
    ft_states = list(range(rules.free_transfer_cap + 1))
    ft = model.addVariables([*weeks, weeks[-1] + 1], ft_states, lb=0, ub=1, type=highspy.HighsVarType.kInteger)
    joints: dict[int, dict[tuple[int, int], Any]] = {}
    cover_vars: dict[int, Any] = {}
    slack_vars: dict[tuple[int, int], Any] = {}
    week_objectives: list[Any] = []
    ft_value = {f: sum(float(options["ft_value_list"].get(str(n), 1.5)) for n in range(f + 1)) for f in ft_states}
    raw_hold_w = options.get("spare_ft_hold_weight")
    spare_ft_hold_weight = DEFAULT_STRATEGIC_SPARE_FT_HOLD_WEIGHT if raw_hold_w is None else float(raw_hold_w)
    ft_hold_weights = {f: spare_ft_hold_weight * max(0.0, ft_value[f] - ft_value[1]) for f in ft_states}
    clubs = sorted({p.club for p in players.values()})
    held_club_counts: Counter[int] = Counter(p.club for p in state.squad)
    club_excess = {club: max(0, held_club_counts.get(club, 0) - 3) for club in clubs} if state.deadline > 1 else {}
    has_club_overage = any(v > 0 for v in club_excess.values())
    no_transfer = binary("notr_", [gw for gw in weeks if chip_by_gw.get(gw) != "free_hit"]) if has_club_overage else {}
    hit_lim = int(options["weekly_hit_limit"])
    cum_nonfree_buys: list[Any] = []
    max_ft = state.free_transfers
    block_cap = state.free_transfers
    has_free_so_far = False
    weights = (0.03, 0.21, 0.06, 0.002)

    for gw in weeks:
        chip = chip_by_gw.get(gw)
        free = chip in ("wildcard", "free_hit")
        if free:
            has_free_so_far = True
        prior_bank = state.bank if gw == state.deadline else bank[gw - 1]
        active: dict[int, Any] = {}
        for p in ids:
            prev_n = 0 if gw == state.deadline else new[p, gw - 1]
            prev_o = (1 if gw == state.deadline else old[p, gw - 1]) if p in owned else 0
            if gw == 1 or not players[p].purchase_eligible:
                model.addConstr(buy[p, gw] == 0)
            if gw == state.deadline:
                model.addConstr(sell_new[p, gw] == 0)
                if p in owned:
                    model.addConstr(buy[p, gw] == 0)
            if gw == 1 and p in owned:
                model.addConstr(sell_old[p, gw] == 0)
            model.addConstr(sell_new[p, gw] <= prev_n)
            a_new_expr = prev_n - sell_new[p, gw] + buy[p, gw]
            if chip == "free_hit":
                model.addConstr(active_new_fh[p, gw] == a_new_expr)
                model.addConstr(new[p, gw] == prev_n)
                a_new = active_new_fh[p, gw]
            else:
                model.addConstr(new[p, gw] == a_new_expr)
                a_new = new[p, gw]
            if p in owned:
                model.addConstr(sell_old[p, gw] <= prev_o)
                a_old_expr = prev_o - sell_old[p, gw]
                if chip == "free_hit":
                    model.addConstr(active_old_fh[p, gw] == a_old_expr)
                    model.addConstr(old[p, gw] == prev_o)
                    a_old = active_old_fh[p, gw]
                else:
                    model.addConstr(old[p, gw] == a_old_expr)
                    a_old = old[p, gw]
                model.addConstr(buy[p, gw] + prev_o + prev_n <= 1)
                active[p] = a_old + a_new
                model.addConstr(active[p] <= 1)
            else:
                model.addConstr(buy[p, gw] + prev_n <= 1)
                active[p] = a_new
            if gw in nonfirst_bb_weeks:
                model.addConstr(start[p, gw] <= active[p])
            elif players[p].position == "GK":
                model.addConstr(start[p, gw] + bench0[p, gw] == active[p])
            else:
                model.addConstr(start[p, gw] + bench_out[p, gw, 1] + bench_out[p, gw, 2] + bench_out[p, gw, 3] == active[p])
            model.addConstr(captain[p, gw] + vice[p, gw] <= start[p, gw])

        cash = prior_bank + total(selling_price(owned[p].purchase, owned[p].market) * sell_old[p, gw] for p in owned_ids)
        cash += total(players[p].market * (sell_new[p, gw] - buy[p, gw]) for p in ids)
        model.addConstr(cash >= 0)
        model.addConstr(bank[gw] == (prior_bank if chip == "free_hit" else cash))
        for position, count in (("GK", 2), ("D", 5), ("M", 5), ("F", 3)):
            model.addConstr(total(active[p] for p in ids if players[p].position == position) == count)
        for position, low, high in (("GK", 1, 1), ("D", 3, 5), ("M", 2, 5), ("F", 1, 3)):
            count = total(start[p, gw] for p in ids if players[p].position == position)
            model.addConstr(count >= low)
            model.addConstr(count <= high)
        model.addConstr(total(start[p, gw] for p in ids) == 11)
        model.addConstr(total(captain[p, gw] for p in ids) == 1)
        model.addConstr(total(vice[p, gw] for p in ids) == 1)
        if gw not in nonfirst_bb_weeks:
            model.addConstr(total(bench0[p, gw] for p in gks) == 1)
            for slot in (1, 2, 3):
                model.addConstr(total(bench_out[p, gw, slot] for p in outfield) == 1)

        model.addConstr(total(ft[gw, f] for f in ft_states) == 1)
        if gw == state.deadline:
            model.addConstr(ft[gw, state.free_transfers] == 1)
        valid_ft = [0] if gw == 1 else list(range(1, rules.free_transfer_cap + 1))
        choices = [(f, n) for f in valid_ft for n in range(1 if gw == 1 else 16) if free or max(n - f, 0) <= hit_lim]
        jvars = {(f, n): model.addVariable(lb=0, ub=1, type=highspy.HighsVarType.kInteger) for f, n in choices}
        joints[gw] = jvars
        model.addConstr(total(jvars.values()) == 1)
        gw_buys = total(buy[p, gw] for p in ids)
        model.addConstr(total(n * v for (_, n), v in jvars.items()) == gw_buys)
        allow_hold_overage = has_club_overage and chip != "free_hit"
        if allow_hold_overage:
            model.addConstr(gw_buys <= 15 * (1 - no_transfer[gw]))
            model.addConstr(gw_buys >= 1 - 15 * no_transfer[gw])
        for club in clubs:
            excess = club_excess.get(club, 0)
            club_limit: Any = 3 + excess * no_transfer[gw] if allow_hold_overage and excess > 0 else 3
            model.addConstr(total(active[p] for p in ids if players[p].club == club) <= club_limit)
        if not free and not has_free_so_far:
            if gw > 1:
                model.addConstr(gw_buys <= min(15, rules.free_transfer_cap + hit_lim, max_ft + hit_lim))
                cum_nonfree_buys.append(gw_buys)
                if hit_lim == 0:
                    model.addConstr(total(cum_nonfree_buys) <= block_cap)
            if gw == 1:
                max_ft = 1
                block_cap = 1
                cum_nonfree_buys.clear()
            elif rules.afcon_gw15_topup and gw == 15:
                max_ft = 5
                block_cap = 5
                cum_nonfree_buys.clear()
            else:
                max_ft = min(rules.free_transfer_cap, max_ft + 1)
                block_cap += 1
        for f in ft_states:
            model.addConstr(total(v for (previous, _), v in jvars.items() if previous == f) == ft[gw, f])
            model.addConstr(
                ft[gw + 1, f] == total(v for (previous, n), v in jvars.items() if next_free_transfers(rules, previous, n, chip, gw) == f)
            )

        paid = total((0 if free else max(n - f, 0)) * v for (f, n), v in jvars.items())
        ft_use = total(n * v for (_, n), v in jvars.items()) if not free else 0
        scoring_lineup = {p: active[p] if chip == "bench_boost" else start[p, gw] for p in ids}
        floor_penalty = total(risk.outfield_penalty[p, gw] * scoring_lineup[p] for p in outfield if risk.outfield_penalty[p, gw] > 0.0)
        cover = model.addVariable(lb=0)
        cover_vars[gw] = cover
        model.addConstr(
            cover + total(risk.bcover_contrib[p, gw] * active[p] for p in ids if risk.bcover_contrib[p, gw] > 0.0)
            >= float(options["bench_cover_min"])
        )
        stack: list[Any] = []
        for club in clubs:
            slack = model.addVariable(lb=0)
            model.addConstr(total(scoring_lineup[p] for p in ids if players[p].club == club and players[p].position in ("GK", "D")) <= int(options["def_stack_cap"]) + slack)
            stack.append(slack)
            slack_vars[gw, club] = slack
        gk_cost = 0 if free else float(options["gk_transfer_friction"]) * total(buy[p, gw] for p in gks)
        if chip == "bench_boost":
            score = total(xp[p, gw] * (active[p] + captain[p, gw] + 0.1 * vice[p, gw]) for p in ids)
        else:
            score = total(
                xp[p, gw]
                * (
                    start[p, gw]
                    + (2 if chip == "triple_captain" else 1) * captain[p, gw]
                    + 0.1 * vice[p, gw]
                    + (weights[0] * bench0[p, gw] if players[p].position == "GK" else total(weights[b] * bench_out[p, gw, b] for b in (1, 2, 3)))
                )
                for p in ids
            )
        ft_gain = total(ft_value[f] * ft[gw + 1, f] for f in ft_states) - total(ft_value[f] * ft[gw, f] for f in ft_states)
        if options.get("ft_value_list") and gw < weeks[-1] and not free:
            ft_gain += total(
                ft_hold_weights[next_f] * v
                for (previous, n), v in jvars.items()
                if (next_f := next_free_transfers(rules, previous, n, chip, gw)) >= 2
                and not (gw > 1 and not (rules.afcon_gw15_topup and gw == 15) and max(previous - n, 0) + 1 > rules.free_transfer_cap)
            )
        objective = score - float(options["hit_hurdle"]) * paid - float(options["ft_use_penalty"]) * ft_use
        objective += ft_gain + 0.008 * bank[gw] - floor_penalty - abs(float(options["bench_cover_penalty"])) * cover
        objective -= abs(float(options["def_stack_penalty"])) * total(stack) + gk_cost
        week_objectives.append(float(options["decay_base"]) ** (gw - state.deadline) * objective)

    model.setObjective(total(week_objectives), sense=highspy.ObjSense.kMaximize)
    asm_elapsed = round(time.perf_counter() - asm_t0, 6)
    handles = {
        "start": start, "captain": captain, "vice": vice,
        "bench0": bench0, "bench_out": bench_out, "old": old, "sell_old": sell_old,
        "new": new, "buy": buy, "sell_new": sell_new, "active_old_fh": active_old_fh,
        "active_new_fh": active_new_fh, "bank": bank, "ft": ft,
        "cover": cover_vars, "slack": slack_vars, "j": joints, "no_transfer": no_transfer,
    }
    return model, handles, asm_elapsed


def _lp_kernel_variant(
    state: ReplayState,
    ids: list[int],
    weeks: list[int],
    players: dict[int, Player],
    xp: dict[tuple[int, int], float],
    risk: RiskTerms,
    options: dict[str, Any],
    chip_by_gw: dict[int, Chip],
    *,
    time_limit: float,
) -> tuple[list[int], float, float]:
    lp_model, lp_vars, lp_asm = _build_research_milp(
        state, weeks, players, xp, risk, ids, options, chip_by_gw,
        target_gap=0.0, time_limit=time_limit, disable_submip=False,
    )
    lp_model.setOptionValue("solve_relaxation", True)
    lp_model.run()
    lp_run = float(lp_model.getRunTime())
    owned_set = {p.player_id for p in state.squad}
    lp_sol_obj = lp_model.getSolution()
    if not lp_sol_obj.value_valid:
        return _seed_candidate_ids_variant(state, ids, players, xp, risk, weeks), lp_run, lp_asm
    lp_sol = lp_sol_obj.col_value
    active_lp: set[int] = set()
    for p in ids:
        activity = 0.0
        for gw in weeks:
            for key in ("new", "buy", "active_new_fh", "start"):
                if (p, gw) in lp_vars[key]:
                    activity += float(lp_sol[lp_vars[key][p, gw].index])
        if activity > 1e-4:
            active_lp.add(p)
    extras: set[int] = set(owned_set) | active_lp
    tot_ev = {p: sum(xp[p, gw] for gw in weeks) for p in ids}
    if lp_sol_obj.dual_valid and len(lp_sol_obj.col_dual) == lp_model.getNumCol():
        col_dual = lp_sol_obj.col_dual

        def _gw_rc(p: int, gw: int) -> float:
            rc = float(col_dual[lp_vars["buy"][p, gw].index]) if (p, gw) in lp_vars["buy"] else 0.0
            if (p, gw) in lp_vars["active_new_fh"]:
                return rc + float(col_dual[lp_vars["active_new_fh"][p, gw].index])
            if (p, gw) in lp_vars["new"]:
                return rc + float(col_dual[lp_vars["new"][p, gw].index])
            return rc

        rc_sum = {p: sum(_gw_rc(p, gw) for gw in weeks) for p in ids if p not in extras}
        for pos in sorted({players[p].position for p in rc_sum}):
            pos_cands = sorted((p for p in rc_sum if players[p].position == pos), key=lambda p: (-rc_sum[p], -tot_ev[p], p))
            extras.update(pos_cands[:_LP_KERNEL_TOP_RC_PER_POS])
    top_ev = sorted(ids, key=lambda p: (-tot_ev[p], p))[:_LP_KERNEL_TOP_EV]
    return sorted(extras | set(top_ev)), lp_run, lp_asm


def _solve_variant(
    state: ReplayState,
    horizon: int,
    forecast_df: pd.DataFrame,
    options: dict[str, Any],
    *,
    variant: str,
    long_df: pd.DataFrame | None = None,
    disable_pruning: bool = False,
) -> tuple[Decision, SolverCertificate, dict[str, Any]]:
    rules = get_rules(state.rules_version)
    calendar = cast(tuple[tuple[int, Chip], ...], tuple(tuple(item) for item in options.get("chip_calendar", ())))
    chip_by_gw = dict(calendar)
    solve_t0 = time.perf_counter()
    players, xp, xmins = _forecast_universe(state, horizon, forecast_df)
    weeks = list(range(state.deadline, state.deadline + horizon))
    risk = _compute_risk_terms(variant, players, xmins, weeks, long_df)

    owned_set = {p.player_id for p in state.squad}
    raw_pool_size = sum(1 for p in players if (p in owned_set or players[p].purchase_eligible))
    if disable_pruning:
        ids = sorted(p for p in players if (p in owned_set or players[p].purchase_eligible))
    else:
        ids = _exact_undominated_ids_variant(state, players, xp, risk, weeks)
    pruning_pool_size = len(ids)

    target_gap = float(options.get("target_gap", 0.0))
    total_limit = float(options.get("time_limit_seconds", 600.0))
    seed_run_time = 0.0
    total_assembly_seconds = 0.0
    seed_model: highspy.Highs | None = None
    seed_vars: dict[str, Any] | None = None
    has_start = False
    if len(ids) > _SEED_MIN_CANDIDATES and total_limit >= _SEED_MIN_BUDGET_SECONDS:
        has_free_chip = any(chip_by_gw.get(gw) in ("wildcard", "free_hit") for gw in weeks)
        if has_free_chip:
            seed_ids, lp_run_time, lp_asm = _lp_kernel_variant(
                state, ids, weeks, players, xp, risk, options, chip_by_gw,
                time_limit=min(_LP_TIME_CAP, _LP_TIME_FRACTION * total_limit),
            )
            seed_run_time += lp_run_time
            total_assembly_seconds += lp_asm
            seed_gap = max(target_gap, _LP_KERNEL_GAP)
            seed_budget = min(_SEED_AFTER_LP_CAP, max(_SEED_AFTER_LP_MIN, _SEED_AFTER_LP_FRACTION * (total_limit - seed_run_time)))
        else:
            seed_ids = _seed_candidate_ids_variant(state, ids, players, xp, risk, weeks)
            seed_gap = max(target_gap, _HEURISTIC_SEED_GAP)
            seed_budget = min(_SEED_TIME_CAP, _SEED_TIME_FRACTION * total_limit)
        seed_model, seed_vars, seed_asm = _build_research_milp(
            state, weeks, players, xp, risk, seed_ids, options, chip_by_gw,
            target_gap=seed_gap, time_limit=seed_budget, disable_submip=False,
        )
        total_assembly_seconds += seed_asm
        seed_model.run()
        seed_run_time += float(seed_model.getRunTime())
        has_start = seed_model.getSolution().value_valid and seed_model.getInfo().primal_solution_status == highspy.SolutionStatus.kSolutionStatusFeasible

    elapsed_wall = time.perf_counter() - solve_t0
    remaining_budget = max(1e-3, min(total_limit - seed_run_time - 0.5, total_limit - elapsed_wall)) if seed_model is not None else max(1e-3, total_limit)
    model, hvars, full_asm = _build_research_milp(
        state, weeks, players, xp, risk, ids, options, chip_by_gw,
        target_gap=target_gap, time_limit=remaining_budget, disable_submip=has_start,
    )
    assembly_time_seconds = round(total_assembly_seconds + full_asm, 6)
    if has_start and seed_model is not None and seed_vars is not None:
        if not _inject_mip_start(seed_model, seed_vars, model, hvars):
            _set_highs_heuristics(model, enabled=True)
    model.run()
    wall_seconds = round(time.perf_counter() - solve_t0, 6)

    info = model.getInfo()
    status = model.getModelStatus()
    if not model.getSolution().value_valid or info.primal_solution_status != highspy.SolutionStatus.kSolutionStatusFeasible:
        raise UncertifiedSolveError(f"Solve failed ({variant}): {model.modelStatusToString(status)}")

    decision, plans = extract_native_solution(model, hvars, state, weeks, ids, players, chip_by_gw, rules)
    objective_value, bound = model.getObjectiveValue(), float(info.mip_dual_bound)
    status_str = (
        "OPTIMAL"
        if status == highspy.HighsModelStatus.kOptimal
        else ("TIME_LIMIT" if status == highspy.HighsModelStatus.kTimeLimit else model.modelStatusToString(status).upper().replace(" ", "_"))
    )
    cert = SolverCertificate(
        True,
        objective_value,
        bound,
        abs(bound - objective_value),
        float(info.mip_gap),
        status_str,
        round(seed_run_time + float(model.getRunTime()), 6),
        1,
        42,
        f"highs-{model.version()}-research-{variant}",
        "certified" if status == highspy.HighsModelStatus.kOptimal else "time_capped",
        {**options, "variant": variant, "assembly_time_seconds": assembly_time_seconds, "plans": plans},
        solver_binary_sha256=replay_solver_binary_sha256(),
    )
    gw0 = weeks[0]
    col_vals = list(model.getSolution().col_value)
    scored_pids = (
        decision.lineup.starters + decision.lineup.bench
        if chip_by_gw.get(gw0) == "bench_boost"
        else decision.lineup.starters
    )
    starter_pen = sum(
        risk.outfield_penalty[pid, gw0]
        for pid in scored_pids
        if players[pid].position != "GK"
    )
    cover_slack = float(col_vals[hvars["cover"][gw0].index])
    diag = {
        "raw_pool_size": raw_pool_size,
        "pruning_pool_size": pruning_pool_size,
        "assembly_seconds": assembly_time_seconds,
        "wall_seconds": wall_seconds,
        "starter_risk_penalty": round(starter_pen, 4),
        "bench_cover_slack": round(cover_slack, 4),
    }
    return decision, cert, diag


def _risk_panel_task(
    payload: tuple[str, str, int, ReplayState, OutcomeBatch, dict[int, float], tuple[tuple[int, Chip], ...]],
) -> dict[str, Any]:
    arm, variant, gw, pre_state, outcomes_batch, blend_values, calendar = payload
    cache_file = CACHE / "risk_v2" / f"{arm}__{variant}__gw{gw:02d}.json"
    if cache_file.is_file():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    wide_df = _load_wide(arm, gw)
    long_df = _load_long(arm, gw)
    eff_horizon = clipped_replay_horizon(gw, last_gw=38, horizon=DEFAULT_HORIZON)
    options = get_strategic_replay_options(eff_horizon, rules_version=SEASON)
    options.update(chip_calendar=calendar, target_gap=0.0, time_limit_seconds=DEFAULT_CERTIFIED_TIME_LIMIT_SECONDS)
    decision, cert, diag = _solve_variant(pre_state, eff_horizon, wide_df, options, variant=variant, long_df=long_df)
    assert cert.termination_status == "OPTIMAL" and cert.threads == 1 and cert.relative_gap <= 1e-8
    tr = transition(pre_state, decision, outcomes_batch)
    blend_net = _score_decision_blend50(pre_state, decision, outcomes_batch, blend_values)

    out_map = dict(outcomes_batch.outcomes)
    wide_idx = wide_df.set_index("player_id")
    sub65_out = sum(
        1 for pid in decision.lineup.starters
        if int(wide_idx.loc[pid, "position_id"]) in (2, 3, 4) and float(wide_idx.loc[pid, f"{gw}_xMins"]) < 65.0
    )
    no_show = sum(1 for pid in decision.lineup.starters if out_map[pid].minutes == 0)
    sub60_act = sum(1 for pid in decision.lineup.starters if out_map[pid].minutes < 60)

    row = {
        "arm": arm,
        "variant": variant,
        "gw": gw,
        "horizon": eff_horizon,
        "threads": cert.threads,
        "target_gap": 0.0,
        "exact": True,
        "termination_status": cert.termination_status,
        "relative_gap": cert.relative_gap,
        "objective": round(cert.objective, 6),
        "raw_pool_size": diag["raw_pool_size"],
        "pruning_pool_size": diag["pruning_pool_size"],
        "prune_pct": round(100.0 * (1.0 - diag["pruning_pool_size"] / diag["raw_pool_size"]), 2),
        "assembly_seconds": diag["assembly_seconds"],
        "solver_seconds": cert.runtime_seconds,
        "wall_seconds": diag["wall_seconds"],
        "realized_net": int(tr.net),
        "blend50_net": round(blend_net, 4),
        "starter_risk_penalty": diag["starter_risk_penalty"],
        "bench_cover_slack": diag["bench_cover_slack"],
        "sub65_outfield_starters": sub65_out,
        "no_show_starters": no_show,
        "sub60_actual_starters": sub60_act,
        "transfers_count": len(decision.transfers),
        "starters": list(decision.lineup.starters),
        "state_hash": state_hash(pre_state),
    }
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(row, sort_keys=True), encoding="utf-8")
    return row


def _pruning_parity_task(payload: tuple[str, int, ReplayState, tuple[tuple[int, Chip], ...]]) -> dict[str, Any]:
    variant, gw, pre_state, calendar = payload
    wide_df = _load_wide("SP_Soft_Shield_M1", gw)
    long_df = _load_long("SP_Soft_Shield_M1", gw)
    eff_horizon = clipped_replay_horizon(gw, last_gw=38, horizon=DEFAULT_HORIZON)
    options = get_strategic_replay_options(eff_horizon, rules_version=SEASON)
    options.update(chip_calendar=calendar, target_gap=0.0, time_limit_seconds=DEFAULT_CERTIFIED_TIME_LIMIT_SECONDS)
    _, cert_p, diag_p = _solve_variant(pre_state, eff_horizon, wide_df, options, variant=variant, long_df=long_df, disable_pruning=False)
    _, cert_u, diag_u = _solve_variant(pre_state, eff_horizon, wide_df, options, variant=variant, long_df=long_df, disable_pruning=True)
    diff = abs(cert_p.objective - cert_u.objective)
    assert cert_p.termination_status == "OPTIMAL" and cert_u.termination_status == "OPTIMAL"
    assert diff <= 1e-5, f"Pruning parity violation on {variant} GW{gw}: {diff}"
    return {
        "arm": "SP_Soft_Shield_M1",
        "variant": variant,
        "gw": gw,
        "raw_pool_size": diag_p["raw_pool_size"],
        "pruning_pool_size": diag_p["pruning_pool_size"],
        "pruned_objective": round(cert_p.objective, 6),
        "unpruned_objective": round(cert_u.objective, 6),
        "abs_obj_diff": round(diff, 9),
        "pruned_wall_seconds": diag_p["wall_seconds"],
        "unpruned_wall_seconds": diag_u["wall_seconds"],
        "parity_pass": True,
    }


def _run_variant_rolling_task(
    payload: tuple[str, str, tuple[tuple[int, Chip], ...], OwnershipAnchor, dict[int, OutcomeBatch]],
) -> dict[str, Any]:
    arm, variant, calendar, anchor, outcomes_by_gw = payload
    wides = {gw: _load_wide(arm, gw) for gw in range(1, 39)}
    longs = {gw: _load_long(arm, gw) for gw in range(1, 39)}

    def _solve_fn(state: ReplayState, horizon: int, forecast_df: pd.DataFrame, options: dict[str, Any]) -> tuple[Decision, SolverCertificate]:
        dec, cert, _ = _solve_variant(state, horizon, forecast_df, options, variant=variant, long_df=longs[state.deadline])
        return dec, cert

    _solve_fn.__module__ = "backtesting.native_transfer_solver"

    cp_dir = CACHE / "risk_rolling" / f"{variant}__{arm}"
    traj = run_rolling_replay(
        f"{variant}__{arm}",
        SEASON,
        anchor,
        lambda gw, _state: wides[gw],
        lambda gw: outcomes_by_gw[gw],
        horizon=DEFAULT_HORIZON,
        end_gw=38,
        solve_fn=_solve_fn,
        policy=QualityPolicy(mode="certified", target_gap=0.0, time_limit_seconds=DEFAULT_CERTIFIED_TIME_LIMIT_SECONDS),
        checkpoint_dir=cp_dir,
        model_version_hash=f"d1-risk-{variant}-{arm}",
        protocol_hash=f"{PROTOCOL_HASH}-{variant}",
        chip_calendar=calendar,
    )
    traj.audit_reconstructed_net_score()
    assert len(traj.records) == 38
    assert all(r.execution_status == "SUCCESS" and r.certificate.termination_status == "OPTIMAL" for r in traj.records)
    no_shows = 0
    sub60 = 0
    for rec in traj.records:
        omap = dict(rec.outcomes.outcomes)
        no_shows += sum(1 for pid in rec.decision.lineup.starters if omap[pid].minutes == 0)
        sub60 += sum(1 for pid in rec.decision.lineup.starters if omap[pid].minutes < 60)
    return {
        "variant": variant,
        "arm": arm,
        "gross": traj.cumulative_gross,
        "hits": traj.cumulative_hits,
        "net": traj.cumulative_net,
        "optimal_gws": 38,
        "transfers": sum(len(r.decision.transfers) for r in traj.records),
        "no_show_starters": no_shows,
        "sub60_actual_starters": sub60,
        "total_solver_seconds": round(sum(r.certificate.runtime_seconds for r in traj.records), 2),
        "max_gw_solver_seconds": round(max(r.certificate.runtime_seconds for r in traj.records), 2),
    }


def phase_check4(workers: int) -> None:
    _assert_s1_access()
    anchor, calendar = _load_meta()
    outcomes_by_gw, blend_by_gw, _ = _load_outcomes_and_blends()
    wides_base = {gw: _load_wide(BASE_ARM, gw) for gw in range(1, 39)}
    base_traj = _run_named_replay(BASE_ARM, wides_base, CACHE / "rolling" / BASE_ARM, calendar, anchor, outcomes_by_gw)

    # 1. Mandatory 0%-loss pruning parity check on GW1 and GW10
    parity_tasks = [
        (variant, gw, base_traj.records[gw - 1].pre_state, calendar)
        for variant in ("ramp_soft", "ramp_5band", "prob_risk")
        for gw in (1, 10)
    ]
    print(f"[check4] Running {len(parity_tasks)} 0%-loss pruning parity checks...", flush=True)
    parity_rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(_pruning_parity_task, cast(Any, t)) for t in parity_tasks]):
            parity_rows.append(fut.result())
    pd.DataFrame(parity_rows).sort_values(["variant", "gw"]).to_csv(OUT_DIR / "risk_pruning_parity.csv", index=False)

    # 2. 12-GW stratified panel (7 variants x 3 arms x 12 GWs = 252 solves)
    panel_tasks = [
        (arm, variant, gw, cast(ReplayState, base_traj.records[gw - 1].pre_state), outcomes_by_gw[gw], blend_by_gw[gw], calendar)
        for gw in RISK_PANEL_GWS
        for arm in RISK_ARMS
        for variant in RISK_VARIANTS
    ]
    print(f"[check4] Running {len(panel_tasks)} risk-panel solves (workers={workers})...", flush=True)
    panel_rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(_risk_panel_task, t) for t in panel_tasks]):
            panel_rows.append(fut.result())

    # Compute XI overlap vs SP_Soft_Shield_M1 per (variant, gw)
    sp_starters = {(r["variant"], r["gw"]): set(r["starters"]) for r in panel_rows if r["arm"] == "SP_Soft_Shield_M1"}
    for r in panel_rows:
        r["xi_overlap_vs_sp"] = len(set(r["starters"]) & sp_starters[(r["variant"], r["gw"])])
        r.pop("starters", None)

    df_panel = pd.DataFrame(panel_rows).sort_values(["variant", "arm", "gw"])
    df_panel.to_csv(OUT_DIR / "risk_panel_deadlines.csv", index=False)

    sp_totals = (
        df_panel[df_panel["arm"] == "SP_Soft_Shield_M1"]
        .groupby("variant", as_index=False)
        .agg(sp_real=("realized_net", "sum"), sp_blend=("blend50_net", "sum"))
        .set_index("variant")
    )
    panel_sum = (
        df_panel.groupby(["variant", "arm"], as_index=False)
        .agg(
            exact_gws=("exact", "sum"),
            realized_net=("realized_net", "sum"),
            blend50_net=("blend50_net", "sum"),
            mean_pool_size=("pruning_pool_size", "mean"),
            mean_prune_pct=("prune_pct", "mean"),
            mean_wall_seconds=("wall_seconds", "mean"),
            max_wall_seconds=("wall_seconds", "max"),
            mean_solver_seconds=("solver_seconds", "mean"),
            mean_risk_penalty=("starter_risk_penalty", "mean"),
            mean_cover_slack=("bench_cover_slack", "mean"),
            sub65_outfield_starters=("sub65_outfield_starters", "sum"),
            no_show_starters=("no_show_starters", "sum"),
            sub60_actual_starters=("sub60_actual_starters", "sum"),
            mean_xi_overlap_vs_sp=("xi_overlap_vs_sp", "mean"),
        )
    )
    panel_sum["delta_realized_vs_sp"] = [
        int(r["realized_net"] - sp_totals.loc[r["variant"], "sp_real"]) for _, r in panel_sum.iterrows()
    ]
    panel_sum["delta_blend50_vs_sp"] = [
        round(float(r["blend50_net"] - sp_totals.loc[r["variant"], "sp_blend"]), 2) for _, r in panel_sum.iterrows()
    ]
    panel_sum.to_csv(OUT_DIR / "risk_panel_summary.csv", index=False)

    # 3. Full 38-GW rolling verification on leading decoupling variants (Option 1 + Option 3)
    roll_variants = ("ramp_soft", "ramp_5band", "prob_risk")
    roll_tasks = [
        (arm, variant, calendar, anchor, outcomes_by_gw)
        for variant in roll_variants
        for arm in RISK_ARMS
    ]
    print(f"[check4] Running {len(roll_tasks)} full 38-GW decoupling verification replays (workers={workers})...", flush=True)
    roll_rows: list[dict[str, Any]] = []
    # Include native_65 reference rows
    l1_traj = _run_named_replay(
        "L1_native",
        {gw: _load_wide("L1_native", gw) for gw in range(1, 39)},
        CACHE / "risk_rolling" / "native_65__L1_native",
        calendar,
        anchor,
        outcomes_by_gw,
        model_version_hash="d1-risk-native_65-L1_native",
    )
    ab_traj = _run_named_replay(
        "bucket_ab",
        {gw: _load_wide("bucket_ab", gw) for gw in range(1, 39)},
        CACHE / "rolling" / "bucket_ab",
        calendar,
        anchor,
        outcomes_by_gw,
    )
    for arm, traj in (("L1_native", l1_traj), ("SP_Soft_Shield_M1", base_traj), ("bucket_ab", ab_traj)):
        no_shows = sum(
            sum(1 for pid in rec.decision.lineup.starters if dict(rec.outcomes.outcomes)[pid].minutes == 0)
            for rec in traj.records
        )
        sub60 = sum(
            sum(1 for pid in rec.decision.lineup.starters if dict(rec.outcomes.outcomes)[pid].minutes < 60)
            for rec in traj.records
        )
        roll_rows.append({
            "variant": "native_65",
            "arm": arm,
            "gross": traj.cumulative_gross,
            "hits": traj.cumulative_hits,
            "net": traj.cumulative_net,
            "optimal_gws": 38,
            "transfers": sum(len(r.decision.transfers) for r in traj.records),
            "no_show_starters": no_shows,
            "sub60_actual_starters": sub60,
            "total_solver_seconds": round(sum(r.certificate.runtime_seconds for r in traj.records), 2),
            "max_gw_solver_seconds": round(max(r.certificate.runtime_seconds for r in traj.records), 2),
        })

    with ProcessPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(_run_variant_rolling_task, t) for t in roll_tasks]):
            roll_rows.append(fut.result())

    df_roll = pd.DataFrame(roll_rows)
    sp_net_by_var = df_roll[df_roll["arm"] == "SP_Soft_Shield_M1"].set_index("variant")["net"]
    df_roll["delta_vs_sp"] = [int(r["net"] - sp_net_by_var.loc[r["variant"]]) for _, r in df_roll.iterrows()]
    df_roll = df_roll.sort_values(["variant", "arm"])
    df_roll.to_csv(OUT_DIR / "risk_rolling_verification.csv", index=False)
    print("[check4] Completed risk-control head-to-head and 38-GW rolling verification.", flush=True)


def phase_check4b(workers: int) -> None:
    """Evaluate floor-anchored [35m, 65m] and [40m, 65m] ramps against native_65 on S-1."""
    _assert_s1_access()
    for arm in (BASE_ARM, "bucket_ab"):
        tb.prepare_arm(SEASON, arm, use_avail_history=True)
    missing_l1 = [gw for gw in range(1, 39) if not (CACHE / f"l1_native/wide/gw{gw:02d}.parquet").is_file()]
    if missing_l1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for fut in as_completed([ex.submit(_build_l1_native_gw, gw) for gw in missing_l1]):
                fut.result()

    anchor, calendar = _load_meta()
    outcomes_by_gw, blend_by_gw, _ = _load_outcomes_and_blends()
    wides_base = {gw: _load_wide(BASE_ARM, gw) for gw in range(1, 39)}
    base_traj = _run_named_replay(BASE_ARM, wides_base, CACHE / "rolling" / BASE_ARM, calendar, anchor, outcomes_by_gw)

    # 1. Exact 0%-loss pruning parity checks on GW1 and GW10
    parity_tasks = [
        (variant, gw, base_traj.records[gw - 1].pre_state, calendar)
        for variant in CHECK4B_VARIANTS
        for gw in (1, 10)
    ]
    print(f"[check4b] Running {len(parity_tasks)} 0%-loss pruning parity checks...", flush=True)
    parity_rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(_pruning_parity_task, cast(Any, t)) for t in parity_tasks]):
            parity_rows.append(fut.result())
    pd.DataFrame(parity_rows).sort_values(["variant", "gw"]).to_csv(OUT_DIR / "risk_check4b_pruning_parity.csv", index=False)

    # 2. 12-GW stratified panel (2 floor-anchored variants x 3 arms x 12 GWs = 72 solves)
    panel_tasks = [
        (arm, variant, gw, cast(ReplayState, base_traj.records[gw - 1].pre_state), outcomes_by_gw[gw], blend_by_gw[gw], calendar)
        for gw in RISK_PANEL_GWS
        for arm in RISK_ARMS
        for variant in CHECK4B_VARIANTS
    ]
    print(f"[check4b] Running {len(panel_tasks)} risk-panel solves (workers={workers})...", flush=True)
    panel_rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(_risk_panel_task, t) for t in panel_tasks]):
            panel_rows.append(fut.result())

    sp_starters = {(r["variant"], r["gw"]): set(r["starters"]) for r in panel_rows if r["arm"] == "SP_Soft_Shield_M1"}
    for r in panel_rows:
        r["xi_overlap_vs_sp"] = len(set(r["starters"]) & sp_starters[(r["variant"], r["gw"])])
        r.pop("starters", None)

    df_new = pd.DataFrame(panel_rows)
    prev_panel = pd.read_csv(OUT_DIR / "risk_panel_deadlines.csv")
    df_native = prev_panel[prev_panel["variant"] == "native_65"].copy()
    df_all = pd.concat([df_native, df_new], ignore_index=True).sort_values(["variant", "arm", "gw"])
    df_all.to_csv(OUT_DIR / "risk_check4b_panel_deadlines.csv", index=False)

    sp_totals = (
        df_all[df_all["arm"] == "SP_Soft_Shield_M1"]
        .groupby("variant", as_index=False)
        .agg(sp_real=("realized_net", "sum"), sp_blend=("blend50_net", "sum"))
        .set_index("variant")
    )
    panel_sum = (
        df_all.groupby(["variant", "arm"], as_index=False)
        .agg(
            exact_gws=("exact", "sum"),
            realized_net=("realized_net", "sum"),
            blend50_net=("blend50_net", "sum"),
            mean_pool_size=("pruning_pool_size", "mean"),
            mean_prune_pct=("prune_pct", "mean"),
            mean_wall_seconds=("wall_seconds", "mean"),
            max_wall_seconds=("wall_seconds", "max"),
            mean_solver_seconds=("solver_seconds", "mean"),
            mean_risk_penalty=("starter_risk_penalty", "mean"),
            mean_cover_slack=("bench_cover_slack", "mean"),
            sub65_outfield_starters=("sub65_outfield_starters", "sum"),
            no_show_starters=("no_show_starters", "sum"),
            sub60_actual_starters=("sub60_actual_starters", "sum"),
            mean_xi_overlap_vs_sp=("xi_overlap_vs_sp", "mean"),
        )
    )
    panel_sum["delta_realized_vs_sp"] = [
        int(r["realized_net"] - sp_totals.loc[r["variant"], "sp_real"]) for _, r in panel_sum.iterrows()
    ]
    panel_sum["delta_blend50_vs_sp"] = [
        round(float(r["blend50_net"] - sp_totals.loc[r["variant"], "sp_blend"]), 2) for _, r in panel_sum.iterrows()
    ]
    panel_sum.to_csv(OUT_DIR / "risk_check4b_panel_summary.csv", index=False)

    # 3. Full 38-GW rolling verification (6 replays) + native_65 reference from risk_rolling_verification.csv
    roll_tasks = [
        (arm, variant, calendar, anchor, outcomes_by_gw)
        for variant in CHECK4B_VARIANTS
        for arm in RISK_ARMS
    ]
    print(f"[check4b] Running {len(roll_tasks)} full 38-GW floor-ramp verification replays (workers={workers})...", flush=True)
    roll_rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(_run_variant_rolling_task, t) for t in roll_tasks]):
            roll_rows.append(fut.result())

    df_roll_new = pd.DataFrame(roll_rows)
    sp_net_by_var = df_roll_new[df_roll_new["arm"] == "SP_Soft_Shield_M1"].set_index("variant")["net"]
    df_roll_new["delta_vs_sp"] = [int(r["net"] - sp_net_by_var.loc[r["variant"]]) for _, r in df_roll_new.iterrows()]
    prev_roll = pd.read_csv(OUT_DIR / "risk_rolling_verification.csv")
    df_roll_native = prev_roll[prev_roll["variant"] == "native_65"].copy()
    df_roll_all = pd.concat([df_roll_native, df_roll_new], ignore_index=True).sort_values(["variant", "arm"])
    df_roll_all.to_csv(OUT_DIR / "risk_check4b_rolling_verification.csv", index=False)
    print("[check4b] Completed floor-anchored ramp verification.", flush=True)


def phase_verify() -> None:
    ind = pd.read_csv(OUT_DIR / "independent_summary.csv").set_index("arm")
    for arm, exp in RETAINED_TRACK_B_NET.items():
        assert int(ind.loc[arm, "net"]) == exp, f"{arm}: {ind.loc[arm, 'net']} != {exp}"
        assert int(ind.loc[arm, "optimal_gws"]) == 38

    cf = pd.read_csv(OUT_DIR / "counterfactual_summary.csv")
    assert len(cf) == 3
    for row in cf.itertuples():
        assert row.full_delta_net == row.xp_delta_at_base_mins + row.xmins_delta_at_base_pts + row.interaction_net
        assert math.isclose(row.full_delta_net, row.xp_average_contrast + row.xmins_average_contrast, abs_tol=1e-6)

    cross = pd.read_csv(OUT_DIR / "starter_floor_crossings_summary.csv")
    assert len(cross) > 0
    pd.read_csv(OUT_DIR / "dgw_cameo_audit.csv")

    ps = pd.read_csv(OUT_DIR / "paired_summary.csv")
    pw = pd.read_csv(OUT_DIR / "paired_weekly.csv")
    assert len(ps) == 22 and len(pw) == 22 * 38
    assert np.allclose(pw["candidate"] - pw["baseline"], pw["delta"], atol=1e-3)

    cs = pd.read_csv(OUT_DIR / "calendar_spread.csv")
    ct = pd.read_csv(OUT_DIR / "calendar_totals.csv")
    assert len(cs) == 4 and len(ct) == 16

    pp = pd.read_csv(OUT_DIR / "risk_pruning_parity.csv")
    assert len(pp) == 6 and pp["parity_pass"].all()
    rp = pd.read_csv(OUT_DIR / "risk_panel_deadlines.csv")
    assert len(rp) == len(RISK_ARMS) * len(RISK_VARIANTS) * len(RISK_PANEL_GWS)
    assert rp["exact"].all() and rp["threads"].eq(1).all() and rp["relative_gap"].le(1e-8).all()
    rr = pd.read_csv(OUT_DIR / "risk_rolling_verification.csv")
    assert rr["optimal_gws"].eq(38).all()
    print("[verify] ALL D1 CSV invariants passed!", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="S-1 evaluation variance decomposition & solver decoupling diagnostic")
    parser.add_argument(
        "--phase",
        choices=("prepare", "check1", "check2", "check3", "check4", "check4b", "verify", "all"),
        default="all",
    )
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 4))
    parser.add_argument("--keep-cache", action="store_true")
    args = parser.parse_args()

    if args.phase in ("prepare", "all"):
        phase_prepare(args.workers)
    if args.phase in ("check1", "all"):
        phase_check1(args.workers)
    if args.phase in ("check2", "all"):
        phase_check2(args.workers)
    if args.phase in ("check3", "all"):
        phase_check3(args.workers)
    if args.phase in ("check4", "all"):
        phase_check4(args.workers)
    if args.phase == "check4b":
        phase_check4b(args.workers)
    if args.phase in ("verify", "all"):
        phase_verify()


if __name__ == "__main__":
    main()
