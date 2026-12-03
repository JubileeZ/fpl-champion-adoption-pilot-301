"""Two-Stage Dual-Win Gate verification runner for Internal Minutes Baseline v2 (Track A / #257).

Evaluates production `build_frozen_internal_minutes_baseline` + `DefXgShrinkChallengerModel` on:
- Stage 1: t=0 and t=0..5 state-stratified xMins quality, false_start_pct, position splits, and t=0 xP MAE/RMSE.
- Stage 2: Certified 600s target_gap=0.0 6-GW rolling Strategic MILP Net Points (S-1 2025-26 and untuned S-2 2024-25).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import json
import lzma
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any, cast

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
IDEATION_DIR = ROOT / "docs/research/candidate-ideation"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(IDEATION_DIR) not in sys.path:
    sys.path.insert(0, str(IDEATION_DIR))

from backtesting.historical_qualification import (  # noqa: E402
    Layer2Stage1Metrics,
    evaluate_layer2_stage1,
    evaluate_layer2_stage2,
    evaluate_multi_calendar_guardrail,
    get_guardrail_calendars,
)
from backtesting.projection_guards import GuardOutput, evaluate_gw_clustered_non_inferiority_guard  # noqa: E402
from backtesting.native_transfer_solver import native_strategic_solve  # noqa: E402
from backtesting.ownership_anchor import OwnershipAnchor, UniverseSchema, solve_ownership_anchor  # noqa: E402
from backtesting.paired_decision_eval import (  # noqa: E402
    PairedCommonStateReport,
    assert_historical_eval_season,
    build_process_and_blend50_maps,
    evaluate_paired_common_state,
    extract_common_state_bank,
    solve_common_state_deadlines,
)
from backtesting.rolling_replay import (  # noqa: E402
    DEFAULT_CERTIFIED_TIME_LIMIT_SECONDS,
    DEFAULT_HORIZON,
    QualityPolicy,
    ReplayTrajectory,
    run_rolling_replay,
)
from commands.evaluate_minutes import (  # noqa: E402
    build_minutes_evaluation_frame,
    compute_minutes_metrics,
)
from commands.run_stage_a_and_b import _outcomes_for_gw  # noqa: E402
from features.availability_snapshots import (  # noqa: E402
    load_empirical_mirror_availability_history,
    resolve_latest_snapshot,
)
from features.builder import attach_external_xmins, build_features  # noqa: E402
from features.internal_xmins import build_frozen_internal_minutes_baseline  # noqa: E402
from historical_replay_inputs import stage_s1_inputs  # noqa: E402
from models.def_xg_shrink_challenger import DefXgShrinkChallengerModel  # noqa: E402
from s2_historical_replay_inputs import stage_s2_inputs  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent
CACHE_ROOT = ROOT / ".tmp/agent/track-a-v2-verify"
# Certified [I1] decoupled [35m, 65m] SP_Soft_Shield_M1 baselines (i1_decoupled_baselines.csv).
BASELINE_REF_NET = {"2025-26": 2179, "2024-25": 2233}


def _bootstrap_meta_maps(season: str, gw: int) -> tuple[dict[int, str], dict[int, str]]:
    bp = ROOT / f"data/reports/empirical_mirrors/{season}/bootstraps/gw{gw:02d}.json.xz"
    with lzma.open(bp, "rt", encoding="utf-8") as fh:
        payload = json.load(fh)
    news = {int(e["id"]): str(e.get("news") or "") for e in payload["elements"]}
    names = {int(e["id"]): str(e.get("web_name") or f"Player_{e['id']}") for e in payload["elements"]}
    return news, names


def _wide_from_long(wide_base: pd.DataFrame, projections: pd.DataFrame, targets: range) -> pd.DataFrame:
    wide = wide_base.copy()
    by_pg = projections.groupby(["player_id", "gameweek_id"])[["projected_points", "projected_minutes"]].sum()
    for target in targets:
        agg = by_pg.xs(target, level="gameweek_id")
        wide[f"{target}_Pts"] = wide["player_id"].map(agg["projected_points"]).astype(float)
        wide[f"{target}_xMins"] = wide["player_id"].map(agg["projected_minutes"]).astype(float)
        assert wide[f"{target}_Pts"].notna().all() and np.isfinite(wide[f"{target}_Pts"]).all()
        assert wide[f"{target}_xMins"].notna().all() and np.isfinite(wide[f"{target}_xMins"]).all()
    for col in ("player_id", "position_id", "club_id", "now_cost"):
        wide[col] = wide[col].astype(int)
    wide["purchase_eligible"] = wide["purchase_eligible"].astype(bool)
    return wide


def _normalize_pred_for_minutes_eval(pred: pd.DataFrame, df_players: pd.DataFrame) -> pd.DataFrame:
    """Attach `position_id` and `p_60_plus` for `commands.evaluate_minutes` compatibility."""
    pos_map = df_players.set_index("id")["position_id"].astype(int).to_dict()
    out = pred.copy()
    if "position_id" not in out.columns:
        out["position_id"] = out["player_id"].astype(int).map(pos_map).fillna(3).astype(int)
    if "p_60_plus" not in out.columns:
        p_start = pd.to_numeric(out.get("p_start", 0.0), errors="coerce").fillna(0.0)
        p_sub = pd.to_numeric(out.get("p_sub_in", 0.0), errors="coerce").fillna(0.0)
        p60_s = pd.to_numeric(out.get("p_60_if_start", 0.0), errors="coerce").fillna(0.0)
        p60_sub = pd.to_numeric(out.get("p_60_if_sub_in", 0.0), errors="coerce").fillna(0.0)
        out["p_60_plus"] = (p_start * p60_s + p_sub * p60_sub).astype(float)
    return out


def _build_gw_forecasts(
    season: str,
    gw: int,
    deadline: str,
    seed_dir_str: str,
    arm: str,
    *,
    use_avail_history: bool,
    reuse_forecasts: bool,
) -> int:
    season_dir = CACHE_ROOT / season
    wide_path = season_dir / f"wide_{arm}" / f"gw{gw:02d}.parquet"
    long_path = season_dir / f"long_{arm}" / f"gw{gw:02d}.parquet"
    if reuse_forecasts and wide_path.is_file() and long_path.is_file():
        return gw

    gw_dir = season_dir / "verified_inputs" / f"gw{gw:02d}"
    seed_dir = Path(seed_dir_str)
    horizon = min(DEFAULT_HORIZON, 39 - gw)
    targets = range(gw, gw + horizon)

    df_feat_base = build_features(
        gw_dir,
        gw,
        horizon,
        use_archive_seed=False,
        seed_processed_dir=seed_dir,
        as_of_gw=gw,
        history_before_gw=gw,
        target_deadline=deadline,
        availability_snapshot_root=gw_dir / "snapshots",
        season=season,
        require_availability_snapshot=True,
        minutes_prior_source="seed_state",
    )
    history = pd.read_parquet(gw_dir / "player_performances.parquet")
    if not history.empty:
        assert int(history["gameweek_id"].max()) < gw

    model = DefXgShrinkChallengerModel()
    model.fit(history)
    pred_l1 = model.predict(df_feat_base, horizon)
    agg_l1 = pred_l1.groupby(["player_id", "gameweek_id"])["projected_minutes"].sum()
    native_mins_map = {(int(pid), int(g)): float(val) for (pid, g), val in agg_l1.items()}

    snapshot = resolve_latest_snapshot(gw_dir / "snapshots", season, gw, deadline)
    assert snapshot is not None
    snap_players = cast(pd.DataFrame, snapshot["players"]).copy()
    snap_fixtures = cast(pd.DataFrame, snapshot["fixtures"]).copy()
    news_map, name_map = _bootstrap_meta_maps(season, gw)
    snap_players["news"] = snap_players["id"].astype(int).map(news_map).fillna("")
    snap_players["web_name"] = snap_players["id"].astype(int).map(name_map).fillna("Unknown")
    ref_date = datetime.fromisoformat(deadline).date()

    seed_perfs = pd.read_parquet(seed_dir / "player_performances.parquet")
    seed_players = pd.read_parquet(seed_dir / "players.parquet")
    wide_base = pd.read_parquet(
        gw_dir / "market.parquet",
        columns=["player_id", "position_id", "club_id", "now_cost", "purchase_eligible"],
    )

    avail_hist = load_empirical_mirror_availability_history(season, gw) if use_avail_history else None
    xmins_map = build_frozen_internal_minutes_baseline(
        snap_players,
        snap_fixtures,
        history,
        gw,
        horizon,
        native_mins_map=native_mins_map,
        seed_perfs=seed_perfs,
        seed_players=seed_players,
        reference_date=ref_date,
        availability_history=avail_hist,
    )
    pred = model.predict(attach_external_xmins(df_feat_base, xmins_map), horizon)
    pred_norm = _normalize_pred_for_minutes_eval(pred, snap_players)

    wide_path.parent.mkdir(parents=True, exist_ok=True)
    long_path.parent.mkdir(parents=True, exist_ok=True)
    _wide_from_long(wide_base, pred, targets).to_parquet(wide_path, index=False)
    pred_norm.to_parquet(long_path, index=False)
    return gw


def prepare_arm(season: str, arm: str, *, use_avail_history: bool) -> dict[str, Any]:
    assert_historical_eval_season(season)
    season_dir = CACHE_ROOT / season
    meta_path = season_dir / "meta.json"
    history_marker = season_dir / f"wide_{arm}" / "use_avail_history.json"
    history_setting = json.dumps(use_avail_history)
    reuse_forecasts = history_marker.is_file() and history_marker.read_text(encoding="utf-8") == history_setting
    ready = reuse_forecasts and meta_path.is_file() and all(
        (season_dir / f"wide_{arm}" / f"gw{gw:02d}.parquet").is_file()
        and (season_dir / f"long_{arm}" / f"gw{gw:02d}.parquet").is_file()
        for gw in range(1, 39)
    )
    if ready:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    if not reuse_forecasts:
        history_marker.unlink(missing_ok=True)

    season_dir.mkdir(parents=True, exist_ok=True)
    manifest, seed_dir = stage_s1_inputs(season_dir) if season == "2025-26" else stage_s2_inputs(season_dir)
    anchor = solve_ownership_anchor(
        pd.read_parquet(season_dir / "verified_inputs/gw01/market.parquet"),
        season,
        gameweek=1,
        anchor_type="opening",
        schema=UniverseSchema(eligibility_col="purchase_eligible"),
    )
    deadlines = {int(o["gw"]): str(o["deadline_utc"]) for o in manifest["origins"]}
    calendar = [[int(r["gameweek"]), str(r["chip"])] for r in manifest["shared_chip_calendar"]]

    max_workers = min(8, os.cpu_count() or 4)
    print(f"[{season} | {arm}] Building GW1-38 forecasts (workers={max_workers})...", flush=True)
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futs = [
            executor.submit(
                _build_gw_forecasts,
                season,
                gw,
                deadlines[gw],
                str(seed_dir),
                arm,
                use_avail_history=use_avail_history,
                reuse_forecasts=reuse_forecasts,
            )
            for gw in range(1, 39)
        ]
        for fut in as_completed(futs):
            fut.result()
    history_marker.write_text(history_setting, encoding="utf-8")

    meta = {"season": season, "anchor": anchor.to_dict(), "chip_calendar": calendar}
    if not meta_path.is_file():
        meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    return meta


def evaluate_stage1(season: str, arm: str, *, cache_root: Path = CACHE_ROOT) -> dict[str, Any]:
    """Compute Stage 1 state-stratified t=0 and t=0..5 xMins quality + t=0 xP MAE/RMSE."""
    assert_historical_eval_season(season)
    season_dir = cache_root / season
    proc = ROOT / f"data/archive/{season}/processed"
    perfs = pd.read_parquet(proc / "player_performances.parquet")
    fixtures = pd.read_parquet(proc / "fixtures.parquet")
    actual = perfs.groupby(["player_id", "gameweek_id"], as_index=False).agg(
        act_mins=("minutes", "sum"),
        act_pts=("total_points", "sum"),
    )
    club_active_gws: dict[int, set[int]] = defaultdict(set)
    for _, r in fixtures.iterrows():
        gw = int(r["gameweek_id"])
        club_active_gws[int(r["home_club_id"])].add(gw)
        club_active_gws[int(r["away_club_id"])].add(gw)

    t0_frames: list[pd.DataFrame] = []
    t05_frames: list[pd.DataFrame] = []
    xp_frames: list[pd.DataFrame] = []

    for gw in range(1, 39):
        long_df = pd.read_parquet(season_dir / f"long_{arm}" / f"gw{gw:02d}.parquet")
        wide_df = pd.read_parquet(season_dir / f"wide_{arm}" / f"gw{gw:02d}.parquet")
        horizon = min(DEFAULT_HORIZON, 39 - gw)
        for step in range(horizon):
            eval_gw = gw + step
            eval_frame = build_minutes_evaluation_frame(long_df, perfs, eval_gw)
            if not eval_frame.empty:
                t05_frames.append(eval_frame)
                if step == 0:
                    t0_frames.append(eval_frame)

        active_clubs = {cid for cid, gws in club_active_gws.items() if gw in gws}
        sub = wide_df[wide_df["club_id"].isin(active_clubs)][["player_id", f"{gw}_Pts"]].rename(
            columns={f"{gw}_Pts": "pred_pts"}
        )
        act_sub = actual[actual["gameweek_id"] == gw][["player_id", "act_pts"]]
        sub = sub.merge(act_sub, on="player_id", how="left")
        sub["act_pts"] = sub["act_pts"].fillna(0.0)
        xp_frames.append(sub)

    m_t0 = compute_minutes_metrics(pd.concat(t0_frames, ignore_index=True))
    m_t05 = compute_minutes_metrics(pd.concat(t05_frames, ignore_index=True))
    df_xp = pd.concat(xp_frames, ignore_index=True)
    err_xp = df_xp["pred_pts"] - df_xp["act_pts"]
    by_pos_t0 = m_t0.stratified.get("by_position", {})
    by_pos_t05 = m_t05.stratified.get("by_position", {})

    return {
        "t0_active_mae": round(m_t0.mae, 4),
        "t0_overall_mae": round(m_t0.overall_mae, 4),
        "t0_brier": round(m_t0.brier_score, 5),
        "t0_false_start_pct": round(float(m_t0.stratified.get("false_start_rate", 0.0)) * 100.0, 3),
        "t0_missed_starter_pct": round(float(m_t0.stratified.get("missed_starter_rate", 0.0)) * 100.0, 3),
        "t0_gkp_mae": round(float(by_pos_t0.get("GKP", {}).get("mae", 0.0)), 4),
        "t0_def_mae": round(float(by_pos_t0.get("DEF", {}).get("mae", 0.0)), 4),
        "t0_mid_mae": round(float(by_pos_t0.get("MID", {}).get("mae", 0.0)), 4),
        "t0_fwd_mae": round(float(by_pos_t0.get("FWD", {}).get("mae", 0.0)), 4),
        "t05_active_mae": round(m_t05.mae, 4),
        "t05_overall_mae": round(m_t05.overall_mae, 4),
        "t05_brier": round(m_t05.brier_score, 5),
        "t05_false_start_pct": round(float(m_t05.stratified.get("false_start_rate", 0.0)) * 100.0, 3),
        "t05_gkp_mae": round(float(by_pos_t05.get("GKP", {}).get("mae", 0.0)), 4),
        "t0_xp_mae": round(float(np.mean(np.abs(err_xp))), 4),
        "t0_xp_rmse": round(float(np.sqrt(np.mean(err_xp ** 2))), 4),
    }


def _stage1_metrics_from_dict(row: dict[str, Any]) -> Layer2Stage1Metrics:
    return Layer2Stage1Metrics(
        t0_active_mae=float(row["t0_active_mae"]),
        t05_active_mae=float(row["t05_active_mae"]),
        t0_brier=float(row["t0_brier"]),
        t0_xp_rmse=float(row["t0_xp_rmse"]),
        t0_false_start_pct=float(row["t0_false_start_pct"]),
        t05_false_start_pct=float(row["t05_false_start_pct"]),
        t0_xp_mae=float(row["t0_xp_mae"]) if row.get("t0_xp_mae") is not None else None,
    )


def _run_stage2_trajectory(
    season: str,
    arm: str,
    *,
    cache_root: Path = CACHE_ROOT,
    model_version_prefix: str = "track-a-v2",
    calendar_name: str = "default",
    chip_calendar: tuple[tuple[int, str], ...] | None = None,
) -> tuple[ReplayTrajectory, dict[int, pd.DataFrame], dict[int, Any]]:
    assert_historical_eval_season(season)
    season_dir = cache_root / season
    meta = json.loads((season_dir / "meta.json").read_text(encoding="utf-8"))
    anchor = OwnershipAnchor.from_dict(meta["anchor"])
    calendar = chip_calendar or tuple((int(g), str(c)) for g, c in meta["chip_calendar"])
    wide_by_gw = {gw: pd.read_parquet(season_dir / f"wide_{arm}" / f"gw{gw:02d}.parquet") for gw in range(1, 39)}
    outcomes_by_gw = {gw: _outcomes_for_gw(season, gw) for gw in range(1, 39)}

    cp_dir = season_dir / ("checkpoints" if calendar_name == "default" else f"checkpoints_k3/{calendar_name}") / arm
    traj = run_rolling_replay(
        arm,
        season,
        anchor,
        lambda gw, _state: wide_by_gw[gw],
        lambda gw: outcomes_by_gw[gw],
        horizon=DEFAULT_HORIZON,
        end_gw=38,
        solve_fn=native_strategic_solve,
        policy=QualityPolicy(mode="certified", target_gap=0.0, time_limit_seconds=DEFAULT_CERTIFIED_TIME_LIMIT_SECONDS),
        checkpoint_dir=cp_dir,
        model_version_hash=f"{model_version_prefix}-{arm}-{calendar_name}",
        protocol_hash=f"{season}-strategic-h6",
        chip_calendar=cast(Any, calendar),
    )
    traj.audit_reconstructed_net_score()
    assert len(traj.records) == 38
    assert all(r.execution_status == "SUCCESS" for r in traj.records)
    return traj, wide_by_gw, outcomes_by_gw


def evaluate_stage2(
    season: str,
    arm: str,
    *,
    cache_root: Path = CACHE_ROOT,
    model_version_prefix: str = "track-a-v2",
) -> dict[str, Any]:
    """Run certified 600s gap=0.0 6-GW rolling Strategic MILP replay."""
    t0 = time.perf_counter()
    traj, _, _ = _run_stage2_trajectory(
        season, arm, cache_root=cache_root, model_version_prefix=model_version_prefix
    )
    elapsed = round(time.perf_counter() - t0, 2)
    net_audit = int(traj.cumulative_net)
    optimal_gws = sum(1 for r in traj.records if r.certificate.termination_status == "OPTIMAL")

    return {
        "cumulative_gross": int(traj.cumulative_gross),
        "cumulative_hits": int(traj.cumulative_hits),
        "cumulative_net": net_audit,
        "delta_vs_ref": net_audit - BASELINE_REF_NET[season],
        "total_transfers": int(sum(len(r.decision.transfers) for r in traj.records)),
        "hit_count": int(sum(int(r.hit_penalty // 4) for r in traj.records)),
        "gw1_4_net": int(sum(r.net_points for r in traj.records if 1 <= r.deadline <= 4)),
        "gw5_19_net": int(sum(r.net_points for r in traj.records if 5 <= r.deadline <= 19)),
        "gw20_38_net": int(sum(r.net_points for r in traj.records if 20 <= r.deadline <= 38)),
        "optimal_gws": int(optimal_gws),
        "runtime_seconds": elapsed,
    }


def evaluate_stage2_paired(
    season: str,
    arm: str,
    *,
    baseline_arm: str,
    cache_root: Path = CACHE_ROOT,
    model_version_prefix: str = "track-a-v2",
) -> tuple[dict[str, Any], PairedCommonStateReport]:
    """Run ADR 0074 §2 1-GW Common-State Paired Decision Value vs ``baseline_arm``."""
    assert_historical_eval_season(season)
    t0 = time.perf_counter()
    season_dir = cache_root / season
    meta = json.loads((season_dir / "meta.json").read_text(encoding="utf-8"))
    calendar = tuple((int(g), str(c)) for g, c in meta["chip_calendar"])
    base_traj, base_wide, outcomes_by_gw = _run_stage2_trajectory(
        season, baseline_arm, cache_root=cache_root, model_version_prefix=model_version_prefix
    )
    pre_states = extract_common_state_bank(base_traj)
    base_records = {rec.deadline: rec for rec in base_traj.records}

    if arm == baseline_arm:
        cand_wide = base_wide
        cand_records = base_records
    else:
        cand_wide = {gw: pd.read_parquet(season_dir / f"wide_{arm}" / f"gw{gw:02d}.parquet") for gw in range(1, 39)}
        cand_records = solve_common_state_deadlines(
            arm,
            season,
            pre_states,
            lambda gw, _s: cand_wide[gw],
            outcomes_by_gw,
            chip_calendar=cast(Any, calendar),
            horizon=DEFAULT_HORIZON,
            last_gw=38,
            cache_dir=season_dir / "paired_checkpoints" / f"{baseline_arm}__vs__{arm}",
            model_version_hash=f"{model_version_prefix}-paired-{arm}",
            protocol_hash=f"{season}-strategic-h6",
        )

    proc_root = ROOT / f"data/archive/{season}/processed"
    proc_by_gw, blend_by_gw = build_process_and_blend50_maps(
        pd.read_parquet(proc_root / "player_performances.parquet"),
        pd.read_parquet(proc_root / "players.parquet"),
        outcomes_by_gw,
        rules_version=season,
    )
    report = evaluate_paired_common_state(
        season,
        arm,
        baseline_arm,
        cand_records,
        base_records,
        cand_wide,
        base_wide,
        outcomes_by_gw,
        proc_by_gw,
        blend_by_gw,
    )
    elapsed = round(time.perf_counter() - t0, 2)
    payload = {
        "paired_baseline_arm": baseline_arm,
        "paired_delta_blend50": round(report.sum_delta_blend50, 3),
        "paired_delta_realized": round(report.sum_delta_realized, 3),
        "paired_delta_process": round(report.sum_delta_process, 3),
        "paired_nonzero_gws_blend50": report.nonzero_delta_gws_blend50,
        "paired_p_sup_blend50": round(report.hac_blend50.p_value_superiority, 4),
        "paired_hgw_decayed_blend50": round(report.sum_delta_hgw_decayed_blend50, 3),
        "paired_hgw_decayed_realized": round(report.sum_delta_hgw_decayed_realized, 3),
        "paired_tx_agree": round(report.transfer_agreement_rate, 4),
        "paired_xi_overlap": round(report.mean_xi_overlap, 3),
        "paired_runtime_seconds": elapsed,
    }
    return payload, report


def evaluate_stage2_k3_guardrail(
    season: str,
    arm: str,
    *,
    baseline_arm: str,
    cache_root: Path = CACHE_ROOT,
    model_version_prefix: str = "track-a-v2",
) -> tuple[dict[str, Any], Any]:
    """Run ADR 0074 §4 K=3 predeclared multi-calendar rolling guardrail."""
    calendars = get_guardrail_calendars(season)
    cal_deltas: dict[str, list[float]] = {}
    for cal_name, cal in calendars.items():
        base_traj, _, _ = _run_stage2_trajectory(
            season,
            baseline_arm,
            cache_root=cache_root,
            model_version_prefix=model_version_prefix,
            calendar_name=cal_name,
            chip_calendar=cast(Any, cal),
        )
        if arm == baseline_arm:
            cal_deltas[cal_name] = [0.0] * 38
        else:
            cand_traj, _, _ = _run_stage2_trajectory(
                season,
                arm,
                cache_root=cache_root,
                model_version_prefix=model_version_prefix,
                calendar_name=cal_name,
                chip_calendar=cast(Any, cal),
            )
            cal_deltas[cal_name] = [
                float(c.net_points - b.net_points)
                for c, b in zip(cand_traj.records, base_traj.records, strict=True)
            ]
    guardrail = evaluate_multi_calendar_guardrail(season, cal_deltas)
    payload = {
        "k3_guardrail_passed": guardrail.passed,
        "k3_mean_season_delta": round(guardrail.mean_season_delta, 3),
        "k3_se_season_hac": round(guardrail.se_season_hac, 3),
        "k3_hac_t": round(guardrail.hac_result.t_statistic, 3),
        "k3_reasons": "; ".join(guardrail.reasons),
    }
    return payload, guardrail


def compute_stage1_points_mse_guard(
    season: str,
    cand_arm: str,
    base_arm: str,
    *,
    cache_root: Path = CACHE_ROOT,
) -> GuardOutput:
    """Compute clustered GW non-inferiority GuardOutput on t=0 ``points_mse`` (ADR 0074 §3)."""
    assert_historical_eval_season(season)
    season_dir = cache_root / season
    proc = ROOT / f"data/archive/{season}/processed"
    perfs = pd.read_parquet(proc / "player_performances.parquet")
    fixtures = pd.read_parquet(proc / "fixtures.parquet")
    actual = perfs.groupby(["player_id", "gameweek_id"], as_index=False).agg(act_pts=("total_points", "sum"))
    club_active_gws: dict[int, set[int]] = defaultdict(set)
    for _, r in fixtures.iterrows():
        gw = int(r["gameweek_id"])
        club_active_gws[int(r["home_club_id"])].add(gw)
        club_active_gws[int(r["away_club_id"])].add(gw)

    cand_sq: list[float] = []
    base_sq: list[float] = []
    clusters: list[int] = []
    by_gw_base: dict[int, list[float]] = defaultdict(list)
    for gw in range(1, 39):
        active_clubs = {cid for cid, gws in club_active_gws.items() if gw in gws}
        cw = pd.read_parquet(season_dir / f"wide_{cand_arm}" / f"gw{gw:02d}.parquet")
        bw = pd.read_parquet(season_dir / f"wide_{base_arm}" / f"gw{gw:02d}.parquet")
        act_sub = actual[actual["gameweek_id"] == gw][["player_id", "act_pts"]]
        sub = (
            cw[cw["club_id"].isin(active_clubs)][["player_id", f"{gw}_Pts"]]
            .rename(columns={f"{gw}_Pts": "cand_pts"})
            .merge(bw[["player_id", f"{gw}_Pts"]].rename(columns={f"{gw}_Pts": "base_pts"}), on="player_id", how="inner")
            .merge(act_sub, on="player_id", how="left")
        )
        sub["act_pts"] = sub["act_pts"].fillna(0.0)
        for row in sub.itertuples(index=False):
            c_err = float(row.cand_pts - row.act_pts) ** 2
            b_err = float(row.base_pts - row.act_pts) ** 2
            cand_sq.append(c_err)
            base_sq.append(b_err)
            clusters.append(gw)
            by_gw_base[gw].append(b_err)

    gw_means = [float(np.mean(vals)) for vals in by_gw_base.values() if vals]
    base_mean = float(np.mean(base_sq))
    base_se = float(np.std(gw_means, ddof=1) / np.sqrt(len(gw_means))) if len(gw_means) > 1 else 0.0
    margin = max(0.05 * base_mean, base_se)
    return evaluate_gw_clustered_non_inferiority_guard(
        "points_mse",
        np.asarray(cand_sq, dtype=float),
        np.asarray(base_sq, dtype=float),
        clusters=clusters,
        margin=margin,
        alpha=0.05,
        direction="lower_is_better",
    )


def summarize_layer2_dual_season_verdict(
    arm: str,
    *,
    baseline_arm: str,
    s1_paired: PairedCommonStateReport,
    s2_paired: PairedCommonStateReport,
    s1_guardrail: Any,
    s2_guardrail: Any,
    s1_cand_row: dict[str, Any] | None = None,
    s1_base_row: dict[str, Any] | None = None,
    s1_xp_rmse_guard: GuardOutput | None = None,
) -> dict[str, Any]:
    """Compute full ADR 0074 §3 Layer 2 Stage 1 + Stage 2 dual-season verdict."""
    stage1_res = (
        evaluate_layer2_stage1(
            _stage1_metrics_from_dict(s1_cand_row),
            _stage1_metrics_from_dict(s1_base_row),
            t0_xp_rmse_guard=s1_xp_rmse_guard,
        )
        if s1_cand_row is not None and s1_base_row is not None and s1_xp_rmse_guard is not None
        else None
    )
    stage2_res = evaluate_layer2_stage2(s1_paired, s2_paired, s1_guardrail, s2_guardrail)
    return {
        "arm": arm,
        "baseline_arm": baseline_arm,
        "stage1_passed": stage1_res.passed if stage1_res is not None else None,
        "stage1_reasons": list(stage1_res.reasons) if stage1_res is not None else [],
        "diag_t0_xp_mae_delta": stage1_res.diagnostic_t0_xp_mae_delta if stage1_res is not None else None,
        "stage2_passed": stage2_res.passed,
        "stage2_reasons": list(stage2_res.reasons),
        "overall_layer2_passed": stage1_res is not None and stage1_res.passed and stage2_res.passed,
    }


def upsert_metrics_csv(out_path: Path, df_new: pd.DataFrame) -> pd.DataFrame:
    """Upsert rows by exact ``(season, arm)`` key preserving unaffected rows."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.is_file():
        existing = pd.read_csv(out_path)
        new_keys = set(zip(df_new["season"].astype(str), df_new["arm"].astype(str)))
        keep_mask = [
            (str(s), str(a)) not in new_keys
            for s, a in zip(existing["season"], existing["arm"])
        ]
        df_new = pd.concat([existing.loc[keep_mask], df_new], ignore_index=True)
    df_new.to_csv(out_path, index=False)
    return df_new


def _eval_prepared_arm_with_artifacts(
    season: str,
    arm: str,
    *,
    stage1_only: bool,
    cache_root: Path = CACHE_ROOT,
    model_version_prefix: str = "track-a-v2",
    eval_mode: str = "paired",
    baseline_arm: str = "baseline",
) -> tuple[dict[str, Any], dict[str, Any]]:
    s1 = evaluate_stage1(season, arm, cache_root=cache_root)
    row: dict[str, Any] = {"season": season, "arm": arm, **s1}
    artifacts: dict[str, Any] = {}
    if not stage1_only:
        if eval_mode in ("paired", "paired+k3"):
            paired_row, paired_report = evaluate_stage2_paired(
                season,
                arm,
                baseline_arm=baseline_arm,
                cache_root=cache_root,
                model_version_prefix=model_version_prefix,
            )
            row.update(paired_row)
            artifacts["paired"] = paired_report
            if eval_mode == "paired+k3":
                k3_row, k3_result = evaluate_stage2_k3_guardrail(
                    season,
                    arm,
                    baseline_arm=baseline_arm,
                    cache_root=cache_root,
                    model_version_prefix=model_version_prefix,
                )
                row.update(k3_row)
                artifacts["k3"] = k3_result
        else:
            s2 = evaluate_stage2(season, arm, cache_root=cache_root, model_version_prefix=model_version_prefix)
            row.update(s2)
    return row, artifacts


def eval_prepared_arm(
    season: str,
    arm: str,
    *,
    stage1_only: bool,
    cache_root: Path = CACHE_ROOT,
    model_version_prefix: str = "track-a-v2",
    eval_mode: str = "paired",
    baseline_arm: str = "baseline",
) -> dict[str, Any]:
    row, _ = _eval_prepared_arm_with_artifacts(
        season,
        arm,
        stage1_only=stage1_only,
        cache_root=cache_root,
        model_version_prefix=model_version_prefix,
        eval_mode=eval_mode,
        baseline_arm=baseline_arm,
    )
    return row


def execute_minutes_runner(
    *,
    seasons: list[str],
    arms: list[str],
    baseline_arm: str,
    eval_mode: str,
    use_avail_history: bool,
    stage1_only: bool,
    cache_root: Path,
    model_version_prefix: str,
    prepare_arm_fn: Callable[..., dict[str, Any]],
    baseline_use_avail_history: bool | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Shared execution driver for Track A and Track B ADR 0074 verification runners."""
    for season in seasons:
        assert_historical_eval_season(season)
    rows: list[dict[str, Any]] = []
    artifacts_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for season in seasons:
        prepare_targets = (
            list(dict.fromkeys([baseline_arm, *arms]))
            if (eval_mode != "rolling" or baseline_arm in arms)
            else arms
        )
        for arm in prepare_targets:
            arm_history = baseline_use_avail_history if arm == baseline_arm else None
            prepare_arm_fn(season, arm, use_avail_history=use_avail_history if arm_history is None else arm_history)
        if not stage1_only and eval_mode != "rolling":
            # Pre-warm baseline trajectories serially before ProcessPoolExecutor workers read/reuse them
            _run_stage2_trajectory(season, baseline_arm, cache_root=cache_root, model_version_prefix=model_version_prefix)
            if eval_mode == "paired+k3":
                for cal_name, cal in get_guardrail_calendars(season).items():
                    _run_stage2_trajectory(
                        season,
                        baseline_arm,
                        cache_root=cache_root,
                        model_version_prefix=model_version_prefix,
                        calendar_name=cal_name,
                        chip_calendar=cast(Any, cal),
                    )
        if len(arms) == 1:
            r, art = _eval_prepared_arm_with_artifacts(
                season,
                arms[0],
                stage1_only=stage1_only,
                cache_root=cache_root,
                model_version_prefix=model_version_prefix,
                eval_mode=eval_mode,
                baseline_arm=baseline_arm,
            )
            rows.append(r)
            artifacts_by_key[(season, arms[0])] = art
        else:
            with ProcessPoolExecutor(max_workers=min(len(arms), 4)) as executor:
                futs = [
                    executor.submit(
                        _eval_prepared_arm_with_artifacts,
                        season,
                        arm,
                        stage1_only=stage1_only,
                        cache_root=cache_root,
                        model_version_prefix=model_version_prefix,
                        eval_mode=eval_mode,
                        baseline_arm=baseline_arm,
                    )
                    for arm in arms
                ]
                for fut in as_completed(futs):
                    r, art = fut.result()
                    rows.append(r)
                    artifacts_by_key[(r["season"], r["arm"])] = art

    # Evaluate Stage 1 gates whenever baseline_arm forecasts are available in cache_root
    base_rows_by_season = {r["season"]: r for r in rows if r["arm"] == baseline_arm}
    for season in seasons:
        if season not in base_rows_by_season and (cache_root / season / f"long_{baseline_arm}" / "gw01.parquet").is_file():
            base_rows_by_season[season] = {"season": season, "arm": baseline_arm, **evaluate_stage1(season, baseline_arm, cache_root=cache_root)}
    guards_by_key: dict[tuple[str, str], GuardOutput] = {}
    for r in rows:
        base_row = base_rows_by_season.get(r["season"])
        if base_row is not None and r["arm"] != baseline_arm:
            xp_guard = compute_stage1_points_mse_guard(
                r["season"], r["arm"], baseline_arm, cache_root=cache_root
            )
            guards_by_key[(r["season"], r["arm"])] = xp_guard
            s1_gate = evaluate_layer2_stage1(
                _stage1_metrics_from_dict(r),
                _stage1_metrics_from_dict(base_row),
                t0_xp_rmse_guard=xp_guard,
            )
            r["stage1_gate_passed"] = s1_gate.passed
            r["stage1_xp_mse_guard_status"] = xp_guard.status
            r["stage1_gate_reasons"] = "; ".join(s1_gate.reasons)
            r["diag_t0_xp_mae_delta"] = s1_gate.diagnostic_t0_xp_mae_delta

    verdicts: list[dict[str, Any]] = []
    if not stage1_only and eval_mode == "paired+k3" and {"2025-26", "2024-25"} <= set(seasons):
        row_lookup = {(r["season"], r["arm"]): r for r in rows}
        for arm in arms:
            if arm == baseline_arm:
                continue
            art_s1 = artifacts_by_key[("2025-26", arm)]
            art_s2 = artifacts_by_key[("2024-25", arm)]
            verdicts.append(
                summarize_layer2_dual_season_verdict(
                    arm,
                    baseline_arm=baseline_arm,
                    s1_paired=art_s1["paired"],
                    s2_paired=art_s2["paired"],
                    s1_guardrail=art_s1["k3"],
                    s2_guardrail=art_s2["k3"],
                    s1_cand_row=row_lookup.get(("2025-26", arm)),
                    s1_base_row=base_rows_by_season.get("2025-26"),
                    s1_xp_rmse_guard=guards_by_key.get(("2025-26", arm)),
                )
            )
    return rows, verdicts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seasons", default="2025-26")
    parser.add_argument("--arm", default="track_a", help="Single arm label (e.g. baseline or track_a_v2)")
    parser.add_argument("--arms", default="", help="Optional comma-separated arms to run in parallel")
    parser.add_argument("--baseline-arm", default="baseline", help="Baseline comparator arm for ADR 0074 paired evaluation")
    parser.add_argument("--eval-mode", choices=("paired", "rolling", "paired+k3"), default="paired")
    parser.add_argument("--use-avail-history", action="store_true")
    parser.add_argument("--stage1-only", action="store_true")
    parser.add_argument("--keep-cache", action="store_true")
    parser.add_argument("--out-csv", default="")
    args = parser.parse_args()

    seasons = [s.strip() for s in args.seasons.split(",") if s.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()] if args.arms else [args.arm]
    rows, verdicts = execute_minutes_runner(
        seasons=seasons,
        arms=arms,
        baseline_arm=args.baseline_arm,
        eval_mode=args.eval_mode,
        use_avail_history=args.use_avail_history,
        stage1_only=args.stage1_only,
        cache_root=CACHE_ROOT,
        model_version_prefix="track-a-v2",
        prepare_arm_fn=prepare_arm,
        baseline_use_avail_history=False,
    )

    df = pd.DataFrame(rows)
    if args.out_csv:
        out_path = Path(args.out_csv)
        df = upsert_metrics_csv(out_path, df)
        if verdicts:
            out_path.with_suffix(".verdict.json").write_text(json.dumps(verdicts, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(df.to_string(index=False))
    if verdicts:
        print(json.dumps(verdicts, indent=2, sort_keys=True))

    if not args.keep_cache and CACHE_ROOT.exists():
        shutil.rmtree(CACHE_ROOT)


if __name__ == "__main__":
    main()
