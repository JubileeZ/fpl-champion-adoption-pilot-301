"""Stage 1 multi-horizon minutes diagnostic & Oracle parity runner for E1 Layer 1 batch."""

from __future__ import annotations

from collections import defaultdict
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[5]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtesting import walkforward  # noqa: E402
from backtesting.walkforward import (  # noqa: E402
    WalkforwardConfig,
    load_gameweek_deadlines,
    run_walkforward_backtest,
)
from commands.evaluate_minutes import (  # noqa: E402
    build_minutes_evaluation_frame,
    compute_minutes_metrics,
    evaluate_minutes_from_eval_frames,
    extract_minutes_prediction_frame,
)
from features.builder import build_features, history_before_target  # noqa: E402
from models import get_model  # noqa: E402

PROTOTYPE_PATH = Path(__file__).resolve().with_name("prototypes.py")
OUT_STAGE1_CSV = Path(__file__).resolve().with_name("s1_layer1_minutes_stage1.csv")
OUT_HORIZON_CSV = Path(__file__).resolve().with_name("s1_layer1_minutes_horizon.csv")
OUT_ORACLE_JSON = Path(__file__).resolve().with_name("s1_oracle_parity_check.json")
S1_DATA_DIR = ROOT / "data/archive/2025-26/processed"
S1_SEED_DIR = ROOT / "data/archive/2024-25/processed"


def _load_prototypes() -> dict[str, type]:
    spec = importlib.util.spec_from_file_location("e1_layer1_minutes_prototypes", PROTOTYPE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["e1_layer1_minutes_prototypes"] = mod
    spec.loader.exec_module(mod)
    return dict(mod.PROTOTYPES)


def run_stage1_screen(horizon: int = 6) -> tuple[pd.DataFrame, pd.DataFrame]:
    prototypes = _load_prototypes()
    models_map: dict[str, Any] = {"def_xg_shrink_challenger": get_model("def_xg_shrink_challenger")}
    for name, cls in prototypes.items():
        models_map[name] = cls()

    df_perf = pd.read_parquet(S1_DATA_DIR / "player_performances.parquet")
    df_fixtures = pd.read_parquet(S1_DATA_DIR / "fixtures.parquet")
    deadlines = load_gameweek_deadlines(S1_DATA_DIR)
    completed_gws = sorted(df_perf["gameweek_id"].dropna().unique().astype(int).tolist())
    max_gw = completed_gws[-1]

    actual_pts = df_perf.groupby(["player_id", "gameweek_id"], as_index=False).agg(act_pts=("total_points", "sum"))
    club_active_gws: dict[int, set[int]] = defaultdict(set)
    for _, r in df_fixtures.iterrows():
        gw = int(r["gameweek_id"])
        club_active_gws[int(r["home_club_id"])].add(gw)
        club_active_gws[int(r["away_club_id"])].add(gw)

    by_model_step: dict[str, dict[int, list[pd.DataFrame]]] = {
        name: {step: [] for step in range(horizon)} for name in models_map
    }
    xp_frames_by_model: dict[str, list[pd.DataFrame]] = {name: [] for name in models_map}

    for gw in completed_gws:
        deadline = deadlines.get(gw)
        eff_h = min(horizon, max_gw - gw + 1)
        df_feat = build_features(
            S1_DATA_DIR,
            gw,
            horizon=eff_h,
            seed_processed_dir=S1_SEED_DIR,
            use_archive_seed=False,
            as_of_gw=gw,
            history_before_gw=gw,
            target_deadline=deadline,
            minutes_prior_source="seed_state",
        )
        df_feat["native_rules_version"] = "2025-26"
        df_feat.attrs["issue_gameweek"] = gw
        hist_before = history_before_target(df_perf, gw, deadline, require_kickoff_time=False)

        active_clubs = {cid for cid, gws in club_active_gws.items() if gw in gws}
        active_pids = set(df_feat.loc[df_feat["club_id"].isin(active_clubs), "player_id"].astype(int))
        act_sub = actual_pts[actual_pts["gameweek_id"] == gw][["player_id", "act_pts"]]

        for name, model in models_map.items():
            model.fit(hist_before)
            raw_pred = model.predict(df_feat, eff_h)
            preds_eval = extract_minutes_prediction_frame(model, df_feat, horizon=eff_h, issue_gw=gw)
            for step in range(eff_h):
                eval_gw = gw + step
                frame = build_minutes_evaluation_frame(preds_eval, df_perf, eval_gw)
                if not frame.empty:
                    frame["gameweek"] = eval_gw
                    by_model_step[name][step].append(frame)

            gw_pred = (
                raw_pred[(raw_pred["gameweek_id"] == gw) & (raw_pred["player_id"].isin(active_pids))]
                .groupby("player_id", as_index=False)["projected_points"]
                .sum()
                .rename(columns={"projected_points": "pred_pts"})
            )
            xp_sub = pd.DataFrame({"player_id": sorted(active_pids)}).merge(gw_pred, on="player_id", how="left")
            xp_sub["pred_pts"] = xp_sub["pred_pts"].fillna(0.0)
            xp_sub = xp_sub.merge(act_sub, on="player_id", how="left")
            xp_sub["act_pts"] = xp_sub["act_pts"].fillna(0.0)
            xp_frames_by_model[name].append(xp_sub)

    champ_t0 = pd.concat(by_model_step["def_xg_shrink_challenger"][0], ignore_index=True)
    summary_rows: list[dict[str, Any]] = []
    horizon_rows: list[dict[str, Any]] = []

    for name in models_map:
        t0_df = pd.concat(by_model_step[name][0], ignore_index=True)
        t05_df = pd.concat([f for step in range(horizon) for f in by_model_step[name][step]], ignore_index=True)
        m_t0 = compute_minutes_metrics(t0_df)
        m_t05 = compute_minutes_metrics(t05_df)
        gate_t0 = evaluate_minutes_from_eval_frames(champ_t0, t0_df)

        xp_df = pd.concat(xp_frames_by_model[name], ignore_index=True)
        err_xp = xp_df["pred_pts"] - xp_df["act_pts"]
        by_pos_t0 = m_t0.stratified.get("by_position", {})
        by_pos_t05 = m_t05.stratified.get("by_position", {})

        summary_rows.append({
            "model": name,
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
            "t0_tier1_passed": bool(gate_t0.passed) if name != "def_xg_shrink_challenger" else None,
            "t0_delta_mae": round(float(gate_t0.delta_mae), 4) if name != "def_xg_shrink_challenger" else 0.0,
            "t0_bootstrap_p": round(float(gate_t0.bootstrap_p), 4) if name != "def_xg_shrink_challenger" else None,
        })

        for step in range(horizon):
            s_df = pd.concat(by_model_step[name][step], ignore_index=True)
            sm = compute_minutes_metrics(s_df)
            sg = compute_minutes_metrics(s_df[s_df["position_id"] == 1])
            horizon_rows.append({
                "model": name,
                "horizon_step": step,
                "active_mae": round(sm.mae, 4),
                "overall_mae": round(sm.overall_mae, 4),
                "brier_score": round(sm.brier_score, 5),
                "false_start_pct": round(float(sm.stratified.get("false_start_rate", 0.0)) * 100.0, 3),
                "gkp_active_mae": round(sg.mae, 4),
            })

    df_summary = pd.DataFrame(summary_rows)
    df_horizon = pd.DataFrame(horizon_rows)
    df_summary.to_csv(OUT_STAGE1_CSV, index=False)
    df_horizon.to_csv(OUT_HORIZON_CSV, index=False)
    return df_summary, df_horizon


def run_oracle_parity() -> dict[str, Any]:
    prototypes = _load_prototypes()
    orig_get_model = walkforward.get_model
    walkforward.get_model = lambda name: prototypes[name]() if name in prototypes else orig_get_model(name)
    try:
        champ_res = run_walkforward_backtest(
            WalkforwardConfig(
                model_name="def_xg_shrink_challenger",
                data_dir=S1_DATA_DIR,
                start_gw=1,
                end_gw=5,
                seed_processed_dir=S1_SEED_DIR,
                oracle_minutes=True,
            )
        )
        checks: dict[str, bool] = {}
        for name in prototypes:
            cand_res = run_walkforward_backtest(
                WalkforwardConfig(
                    model_name=name,
                    data_dir=S1_DATA_DIR,
                    start_gw=1,
                    end_gw=5,
                    seed_processed_dir=S1_SEED_DIR,
                    oracle_minutes=True,
                )
            )
            checks[name] = bool(cand_res.df_eval.equals(champ_res.df_eval))
    finally:
        walkforward.get_model = orig_get_model

    payload = {
        "gw_range": "1-5",
        "all_exact_equal": all(checks.values()),
        "per_variant_exact_equal": checks,
    }
    OUT_ORACLE_JSON.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    df_summary, _ = run_stage1_screen(horizon=6)
    oracle = run_oracle_parity()
    print("=== E1 Layer 1 Stage 1 Minutes Screen (S-1 GW1-38, horizon=6) ===")
    print(df_summary.to_string(index=False))
    print("=== Oracle Participation State GW1-5 Sanity ===")
    print(json.dumps(oracle, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
