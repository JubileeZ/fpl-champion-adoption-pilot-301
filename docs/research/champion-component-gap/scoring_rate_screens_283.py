"""Causal pre-deadline 2025-26 (#283) scoring-rate diagnostic screens.

Runs strictly outside ``models/`` on ``2025-26`` (``S-1`` Dev, seeded from ``2024-25``)
using pre-deadline participation and pre-deadline club metadata only:

1. MID assists: compare Champion forecast assists, recorded Opta ``expected_assists``,
   and official FPL ``assists`` on identical player-fixtures, then test strictly
   expanding-window predictability of official assists / the ``assists - xA`` gap.
2. Premium-FWD (``> £7.5m`` pre-deadline price) goals: rank ``forecast_goals`` per
   fixture, inspect top 10% tail and full band separately across SGW vs DGW, and run
   Leave-One-Forward-Out (LOFO) persistence checks on SGW.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

if __name__ == "__main__":
    for _env_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(_env_var, "1")

import numpy as np
import pandas as pd
from scipy import stats

ROOT: Path = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtesting.walkforward import load_gameweek_deadlines  # noqa: E402
from features.builder import build_features, history_before_target  # noqa: E402
from models import get_model  # noqa: E402
from models.multi_feature_assist_challenger import (  # noqa: E402
    _MULT_CLIP,
    _RIDGE_LAMBDA,
    _attach_club,
    _club_asof,
    _club_fixture_table,
    _design,
    _player_asof,
    _poisson_ridge,
)

OUT_DIR: Path = Path(__file__).resolve().parent
S1_DATA_DIR: Path = ROOT / "data/archive/2025-26/processed"
S1_SEED_DIR: Path = ROOT / "data/archive/2024-25/processed"

_GKP_POS: int = 1
_MID_POS: int = 3
_FWD_POS: int = 4
_ASSIST_PTS: float = 3.0
_FWD_GOAL_PTS: float = 4.0
_PREMIUM_COST_THRESHOLD: float = 75.0
_PRICE_BINS: list[float] = [-np.inf, 50.0, _PREMIUM_COST_THRESHOLD, np.inf]
_PRICE_LABELS: list[str] = ["<=5.0", "5.1-7.5", ">7.5"]
_JOIN_KEYS: list[str] = ["player_id", "fixture_id", "gameweek_id"]

METHOD_ELIGIBILITY: dict[str, str] = {
    "champion_xa_glm": "baseline",
    "mid_pooled_ratio": "dead_until_2027-09-29 (atk_01 position FPL-assist conversion)",
    "mid_pooled_additive": "diagnostic_only (pooled MID assists-xA shift)",
    "player_shrunk_gap_k900": "dead_until_2027-09-28 (off_k900 player assist offset)",
    "causal_ridge_gap_proxy": "eligible_non_locked (causal pre-GW ridge on official-vs-xA residual)",
    "causal_poisson_official_assists": "eligible_non_locked (Champion xA Poisson GLM trained on official assists)",
}


def assign_deciles(values: pd.Series) -> pd.Series:
    """Assign 1..10 decile bins by average percentile rank (empty deciles possible on ties)."""
    if values.empty:
        return pd.Series(dtype=int, index=values.index)
    pct = values.rank(method="average", pct=True)
    return np.ceil(pct * 10.0).clip(lower=1.0, upper=10.0).astype(int)


def _gw_clustered_one_sided_p(deltas: np.ndarray, gameweeks: np.ndarray, *, alternative: str) -> tuple[float, float, int]:
    """Return ``(gw_mean, p_value, n_gws)`` clustering per-fixture deltas by gameweek."""
    frame = pd.DataFrame({"delta": deltas, "gw": gameweeks})
    gw_means = frame.groupby("gw")["delta"].mean().to_numpy(dtype=float)
    n_gws = len(gw_means)
    if n_gws == 0:
        return 0.0, 1.0, 0
    mean_val = float(np.mean(gw_means))
    if n_gws < 2:
        return mean_val, 1.0, n_gws
    sd = float(np.std(gw_means, ddof=1))
    if sd <= 1e-12:
        if (alternative == "less" and mean_val < 0.0) or (alternative == "greater" and mean_val > 0.0):
            return mean_val, 0.0, n_gws
        return mean_val, 1.0, n_gws
    t_stat = mean_val / (sd / math.sqrt(n_gws))
    p_val = float(stats.t.cdf(t_stat, df=n_gws - 1) if alternative == "less" else stats.t.sf(t_stat, df=n_gws - 1))
    return mean_val, p_val, n_gws


def build_s1_causal_fixture_frame(
    data_dir: Path = S1_DATA_DIR,
    seed_dir: Path = S1_SEED_DIR,
    *,
    start_gw: int = 1,
    end_gw: int = 38,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run causal pre-deadline ``def_xg_shrink_challenger`` predictions across ``S-1`` fixtures."""
    df_perf = pd.read_parquet(data_dir / "player_performances.parquet")
    df_players = pd.read_parquet(data_dir / "players.parquet")
    deadlines = load_gameweek_deadlines(data_dir)
    name_col = "web_name" if "web_name" in df_players.columns else "id"
    name_map = df_players.set_index("id")[name_col].astype(str).to_dict()

    model = get_model("def_xg_shrink_challenger")
    pred_chunks: list[pd.DataFrame] = []
    keep_cols = [
        "player_id",
        "fixture_id",
        "gameweek_id",
        "position_id",
        "club_id",
        "opponent_id",
        "is_home",
        "now_cost",
        "projected_minutes",
        "per90_xg",
        "per90_xa",
        "attack_multiplier",
        "xp_goals",
        "xp_assists",
        "projected_points",
    ]
    for gw in range(start_gw, end_gw + 1):
        deadline = deadlines.get(gw)
        df_feat = build_features(
            data_dir,
            gw,
            horizon=1,
            seed_processed_dir=seed_dir,
            use_archive_seed=False,
            as_of_gw=gw,
            history_before_gw=gw,
            target_deadline=deadline,
            minutes_prior_source="seed_state",
        )
        df_feat["native_rules_version"] = "2025-26"
        df_feat.attrs["issue_gameweek"] = gw
        hist_before = history_before_target(df_perf, gw, deadline, require_kickoff_time=False)
        model.fit(hist_before)
        raw_pred = model.predict(df_feat, 1)
        merged = raw_pred[raw_pred["fixture_id"] >= 0].merge(
            df_feat[
                [
                    "player_id",
                    "fixture_id",
                    "gameweek_id",
                    "position_id",
                    "club_id",
                    "opponent_id",
                    "is_home",
                    "now_cost",
                    "per90_xg",
                    "per90_xa",
                    "attack_multiplier",
                ]
            ].drop_duplicates(_JOIN_KEYS),
            on=_JOIN_KEYS,
            how="left",
            suffixes=("", "_feat"),
            validate="one_to_one",
        )
        for col in ("position_id", "club_id", "opponent_id", "is_home", "now_cost", "per90_xg", "per90_xa", "attack_multiplier"):
            feat_col = f"{col}_feat"
            if feat_col in merged.columns:
                merged[col] = merged[col].fillna(merged[feat_col]) if col in merged.columns else merged[feat_col]
        merged["player_name"] = merged["player_id"].map(name_map).fillna(merged["player_id"].astype(str))
        pred_chunks.append(merged[[*keep_cols, "player_name"]])
        if gw == start_gw or gw % 5 == 0 or gw == end_gw:
            print(f"[S-1 causal] GW{gw}/{end_gw} ready", flush=True)

    return pd.concat(pred_chunks, ignore_index=True), df_perf


def join_causal_forecasts_with_actuals(
    pred_df: pd.DataFrame,
    perf_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Left-join pre-deadline fixture forecasts with settled outcomes and attach schedule/price tags."""
    if pred_df.duplicated(_JOIN_KEYS).any():
        raise ValueError("Duplicate (player_id, fixture_id, gameweek_id) keys in causal forecasts")
    if perf_df.duplicated(_JOIN_KEYS).any():
        raise ValueError("Duplicate (player_id, fixture_id, gameweek_id) keys in player_performances")

    df = pred_df[pred_df["fixture_id"] >= 0].copy()
    fx_counts = df.groupby(["player_id", "gameweek_id"])["fixture_id"].transform("nunique")
    df["gw_fixture_count"] = fx_counts.astype(int)
    df["gw_schedule_type"] = np.where(df["gw_fixture_count"] >= 2, "DGW", "SGW")

    perf_cols = {
        "minutes": "actual_minutes",
        "goals_scored": "actual_goals",
        "assists": "actual_assists",
        "expected_goals": "actual_xg",
        "expected_assists": "actual_xa",
        "creativity": "actual_creativity",
        "opponent_club_id": "actual_opponent_club_id",
        "was_home": "actual_was_home",
    }
    avail = [c for c in [*_JOIN_KEYS, *perf_cols.keys()] if c in perf_df.columns]
    perf_sub = perf_df[avail].rename(columns=perf_cols)
    joined = df.merge(perf_sub, on=_JOIN_KEYS, how="left", validate="one_to_one")

    for target_col in ("actual_minutes", "actual_goals", "actual_assists", "actual_xg", "actual_xa", "actual_creativity"):
        joined[target_col] = pd.to_numeric(joined.get(target_col, 0.0), errors="coerce").fillna(0.0).astype(float)

    joined["forecast_assists"] = _num_arr(joined, "xp_assists") / _ASSIST_PTS
    joined["forecast_goals"] = _num_arr(joined, "xp_goals") / _FWD_GOAL_PTS
    joined["now_cost"] = _num_arr(joined, "now_cost")
    joined["price_tier"] = pd.cut(joined["now_cost"], bins=_PRICE_BINS, labels=_PRICE_LABELS).astype(str)

    # Audit played rows missed by causal pre-deadline club lag
    pred_keys = joined.set_index(_JOIN_KEYS).index
    played_perf = perf_df[pd.to_numeric(perf_df["minutes"], errors="coerce").fillna(0.0) > 0]
    unmatched_mask = ~played_perf.set_index(_JOIN_KEYS).index.isin(pred_keys)
    unmatched_played = played_perf[unmatched_mask]
    coverage_stats = {
        "total_pred_fixtures": int(len(joined)),
        "total_played_perf_rows": int(len(played_perf)),
        "matched_played_rows": int(len(played_perf) - len(unmatched_played)),
        "unmatched_played_rows": int(len(unmatched_played)),
        "unmatched_played_pct": round(100.0 * len(unmatched_played) / max(len(played_perf), 1), 3),
    }
    return joined, coverage_stats


def _calibration_metrics(slice_df: pd.DataFrame, *, pool: str, price_tier: str, decile: str) -> dict[str, Any]:
    fa = slice_df["forecast_assists"].to_numpy(dtype=float)
    xa = slice_df["actual_xa"].to_numpy(dtype=float)
    act = slice_df["actual_assists"].to_numpy(dtype=float)
    return {
        "pool": pool,
        "price_tier": price_tier,
        "forecast_decile": decile,
        "n_fixtures": int(len(slice_df)),
        "mean_forecast_assists": round(float(np.mean(fa)), 6),
        "mean_xa": round(float(np.mean(xa)), 6),
        "mean_actual_assists": round(float(np.mean(act)), 6),
        "bias_vs_xa": round(float(np.mean(fa - xa)), 6),
        "bias_vs_actual": round(float(np.mean(fa - act)), 6),
        "actual_minus_xa": round(float(np.mean(act - xa)), 6),
        "mae_vs_xa": round(float(np.mean(np.abs(fa - xa))), 6),
        "mse_vs_xa": round(float(np.mean((fa - xa) ** 2)), 6),
        "mae_vs_actual": round(float(np.mean(np.abs(fa - act))), 6),
        "mse_vs_actual": round(float(np.mean((fa - act) ** 2)), 6),
    }


def _num_arr(df: pd.DataFrame, col: str, default: float = 0.0) -> np.ndarray:
    """Return finite float64 numpy array for column ``col``."""
    return pd.to_numeric(df[col], errors="coerce").fillna(default).to_numpy(dtype=float)


def _appeared_pool(df: pd.DataFrame) -> pd.DataFrame:
    """Subset fixtures where player recorded positive actual minutes."""
    return df[df["actual_minutes"] > 0]


def compute_mid_assists_calibration(joined_df: pd.DataFrame) -> pd.DataFrame:
    """Compute MID assist calibration vs recorded Opta ``actual_xa`` and official ``actual_assists``."""
    mid = joined_df[joined_df["position_id"] == _MID_POS].copy()
    pools = {"all_mid_fixtures": mid, "appeared_mid_fixtures": _appeared_pool(mid)}
    rows: list[dict[str, Any]] = []
    for pool_name, pool_df in pools.items():
        if pool_df.empty:
            continue
        for tier in ("all", *_PRICE_LABELS):
            tier_df = pool_df if tier == "all" else pool_df[pool_df["price_tier"] == tier]
            if tier_df.empty:
                continue
            rows.append(_calibration_metrics(tier_df, pool=pool_name, price_tier=tier, decile="all"))
            deciles = assign_deciles(tier_df["forecast_assists"])
            for d in range(1, 11):
                sub = tier_df[deciles == d]
                if not sub.empty:
                    rows.append(_calibration_metrics(sub, pool=pool_name, price_tier=tier, decile=str(d)))
    return pd.DataFrame(rows)


def _fit_linear_ridge(x: np.ndarray, y: np.ndarray, lam: float = 50.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit ridge linear regression with unpenalized intercept on standardized covariates."""
    mean = x.mean(axis=0)
    sd = np.where(x.std(axis=0) > 1e-9, x.std(axis=0), 1.0)
    design = np.column_stack([np.ones(len(x)), (x - mean) / sd])
    penalty = lam * np.eye(design.shape[1])
    penalty[0, 0] = 0.0
    beta = np.linalg.solve(design.T @ design + penalty, design.T @ y)
    return beta, mean, sd


def _ridge_design_matrix(df: pd.DataFrame) -> np.ndarray:
    return np.column_stack([
        np.log1p(_num_arr(df, "projected_minutes")),
        np.log(np.maximum(_num_arr(df, "per90_xa"), 0.01)),
        np.log(np.maximum(_num_arr(df, "per90_xg"), 0.01)),
        np.log(np.maximum(_num_arr(df, "attack_multiplier", 1.0), 0.25)),
        pd.Series(df["is_home"]).astype(float).fillna(0.0).to_numpy(dtype=float),
        _num_arr(df, "now_cost", 50.0) / 100.0,
        _num_arr(df, "forecast_assists"),
    ])


def _history_for_poisson(joined_df: pd.DataFrame, perf_df: pd.DataFrame | None) -> pd.DataFrame:
    if perf_df is not None:
        cols = ["player_id", "fixture_id", "gameweek_id", "opponent_club_id", "was_home", "minutes", "expected_goals", "expected_assists", "assists", "creativity"]
        hist = perf_df[[c for c in cols if c in perf_df.columns]].copy()
        num = [c for c in hist.columns if c != "was_home"]
        hist[num] = hist[num].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        return hist
    return pd.DataFrame({
        "player_id": joined_df["player_id"].to_numpy(dtype=float),
        "fixture_id": joined_df["fixture_id"].to_numpy(dtype=float),
        "gameweek_id": joined_df["gameweek_id"].to_numpy(dtype=float),
        "opponent_club_id": pd.to_numeric(joined_df["opponent_id"], errors="coerce").fillna(0.0).to_numpy(dtype=float),
        "was_home": joined_df["is_home"].astype(bool).to_numpy(),
        "minutes": joined_df["actual_minutes"].to_numpy(dtype=float),
        "expected_goals": joined_df["actual_xg"].to_numpy(dtype=float),
        "expected_assists": joined_df["actual_xa"].to_numpy(dtype=float),
        "assists": joined_df["actual_assists"].to_numpy(dtype=float),
        "creativity": joined_df["actual_creativity"].to_numpy(dtype=float),
    })


def _poisson_feature_block(
    meta: dict[str, np.ndarray],
    hist_slice: pd.DataFrame,
    positions: pd.Series,
    player_ids: np.ndarray,
    own_clubs: np.ndarray,
    opp_clubs: np.ndarray,
    clubs: pd.DataFrame,
    league: float,
) -> pd.DataFrame:
    """Assemble Champion-matching Poisson GLM design rows with attached causal club strengths."""
    frame = pd.concat([
        pd.DataFrame(meta),
        _player_asof(hist_slice, positions, pd.unique(player_ids)).reindex(player_ids).reset_index(drop=True),
    ], axis=1)
    return _attach_club(frame, own_clubs, opp_clubs, clubs, league)


def _precompute_poisson_train_chunks(
    hist: pd.DataFrame,
    positions: pd.Series,
    max_train_gw: int,
) -> tuple[dict[int, pd.DataFrame], pd.DataFrame]:
    """Precompute each training GW's causal design slice once (O(G) instead of O(G^2))."""
    causal_hist = hist[hist["gameweek_id"] < max_train_gw]
    if causal_hist.empty:
        return {}, pd.DataFrame()
    club_fx = _club_fixture_table(causal_hist)
    club_of = club_fx.set_index(["fixture_id", "opp"])["club"]
    chunks: dict[int, pd.DataFrame] = {}
    for train_gw in sorted(causal_hist["gameweek_id"].unique()):
        gw_int = int(train_gw)
        p_sub = causal_hist[causal_hist["gameweek_id"] < gw_int]
        if gw_int < 2 or p_sub.empty:
            continue
        target = causal_hist[(causal_hist["gameweek_id"] == gw_int) & (causal_hist["minutes"] > 0)]
        if target.empty:
            continue
        clubs, league = _club_asof(club_fx, gw_int)
        own = club_of.reindex(pd.MultiIndex.from_arrays([target["fixture_id"], target["opponent_club_id"]])).to_numpy()
        chunks[gw_int] = _poisson_feature_block(
            {
                "minutes": target["minutes"].to_numpy(),
                "y": target["assists"].to_numpy(),
                "home": target["was_home"].astype(bool).to_numpy(),
            },
            p_sub,
            positions,
            target["player_id"].to_numpy(),
            own,
            target["opponent_club_id"].to_numpy(),
            clubs,
            league,
        )
    return chunks, club_fx


def _causal_poisson_official_gw(
    gw: int,
    gw_mid: pd.DataFrame,
    prior_hist: pd.DataFrame,
    positions: pd.Series,
    train_chunks: dict[int, pd.DataFrame],
    club_fx: pd.DataFrame,
    *,
    min_train_gws: int,
    min_train_rows: int,
) -> np.ndarray:
    """Fit Champion's exact xA Poisson GLM covariate structure on official ``assists`` prior to ``gw``."""
    if prior_hist.empty or prior_hist["gameweek_id"].nunique() < min_train_gws or club_fx.empty:
        return gw_mid["forecast_assists"].to_numpy(dtype=float)

    train_parts = [chunk for t_gw, chunk in sorted(train_chunks.items()) if t_gw < gw]
    if not train_parts:
        return gw_mid["forecast_assists"].to_numpy(dtype=float)
    train = pd.concat(train_parts, ignore_index=True)
    train = train[train["position"] != _GKP_POS]
    if len(train) < min_train_rows:
        return gw_mid["forecast_assists"].to_numpy(dtype=float)

    log_base, z = _design(train)
    mu, sd = z.mean(axis=0), z.std(axis=0) + 1e-9
    offset = np.log(np.maximum(train["minutes"].to_numpy(dtype=float), 1e-3) / 90.0) + log_base
    beta = _poisson_ridge((z - mu) / sd, train["y"].to_numpy(dtype=float), offset, _RIDGE_LAMBDA)

    clubs, league = _club_asof(club_fx, gw)
    pred_frame = _poisson_feature_block(
        {
            "player_id": gw_mid["player_id"].to_numpy(),
            "home": gw_mid["is_home"].astype(bool).to_numpy(),
        },
        prior_hist,
        positions,
        gw_mid["player_id"].to_numpy(),
        gw_mid["club_id"].to_numpy(),
        gw_mid["opponent_id"].to_numpy(),
        clubs,
        league,
    )
    p_log_base, p_z = _design(pred_frame)
    rates = np.exp(p_log_base) * np.clip(np.exp(beta[0] + ((p_z - mu) / sd) @ beta[1:]), *_MULT_CLIP)
    return np.clip(rates * gw_mid["projected_minutes"].to_numpy(dtype=float) / 90.0, 0.0, None)


def _aggregate_mid_gap_segments(full_pred: pd.DataFrame, *, eval_start_gw: int, eval_end_gw: int) -> pd.DataFrame:
    """Aggregate causal MID official-assist predictions across pools, segments, and GW clusters."""
    segments = [
        ("full", eval_start_gw, eval_end_gw),
        ("early_mid", max(eval_start_gw, 5), min(eval_end_gw, 19)),
        ("late", max(eval_start_gw, 20), eval_end_gw),
    ]
    pools = {"all_mid_fixtures": full_pred, "appeared_mid_fixtures": _appeared_pool(full_pred)}
    methods = [
        "champion_xa_glm",
        "mid_pooled_ratio",
        "mid_pooled_additive",
        "player_shrunk_gap_k900",
        "causal_ridge_gap_proxy",
        "causal_poisson_official_assists",
    ]
    out_rows: list[dict[str, Any]] = []
    for pool_name, pool_df in pools.items():
        if pool_df.empty:
            continue
        for seg_name, seg_lo, seg_hi in segments:
            if seg_lo > seg_hi:
                continue
            seg_df = pool_df[(pool_df["gameweek_id"] >= seg_lo) & (pool_df["gameweek_id"] <= seg_hi)]
            if seg_df.empty:
                continue
            act = seg_df["actual_assists"].to_numpy(dtype=float)
            champ_p = seg_df["champion_xa_glm"].to_numpy(dtype=float)
            champ_mse_vec = (champ_p - act) ** 2
            champ_mae_vec = np.abs(champ_p - act)
            champ_mse = float(np.mean(champ_mse_vec))
            champ_mae = float(np.mean(champ_mae_vec))
            gws = seg_df["gameweek_id"].to_numpy(dtype=int)

            for method in methods:
                pred_v = seg_df[method].to_numpy(dtype=float)
                mse_vec = (pred_v - act) ** 2
                mae_vec = np.abs(pred_v - act)
                delta_mse_vec = mse_vec - champ_mse_vec
                gw_frame = pd.DataFrame({"gw": gws, "dmse": delta_mse_vec}).groupby("gw")["dmse"].mean()
                pct_improved = float(np.mean(gw_frame.to_numpy(dtype=float) < 0.0) * 100.0) if len(gw_frame) else 0.0
                _, p_val, _ = _gw_clustered_one_sided_p(delta_mse_vec, gws, alternative="less")
                out_rows.append({
                    "pool": pool_name,
                    "segment": seg_name,
                    "method": method,
                    "ledger_eligibility": METHOD_ELIGIBILITY[method],
                    "n_fixtures": int(len(seg_df)),
                    "mean_pred": round(float(np.mean(pred_v)), 6),
                    "mean_actual": round(float(np.mean(act)), 6),
                    "bias_vs_actual": round(float(np.mean(pred_v - act)), 6),
                    "mse_vs_actual": round(float(np.mean(mse_vec)), 6),
                    "delta_mse_vs_champ": round(float(np.mean(mse_vec)) - champ_mse, 6),
                    "mae_vs_actual": round(float(np.mean(mae_vec)), 6),
                    "delta_mae_vs_champ": round(float(np.mean(mae_vec)) - champ_mae, 6),
                    "pct_gws_mse_improved": round(pct_improved, 2),
                    "gw_clustered_p_mse_improved": round(p_val, 6) if method != "champion_xa_glm" else 1.0,
                })
    return pd.DataFrame(out_rows)


def evaluate_mid_gap_predictability(
    joined_df: pd.DataFrame,
    *,
    perf_df: pd.DataFrame | None = None,
    eval_start_gw: int = 5,
    eval_end_gw: int = 38,
    min_train_gws: int = 3,
    min_train_rows: int = 200,
) -> pd.DataFrame:
    """Evaluate strictly causal expanding-window MID official-assist predictors against Champion."""
    mid = joined_df[joined_df["position_id"] == _MID_POS].copy()
    hist = _history_for_poisson(joined_df, perf_df)
    positions = joined_df.drop_duplicates("player_id").set_index("player_id")["position_id"]

    eval_gws = sorted(gw for gw in mid["gameweek_id"].unique() if eval_start_gw <= int(gw) <= eval_end_gw)
    max_eval_gw = int(eval_gws[-1]) if eval_gws else 0
    train_chunks, club_fx = _precompute_poisson_train_chunks(hist, positions, max_train_gw=max_eval_gw)
    pred_records: list[pd.DataFrame] = []

    for gw in eval_gws:
        gw_i = int(gw)
        gw_df = mid[mid["gameweek_id"] == gw_i].copy()
        prior_all = mid[mid["gameweek_id"] < gw_i]
        prior_app = _appeared_pool(prior_all)
        champ = gw_df["forecast_assists"].to_numpy(dtype=float)
        proj_mins = gw_df["projected_minutes"].to_numpy(dtype=float)

        # 1. Ledger-locked pooled ratio (official assists / recorded xA over prior appeared MID rows)
        xa_sum = float(prior_app["actual_xa"].sum())
        ratio = float(prior_app["actual_assists"].sum()) / xa_sum if xa_sum > 1e-6 else 1.0
        gw_df["mid_pooled_ratio"] = np.clip(champ * np.clip(ratio, 0.25, 4.0), 0.0, None)

        # 2. Pooled additive gap scaled by projected minutes
        prior_mins = float(prior_app["actual_minutes"].mean()) if not prior_app.empty else 75.0
        mean_gap = float((prior_app["actual_assists"] - prior_app["actual_xa"]).mean()) if not prior_app.empty else 0.0
        gw_df["mid_pooled_additive"] = np.clip(champ + mean_gap * (proj_mins / max(prior_mins, 1.0)), 0.0, None)

        # 3. Ledger-locked player-level shrunk assist-xA offset (K=900)
        if prior_app.empty:
            gw_df["player_shrunk_gap_k900"] = champ
        else:
            p_agg = prior_app.groupby("player_id").agg(
                ast=("actual_assists", "sum"),
                xa=("actual_xa", "sum"),
                mins=("actual_minutes", "sum"),
            )
            p_off = ((p_agg["ast"] - p_agg["xa"]) * 90.0 / (p_agg["mins"] + 900.0)).to_dict()
            off_per90 = gw_df["player_id"].map(p_off).fillna(0.0).to_numpy(dtype=float)
            gw_df["player_shrunk_gap_k900"] = np.clip(champ + off_per90 * (proj_mins / 90.0), 0.0, None)

        # 4. Eligible causal ridge predicting (assists - expected_assists) on prior appeared MID rows
        if len(prior_app) >= max(10, min_train_rows // 10):
            x_tr = _ridge_design_matrix(prior_app)
            y_tr = (prior_app["actual_assists"] - prior_app["actual_xa"]).to_numpy(dtype=float)
            beta, mean_x, sd_x = _fit_linear_ridge(x_tr, y_tr, lam=50.0)
            x_te = _ridge_design_matrix(gw_df)
            pred_gap = beta[0] + ((x_te - mean_x) / sd_x) @ beta[1:]
            gw_df["causal_ridge_gap_proxy"] = np.clip(champ + pred_gap, 0.0, None)
        else:
            gw_df["causal_ridge_gap_proxy"] = champ

        # 5. Eligible Champion Poisson GLM covariate/offset structure re-targeted to official assists
        prior_hist = hist[hist["gameweek_id"] < gw_i]
        gw_df["causal_poisson_official_assists"] = _causal_poisson_official_gw(
            gw_i,
            gw_df,
            prior_hist,
            positions,
            train_chunks,
            club_fx,
            min_train_gws=min_train_gws,
            min_train_rows=min_train_rows,
        )
        gw_df["champion_xa_glm"] = champ
        pred_records.append(gw_df)

    full_pred = pd.concat(pred_records, ignore_index=True)
    return _aggregate_mid_gap_segments(full_pred, eval_start_gw=eval_start_gw, eval_end_gw=eval_end_gw)


def _summarize_fwd_slice(
    slice_df: pd.DataFrame,
    *,
    band: str,
    pool: str,
    slice_scope: str,
    schedule_type: str,
    threshold: float,
) -> dict[str, Any]:
    fg = slice_df["forecast_goals"].to_numpy(dtype=float)
    ag = slice_df["actual_goals"].to_numpy(dtype=float)
    xg = slice_df["actual_xg"].to_numpy(dtype=float)
    err = fg - ag
    _, p_over, _ = _gw_clustered_one_sided_p(err, slice_df["gameweek_id"].to_numpy(dtype=int), alternative="greater")
    return {
        "band": band,
        "pool": pool,
        "slice_scope": slice_scope,
        "schedule_type": schedule_type,
        "n_fixtures": int(len(slice_df)),
        "n_players": int(slice_df["player_id"].nunique()),
        "threshold_forecast_goals": round(float(threshold), 6),
        "mean_forecast_goals": round(float(np.mean(fg)), 6),
        "mean_actual_goals": round(float(np.mean(ag)), 6),
        "mean_xg": round(float(np.mean(xg)), 6),
        "forecast_minus_actual": round(float(np.mean(err)), 6),
        "forecast_minus_xg": round(float(np.mean(fg - xg)), 6),
        "sum_forecast_minus_actual": round(float(np.sum(err)), 4),
        "mae_vs_actual": round(float(np.mean(np.abs(err))), 6),
        "mse_vs_actual": round(float(np.mean(err**2)), 6),
        "gw_clustered_p_overpred": round(p_over, 6),
    }


def compute_fwd_goals_tail_sgw_dgw(joined_df: pd.DataFrame) -> pd.DataFrame:
    """Rank per-fixture FWD goal forecasts and report top-10% + full-band SGW vs DGW errors."""
    fwd = joined_df[joined_df["position_id"] == _FWD_POS].copy()
    bands = {">7.5": fwd[fwd["now_cost"] > _PREMIUM_COST_THRESHOLD], "all_fwd": fwd}
    rows: list[dict[str, Any]] = []
    for band_name, band_df in bands.items():
        pools = {"all_fixtures": band_df, "appeared_fixtures": _appeared_pool(band_df)}
        for pool_name, pool_df in pools.items():
            if pool_df.empty:
                continue
            cutoff = float(pool_df["forecast_goals"].quantile(0.90))
            scopes = {
                "full_band": (pool_df, float(pool_df["forecast_goals"].min())),
                "top_10pct": (pool_df[pool_df["forecast_goals"] >= cutoff], cutoff),
            }
            for scope_name, (scope_df, thresh) in scopes.items():
                for sched in ("SGW", "DGW", "ALL"):
                    sub = scope_df if sched == "ALL" else scope_df[scope_df["gw_schedule_type"] == sched]
                    if not sub.empty:
                        rows.append(
                            _summarize_fwd_slice(
                                sub,
                                band=band_name,
                                pool=pool_name,
                                slice_scope=scope_name,
                                schedule_type=sched,
                                threshold=thresh,
                            )
                        )
    return pd.DataFrame(rows)


def compute_fwd_goals_lofo(joined_df: pd.DataFrame) -> pd.DataFrame:
    """Run Leave-One-Forward-Out (LOFO) persistence check on ``>£7.5m`` SGW goals."""
    prem_fwd = joined_df[(joined_df["position_id"] == _FWD_POS) & (joined_df["now_cost"] > _PREMIUM_COST_THRESHOLD)].copy()
    pools = {"all_fixtures": prem_fwd, "appeared_fixtures": _appeared_pool(prem_fwd)}
    rows: list[dict[str, Any]] = []
    for pool_name, pool_df in pools.items():
        if pool_df.empty:
            continue
        cutoff = float(pool_df["forecast_goals"].quantile(0.90))
        sgw_full = pool_df[pool_df["gw_schedule_type"] == "SGW"]
        sgw_top10 = sgw_full[sgw_full["forecast_goals"] >= cutoff]
        for scope_name, scope_df in (("full_band", sgw_full), ("top_10pct", sgw_top10)):
            if scope_df.empty:
                continue
            pids = sorted(scope_df["player_id"].astype(int).unique())
            for pid in pids:
                dropped = scope_df[scope_df["player_id"] == pid]
                rem = scope_df[scope_df["player_id"] != pid]
                pname = str(dropped["player_name"].iloc[0])
                rem_bias = float((rem["forecast_goals"] - rem["actual_goals"]).mean()) if not rem.empty else 0.0
                rem_xg_bias = float((rem["forecast_goals"] - rem["actual_xg"]).mean()) if not rem.empty else 0.0
                rows.append({
                    "pool": pool_name,
                    "slice_scope": scope_name,
                    "dropped_player_id": pid,
                    "dropped_player_name": pname,
                    "dropped_fixtures": int(len(dropped)),
                    "dropped_sum_forecast": round(float(dropped["forecast_goals"].sum()), 4),
                    "dropped_sum_actual": round(float(dropped["actual_goals"].sum()), 4),
                    "dropped_sum_xg": round(float(dropped["actual_xg"].sum()), 4),
                    "remaining_fixtures": int(len(rem)),
                    "remaining_players": int(rem["player_id"].nunique()) if not rem.empty else 0,
                    "remaining_mean_forecast": round(float(rem["forecast_goals"].mean()), 6) if not rem.empty else 0.0,
                    "remaining_mean_actual": round(float(rem["actual_goals"].mean()), 6) if not rem.empty else 0.0,
                    "remaining_mean_xg": round(float(rem["actual_xg"].mean()), 6) if not rem.empty else 0.0,
                    "remaining_forecast_minus_actual": round(rem_bias, 6),
                    "remaining_forecast_minus_xg": round(rem_xg_bias, 6),
                    "remaining_sum_forecast_minus_actual": round(
                        float((rem["forecast_goals"] - rem["actual_goals"]).sum()), 4
                    )
                    if not rem.empty
                    else 0.0,
                    "overprediction_persists": bool(not rem.empty and rem_bias > 0.0),
                })
    return pd.DataFrame(rows)


def build_summary_payload(
    *,
    coverage: dict[str, Any],
    mid_cal: pd.DataFrame,
    mid_gap: pd.DataFrame,
    fwd_tail: pd.DataFrame,
    fwd_lofo: pd.DataFrame,
) -> dict[str, Any]:
    """Assemble compact headline summary JSON for ``#283`` decision gating."""
    mid_all = mid_cal[(mid_cal["pool"] == "all_mid_fixtures") & (mid_cal["price_tier"] == "all") & (mid_cal["forecast_decile"] == "all")].iloc[0]
    mid_app = mid_cal[(mid_cal["pool"] == "appeared_mid_fixtures") & (mid_cal["price_tier"] == "all") & (mid_cal["forecast_decile"] == "all")].iloc[0]

    non_locked = ["causal_ridge_gap_proxy", "causal_poisson_official_assists"]
    gap_sub = mid_gap[(mid_gap["pool"] == "all_mid_fixtures") & (mid_gap["method"].isin(non_locked))]
    gap_app = mid_gap[(mid_gap["pool"] == "appeared_mid_fixtures") & (mid_gap["method"].isin(non_locked))]

    sgw_full = fwd_tail[(fwd_tail["band"] == ">7.5") & (fwd_tail["pool"] == "all_fixtures") & (fwd_tail["slice_scope"] == "full_band") & (fwd_tail["schedule_type"] == "SGW")]
    sgw_top10 = fwd_tail[(fwd_tail["band"] == ">7.5") & (fwd_tail["pool"] == "all_fixtures") & (fwd_tail["slice_scope"] == "top_10pct") & (fwd_tail["schedule_type"] == "SGW")]
    dgw_top10 = fwd_tail[(fwd_tail["band"] == ">7.5") & (fwd_tail["pool"] == "all_fixtures") & (fwd_tail["slice_scope"] == "top_10pct") & (fwd_tail["schedule_type"] == "DGW")]
    dgw_full = fwd_tail[(fwd_tail["band"] == ">7.5") & (fwd_tail["pool"] == "all_fixtures") & (fwd_tail["slice_scope"] == "full_band") & (fwd_tail["schedule_type"] == "DGW")]

    lofo_all_full = fwd_lofo[(fwd_lofo["pool"] == "all_fixtures") & (fwd_lofo["slice_scope"] == "full_band")]
    lofo_all_top10 = fwd_lofo[(fwd_lofo["pool"] == "all_fixtures") & (fwd_lofo["slice_scope"] == "top_10pct")]

    return {
        "season": "2025-26",
        "seed": "2024-25",
        "mode": "strict_causal_pre_deadline_no_oracle",
        "coverage": coverage,
        "screen1_mid_assists": {
            "all_mid_fixtures": mid_all.to_dict(),
            "appeared_mid_fixtures": mid_app.to_dict(),
            "non_locked_gap_all_mid": gap_sub.to_dict("records"),
            "non_locked_gap_appeared_mid": gap_app.to_dict("records"),
        },
        "screen2_prem_fwd_goals": {
            "sgw_full": sgw_full.iloc[0].to_dict() if not sgw_full.empty else None,
            "sgw_top10": sgw_top10.iloc[0].to_dict() if not sgw_top10.empty else None,
            "dgw_full": dgw_full.iloc[0].to_dict() if not dgw_full.empty else None,
            "dgw_top10": dgw_top10.iloc[0].to_dict() if not dgw_top10.empty else None,
            "lofo_all_persist_full_band": bool(lofo_all_full["overprediction_persists"].all()) if not lofo_all_full.empty else False,
            "lofo_all_persist_top10": bool(lofo_all_top10["overprediction_persists"].all()) if not lofo_all_top10.empty else False,
            "lofo_min_remaining_bias_full_band": float(lofo_all_full["remaining_forecast_minus_actual"].min()) if not lofo_all_full.empty else 0.0,
            "lofo_min_remaining_bias_top10": float(lofo_all_top10["remaining_forecast_minus_actual"].min()) if not lofo_all_top10.empty else 0.0,
            "lofo_n_players_top10": int(len(lofo_all_top10)),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run #283 causal pre-deadline S-1 scoring-rate screens.")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    pred_df, perf_df = build_s1_causal_fixture_frame()
    joined_df, coverage = join_causal_forecasts_with_actuals(pred_df, perf_df)

    mid_cal = compute_mid_assists_calibration(joined_df)
    print("[S-1] MID assist calibration done", flush=True)
    mid_gap = evaluate_mid_gap_predictability(joined_df, perf_df=perf_df)
    print("[S-1] MID gap predictability done", flush=True)
    fwd_tail = compute_fwd_goals_tail_sgw_dgw(joined_df)
    fwd_lofo = compute_fwd_goals_lofo(joined_df)
    print("[S-1] Prem-FWD SGW/DGW + LOFO done", flush=True)
    summary = build_summary_payload(
        coverage=coverage, mid_cal=mid_cal, mid_gap=mid_gap, fwd_tail=fwd_tail, fwd_lofo=fwd_lofo
    )

    mid_cal.to_csv(out_dir / "s1_283_mid_assists_calibration.csv", index=False)
    mid_gap.to_csv(out_dir / "s1_283_mid_assists_gap_predictability.csv", index=False)
    fwd_tail.to_csv(out_dir / "s1_283_fwd_goals_tail_sgw_dgw.csv", index=False)
    fwd_lofo.to_csv(out_dir / "s1_283_fwd_goals_lofo.csv", index=False)
    (out_dir / "s1_283_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(summary["coverage"], indent=2))
    print("MID cal (all_mid):", summary["screen1_mid_assists"]["all_mid_fixtures"])
    print("MID cal (app_mid):", summary["screen1_mid_assists"]["appeared_mid_fixtures"])
    print("FWD Prem Summary:", json.dumps(summary["screen2_prem_fwd_goals"], indent=2))


if __name__ == "__main__":
    main()
