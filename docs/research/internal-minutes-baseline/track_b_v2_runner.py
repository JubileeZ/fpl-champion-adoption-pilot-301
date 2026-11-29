"""Two-Stage Dual-Win Gate verification runner for Internal Minutes Baseline v2 (Track B / #258).

Evaluates `build_frozen_internal_minutes_baseline` + `DefXgShrinkChallengerModel` across Bucket A,
Bucket B, and isolated Bucket D-lite toggle on:
- Stage 1: t=0 and t=0..5 state-stratified xMins quality, false_start_pct, position splits, and t=0 xP MAE/RMSE.
- Stage 2: Certified 600s target_gap=0.0 6-GW rolling Strategic MILP Net Points (S-1 2025-26 and untuned S-2 2024-25).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any, cast

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
IDEATION_DIR = ROOT / "docs/research/candidate-ideation"
RUNNER_DIR = Path(__file__).resolve().parent
for _p in (ROOT, IDEATION_DIR, RUNNER_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from backtesting.ownership_anchor import UniverseSchema, solve_ownership_anchor  # noqa: E402
from backtesting.rolling_replay import DEFAULT_HORIZON  # noqa: E402
from features.availability_snapshots import (  # noqa: E402
    load_empirical_mirror_availability_history,
    resolve_latest_snapshot,
)
from features.builder import attach_external_xmins, build_features  # noqa: E402
from features.internal_xmins import (  # noqa: E402
    InternalMinutesV2Config,
    build_frozen_internal_minutes_baseline,
)
from historical_replay_inputs import stage_s1_inputs  # noqa: E402
from models.def_xg_shrink_challenger import DefXgShrinkChallengerModel  # noqa: E402
from s2_historical_replay_inputs import stage_s2_inputs  # noqa: E402
from track_a_v2_runner import (  # noqa: E402
    _bootstrap_meta_maps,
    _eval_prepared_arm,
    _normalize_pred_for_minutes_eval,
    _wide_from_long,
)

OUT_DIR = RUNNER_DIR
CACHE_ROOT = ROOT / ".tmp/agent/track-b-v2-verify"

ARM_CONFIGS: dict[str, InternalMinutesV2Config] = {
    "bucket_a_only": InternalMinutesV2Config(
        enable_bucket_a=True,
        enable_bucket_b=False,
        enable_downward_overflow_cap=False,
    ),
    "bucket_a_t1": InternalMinutesV2Config(
        enable_bucket_a=True,
        enable_bucket_b=False,
        enable_downward_overflow_cap=False,
        bucket_a_start_step=1,
    ),
    "bucket_b_only": InternalMinutesV2Config(
        enable_bucket_a=False,
        enable_bucket_b=True,
        enable_downward_overflow_cap=False,
    ),
    "bucket_ab": InternalMinutesV2Config(
        enable_bucket_a=True,
        enable_bucket_b=True,
        enable_downward_overflow_cap=False,
    ),
    "bucket_ab_t1": InternalMinutesV2Config(
        enable_bucket_a=True,
        enable_bucket_b=True,
        enable_downward_overflow_cap=False,
        bucket_a_start_step=1,
    ),
    "bucket_ab_dlite": InternalMinutesV2Config(
        enable_bucket_a=True,
        enable_bucket_b=True,
        enable_downward_overflow_cap=True,
    ),
    "bucket_ab_t1_dlite": InternalMinutesV2Config(
        enable_bucket_a=True,
        enable_bucket_b=True,
        enable_downward_overflow_cap=True,
        bucket_a_start_step=1,
    ),
    "bucket_a_cons": InternalMinutesV2Config(
        enable_bucket_a=True,
        enable_bucket_b=False,
        enable_downward_overflow_cap=False,
        bucket_a_min_start_rate=0.85,
        bucket_a_rate_cap=0.70,
        bucket_a_horizon_decay=0.96,
        bucket_a_seed_min_rate=0.85,
    ),
    "bucket_a_cons_t1": InternalMinutesV2Config(
        enable_bucket_a=True,
        enable_bucket_b=False,
        enable_downward_overflow_cap=False,
        bucket_a_min_start_rate=0.85,
        bucket_a_rate_cap=0.70,
        bucket_a_horizon_decay=0.96,
        bucket_a_start_step=1,
        bucket_a_seed_min_rate=0.85,
    ),
    "bucket_b_cons": InternalMinutesV2Config(
        enable_bucket_a=False,
        enable_bucket_b=True,
        enable_downward_overflow_cap=False,
        bucket_b_allow_doubtful=False,
        bucket_b_allow_prev2=False,
        bucket_b_seed_min_starts=15,
        bucket_b_seed_min_rate=0.75,
        bucket_b_susp_curve=(0.75, 0.75, 0.75, 0.75, 0.75, 0.75),
        bucket_b_inj_fresh_curve=(0.55, 0.62, 0.68, 0.70, 0.70, 0.70),
        bucket_b_inj_comeback_curve=(0.65, 0.70, 0.72, 0.72, 0.72, 0.72),
    ),
    "bucket_ab_cons": InternalMinutesV2Config(
        enable_bucket_a=True,
        enable_bucket_b=True,
        enable_downward_overflow_cap=False,
        bucket_a_min_start_rate=0.85,
        bucket_a_rate_cap=0.70,
        bucket_a_horizon_decay=0.96,
        bucket_a_seed_min_rate=0.85,
        bucket_b_allow_doubtful=False,
        bucket_b_allow_prev2=False,
        bucket_b_seed_min_starts=15,
        bucket_b_seed_min_rate=0.75,
        bucket_b_susp_curve=(0.75, 0.75, 0.75, 0.75, 0.75, 0.75),
        bucket_b_inj_fresh_curve=(0.55, 0.62, 0.68, 0.70, 0.70, 0.70),
        bucket_b_inj_comeback_curve=(0.65, 0.70, 0.72, 0.72, 0.72, 0.72),
    ),
    "bucket_ab_cons_dlite": InternalMinutesV2Config(
        enable_bucket_a=True,
        enable_bucket_b=True,
        enable_downward_overflow_cap=True,
        bucket_a_min_start_rate=0.85,
        bucket_a_rate_cap=0.70,
        bucket_a_horizon_decay=0.96,
        bucket_a_seed_min_rate=0.85,
        bucket_b_allow_doubtful=False,
        bucket_b_allow_prev2=False,
        bucket_b_seed_min_starts=15,
        bucket_b_seed_min_rate=0.75,
        bucket_b_susp_curve=(0.75, 0.75, 0.75, 0.75, 0.75, 0.75),
        bucket_b_inj_fresh_curve=(0.55, 0.62, 0.68, 0.70, 0.70, 0.70),
        bucket_b_inj_comeback_curve=(0.65, 0.70, 0.72, 0.72, 0.72, 0.72),
    ),
    "dlite_only": InternalMinutesV2Config(
        enable_bucket_a=False,
        enable_bucket_b=False,
        enable_downward_overflow_cap=True,
    ),
    "bucket_a_cons_t1_dlite": InternalMinutesV2Config(
        enable_bucket_a=True,
        enable_bucket_b=False,
        enable_downward_overflow_cap=True,
        bucket_a_min_start_rate=0.85,
        bucket_a_rate_cap=0.70,
        bucket_a_horizon_decay=0.96,
        bucket_a_start_step=1,
        bucket_a_seed_min_rate=0.85,
    ),
    "track_b_restored_default": InternalMinutesV2Config(),
}


def _prepare_gw_layer1(season: str, gw: int, deadline: str, seed_dir_str: str) -> int:
    season_dir = CACHE_ROOT / season
    l1_dir = season_dir / "layer1_cache" / f"gw{gw:02d}"
    feat_path = l1_dir / "df_feat_base.parquet"
    native_path = l1_dir / "native_mins.parquet"
    players_path = l1_dir / "snap_players.parquet"
    fixtures_path = l1_dir / "snap_fixtures.parquet"
    if feat_path.is_file() and native_path.is_file() and players_path.is_file() and fixtures_path.is_file():
        return gw

    gw_dir = season_dir / "verified_inputs" / f"gw{gw:02d}"
    seed_dir = Path(seed_dir_str)
    horizon = min(DEFAULT_HORIZON, 39 - gw)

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
    agg_l1 = pred_l1.groupby(["player_id", "gameweek_id"], as_index=False)["projected_minutes"].sum()

    snapshot = resolve_latest_snapshot(gw_dir / "snapshots", season, gw, deadline)
    assert snapshot is not None
    snap_players = cast(pd.DataFrame, snapshot["players"]).copy()
    snap_fixtures = cast(pd.DataFrame, snapshot["fixtures"]).copy()
    news_map, name_map = _bootstrap_meta_maps(season, gw)
    snap_players["news"] = snap_players["id"].astype(int).map(news_map).fillna("")
    snap_players["web_name"] = snap_players["id"].astype(int).map(name_map).fillna("Unknown")

    l1_dir.mkdir(parents=True, exist_ok=True)
    df_feat_base.to_parquet(feat_path, index=False)
    agg_l1.to_parquet(native_path, index=False)
    snap_players.to_parquet(players_path, index=False)
    snap_fixtures.to_parquet(fixtures_path, index=False)
    return gw


def _build_gw_forecasts(
    season: str,
    gw: int,
    deadline: str,
    seed_dir_str: str,
    arm: str,
    *,
    use_avail_history: bool,
) -> int:
    season_dir = CACHE_ROOT / season
    wide_path = season_dir / f"wide_{arm}" / f"gw{gw:02d}.parquet"
    long_path = season_dir / f"long_{arm}" / f"gw{gw:02d}.parquet"
    if wide_path.is_file() and long_path.is_file():
        return gw

    gw_dir = season_dir / "verified_inputs" / f"gw{gw:02d}"
    l1_dir = season_dir / "layer1_cache" / f"gw{gw:02d}"
    seed_dir = Path(seed_dir_str)
    horizon = min(DEFAULT_HORIZON, 39 - gw)
    targets = range(gw, gw + horizon)

    df_feat_base = pd.read_parquet(l1_dir / "df_feat_base.parquet")
    agg_l1 = pd.read_parquet(l1_dir / "native_mins.parquet")
    native_mins_map = {
        (int(r["player_id"]), int(r["gameweek_id"])): float(r["projected_minutes"])
        for _, r in agg_l1.iterrows()
    }
    snap_players = pd.read_parquet(l1_dir / "snap_players.parquet")
    snap_fixtures = pd.read_parquet(l1_dir / "snap_fixtures.parquet")
    history = pd.read_parquet(gw_dir / "player_performances.parquet")
    seed_perfs = pd.read_parquet(seed_dir / "player_performances.parquet")
    seed_players = pd.read_parquet(seed_dir / "players.parquet")
    wide_base = pd.read_parquet(
        gw_dir / "market.parquet",
        columns=["player_id", "position_id", "club_id", "now_cost", "purchase_eligible"],
    )
    ref_date = datetime.fromisoformat(deadline).date()
    avail_hist = load_empirical_mirror_availability_history(season, gw) if use_avail_history else None
    v2_cfg = ARM_CONFIGS[arm]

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
        v2_config=v2_cfg,
    )
    model = DefXgShrinkChallengerModel()
    model.fit(history)
    pred = model.predict(attach_external_xmins(df_feat_base, xmins_map), horizon)
    pred_norm = _normalize_pred_for_minutes_eval(pred, snap_players)

    wide_path.parent.mkdir(parents=True, exist_ok=True)
    long_path.parent.mkdir(parents=True, exist_ok=True)
    _wide_from_long(wide_base, pred, targets).to_parquet(wide_path, index=False)
    pred_norm.to_parquet(long_path, index=False)
    return gw


def prepare_arm(season: str, arm: str, *, use_avail_history: bool) -> dict[str, Any]:
    if arm not in ARM_CONFIGS:
        raise KeyError(f"Unknown arm {arm!r}. Known: {sorted(ARM_CONFIGS)}")
    season_dir = CACHE_ROOT / season
    meta_path = season_dir / "meta.json"
    ready = meta_path.is_file() and all(
        (season_dir / f"wide_{arm}" / f"gw{gw:02d}.parquet").is_file()
        and (season_dir / f"long_{arm}" / f"gw{gw:02d}.parquet").is_file()
        for gw in range(1, 39)
    )
    if ready:
        return json.loads(meta_path.read_text(encoding="utf-8"))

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
    l1_missing = [
        gw for gw in range(1, 39)
        if not (season_dir / "layer1_cache" / f"gw{gw:02d}" / "df_feat_base.parquet").is_file()
    ]
    if l1_missing:
        print(f"[{season}] Preparing Layer 1 cache ({len(l1_missing)} GWs, workers={max_workers})...", flush=True)
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futs = [
                executor.submit(_prepare_gw_layer1, season, gw, deadlines[gw], str(seed_dir))
                for gw in l1_missing
            ]
            for fut in as_completed(futs):
                fut.result()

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
            )
            for gw in range(1, 39)
        ]
        for fut in as_completed(futs):
            fut.result()

    meta = {"season": season, "anchor": anchor.to_dict(), "chip_calendar": calendar}
    if not meta_path.is_file():
        meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    return meta


def run_solio_diagnostic(solio_csv: Path, *, out_csv: Path | None = None) -> pd.DataFrame:
    """Read-only comparison of Track A vs Track B arms against external Solio CSV (zero 2026-27 tuning)."""
    import tempfile
    from features.availability_snapshots import (
        load_availability_history_parquet,
        sync_availability_history_cache,
    )
    from features.builder import _archive_processed_dir, load_fit_history, resolve_operational_processed_dir
    from features.injury_triage import resolve_gw_reference_date

    proc = resolve_operational_processed_dir(ROOT)
    df_players = pd.read_parquet(proc / "players.parquet")
    df_fixtures = pd.read_parquet(proc / "fixtures.parquet")
    df_perfs = pd.read_parquet(proc / "player_performances.parquet")
    solio = pd.read_csv(solio_csv)
    xmin_cols = [c for c in solio.columns if c.endswith("_xMins")]
    gws = sorted(int(c.split("_")[0]) for c in xmin_cols)
    target_gw, horizon = gws[0], len(gws)
    seed_dir = _archive_processed_dir(proc, None)
    seed_perfs = pd.read_parquet(seed_dir / "player_performances.parquet") if seed_dir else None
    seed_players = pd.read_parquet(seed_dir / "players.parquet") if seed_dir else None
    avail_hist = load_availability_history_parquet(proc, target_gw)
    if avail_hist.empty:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_proc = Path(tmp_dir)
            sync_availability_history_cache("2026-27", tmp_proc, fetch_remote=False)
            avail_hist = load_availability_history_parquet(tmp_proc, target_gw)
    ref_date = resolve_gw_reference_date(proc, target_gw)

    df_feat = build_features(proc, target_gw, horizon=horizon, history_before_gw=target_gw)
    model = DefXgShrinkChallengerModel()
    fit_hist = load_fit_history(proc, target_gw)
    if fit_hist is not None:
        model.fit(fit_hist)
    pred_l1 = model.predict(df_feat, horizon)
    agg_l1 = pred_l1.groupby(["player_id", "gameweek_id"])["projected_minutes"].sum()
    native_mins_map = {(int(pid), int(gw)): float(val) for (pid, gw), val in agg_l1.items()}

    solio_id = pd.to_numeric(solio["ID"], errors="coerce")
    solio = solio.loc[solio_id.notna()].copy()
    solio["ID"] = solio_id.loc[solio_id.notna()].astype(int)

    diag_arms = [
        ("track_b_restored_default", ARM_CONFIGS["track_b_restored_default"]),
        ("bucket_a_only", ARM_CONFIGS["bucket_a_only"]),
        ("bucket_b_only", ARM_CONFIGS["bucket_b_only"]),
        ("bucket_ab", ARM_CONFIGS["bucket_ab"]),
        ("dlite_only", ARM_CONFIGS["dlite_only"]),
    ]
    rows: list[dict[str, Any]] = []
    for label, v2_cfg in diag_arms:
        xmins_map = build_frozen_internal_minutes_baseline(
            df_players,
            df_fixtures,
            df_perfs,
            target_gw,
            horizon,
            native_mins_map=native_mins_map,
            seed_perfs=seed_perfs,
            seed_players=seed_players,
            reference_date=ref_date,
            availability_history=avail_hist,
            v2_config=v2_cfg,
        )
        pred = model.predict(attach_external_xmins(df_feat, xmins_map), horizon)
        agg = pred.groupby(["player_id", "gameweek_id"])["projected_minutes"].sum().unstack()
        errs_t0, errs_all = [], []
        for _, r in solio.iterrows():
            pid = int(r["ID"])
            if pid not in agg.index:
                continue
            for idx, gw in enumerate(gws):
                sv = pd.to_numeric(r.get(f"{gw}_xMins"), errors="coerce")
                pv = agg.loc[pid, gw] if gw in agg.columns else np.nan
                if pd.notna(sv) and pd.notna(pv):
                    diff = abs(float(pv) - float(sv))
                    errs_all.append(diff)
                    if idx == 0:
                        errs_t0.append(diff)
        rows.append({
            "season": "2026-27",
            "solio_file": solio_csv.name,
            "target_gw": target_gw,
            "arm": label,
            "n_t0": len(errs_t0),
            "t0_mae_vs_solio": round(float(np.mean(errs_t0)), 3),
            "n_all": len(errs_all),
            "horizon_mae_vs_solio": round(float(np.mean(errs_all)), 3),
        })
    df_diag = pd.DataFrame(rows)
    dest = out_csv or (OUT_DIR / "2026_27_solio_diagnostic.csv")
    dest.parent.mkdir(parents=True, exist_ok=True)
    df_diag.to_csv(dest, index=False)
    print(df_diag.to_string(index=False))
    return df_diag


def _upsert_csv(out_path: Path, df_new: pd.DataFrame) -> pd.DataFrame:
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seasons", default="2025-26")
    parser.add_argument("--arm", default="track_b_restored_default", help=f"Single arm ({', '.join(sorted(ARM_CONFIGS))})")
    parser.add_argument("--arms", default="", help="Optional comma-separated arms")
    parser.add_argument("--use-avail-history", action="store_true")
    parser.add_argument("--stage1-only", action="store_true")
    parser.add_argument("--keep-cache", action="store_true")
    parser.add_argument("--out-csv", default="")
    parser.add_argument("--solio-diagnostic", default="")
    args = parser.parse_args()

    if args.solio_diagnostic:
        out_path = Path(args.out_csv) if args.out_csv else None
        run_solio_diagnostic(Path(args.solio_diagnostic), out_csv=out_path)
        return

    seasons = [s.strip() for s in args.seasons.split(",") if s.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()] if args.arms else [args.arm]
    rows: list[dict[str, Any]] = []
    for season in seasons:
        for arm in arms:
            prepare_arm(season, arm, use_avail_history=args.use_avail_history)
        if len(arms) == 1:
            rows.append(_eval_prepared_arm(
                season, arms[0], stage1_only=args.stage1_only, cache_root=CACHE_ROOT, model_version_prefix="track-b-v2"
            ))
        else:
            with ProcessPoolExecutor(max_workers=min(len(arms), 4)) as executor:
                futs = [
                    executor.submit(
                        _eval_prepared_arm,
                        season,
                        arm,
                        stage1_only=args.stage1_only,
                        cache_root=CACHE_ROOT,
                        model_version_prefix="track-b-v2",
                    )
                    for arm in arms
                ]
                for fut in as_completed(futs):
                    rows.append(fut.result())

    df = pd.DataFrame(rows)
    if args.out_csv:
        df = _upsert_csv(Path(args.out_csv), df)
    print(df.to_string(index=False))

    if not args.keep_cache and CACHE_ROOT.exists():
        shutil.rmtree(CACHE_ROOT)


if __name__ == "__main__":
    main()
