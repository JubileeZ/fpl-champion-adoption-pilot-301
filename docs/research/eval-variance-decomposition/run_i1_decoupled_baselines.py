"""Reproduce `[I1]` (#268) live H=10 benchmark and certified S-1/S-2 decoupled solver baselines."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any, cast

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
IDEATION_DIR = ROOT / "docs/research/candidate-ideation"
MINUTES_DIR = ROOT / "docs/research/internal-minutes-baseline"
for _p in (ROOT, IDEATION_DIR, MINUTES_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from backtesting.native_transfer_solver import native_strategic_solve  # noqa: E402
from backtesting.ownership_anchor import OwnershipAnchor  # noqa: E402
from backtesting.paired_decision_eval import validate_certified_record  # noqa: E402
from backtesting.rolling_replay import (  # noqa: E402
    DEFAULT_CERTIFIED_TIME_LIMIT_SECONDS,
    DEFAULT_HORIZON,
    QualityPolicy,
    replay_solver_identity,
    run_rolling_replay,
)
from backtesting.season_rules import load_season_lifecycle  # noqa: E402
from commands.run_model import generate_model_projections  # noqa: E402
from commands.run_stage_a_and_b import _outcomes_for_gw  # noqa: E402
from commands.solve import build_my_data_from_parquet, pad_solver_csv_horizon, resolve_default_target_gw  # noqa: E402
from models import get_default_model_name  # noqa: E402
from models.def_xg_shrink_challenger import DefXgShrinkChallengerModel  # noqa: E402
from run_s1_replay import core_closure_hash  # noqa: E402
from solver.scenarios import ARM_STRATEGIC, apply_scenario_arm  # noqa: E402
from solver.solver import prep_data, solve_multi_period_fpl  # noqa: E402
from solver.utils import load_settings  # noqa: E402
import track_b_v2_runner as tb  # noqa: E402

OUT_CSV = Path(__file__).with_name("i1_decoupled_baselines.csv")
NOTE = Path(__file__).with_name("eval-variance-decomposition.md")
CACHE_ROOT = ROOT / ".tmp/agent/i1_baselines_cache"
LIVE_TMP_DIR = CACHE_ROOT / "live_h10"


def run_live_h10_benchmark() -> float:
    """Benchmark live H=10 (`threads=1`, `gap=0.0`) Strategic solve without modifying `data/solution.json`."""
    processed_dir = ROOT / "data/processed"
    raw_dir = ROOT / "data/raw"
    LIVE_TMP_DIR.mkdir(parents=True, exist_ok=True)
    target_gw = resolve_default_target_gw(processed_dir)
    champ = get_default_model_name()
    proj_csv = generate_model_projections(
        model_name=champ,
        target_gw=target_gw,
        horizon=10,
        output_name="live_h10_bench",
        output_dir=LIVE_TMP_DIR,
        processed_dir=processed_dir,
    )
    pad_solver_csv_horizon(proj_csv, target_gw, 10)
    my_data = build_my_data_from_parquet(processed_dir)
    options = apply_scenario_arm(load_settings(), ARM_STRATEGIC, horizon=10)
    options["horizon"] = 10
    options["override_next_gw"] = target_gw
    options["projections_path"] = str(proj_csv)
    options["gap"] = 0.0
    options["threads"] = 1
    options["parallel"] = "off"
    options["secs"] = 600
    options["verbose"] = False
    options["fpl_bootstrap"] = json.loads((raw_dir / "bootstrap_static.json").read_text(encoding="utf-8"))
    options["fpl_fixtures"] = json.loads((raw_dir / "fixtures_all.json").read_text(encoding="utf-8"))

    solver_data = prep_data(my_data, options)
    t0 = time.perf_counter()
    sols = solve_multi_period_fpl(solver_data, options)
    wall = round(time.perf_counter() - t0, 3)
    sol = sols[0]
    audit = sol["strategic_audit"]
    print(
        f"[LIVE H=10] target_gw={target_gw} wall={wall}s status={sol.get('solver_model_status')} "
        f"gap={sol.get('solver_rel_gap')} score={sol.get('score'):.4f} "
        f"hits={audit.get('total_hits')} slack={audit.get('total_slack_penalty')}",
        flush=True,
    )
    if wall > 120.0:
        raise RuntimeError(f"Live H=10 benchmark exceeded 120s limit: {wall}s")
    if sol.get("solver_model_status") != "Optimal" or not 0.0 <= sol["solver_rel_gap"] <= 1e-8:
        raise RuntimeError("Live H=10 benchmark did not finish with a certified zero-gap optimum")
    return wall


def _build_l1_native_gw(season: str, gw: int) -> int:
    season_dir = CACHE_ROOT / season
    wpath = season_dir / "wide_L1_native" / f"gw{gw:02d}.parquet"
    if wpath.is_file():
        return gw
    gw_dir = season_dir / "verified_inputs" / f"gw{gw:02d}"
    l1_dir = season_dir / "layer1_cache" / f"gw{gw:02d}"
    df_feat_base = pd.read_parquet(l1_dir / "df_feat_base.parquet")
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
    wpath.parent.mkdir(parents=True, exist_ok=True)
    tb._wide_from_long(wide_base, pred, targets).to_parquet(wpath, index=False)
    return gw


def _prepare_season_arms(season: str) -> None:
    tb.prepare_arm(season, "track_b_restored_default", use_avail_history=True, cache_root=CACHE_ROOT)
    season_dir = CACHE_ROOT / season
    missing = [gw for gw in range(1, 39) if not (season_dir / "wide_L1_native" / f"gw{gw:02d}.parquet").is_file()]
    if missing:
        print(f"[{season} | L1_native] Building {len(missing)} GWs...", flush=True)
        with ProcessPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(_build_l1_native_gw, season, gw) for gw in missing]
            for fut in as_completed(futs):
                fut.result()


def _run_one_trajectory(season: str, arm_label: str, wide_folder: str) -> dict[str, Any]:
    purpose = "dev" if season == "2025-26" else "historical_filter"
    load_season_lifecycle().assert_access(season, purpose=purpose)
    season_dir = CACHE_ROOT / season
    meta = json.loads((season_dir / "meta.json").read_text(encoding="utf-8"))
    anchor = OwnershipAnchor.from_dict(meta["anchor"])
    calendar = tuple((int(g), str(c)) for g, c in meta["chip_calendar"])
    wide_by_gw = {gw: pd.read_parquet(season_dir / wide_folder / f"gw{gw:02d}.parquet") for gw in range(1, 39)}
    outcomes_by_gw = {gw: _outcomes_for_gw(season, gw) for gw in range(1, 39)}
    cp_dir = season_dir / "checkpoints_i1" / arm_label
    traj = run_rolling_replay(
        arm_label,
        season,
        anchor,
        lambda gw, _state: wide_by_gw[gw],
        lambda gw: outcomes_by_gw[gw],
        horizon=DEFAULT_HORIZON,
        end_gw=38,
        solve_fn=native_strategic_solve,
        policy=QualityPolicy(mode="certified", target_gap=0.0, time_limit_seconds=DEFAULT_CERTIFIED_TIME_LIMIT_SECONDS),
        checkpoint_dir=cp_dir,
        model_version_hash=f"i1-baseline-{arm_label}",
        protocol_hash=f"{season}-strategic-h6-adr0074",
        chip_calendar=cast(Any, calendar),
    )
    net = int(traj.audit_reconstructed_net_score())
    if len(traj.records) != 38:
        raise ValueError(f"Incomplete trajectory: {season} / {arm_label}")
    for record in traj.records:
        validate_certified_record(record)
    runtimes = [float(r.certificate.runtime_seconds) for r in traj.records]
    optimal_gws = sum(1 for r in traj.records if r.certificate.termination_status == "OPTIMAL")
    return {
        "season": season,
        "arm": arm_label,
        "net_points": net,
        "gross_points": int(traj.cumulative_gross),
        "hits": int(traj.cumulative_hits),
        "optimal_gws": int(optimal_gws),
        "total_solver_seconds": round(sum(runtimes), 3),
        "max_gw_solver_seconds": round(max(runtimes), 3),
    }


def _render_note(df: pd.DataFrame) -> str:
    source = NOTE.read_text(encoding="utf-8")
    heading = "#### 6. `[I1]` Production Decoupled Baselines (`i1_decoupled_baselines.csv`)"
    before, _, tail = source.partition(heading)
    _, separator, after = tail.partition("\n### Alternatives\n")
    if not separator:
        raise ValueError("Baseline note section missing")
    first = df.iloc[0]
    lines = [
        heading, "",
        "Certified `600s` / `target_gap=0.0` / `threads=1` baselines under `[35m, 65m]` Capped xMins Risk Ramp. ",
        f"Solver identity `{first.replay_solver_identity}`. Core closure `{first.core_closure_hash}`. "
        f"Live `H=10` qualified in `{first.live_h10_wall_seconds:.3f}s`.",
        "", "| Season | Arm | Net Points | Gross Points | Hits | Optimal GWs | Total Solver (s) | Max GW (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in df.itertuples(index=False):
        slot = "S-1" if row.season == "2025-26" else "S-2"
        lines.append(
            f"| `{row.season}` (`{slot}`) | `{row.arm}` | `{row.net_points:,}` | `{row.gross_points:,}` | "
            f"`{row.hits}` | `{row.optimal_gws}/38` | `{row.total_solver_seconds:.3f}` | `{row.max_gw_solver_seconds:.3f}` |"
        )
    return before + "\n".join(lines) + "\n" + separator + after


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run [I1] live H=10 benchmark and S-1/S-2 decoupled baselines.")
    parser.add_argument("--workers", type=int, default=4, help="Parallel trajectory workers (default: 4)")
    parser.add_argument("--keep-cache", action="store_true", help="Retain temporary forecast/replay caches in .tmp/agent/")
    parser.add_argument("--historical-out", type=Path, help="Write historical-only recertification to a separate CSV without running the live benchmark")
    args = parser.parse_args(argv)
    if args.historical_out is not None and args.historical_out.resolve() == OUT_CSV:
        parser.error("Historical-only recertification requires a separate CSV path")

    try:
        live_wall = run_live_h10_benchmark() if args.historical_out is None else None
        for season, purpose in (("2025-26", "dev"), ("2024-25", "historical_filter")):
            load_season_lifecycle().assert_access(season, purpose=purpose)
            _prepare_season_arms(season)

        jobs = [
            ("2025-26", "L1_native", "wide_L1_native"),
            ("2025-26", "SP_Soft_Shield_M1", "wide_track_b_restored_default"),
            ("2024-25", "L1_native", "wide_L1_native"),
            ("2024-25", "SP_Soft_Shield_M1", "wide_track_b_restored_default"),
        ]
        rows: list[dict[str, Any]] = []
        with ProcessPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
            futs = [ex.submit(_run_one_trajectory, *j) for j in jobs]
            for fut in as_completed(futs):
                rows.append(fut.result())

        solver_id = replay_solver_identity(native_strategic_solve)
        closure = core_closure_hash()
        for r in rows:
            r["replay_solver_identity"] = solver_id
            r["core_closure_hash"] = closure
            if live_wall is not None:
                r["live_h10_wall_seconds"] = live_wall

        df = pd.DataFrame(rows).sort_values(["season", "arm"], ascending=[False, True]).reset_index(drop=True)
        if not (df["optimal_gws"] == 38).all() or not (df["max_gw_solver_seconds"] <= 600.0).all():
            raise ValueError("Baselines require 38 optimal solves within the certified 600s cap")
        if df["net_points"].to_list() != [2153, 2179, 2326, 2233]:
            raise ValueError("Baseline net scores differ from the retained I1 reference scores")
        if args.historical_out is not None:
            df.to_csv(args.historical_out, index=False)
        else:
            note = _render_note(df)
            df.to_csv(OUT_CSV, index=False)
            NOTE.write_text(note, encoding="utf-8")
        print(df.to_string(index=False), flush=True)
    finally:
        if not args.keep_cache:
            shutil.rmtree(CACHE_ROOT, ignore_errors=True)


if __name__ == "__main__":
    main()
