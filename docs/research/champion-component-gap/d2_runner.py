"""Serial, native-season Oracle Participation State component diagnostic for D2."""

from __future__ import annotations

import argparse
import ctypes
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.util
import os
from pathlib import Path
import sys
import time
from typing import Any
from unittest.mock import patch

if __name__ == "__main__":
    for thread_variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[thread_variable] = "1"

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backtesting import walkforward  # noqa: E402
from backtesting.season_rules import get_rules, load_season_lifecycle  # noqa: E402
from features import builder as feature_builder  # noqa: E402
from features.builder import _attach_fixture_clubs, build_features, point_in_time_players  # noqa: E402
from models.selection import load_model_selection  # noqa: E402

HELPER_SPEC = importlib.util.spec_from_file_location("d2_component_gap_helpers", Path(__file__).with_name("runner.py"))
assert HELPER_SPEC is not None and HELPER_SPEC.loader is not None
HELPERS = importlib.util.module_from_spec(HELPER_SPEC)
HELPER_SPEC.loader.exec_module(HELPERS)
_slice_rows = HELPERS._slice_rows
attach_twins = HELPERS.attach_twins

OUTPUT = Path(__file__).resolve().parent
KEYS = ["player_id", "gameweek_id", "fixture_id"]
COMPONENTS = walkforward.LEDGER_COMPONENTS
SEEDS = {"2025-26": "2024-25", "2024-25": "2023-24"}
POSITIONS = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}


def peak_memory_mb() -> float:
    """Process peak resident memory, including native allocations."""
    if sys.platform != "win32":
        import resource

        scale = 1024**2 if sys.platform == "darwin" else 1024
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale

    class MemoryCounters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)] + [
            (name, ctypes.c_size_t) for name in (
                "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                "PagefileUsage", "PeakPagefileUsage",
            )
        ]

    counters = MemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    get_info = ctypes.windll.psapi.GetProcessMemoryInfo
    get_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(MemoryCounters), ctypes.c_ulong]
    if not get_info(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError()
    return counters.PeakWorkingSetSize / 1024**2


def source_quality(season: str) -> dict[str, Any]:
    """Validate immutable raw fixture rows before any outcome aggregation."""
    path = ROOT / "data/archive" / season / "processed/player_performances.parquet"
    frame = pd.read_parquet(path)
    required = ["minutes", "total_points", "expected_goals", "expected_assists", "expected_goals_conceded"]
    numeric = frame[required].apply(pd.to_numeric, errors="raise")
    duplicate_count = int(frame.duplicated(KEYS).sum())
    null_count = int(frame[KEYS + required].isna().sum().sum())
    outside_count = int((~frame.gameweek_id.between(1, 38)).sum())
    if duplicate_count or null_count or outside_count or not np.isfinite(numeric).all().all():
        raise ValueError(f"Invalid source data in {season}")
    if (numeric.drop(columns="total_points") < 0).any().any():
        raise ValueError(f"Negative minutes or expected event counts in {season}")
    fixtures = pd.read_parquet(path.with_name("fixtures.parquet"))
    sides = frame.merge(fixtures[["id", "home_club_id", "away_club_id"]], left_on="fixture_id", right_on="id", validate="many_to_one")
    expected_opponent = np.where(sides.was_home, sides.away_club_id, sides.home_club_id)
    if len(sides) != len(frame) or not pd.api.types.is_bool_dtype(frame.was_home) or (sides.opponent_club_id != expected_opponent).any():
        raise ValueError(f"Invalid fixture home/away or opponent mapping in {season}")
    print(f"{season} raw rows={len(frame)} columns={len(frame.columns)} sample={frame[KEYS + required].head(2).to_dict('records')}", flush=True)
    return {
        "season": season, "source_rows": len(frame), "duplicate_fixture_keys": duplicate_count,
        "null_required_cells": null_count, "outside_gw1_38": outside_count,
        "negative_points_rows": int((numeric.total_points < 0).sum()),
        "starts_missing_rows": int(frame["starts"].isna().sum()) if "starts" in frame else len(frame),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def native_features(*args: Any, **kwargs: Any) -> pd.DataFrame:
    """Bind explicit native rules absent from generic exploratory walkforward."""
    frame = build_features(*args, **kwargs)
    season = Path(args[0]).parent.name
    frame["native_rules_version"] = get_rules(season).version
    print(f"{season} GW{kwargs.get('target_gw')} features ready; peak={peak_memory_mb():.1f} MiB", flush=True)
    return frame


def oracle_roster(players: pd.DataFrame, performance: pd.DataFrame, fixtures: pd.DataFrame, cutoff_gw: int) -> pd.DataFrame:
    """User-approved retrospective club membership; historical rates stay causal."""
    metadata = point_in_time_players(players, performance, fixtures, cutoff_gw)
    current = _attach_fixture_clubs(performance[performance.gameweek_id == cutoff_gw], fixtures)
    if current.club_id_at_fixture.isna().any():
        raise ValueError("Unknown actual fixture club")
    clubs = current.groupby("player_id").club_id_at_fixture
    if (clubs.nunique() > 1).any():
        raise ValueError("Multiple actual clubs within one gameweek require fixture-specific reconstruction")
    metadata["club_id"] = metadata.player_id.map(clubs.first()).fillna(metadata.club_id).astype(metadata.club_id.dtype)
    return metadata


def validate_evaluation(frame: pd.DataFrame) -> dict[str, Any]:
    columns = ["projected_points", "actual_points", "projected_minutes", "actual_minutes", "now_cost"]
    columns += list(COMPONENTS) + [f"actual_{name}" for name in COMPONENTS]
    if frame.duplicated(["player_id", "gameweek_id"]).any() or not np.isfinite(frame[columns]).all().all():
        raise ValueError("Invalid evaluation rows or duplicate player-gameweek keys")
    projected_error = float((frame[list(COMPONENTS)].sum(axis=1) - frame.projected_points).abs().max())
    actual_error = float((frame[[f"actual_{name}" for name in COMPONENTS]].sum(axis=1) - frame.actual_points).abs().max())
    minute_error = float((frame.projected_minutes - frame.actual_minutes).abs().max())
    appearance_error = float((frame.xp_minutes - frame.actual_xp_minutes).abs().max())
    if max(projected_error, actual_error, minute_error, appearance_error) > 1e-6:
        raise ValueError(f"Ledger or Oracle parity failed: {projected_error}, {actual_error}, {minute_error}, {appearance_error}")
    return {
        "evaluation_rows": len(frame), "projected_ledger_max_error": projected_error,
        "actual_ledger_max_error": actual_error, "minutes_max_error": minute_error,
        "appearance_max_error": appearance_error,
    }


def summarize(frame: pd.DataFrame, season: str, model: str, end_gw: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    calibration: list[dict[str, Any]] = []
    pools = {"all_players": frame, "appeared": frame[frame.actual_minutes > 0], "mins_60": frame[frame.actual_minutes >= 60]}
    for pool, pool_frame in pools.items():
        for position in ["ALL", *POSITIONS.values()]:
            group = pool_frame if position == "ALL" else pool_frame[pool_frame.position_id.map(POSITIONS) == position]
            if group.empty:
                continue
            slices = {"all": group}
            for tier, selected in group.groupby(pd.cut(group.now_cost, [-np.inf, 50, 75, np.inf], labels=["<=5.0", "5.1-7.5", ">7.5"]), observed=True):
                slices[str(tier)] = selected
            for tier, selected in slices.items():
                summary = _slice_rows(selected, model=model, evaluation_season=season, gw_start=1,
                                      gw_end=end_gw, seed_season=SEEDS[season], snapshot_backed=False,
                                      pool=pool, position=position)
                for row in summary:
                    row["price_tier"] = tier
                rows.extend(summary)
            for component in COMPONENTS:
                # Equal forecast values stay together. Empty quantile bins are omitted.
                percentile = group[component].rank(method="average", pct=True)
                deciles = np.ceil(percentile * 10).clip(1, 10).astype(int)
                for decile, selected in group.groupby(deciles, observed=True):
                    projected = selected[component]
                    actual = selected[f"actual_{component}"]
                    error = projected - actual
                    twin_column = f"twin_{component}"
                    twin_mean = selected[twin_column].mean() if twin_column in selected else np.nan
                    calibration.append({
                        "season": season, "pool": pool, "position": position, "component": component,
                        "forecast_decile": int(decile), "sample_count": len(selected),
                        "forecast_min": projected.min(), "forecast_max": projected.max(),
                        "mean_projected": projected.mean(), "mean_actual": actual.mean(),
                        "signed_bias": error.mean(), "rmse": np.sqrt(np.mean(error**2)),
                        "mean_twin": twin_mean, "signed_bias_twin": projected.mean() - twin_mean,
                    })
    return add_pool_attribution(pd.DataFrame(rows)), pd.DataFrame(calibration)


def add_pool_attribution(components: pd.DataFrame) -> pd.DataFrame:
    """Express slice/component error mass relative to the complete matching pool."""
    baseline = components[(components.position == "ALL") & (components.price_tier == "all")]
    denominators = baseline.drop_duplicates("pool").set_index("pool")
    total_error_mass = denominators.sample_count * denominators.total_mse
    components["slice_error_mass_share"] = (components.sample_count * components.total_mse) / components.pool.map(total_error_mass)
    components["mse_share_pool"] = (components.sample_count * components.mse_contrib) / components.pool.map(total_error_mass)
    return components


def coverage_audit(season: str, output: Path) -> None:
    """List every appeared fixture lost by lagged archive club membership."""
    load_season_lifecycle().assert_access(season, purpose="dev" if season == "2025-26" else "historical_filter")
    source_quality(season)
    data_dir = ROOT / "data/archive" / season / "processed"
    players = pd.read_parquet(data_dir / "players.parquet").rename(columns={"id": "player_id"})
    players = players[players.position_id.isin(POSITIONS)]
    fixtures = pd.read_parquet(data_dir / "fixtures.parquet")
    performance = pd.read_parquet(data_dir / "player_performances.parquet")
    observed = _attach_fixture_clubs(performance, fixtures)
    rows: list[pd.DataFrame] = []
    for gw in range(1, 39):
        metadata = point_in_time_players(players, performance, fixtures, gw)
        actual = observed[(observed.gameweek_id == gw) & (observed.minutes > 0) & observed.player_id.isin(players.player_id)]
        compared = actual.merge(metadata[["player_id", "club_id"]], on="player_id", validate="many_to_one")
        missing = compared[compared.club_id != compared.club_id_at_fixture].copy()
        missing["season"] = season
        rows.append(missing[["season", *KEYS, "club_id", "club_id_at_fixture", "minutes", "total_points"]])
    audit = pd.concat(rows, ignore_index=True)
    output.mkdir(parents=True, exist_ok=True)
    audit.to_csv(output / f"d2_{season}_coverage.csv", index=False)
    print(audit.to_string(index=False), flush=True)


def refresh_cached_summaries(season: str, cache_dir: Path, output: Path) -> None:
    """Regenerate companion calculations without replacing measured run provenance."""
    load_season_lifecycle().assert_access(season, purpose="dev" if season == "2025-26" else "historical_filter")
    source = source_quality(season)
    provenance = pd.read_csv(output / f"d2_{season}_gw1-38_quality.csv").iloc[0]
    if source["sha256"] != provenance.sha256 or not provenance.oracle_club_fixture:
        raise ValueError("Cached summary source or Oracle roster provenance mismatch")
    frames = [pd.read_parquet(cache_dir / season / f"gw{gw}.parquet") for gw in range(1, 39)]
    frame = pd.concat(frames, ignore_index=True)
    validate_evaluation(frame)
    if len(frame) != provenance.evaluation_rows:
        raise ValueError("Cached evaluation population differs from accepted run")
    frame = attach_twins(frame, ROOT / "data/archive" / season / "processed")
    summary, calibration = summarize(frame, season, "def_xg_shrink_challenger", 38)
    prefix = f"d2_{season}_gw1-38"
    summary.to_csv(output / f"{prefix}_components.csv", index=False)
    calibration.to_csv(output / f"{prefix}_calibration.csv", index=False)


def run(season: str, end_gw: int, output: Path, cache_dir: Path | None = None) -> None:
    lifecycle = load_season_lifecycle()
    lifecycle.assert_access(season, purpose="dev" if season == "2025-26" else "historical_filter")
    if season not in SEEDS or not 1 <= end_gw <= 38:
        raise ValueError("D2 permits historical seasons and GW1..38 only")
    model = load_model_selection().champion
    if model != "def_xg_shrink_challenger":
        raise ValueError("D2 evidence requires its named Champion")
    quality = source_quality(season)
    start = time.perf_counter()
    data_dir = ROOT / "data/archive" / season / "processed"
    players = pd.read_parquet(data_dir / "players.parquet")
    manager_ids = set(players.loc[players.position_id == 5, "id"])
    actual_builder = walkforward._build_actual_components

    def player_actuals(performance: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
        # Assistant Manager elements score team results outside the player ledger.
        return actual_builder(performance[~performance.player_id.isin(manager_ids)], features)

    quality["excluded_manager_elements"] = len(manager_ids)
    frames: list[pd.DataFrame] = []
    with (
        patch.object(walkforward, "build_features", native_features),
        patch.object(walkforward, "_build_actual_components", player_actuals),
        patch.object(feature_builder, "point_in_time_players", oracle_roster),
    ):
        for gw in range(1, end_gw + 1):
            cache_path = cache_dir / season / f"gw{gw}.parquet" if cache_dir else None
            if cache_path and cache_path.exists():
                frame_gw = pd.read_parquet(cache_path)
            else:
                result = walkforward.run_walkforward_backtest(walkforward.WalkforwardConfig(
                    model_name=model, data_dir=data_dir, start_gw=gw, end_gw=gw,
                    seed_processed_dir=ROOT / "data/archive" / SEEDS[season] / "processed", oracle_minutes=True,
                ))
                frame_gw = result.df_eval
                if cache_path:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    frame_gw.to_parquet(cache_path, index=False)
            validate_evaluation(frame_gw)
            frames.append(frame_gw)
    frame = pd.concat(frames, ignore_index=True)
    quality.update(validate_evaluation(frame))
    frame = attach_twins(frame, data_dir)
    # Both permitted seasons use the helper's 10-point goalkeeper goal weight.
    assert get_rules(season).goalkeeper_goal_points == get_rules("2025-26").goalkeeper_goal_points
    summary, calibration = summarize(frame, season, model, end_gw)
    quality.update({"gw_start": 1, "gw_end": end_gw, "model": model, "rules_version": lifecycle.seasons[season].rules_id,
                    "oracle_club_fixture": True,
                    "seed_season": SEEDS[season], "snapshot_backed": False,
                    "seconds": time.perf_counter() - start, "peak_process_mb": peak_memory_mb()})
    output.mkdir(parents=True, exist_ok=True)
    prefix = f"d2_{season}_gw1-{end_gw}"
    summary.to_csv(output / f"{prefix}_components.csv", index=False)
    calibration.to_csv(output / f"{prefix}_calibration.csv", index=False)
    pd.DataFrame([quality]).to_csv(output / f"{prefix}_quality.csv", index=False)
    print(quality, flush=True)


def write_note(output: Path) -> None:
    """Regenerate numerical findings exclusively from named companion cells."""
    development = add_pool_attribution(pd.read_csv(output / "d2_2025-26_gw1-38_components.csv"))
    leads = development[(development.pool == "appeared") & (development.position != "ALL") &
                        (development.price_tier != "all") & (development.demotion_label == "structural")]
    leads = leads.loc[leads.mse_share_pool.abs().sort_values(ascending=False).head(3).index]
    lines = [
        "# D2 Champion scoring-rate diagnosis",
        "", f"**Updated** {datetime.now(timezone(timedelta(hours=7))).isoformat(timespec='seconds')}",
        "", "**Data stamp** Historical processed archives, GW1-38 each; source SHA-256 per quality companion.",
        "", "**Season** 2025-26 development; 2024-25 descriptive historical context; seeds 2024-25 and 2023-24.",
        "", "**Purpose** Identify current Champion component, position/price and upper-tail errors after exact participation and reconstructed fixture membership.",
        "", "**Artifacts** [S1 components](d2_2025-26_gw1-38_components.csv) · [S1 calibration](d2_2025-26_gw1-38_calibration.csv) · [S1 quality](d2_2025-26_gw1-38_quality.csv) · [S2 components](d2_2024-25_gw1-38_components.csv) · [S2 calibration](d2_2024-25_gw1-38_calibration.csv) · [S2 quality](d2_2024-25_gw1-38_quality.csv) · [S1 coverage](d2_2025-26_coverage.csv) · [S2 coverage](d2_2024-25_coverage.csv)",
        "", "**Scope** `def_xg_shrink_challenger`, historical 2025-26 and 2024-25, GW1-38, fixture-grain Oracle Participation State plus user-approved retrospective club/fixture membership. Descriptive attribution. Development priorities derive from 2025-26 alone; 2024-25 supplies historical context and grants no fresh qualification look.",
        "", "## Method", "",
        "- Inject actual start/sub-in/DNP state, minutes, and 60-minute threshold per fixture through existing Oracle Participation State path. Native season rules set before projection and actual ledger construction. Prior seasons seed causal features.",
        "- User explicitly approved actual-club/fixture reconstruction on 2026-12-03 after transfer-week coverage failure. Override current-GW club membership from actual fixture records before feature construction, so opponent/home/away/club context consistently matches actual fixture. Historical rates, training rows and prices retain original pre-GW cutoffs. This adds roster/fixture hindsight to Oracle participation and prevents transferring players from becoming false DNPs on former-club fixtures. Coverage audits retain every appeared fixture affected by original lagged club metadata.",
        "- Rank Realized component MSE share on all player-gameweek rows. Report appeared and >=60-minute pools separately, plus position and common fixed price bands <=5.0m, 5.1-7.5m, >7.5m. Prices use existing as-of metadata with first-observation fallback for new players.",
        "- Evaluate player positions 1-4. Assistant Manager elements (position 5) excluded from features and native actual player ledger. Source QC counts cover original raw fixture rows; evaluated populations cover player-gameweek rows including DNPs and blank fixtures.",
        "- Deciles use average percentile rank of each component forecast within season/pool/position. Equal forecasts stay together, empty bins omitted. Decile 10 denotes upper forecast tail when populated. Reported distributions condition on actual participation; interpretation applies to retrospective diagnostics.",
        "- Player-gameweek totals sum double-gameweek fixtures. Upper forecast deciles can reflect fixture volume alongside scoring-rate confidence. Tail differences support descriptive investigation.",
        "- Process goals/assists and Poisson-xGC clean-sheet/conceded twins reuse established helper and demotion thresholds. Twin component error is multiplied by the same Realized total error, preserving denominator. Both evaluated seasons award goalkeeper goals 10 points. Defensive contribution points disabled for 2024-25.",
        "- Archive exploration remains snapshot-unbacked. Terminal player universe, position and some club metadata can influence historical features. Exact Oracle injection intentionally conditions on realized participation. Component attribution includes covariance and describes these historical populations.",
        "- Active 2026-27 outcomes excluded. Historical component errors cannot causally allocate the previously reported Solio five-GW gap. Direct matched-provider attribution would require separate admissible evidence.",
        "", "### Metric Definitions & Direction", "",
        "- `mse_share = mean((forecast_component - actual_component) * (forecast_total - actual_total)) / mean((forecast_total - actual_total)^2)`. Rank by absolute magnitude. Signed shares sum to one when both ledgers reconcile. Lower absolute error contribution preferred; negative share indicates offsetting covariance. Undefined at zero total MSE, emitted as blank.",
        "- `mse_share_pool = slice_count * slice_component_mse_contrib / (pool_count * pool_total_mse)`. Signed component contribution to whole pool error; compare disjoint positions or price bands using common denominator. `slice_error_mass_share = slice_count * slice_total_mse / (pool_count * pool_total_mse)`. Fractions sum to one across disjoint slices. Lower error mass preferred at fixed population; magnitude also reflects sample size.",
        "- `signed_bias = mean(forecast - actual)`. Ideal zero; positive means overprediction. `rmse = sqrt(mean((forecast - actual)^2))`, lower preferred, ideal zero. Units points per player-gameweek.",
        "- Companion `mae = mean(abs(forecast - actual))`, lower preferred, ideal zero. `mse_contrib = mean(component_error * total_error)`, lower absolute contribution preferred, ideal zero. `total_mse = mean(total_error^2)`, lower preferred, ideal zero. `total_signed_bias = mean(total_error)`, ideal zero. `bias_share = component_signed_bias / total_signed_bias`, signed descriptive decomposition, no standalone optimum, blank at zero denominator.",
        "- `mean_projected` and `mean_actual` are within-slice arithmetic means; ideal calibration equality. `sample_count` counts player-gameweeks; contextual support, no optimum. `rank_by_mse_share` orders absolute component shares descending. `forecast_min`/`forecast_max` bound each occupied decile; descriptive bounds with no optimum.",
        "- `twin_shrink = 1 - abs(twin_mse_share) / abs(realized_mse_share)`. Higher indicates smaller attribution using diagnostic twin. Shrink >=0.50 plus absolute bias <=0.05 gives `variance`; large-bias clean-sheet/conceded shrink gives `link-bias`; other twin cases `structural`. `no_twin` records absent twin. Labels guide investigation and confer no candidate qualification.",
        "- Demotion labels are heuristics. Absolute-bias threshold makes labels sensitive to DNP dilution between all-player and appeared pools. Reducibility of `no_twin` components remains unestablished. Large bonus error share alone supplies no evidence for a new bonus correction.",
        "- `signed_bias_twin = mean(forecast_component - twin_actual)`, ideal zero. `twin_link_bias = mean(twin_actual - realized_component)`, ideal zero, with large values exposing target/link mismatch. `mse_share_twin` uses twin component error with Realized total error and denominator; lower absolute magnitude indicates less attribution under twin target. Blank twin fields identify components without defined twins.",
        "- Oracle and additive-ledger maximum absolute errors must be <=1e-6. Ideal zero. Elapsed wall time in seconds and peak process resident memory in MiB describe individual serial season processes. Elapsed time includes scheduling delays.",
        "", "## Findings", "",
    ]
    for season in SEEDS:
        prefix = f"d2_{season}_gw1-38"
        components = add_pool_attribution(pd.read_csv(output / f"{prefix}_components.csv"))
        components.to_csv(output / f"{prefix}_components.csv", index=False)
        quality = pd.read_csv(output / f"{prefix}_quality.csv").iloc[0]
        calibration = pd.read_csv(output / f"{prefix}_calibration.csv")
        overall = components[(components.pool == "all_players") & (components.position == "ALL") & (components.price_tier == "all")]
        overall = overall.loc[overall.mse_share.abs().sort_values(ascending=False).index]
        lines += [f"### {season}", "",
                  f"Source rows {int(quality.source_rows):,}; evaluated player-gameweeks {int(quality.evaluation_rows):,}. Required-input nulls {int(quality.null_required_cells)}, duplicate fixture keys {int(quality.duplicate_fixture_keys)}, out-of-window rows {int(quality.outside_gw1_38)}. Retained {int(quality.negative_points_rows)} negative-point records. Oracle minute/appearance errors {quality.minutes_max_error:.3g}/{quality.appearance_max_error:.3g}; projected/actual ledger errors {quality.projected_ledger_max_error:.3g}/{quality.actual_ledger_max_error:.3g}. [Quality companion]({prefix}_quality.csv)", ""]
        requested = {"xp_goals", "xp_assists", "xp_clean_sheet", "xp_bonus", "xp_saves", "xp_defcon"}
        for row in overall[overall.component.isin(requested)].itertuples():
            lines.append(f"- `{row.component}` MSE share {row.mse_share:.4%}, signed bias {row.signed_bias:+.4f}, `{row.demotion_label}`.")
        lines += ["", f"[Component companion]({prefix}_components.csv), `pool=all_players`, `position=ALL`, `price_tier=all`, sorted by absolute `mse_share`.", ""]
        for position in POSITIONS.values():
            selected = components[(components.pool == "appeared") & (components.position == position) & (components.price_tier == "all")]
            leader = selected.loc[selected.mse_share.abs().idxmax()]
            tail = calibration[(calibration.pool == "appeared") & (calibration.position == position) & (calibration.component == leader.component) & (calibration.forecast_decile == 10)]
            lines.append(f"- Appeared {position} largest attribution `{leader.component}` within-position share {leader.mse_share:.4%}, whole appeared-pool contribution {leader.mse_share_pool:.4%}, bias {leader.signed_bias:+.4f}.")
            if not tail.empty:
                top = tail.iloc[0]
                lines.append(f"  Upper forecast decile mean forecast {top.mean_projected:.4f}, mean actual {top.mean_actual:.4f}, bias {top.signed_bias:+.4f} across {int(top.sample_count)} player-gameweeks.")
                if pd.notna(top.mean_twin):
                    lines.append(f"  Same-decile diagnostic twin mean {top.mean_twin:.4f}, forecast-minus-twin bias {top.signed_bias_twin:+.4f}.")
        lines += ["", f"[Tail calibration companion]({prefix}_calibration.csv), `pool=appeared`, named `position`/`component`, `forecast_decile=10`.", "",
                  f"Measured serial elapsed wall time {quality.seconds:.1f}s; peak process working set {quality.peak_process_mb:.1f} MiB. [Quality companion]({prefix}_quality.csv)", ""]
        for tier in ("<=5.0", "5.1-7.5", ">7.5"):
            selected = components[(components.pool == "appeared") & (components.position == "ALL") & (components.price_tier == tier)]
            if selected.empty:
                continue
            leader = selected.loc[selected.mse_share.abs().idxmax()]
            lines.append(f"- Appeared price {tier}m total error mass {leader.slice_error_mass_share:.4%}; largest component `{leader.component}` within-tier share {leader.mse_share:.4%}, whole appeared-pool contribution {leader.mse_share_pool:.4%}, bias {leader.signed_bias:+.4f}, {int(leader.sample_count)} player-gameweeks.")
        lines += ["", f"[Price-tier companion]({prefix}_components.csv), `pool=appeared`, `position=ALL`, named `price_tier`.", ""]
        lines += ["Development-selected position/price leads, chosen solely by 2025-26 appeared-pool structural labels and absolute whole-pool contribution. Same slices displayed on 2024-25 as descriptive context.", ""]
        for lead in leads.itertuples():
            selected = components[(components.pool == "appeared") & (components.position == lead.position) &
                                  (components.price_tier == lead.price_tier) & (components.component == lead.component)].iloc[0]
            lines.append(f"- {lead.position} {lead.price_tier}m `{lead.component}` whole appeared-pool contribution {selected.mse_share_pool:.4%}, bias {selected.signed_bias:+.4f}, `{selected.demotion_label}`, {int(selected.sample_count)} player-gameweeks.")
        assists = components[(components.position == "ALL") & (components.price_tier == "all") & (components.component == "xp_assists")]
        for pool in ("all_players", "appeared"):
            row = assists[assists.pool == pool].iloc[0]
            lines.append(f"- Assist pool sensitivity `{pool}` bias {row.signed_bias:+.4f}, `{row.demotion_label}`; fixed absolute-bias threshold 0.05 points.")
        assist_tail = calibration[(calibration.pool == "appeared") & (calibration.position == "MID") &
                                  (calibration.component == "xp_assists") & (calibration.forecast_decile == 10)].iloc[0]
        lines.append(f"- Position-wide MID upper assist forecast decile mean forecast {assist_tail.mean_projected:.4f}, mean actual {assist_tail.mean_actual:.4f}, Process-assist twin {assist_tail.mean_twin:.4f}; forecast-minus-twin bias {assist_tail.signed_bias_twin:+.4f}. Difference between official and Process-assist targets warrants investigation.")
        lines += ["", f"[Slice and pool sensitivity]({prefix}_components.csv), named `pool`/`position`/`price_tier`/`component`. Each lead requires fresh causal investigation and ledger eligibility review before any model attempt.", ""]
    lines += ["## Source synthesis", "",
              "Native ledger and whole-player-gameweek Oracle checks establish evaluation consistency. Component shares locate historical error mass. Twin comparisons and pool/tail sensitivity narrow diagnostic questions under stated hindsight conditioning.", "",
              "## Project interpretation", "", "### Decision", "",
              "Use development-selected slices as inputs to next scoring-rate investigation. Check Candidate Ledger eligibility and distinct causal mechanisms before designing any correction or complementary bundle. Development and historical qualification gates remain necessary for adoption.", "",
              "### Risks and unknowns", "",
              "Snapshot-unbacked archives and retrospective fixture membership limit prospective interpretation. Absolute-bias demotion thresholds depend on population; tail groups mix fixture counts and repeated players. Direct attribution of previously reported Solio gap requires separate admissible matched-provider evidence. Reducibility and transferable benefit of identified discrepancies remain open questions.", "",
              "## Agent Prompt", "",
              "Inputs `data/archive/2025-26/processed`, `data/archive/2024-25/processed`, seed `data/archive/2023-24/processed`, named Champion and native season rules. Run source/coverage checks, serial diagnostic per season, then `--report-only`. Refresh findings only from `d2_*_components.csv` `mse_share`/`mse_share_pool`/`demotion_label`, `d2_*_calibration.csv` mean/bias columns and `d2_*_quality.csv` checks/runtime/memory. Keep current-season outcomes sealed. Remove session caches and smoke outputs after validation. Stable note path `docs/research/champion-component-gap/d2-component-gap.md`.", "",
              "## Reproduction", "",
              "Run one season per process, sequentially. Runner limits native numerical thread pools to one.", "",
              "```powershell", ".venv/Scripts/python.exe docs/research/champion-component-gap/d2_runner.py --coverage-only --season 2025-26",
              ".venv/Scripts/python.exe docs/research/champion-component-gap/d2_runner.py --coverage-only --season 2024-25",
              ".venv/Scripts/python.exe docs/research/champion-component-gap/d2_runner.py --season 2025-26",
              ".venv/Scripts/python.exe docs/research/champion-component-gap/d2_runner.py --season 2024-25",
              ".venv/Scripts/python.exe docs/research/champion-component-gap/d2_runner.py --report-only", "```", "",
              "## Sources", "",
              "- [Runner](d2_runner.py), [existing twin and attribution definitions](runner.py), [walkforward and exact Oracle parity](../../../backtesting/walkforward.py), [native rules](../../../backtesting/season_rules.py).",
              "- [ADR 0072](../../adr/0072-dashboard-minutes-cascade-and-split-backtesting.md), [archive boundaries](../../testing/archive-testing.md), [Eval canon](../INDEX.md), [D2 question](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/265).",
              "- Source archive performance SHA-256, season, seed, native rules and quality measures recorded per quality companion. All aggregates deterministic; timing and memory vary by device.", ""]
    (output / "d2-component-gap.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", choices=list(SEEDS))
    parser.add_argument("--end-gw", type=int, default=38)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--coverage-only", action="store_true")
    parser.add_argument("--summarize-cache", action="store_true")
    parser.add_argument("--cache-dir", type=Path, help="Session-only per-GW checkpoints; delete after changes to projection logic")
    args = parser.parse_args()
    if args.report_only:
        write_note(args.output)
    elif args.season and args.summarize_cache and args.cache_dir:
        refresh_cached_summaries(args.season, args.cache_dir, args.output)
    elif args.season and args.coverage_only:
        coverage_audit(args.season, args.output)
    elif args.season:
        run(args.season, args.end_gw, args.output, args.cache_dir)
    else:
        parser.error("--season or --report-only required")
