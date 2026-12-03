"""Run a certified S-1 Strategic trajectory from recovered historical inputs."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import subprocess
from typing import Any, cast

import numpy as np
import pandas as pd

from backtesting.ownership_anchor import UniverseSchema, solve_ownership_anchor
from backtesting.paired_decision_eval import (
    assert_historical_eval_season,
    solve_common_state_deadlines,
    validate_certified_record,
)
from backtesting.historical_qualification import get_guardrail_calendars
from backtesting.replay_state import ReplayState
from backtesting.rolling_replay import (
    DEFAULT_CERTIFIED_TIME_LIMIT_SECONDS,
    QualityPolicy,
    ReplayDeadlineRecord,
    record_from_dict,
    run_rolling_replay,
    verify_replay_record,
)
from backtesting.season_rules import Chip
from backtesting.walkforward import LEDGER_COMPONENTS
from commands.run_stage_a_and_b import (
    CONFIG_ROOT,
    REPO,
    _champion_model_name,
    _outcomes_for_gw,
)
from features.builder import TERMINAL_PLAYER_COLUMNS, build_features
from features.availability_snapshots import resolve_latest_snapshot
from historical_replay_inputs import SEASON, SOURCE_PATH, stage_s1_inputs
from models import get_model
from models.base import BaseModel


def core_closure_hash() -> str:
    """Return the core source closure used by the original certified S-1 runner."""
    tracked = subprocess.check_output(
        [
            "git",
            "ls-files",
            "-z",
            "models",
            "backtesting",
            "features",
            "solver",
            "projections",
        ],
        cwd=REPO,
        text=True,
    ).split("\0")
    return sha256(
        b"".join(
            sha256((REPO / path).read_bytes()).digest()
            for path in tracked
            if path.endswith(".py")
        )
    ).hexdigest()


def model_version_hash(
    name: str, source_digest: str, core_hash: str | None = None
) -> str:
    base = core_hash if core_hash is not None else core_closure_hash()
    return sha256(f"{base}\n{name}\n{source_digest}".encode()).hexdigest()


def protocol_source_files() -> tuple[Path, ...]:
    return (
        REPO / "commands/run_stage_a_and_b.py",
        REPO / "uv.lock",
        CONFIG_ROOT / "season_lifecycle.json",
    )


def protocol_data_files(season: str, seed: Path) -> list[Path]:
    archive = REPO / "data/archive" / season / "processed"
    return [*sorted(archive.glob("*.parquet")), *sorted(seed.glob("*.parquet"))]


def _s1_dependency_digests(seed: Path) -> bytes:
    command, lock, lifecycle = protocol_source_files()
    paths = [
        Path(__file__).with_name("historical_replay_inputs.py"),
        command,
        lock,
        SOURCE_PATH,
        CONFIG_ROOT / "dev_mirror_2025_26_manifest.json",
        lifecycle,
        *protocol_data_files(SEASON, seed),
    ]
    return b"".join(sha256(path.read_bytes()).digest() for path in paths)


def s1_protocol_hash(seed: Path) -> str:
    """Bind a new S-1 run to the current runner and its ordered dependencies."""
    runner_digest = sha256(Path(__file__).read_bytes()).digest()
    return sha256(runner_digest + _s1_dependency_digests(seed)).hexdigest()


def s1_protocol_matches(recorded: str, seed: Path) -> bool:
    """Verify current S-1 traces and retained traces from previous runners."""
    dependencies = _s1_dependency_digests(seed)
    current = sha256(Path(__file__).read_bytes()).digest()
    if recorded == sha256(current + dependencies).hexdigest():
        return True
    for revision in ("e820b61b", "fa52dc50"):
        retained = subprocess.check_output(
            [
                "git",
                "show",
                f"{revision}:docs/research/candidate-ideation/run_s1_replay.py",
            ],
            cwd=REPO,
        )
        if recorded == sha256(sha256(retained).digest() + dependencies).hexdigest():
            return True
    return False


def replay_directory(
    work: Path, name: str, through: int, model_digest: str, protocol: str, *, paired: bool = False,
) -> Path:
    return (
        work
        / ("paired" if paired else "replays")
        / f"{name}-gw01-{through:02d}-{model_digest[:8]}-{protocol[:8]}"
    )


def _expected_fixture_keys(
    market: pd.DataFrame, fixtures: pd.DataFrame, targets: range
) -> pd.MultiIndex:
    schedule = fixtures[["id", "gameweek_id", "home_club_id", "away_club_id"]]
    teams = schedule.melt(id_vars=["id", "gameweek_id"], value_name="club_id").drop(
        columns="variable"
    )
    player_weeks = market[["player_id", "club_id"]].merge(
        pd.DataFrame({"gameweek_id": targets}), how="cross"
    )
    expected = player_weeks.merge(teams, on=["club_id", "gameweek_id"], how="left")
    expected["fixture_id"] = expected["id"].fillna(-1).astype(int)
    return pd.MultiIndex.from_frame(
        expected[["player_id", "gameweek_id", "fixture_id"]]
    ).sort_values()


def issue_forecast(
    model: BaseModel,
    features: pd.DataFrame,
    history: pd.DataFrame,
    horizon: int,
    prior_forecasts: list[tuple[int, pd.DataFrame]],
) -> pd.DataFrame:
    """Supply earlier issued forecasts to research models that train a score layer."""
    model.fit(history)
    predict_with_history = getattr(model, "predict_with_prior_forecasts", None)
    if predict_with_history is None:
        return model.predict(features, horizon)
    gw = int(features.attrs["issue_gameweek"])
    if [origin for origin, _ in prior_forecasts] != list(range(1, gw)):
        raise ValueError(f"Missing or out-of-order forecast training origins at GW{gw}")
    projections, observation = predict_with_history(
        features, horizon, history, prior_forecasts
    )
    if not observation["gameweek_id"].eq(gw).all():
        raise ValueError(f"Training forecast must target its issue Gameweek GW{gw}")
    prior_forecasts.append((gw, observation))
    return projections


def forecast(
    work: Path,
    out: Path,
    factory: Callable[[], BaseModel],
    seed: Path,
    gw: int,
    deadline: str,
    *,
    season: str = SEASON,
    prior_forecasts: list[tuple[int, pd.DataFrame]] | None = None,
) -> pd.DataFrame:
    path = work / "verified_inputs" / f"gw{gw:02d}"
    horizon = min(6, 39 - gw)
    features = build_features(
        path,
        gw,
        horizon,
        use_archive_seed=False,
        seed_processed_dir=seed,
        as_of_gw=gw,
        history_before_gw=gw,
        target_deadline=deadline,
        availability_snapshot_root=path / "snapshots",
        season=season,
        require_availability_snapshot=True,
        minutes_prior_source="seed_state",
    )
    history = pd.read_parquet(path / "player_performances.parquet")
    # These two columns come from the verified issue-time availability package.
    timed_availability = {"status", "chance_of_playing_next_round"}
    terminal = set(features).intersection(TERMINAL_PLAYER_COLUMNS) - timed_availability
    if (not history.empty and history["gameweek_id"].max() >= gw) or terminal:
        raise ValueError(f"Point-in-time forecast invariant failed at GW{gw}")
    features.attrs["issue_gameweek"] = gw
    features["native_rules_version"] = season
    model = factory()
    projections = issue_forecast(
        model,
        features,
        history,
        horizon,
        prior_forecasts if prior_forecasts is not None else [],
    )
    wide = pd.read_parquet(
        path / "market.parquet",
        columns=[
            "player_id",
            "position_id",
            "club_id",
            "now_cost",
            "purchase_eligible",
        ],
    )
    snapshot = resolve_latest_snapshot(path / "snapshots", season, gw, deadline)
    if snapshot is None:
        raise ValueError(f"Missing source-bound snapshots at GW{gw}")
    targets = range(gw, gw + horizon)
    expected = _expected_fixture_keys(
        wide, cast(pd.DataFrame, snapshot["fixtures"]), targets
    )
    actual = pd.MultiIndex.from_frame(
        projections[["player_id", "gameweek_id", "fixture_id"]]
    ).sort_values()
    if not actual.is_unique or not actual.equals(expected):
        raise ValueError(
            f"Incomplete, duplicate or unexpected forecast fixtures at GW{gw}"
        )
    components = list(LEDGER_COMPONENTS)
    if "score_head_adjustment" in projections:
        components.append("score_head_adjustment")
    scoring = projections[["projected_points", "projected_minutes", *components]]
    blank = projections["fixture_id"].eq(-1)
    if (
        not np.isfinite(scoring.to_numpy()).all()
        or not scoring["projected_minutes"].between(0, 90).all()
        or not scoring.loc[blank, ["projected_points", "projected_minutes"]]
        .eq(0)
        .all()
        .all()
        or not np.allclose(
            scoring[components].sum(axis=1),
            scoring["projected_points"],
            atol=1e-4,
            rtol=0,
        )
    ):
        raise ValueError(
            f"Unreconciled projection components or invalid minutes at GW{gw}"
        )
    dest = out / "projections"
    dest.mkdir(parents=True, exist_ok=True)
    long_path = dest / f"gw{gw:02d}.parquet"
    if long_path.is_file():
        pd.testing.assert_frame_equal(
            pd.read_parquet(long_path), projections, check_exact=True
        )
    else:
        projections.to_parquet(long_path, index=False)

    by_player_gw = projections.groupby(["player_id", "gameweek_id"])[
        ["projected_points", "projected_minutes"]
    ].sum()
    for target in targets:
        aggregated = by_player_gw.xs(target, level="gameweek_id")
        wide[f"{target}_Pts"] = wide["player_id"].map(aggregated["projected_points"])
        wide[f"{target}_xMins"] = wide["player_id"].map(aggregated["projected_minutes"])
    print(f"{model.name} forecast GW{gw}", flush=True)
    return wide


def reviewed_grid(path: Path, digest: str) -> dict[str, Callable[[], BaseModel]]:
    source = path.read_bytes()
    if sha256(source).hexdigest() != digest:
        raise ValueError("Prototype bytes differ from dual review sign-off")
    spec = spec_from_file_location("reviewed_prototype", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot import {path}")
    module = module_from_spec(spec)
    exec(compile(source, str(path), "exec"), module.__dict__)
    grid = module.PROTOTYPES
    if (
        not isinstance(grid, dict)
        or not grid
        or any(
            not isinstance(constructor, type)
            or not issubclass(constructor, BaseModel)
            or constructor().name != name
            for name, constructor in grid.items()
        )
    ):
        raise ValueError("Invalid reviewed prototype constructors")
    return grid


def champion_factory() -> tuple[str, Callable[[], BaseModel], str]:
    champion = _champion_model_name()
    source = REPO / "models" / f"{champion}.py"
    return (
        champion,
        partial(get_model, champion),
        sha256(source.read_bytes()).hexdigest(),
    )


def _factory(args: argparse.Namespace) -> tuple[str, Callable[[], BaseModel], str]:
    if args.prototype is None:
        return champion_factory()
    grid = reviewed_grid(args.prototype, args.reviewed_sha256)
    return args.variant, grid[args.variant], args.reviewed_sha256


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--prototype", type=Path)
    parser.add_argument("--variant")
    parser.add_argument("--reviewed-sha256")
    parser.add_argument("--through", type=int, choices=range(1, 39), default=38)
    parser.add_argument(
        "--mode",
        choices=("rolling", "paired", "guardrail-k3"),
        default="rolling",
        help="Execution mode: rolling (default/bank), paired (1-GW common-state), or guardrail-k3.",
    )
    parser.add_argument(
        "--champion-dir",
        type=Path,
        help="Verified Champion rolling replay directory providing causal pre_states for --mode paired.",
    )
    args = parser.parse_args()
    if (args.prototype is None and (args.variant or args.reviewed_sha256)) or (
        args.prototype is not None and not (args.variant and args.reviewed_sha256)
    ):
        parser.error("Use --prototype, --variant and --reviewed-sha256 together")
    if args.mode == "paired" and args.champion_dir is None:
        parser.error("--mode paired requires --champion-dir")

    name, factory, source_digest = _factory(args)
    work = args.work.resolve()
    manifest, seed = stage_s1_inputs(work)
    model_hash = model_version_hash(name, source_digest)
    protocol = s1_protocol_hash(seed)
    if args.mode == "paired":
        execute_paired_common_state(
            name,
            factory,
            source_digest,
            work,
            SEASON,
            manifest,
            seed,
            args.champion_dir.resolve(),
            args.through,
            model_hash,
            protocol,
        )
    elif args.mode == "guardrail-k3":
        execute_guardrail_k3(
            name,
            factory,
            source_digest,
            work,
            SEASON,
            manifest,
            seed,
            args.through,
            model_hash,
            protocol,
        )
    else:
        execute_replay(
            name,
            factory,
            source_digest,
            work,
            SEASON,
            manifest,
            seed,
            args.through,
            model_hash,
            protocol,
        )


def _load_champion_pre_states(
    champion_dir: Path,
    through: int,
    *,
    expected_protocol: str,
    season: str,
    calendar: tuple[tuple[int, Chip], ...],
) -> tuple[str, dict[int, ReplayState]]:
    champion, _, source = champion_factory()
    version = model_version_hash(champion, source)
    scores = pd.read_csv(champion_dir / "scores.csv")
    prefix = scores.iloc[:through]
    binding = {
        "season": season, "model": champion, "source_sha256": source,
        "model_version_hash": version, "protocol_hash": expected_protocol,
    }
    if prefix["gameweek"].to_list() != list(range(1, through + 1)) or any(
        not prefix[field].eq(expected).all() for field, expected in binding.items()
    ) or prefix["anchor_id"].nunique(dropna=False) != 1:
        raise ValueError("Champion replay must match the current model, season, and protocol")
    pre_states: dict[int, ReplayState] = {}
    scheduled = dict(calendar)
    previous: ReplayState | None = None
    parent_id: str | None = None
    for row in prefix.itertuples(index=False):
        gw = int(row.gameweek)
        matches = list(champion_dir.glob(f"checkpoint_gw_{gw}_*.json"))
        if len(matches) != 1:
            raise ValueError(f"Expected single Champion checkpoint at GW{gw} in {champion_dir}")
        rec = record_from_dict(json.loads(matches[0].read_text(encoding="utf-8")))
        validate_certified_record(rec)
        state = rec.pre_state
        if (
            state is None or state.rules_version != season or rec.deadline != gw
            or rec.checkpoint_id != row.checkpoint_id or rec.forecast_hash != row.forecast_hash
            or rec.protocol_hash != expected_protocol or rec.model_version_hash != version
            or rec.decision.chip != scheduled.get(gw)
        ):
            raise ValueError(f"Champion checkpoint has different provenance at GW{gw}")
        if previous is not None:
            if (
                {p.player_id: p.purchase for p in state.squad}
                != {p.player_id: p.purchase for p in previous.squad}
                or replace(previous, squad=state.squad) != state
            ):
                raise ValueError(f"Champion checkpoint breaks ownership lineage at GW{gw}")
        previous = verify_replay_record(rec, state, model_name=champion, parent_checkpoint_id=parent_id)
        parent_id = rec.checkpoint_id
        pre_states[gw] = state
    return str(prefix.iloc[0]["anchor_id"]), pre_states


def execute_paired_common_state(
    name: str,
    factory: Callable[[], BaseModel],
    source_digest: str,
    work: Path,
    season: str,
    manifest: dict[str, Any],
    seed: Path,
    champion_dir: Path,
    through: int,
    model_digest: str,
    protocol: str,
    *,
    purpose: str | None = None,
) -> Path:
    """Solve Candidate on Champion's verified causal pre_state bank (ADR 0074 §2)."""
    resolved_purpose = assert_historical_eval_season(
        season,
        purpose=cast(Any, purpose),
    )
    if manifest["season"] != season:
        raise ValueError("Manifest season mismatch for paired common-state replay")
    deadlines = {origin["gw"]: origin["deadline_utc"] for origin in manifest["origins"]}
    calendar = tuple((row["gameweek"], cast(Chip, row["chip"])) for row in manifest["shared_chip_calendar"])
    anchor_id, pre_states = _load_champion_pre_states(
        champion_dir, through, expected_protocol=protocol, season=season, calendar=calendar,
    )
    out = replay_directory(work, name, through, model_digest, protocol, paired=True)
    out.mkdir(parents=True, exist_ok=True)
    prior_forecasts: list[tuple[int, pd.DataFrame]] = []
    wide_by_gw = {
        gw: forecast(
            work,
            out,
            factory,
            seed,
            gw,
            deadlines[gw],
            season=season,
            prior_forecasts=prior_forecasts,
        )
        for gw in range(1, through + 1)
    }
    outcomes_by_gw = {gw: _outcomes_for_gw(season, gw) for gw in range(1, through + 1)}
    records: dict[int, ReplayDeadlineRecord] = solve_common_state_deadlines(
        name,
        season,
        pre_states,
        lambda gw, _state: wide_by_gw[gw],
        outcomes_by_gw,
        chip_calendar=calendar,
        horizon=6,
        last_gw=38,
        purpose=resolved_purpose,
        cache_dir=out,
        model_version_hash=model_digest,
        protocol_hash=protocol,
    )
    rows = [
        {
            "season": season,
            "model": name,
            "gameweek": gw,
            "pre_state_hash": rec.pre_state_hash,
            "net_points": rec.net_points,
            "gross_points": rec.total_gross_points,
            "hit_points": rec.hit_penalty,
            "anchor_id": anchor_id,
            "checkpoint_id": rec.checkpoint_id,
            "evaluation_identity": rec.evaluation_identity,
            "forecast_hash": rec.forecast_hash,
            "model_version_hash": model_digest,
            "protocol_hash": protocol,
            "source_sha256": source_digest,
            "projection_sha256": sha256(
                (out / "projections" / f"gw{gw:02d}.parquet").read_bytes()
            ).hexdigest(),
        }
        for gw, rec in sorted(records.items())
    ]
    pd.DataFrame(rows).to_csv(out / "paired_scores.csv", index=False)
    (out / "paired_meta.json").write_text(
        json.dumps(
            {
                "season": season,
                "purpose": resolved_purpose,
                "model": name,
                "champion_dir": str(champion_dir),
                "through_gw": through,
                "anchor_id": anchor_id,
                "protocol_hash": protocol,
                "model_version_hash": model_digest,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"mode": "paired", "model": name, "season": season, "through_gw": through, "paired_dir": str(out)}, sort_keys=True))
    return out


def execute_guardrail_k3(
    name: str,
    factory: Callable[[], BaseModel],
    source_digest: str,
    work: Path,
    season: str,
    manifest: dict[str, Any],
    seed: Path,
    through: int,
    model_digest: str,
    protocol: str,
    *,
    purpose: str | None = None,
) -> dict[str, Path]:
    """Execute K=3 predeclared non-GW4-WC rolling guardrail replays (ADR 0074 §4)."""
    assert_historical_eval_season(season, purpose=cast(Any, purpose))
    calendars = get_guardrail_calendars(season)
    out_dirs: dict[str, Path] = {}
    for cal_name, cal in calendars.items():
        cal_out = (
            work
            / "guardrail_k3"
            / cal_name
            / f"{name}-gw01-{through:02d}-{model_digest[:8]}-{protocol[:8]}"
        )
        execute_replay(
            name,
            factory,
            source_digest,
            work,
            season,
            manifest,
            seed,
            through,
            model_digest,
            protocol,
            chip_calendar=cal,
            output_dir=cal_out,
        )
        out_dirs[cal_name] = cal_out
    print(
        json.dumps(
            {
                "mode": "guardrail-k3",
                "model": name,
                "season": season,
                "through_gw": through,
                "calendars": {k: str(v) for k, v in out_dirs.items()},
            },
            sort_keys=True,
        )
    )
    return out_dirs


def execute_replay(
    name: str,
    factory: Callable[[], BaseModel],
    source_digest: str,
    work: Path,
    season: str,
    manifest: dict[str, Any],
    seed: Path,
    through: int,
    model_digest: str,
    protocol: str,
    *,
    chip_calendar: tuple[tuple[int, Chip], ...] | None = None,
    output_dir: Path | None = None,
) -> None:
    if season not in {"2025-26", "2024-25"} or manifest["season"] != season:
        raise ValueError(
            "Historical replay is restricted to the Dev and Historical Filter seasons"
        )
    deadlines = {origin["gw"]: origin["deadline_utc"] for origin in manifest["origins"]}
    calendar = (
        chip_calendar
        if chip_calendar is not None
        else tuple(
            (row["gameweek"], cast(Chip, row["chip"]))
            for row in manifest["shared_chip_calendar"]
        )
    )
    anchor = solve_ownership_anchor(
        pd.read_parquet(work / "verified_inputs/gw01/market.parquet"),
        season,
        gameweek=1,
        anchor_type="opening",
        schema=UniverseSchema(eligibility_col="purchase_eligible"),
    )
    out = output_dir if output_dir is not None else replay_directory(work, name, through, model_digest, protocol)
    prior_forecasts: list[tuple[int, pd.DataFrame]] = []
    trajectory = run_rolling_replay(
        name,
        season,
        anchor,
        lambda gw, _state: forecast(
            work,
            out,
            factory,
            seed,
            gw,
            deadlines[gw],
            season=season,
            prior_forecasts=prior_forecasts,
        ),
        partial(_outcomes_for_gw, season),
        horizon=6,
        end_gw=through,
        chip_calendar=calendar,
        policy=QualityPolicy(
            mode="certified",
            target_gap=0.0,
            time_limit_seconds=DEFAULT_CERTIFIED_TIME_LIMIT_SECONDS,
        ),
        checkpoint_dir=out,
        model_version_hash=model_digest,
        protocol_hash=protocol,
    )
    total = trajectory.audit_reconstructed_net_score()
    if len(trajectory.records) != through or any(
        record.execution_status != "SUCCESS" for record in trajectory.records
    ):
        raise ValueError("Replay stopped before its declared last deadline")
    rows = [
        {
            "season": season,
            "model": name,
            "gameweek": record.deadline,
            "net_points": record.net_points,
            "gross_points": record.total_gross_points,
            "hit_points": record.hit_penalty,
            "anchor_id": anchor.anchor_id,
            "checkpoint_id": record.checkpoint_id,
            "forecast_hash": record.forecast_hash,
            "evaluation_identity": record.evaluation_identity,
            "model_version_hash": model_digest,
            "protocol_hash": protocol,
            "source_sha256": source_digest,
            "projection_sha256": sha256(
                (out / "projections" / f"gw{record.deadline:02d}.parquet").read_bytes()
            ).hexdigest(),
        }
        for record in trajectory.records
    ]
    pd.DataFrame(rows).to_csv(out / "scores.csv", index=False)
    print(
        json.dumps(
            {
                "model": name,
                "through_gw": through,
                "net_points": total,
                "anchor_id": anchor.anchor_id,
                "protocol_sha256": protocol,
                "replay_dir": str(out),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
