"""Compare complete paired historical replay traces and fixture projection guards."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from backtesting.evidence_statistics import (
    StatisticalProtocolConfig,
    run_stored_score_bootstrap,
)
from backtesting.historical_qualification import (
    evaluate_multi_calendar_guardrail,
    evaluate_s1_dev_gate,
    evaluate_s2_filter_gate,
    evaluate_tiered_projection_guards,
    get_guardrail_calendars,
    guard_applicability_for_season,
)
from backtesting.paired_decision_eval import (
    build_process_and_blend50_maps,
    evaluate_paired_common_state,
    validate_certified_record,
)
from backtesting.promotion_evidence import (
    GUARD_SEMANTICS,
    _guards_from_rows,
    derive_s1_guard_margins,
    evaluate_milp_segment_floors,
    group_projection_gameweeks,
    pair_replay_score,
)
from backtesting.replay_state import OutcomeBatch, state_hash
from backtesting.rolling_replay import (
    ReplayDeadlineRecord,
    ReplayTrajectory,
    record_from_dict,
    verify_replay_record,
)
from backtesting.walkforward import LEDGER_COMPONENTS, _build_actual_components
from commands.run_stage_a_and_b import REPO, _outcomes_for_gw
from run_s1_replay import SEASON as DEV_SEASON, champion_factory, replay_directory, s1_protocol_matches
from run_s2_filter import (
    DAYS,
    SEASON as FILTER_SEASON,
    _verified_selection,
    is_sha256,
    validate_prefix_parity,
    verified_s2_directories,
)


def _binding(scores: pd.DataFrame) -> dict[str, Any]:
    fields = (
        "model",
        "protocol_hash",
        "evaluation_identity",
        "model_version_hash",
        "source_sha256",
    )
    return {
        **{field: scores.at[0, field] for field in fields},
        "checkpoint_ids": {
            str(gw): checkpoint
            for gw, checkpoint in zip(
                scores["gameweek"], scores["checkpoint_id"], strict=True
            )
        },
        "forecast_hashes": {
            str(gw): forecast
            for gw, forecast in zip(
                scores["gameweek"], scores["forecast_hash"], strict=True
            )
        },
    }


def _actuals(
    season: str,
) -> tuple[set[int], dict[tuple[str, int, int], dict[str, Any]]]:
    archive = REPO / "data/archive" / season / "processed"
    raw = pd.read_parquet(archive / "player_performances.parquet")
    players = pd.read_parquet(archive / "players.parquet").rename(
        columns={"id": "player_id"}
    )
    players = players[players["position_id"].between(1, 4)]
    raw = raw[raw["player_id"].isin(players["player_id"])]
    if raw.duplicated(["player_id", "fixture_id"]).any():
        raise ValueError("Duplicate archive player-fixture outcomes")
    scored = _build_actual_components(
        raw, players[["player_id", "position_id"]].assign(native_rules_version=season)
    )
    sum_cols = [f"actual_{component}" for component in LEDGER_COMPONENTS]
    if not scored[sum_cols].sum(axis=1).eq(scored["total_points"]).all():
        raise ValueError(
            "Archived native scoring components do not reconcile to awarded points"
        )
    names = {"total_points": "actual_points", "minutes": "actual_minutes"}
    names.update(
        {
            f"actual_{row[0]}": row[1]
            for row in GUARD_SEMANTICS.values()
            if row[0].startswith("xp_")
        }
    )
    totals = (
        scored.groupby(["player_id", "gameweek_id"], as_index=False)[list(names)]
        .sum()
        .rename(columns=names)
    )
    outcomes = {
        (season, row["gameweek_id"], row["player_id"]): row
        for row in totals.to_dict(orient="records")
    }
    return set(players["player_id"]), outcomes


def _load_run(
    directory: Path,
    season: str,
    known_players: set[int],
    outcomes: dict[tuple[str, int, int], dict[str, Any]],
) -> tuple[str, pd.DataFrame, ReplayTrajectory, list[dict[str, Any]]]:
    scores = pd.read_csv(directory / "scores.csv")
    if scores["gameweek"].to_list() != DAYS or not scores["season"].eq(season).all():
        raise ValueError(f"Whole-season score inventory required: {directory}")
    columns = [
        "model",
        "anchor_id",
        "evaluation_identity",
        "model_version_hash",
        "protocol_hash",
        "source_sha256",
    ]
    if scores[columns].isna().any().any() or not scores[columns].nunique().eq(1).all():
        raise ValueError(f"Replay identities change inside {directory}")
    for field in (*columns[2:], "checkpoint_id", "forecast_hash", "projection_sha256"):
        if not scores[field].map(is_sha256).all():
            raise ValueError(f"Incomplete replay provenance {field}: {directory}")
    model = str(scores.at[0, "model"])
    anchor_id = str(scores.at[0, "anchor_id"])
    files = set(directory.glob("checkpoint_gw_*.json"))
    if len(files) != len(DAYS):
        raise ValueError(f"Exactly one checkpoint per deadline required: {directory}")
    forecasts: list[dict[str, Any]] = []
    records: list[ReplayDeadlineRecord] = []
    for row in scores.itertuples(index=False):
        matches = list(directory.glob(f"checkpoint_gw_{row.gameweek}_*.json"))
        if len(matches) != 1:
            raise ValueError(
                f"Incomplete or duplicate checkpoint at GW{row.gameweek}: {directory}"
            )
        file = matches[0]
        record = ReplayDeadlineRecord.from_dict(json.loads(file.read_text()))
        cert = record.certificate
        validate_certified_record(record)
        if (
            record.execution_status != "SUCCESS"
            or record.pre_state is None
            or record.pre_state.rules_version != season
            or record.deadline != row.gameweek
            or record.model_name != row.model
            or record.net_points != row.net_points
            or record.total_gross_points != row.gross_points
            or record.hit_penalty != row.hit_points
            or record.forecast_hash != row.forecast_hash
            or record.checkpoint_id != row.checkpoint_id
            or record.protocol_hash != row.protocol_hash
            or record.model_version_hash != row.model_version_hash
            or record.evaluation_identity != row.evaluation_identity
            or file.name != f"checkpoint_gw_{row.gameweek}_{record.pre_state_hash}.json"
            or not cert.feasible
            or cert.quality_mode != "certified"
            or cert.termination_status != "OPTIMAL"
            or cert.relative_gap > 1e-8
        ):
            raise ValueError(f"Checkpoint/score mismatch: {file}")
        records.append(record)
        _, grouped = _load_verified_projection_gw(
            directory,
            int(row.gameweek),
            str(row.projection_sha256),
            season,
            known_players,
            outcomes,
        )
        forecasts.extend(grouped)
    opening = records[0].pre_state
    manifest = json.loads((directory / "evaluation.json").read_bytes())
    if opening is None or manifest != {
        "evaluation_identity": scores.at[0, "evaluation_identity"],
        "initial_state_hash": state_hash(opening),
    }:
        raise ValueError(
            f"Replay manifest does not bind the opening state: {directory}"
        )
    final = records[-1].transition_result.state
    trajectory = ReplayTrajectory(
        model_name=model,
        season=season,
        anchor_id=anchor_id,
        deadlines=tuple(DAYS),
        records=tuple(records),
        cumulative_gross=int(scores["gross_points"].sum()),
        cumulative_hits=int(scores["hit_points"].sum()),
        cumulative_net=int(scores["net_points"].sum()),
        final_squad_ids=tuple(sorted(player.player_id for player in final.squad)),
        final_bank=final.bank,
    )
    trajectory.audit_reconstructed_net_score()
    return model, scores, trajectory, forecasts


def _load_guardrail(
    path: Path,
    season: str,
    players: set[int],
    outcomes: dict[tuple[str, int, int], dict[str, Any]],
    champion_scores: pd.DataFrame,
    candidate_scores: dict[str, pd.DataFrame],
    outcome_batches: dict[int, OutcomeBatch],
) -> tuple[str, dict[str, Any]]:
    spec = json.loads(path.read_text(encoding="utf-8"))
    calendars = get_guardrail_calendars(season)
    if set(spec) != set(calendars):
        raise ValueError(f"K=3 requires exactly the declared {season} calendars")
    fields = ("model", "anchor_id", "protocol_hash", "model_version_hash", "source_sha256")
    model: str | None = None
    deltas: dict[str, list[int]] = {}
    for calendar_name, calendar in calendars.items():
        entry = spec[calendar_name]
        _, c_scores, c_trace, _ = _load_run(Path(entry["champion_dir"]), season, players, outcomes)
        k_model, k_scores, k_trace, _ = _load_run(Path(entry["candidate_dir"]), season, players, outcomes)
        if k_model not in candidate_scores or (model is not None and model != k_model):
            raise ValueError("K=3 must compare the same paired candidate across all calendars")
        model = k_model
        for scores, trace, expected in (
            (c_scores, c_trace, champion_scores), (k_scores, k_trace, candidate_scores[model]),
        ):
            actual_calendar = tuple(
                (record.deadline, record.decision.chip)
                for record in trace.records if record.decision.chip is not None
            )
            if actual_calendar != calendar or any(scores.at[0, field] != expected.at[0, field] for field in fields):
                raise ValueError(f"K=3 replay does not match the declared calendar and model provenance: {calendar_name}")
            if any(record.outcomes != outcome_batches[record.deadline] for record in trace.records):
                raise ValueError(f"K=3 replay outcomes differ from the historical archive: {calendar_name}")
        if c_trace.records[0].pre_state != k_trace.records[0].pre_state:
            raise ValueError(f"K=3 replays must share their opening state: {calendar_name}")
        deltas[calendar_name] = [
            candidate.net_points - champion.net_points
            for candidate, champion in zip(k_trace.records, c_trace.records, strict=True)
        ]
    assert model is not None
    result = asdict(evaluate_multi_calendar_guardrail(season, deltas))
    hac = result["hac_result"]
    if not math.isfinite(hac["t_statistic"]):
        hac["t_statistic"] = None
    return model, result


def _wide_gw_from_projection(proj: pd.DataFrame, work_dir: Path, gw: int) -> pd.DataFrame:
    market = pd.read_parquet(
        work_dir / "verified_inputs" / f"gw{gw:02d}" / "market.parquet",
        columns=["player_id", "position_id", "club_id", "now_cost", "purchase_eligible"],
    )
    by_pg = proj.groupby(["player_id", "gameweek_id"])[["projected_points", "projected_minutes"]].sum()
    wide = market.copy()
    for target in range(gw, min(39, gw + 6)):
        agg = by_pg.xs(target, level="gameweek_id")
        wide[f"{target}_Pts"] = wide["player_id"].map(agg["projected_points"]).astype(float)
        wide[f"{target}_xMins"] = wide["player_id"].map(agg["projected_minutes"]).astype(float)
    return wide


def _load_verified_projection_gw(
    directory: Path,
    gw: int,
    expected_sha256: str,
    season: str,
    known_players: set[int],
    outcomes: dict[tuple[str, int, int], dict[str, Any]],
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    zero = {sem[1]: 0.0 for sem in GUARD_SEMANTICS.values()}
    path = directory / "projections" / f"gw{gw:02d}.parquet"
    if sha256(path.read_bytes()).hexdigest() != expected_sha256:
        raise ValueError(f"Fixture-grain projection checksum mismatch: {path}")
    prediction = pd.read_parquet(path)
    for pid, target_gw in (
        prediction[["player_id", "gameweek_id"]]
        .drop_duplicates()
        .itertuples(index=False, name=None)
    ):
        if pid not in known_players:
            raise ValueError(f"No season roster identity for forecast player {pid}")
        # Missing official performance row for a registered player implies no appearance this gameweek.
        outcomes.setdefault((season, target_gw, pid), zero)
    return prediction, group_projection_gameweeks(prediction, season, gw, outcomes)


def _load_paired_dir(
    directory: Path,
    season: str,
    known_players: set[int],
    outcomes: dict[tuple[str, int, int], dict[str, Any]],
    champ_records: dict[int, ReplayDeadlineRecord],
) -> tuple[str, pd.DataFrame, dict[int, ReplayDeadlineRecord], dict[int, pd.DataFrame], list[dict[str, Any]]]:
    scores = pd.read_csv(directory / "paired_scores.csv")
    if scores["gameweek"].to_list() != DAYS or not scores["season"].eq(season).all():
        raise ValueError(f"Whole-season paired score inventory required: {directory}")
    id_cols = ["model", "anchor_id", "evaluation_identity", "model_version_hash", "protocol_hash", "source_sha256"]
    if scores[id_cols].isna().any().any() or not scores[id_cols].nunique().eq(1).all():
        raise ValueError(f"Paired identities change inside {directory}")
    for field in (*id_cols[2:], "pre_state_hash", "checkpoint_id", "forecast_hash", "projection_sha256"):
        if not scores[field].map(is_sha256).all():
            raise ValueError(f"Incomplete paired provenance {field}: {directory}")
    if len(set(directory.glob("paired_gw_*.json"))) != len(DAYS):
        raise ValueError(f"Exactly one paired checkpoint per deadline required: {directory}")

    model = str(scores.at[0, "model"])
    records: dict[int, ReplayDeadlineRecord] = {}
    wide_by_gw: dict[int, pd.DataFrame] = {}
    forecasts: list[dict[str, Any]] = []
    work_dir = directory.parent.parent
    for row in scores.itertuples(index=False):
        gw = int(row.gameweek)
        champ_rec = champ_records[gw]
        matches = list(directory.glob(f"paired_gw_{gw}_*.json"))
        if len(matches) != 1:
            raise ValueError(f"Expected single paired checkpoint at GW{gw} in {directory}")
        file = matches[0]
        rec = record_from_dict(json.loads(file.read_text(encoding="utf-8")))
        validate_certified_record(rec)
        if (
            rec.pre_state is None
            or rec.pre_state.rules_version != season
            or rec.pre_state_hash != row.pre_state_hash
            or rec.pre_state_hash != champ_rec.pre_state_hash
            or file.name != f"paired_gw_{gw}_{rec.pre_state_hash}.json"
            or rec.model_name != row.model
            or rec.net_points != row.net_points
            or rec.total_gross_points != row.gross_points
            or rec.hit_penalty != row.hit_points
            or rec.forecast_hash != row.forecast_hash
            or rec.checkpoint_id != row.checkpoint_id
            or rec.protocol_hash != row.protocol_hash
            or rec.model_version_hash != row.model_version_hash
            or rec.evaluation_identity != row.evaluation_identity
        ):
            raise ValueError(f"Paired checkpoint/score provenance mismatch: {file}")
        verify_replay_record(
            rec,
            rec.pre_state,
            model_name=model,
            parent_checkpoint_id=rec.pre_state.parent_hash,
        )
        records[gw] = rec
        proj, grouped = _load_verified_projection_gw(
            directory, gw, str(row.projection_sha256), season, known_players, outcomes
        )
        forecasts.extend(grouped)
        wide_by_gw[gw] = _wide_gw_from_projection(proj, work_dir, gw)
    return model, scores, records, wide_by_gw, forecasts


def _wide_from_replay_dir(directory: Path) -> dict[int, pd.DataFrame]:
    work_dir = directory.parent.parent
    return {
        gw: _wide_gw_from_projection(
            pd.read_parquet(directory / "projections" / f"gw{gw:02d}.parquet"), work_dir, gw
        )
        for gw in DAYS
    }


def _process_maps_for_season(season: str) -> tuple[dict[int, OutcomeBatch], dict[int, dict[int, float]], dict[int, dict[int, float]]]:
    archive = REPO / "data/archive" / season / "processed"
    perfs = pd.read_parquet(archive / "player_performances.parquet")
    players_df = pd.read_parquet(archive / "players.parquet")
    outcomes_by_gw = {gw: _outcomes_for_gw(season, gw) for gw in DAYS}
    proc_by_gw, blend_by_gw = build_process_and_blend50_maps(
        perfs, players_df, outcomes_by_gw, rules_version=season
    )
    return outcomes_by_gw, proc_by_gw, blend_by_gw


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--champion", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, action="append", default=[])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--season", choices=(DEV_SEASON, FILTER_SEASON), default=DEV_SEASON
    )
    parser.add_argument("--pin", type=Path)
    parser.add_argument("--prefix-parity", type=Path)
    parser.add_argument(
        "--paired-candidate",
        type=Path,
        action="append",
        default=[],
        help="Optional 1-GW common-state paired candidate directory (from run_s1_replay/run_s2_filter --mode paired).",
    )
    parser.add_argument(
        "--guardrail-k3",
        type=Path,
        action="append",
        default=[],
        help="JSON mapping {calendar_name: {champion_dir, candidate_dir}} for one paired candidate. Repeat per candidate.",
    )
    args = parser.parse_args()
    if not args.candidate and not args.paired_candidate:
        parser.error("Provide at least one --candidate or --paired-candidate directory")
    if args.guardrail_k3 and not args.paired_candidate:
        parser.error("K=3 guardrail verification requires --paired-candidate")
    season = args.season
    selection = None
    parity = None
    prefix_digest = None
    reserved_protocol = None
    if season == FILTER_SEASON:
        if not (
            args.pin
            and args.prefix_parity
            and len(args.candidate) <= 1 and len(args.paired_candidate) <= 1
        ):
            parser.error(
                "S-2 requires --pin, --prefix-parity, and one frozen candidate (--candidate and/or --paired-candidate)"
            )
        selection = _verified_selection(args.pin)
        directories, reserved_protocol = verified_s2_directories(
            selection, require_both_input_inventories=True
        )
        if args.champion.resolve() != directories["champion"]:
            raise ValueError("S-2 comparison must use the reserved Champion replay")
        if args.candidate and args.candidate[0].resolve() != directories["candidate"]:
            raise ValueError("S-2 rolling comparison must use the reserved candidate replay")
        expected = selection.arms["candidate"]
        reserved_paired = replay_directory(
            directories["candidate"].parent.parent, expected.name, len(DAYS), expected.version, reserved_protocol, paired=True,
        )
        if args.paired_candidate and args.paired_candidate[0].resolve() != reserved_paired:
            raise ValueError("S-2 comparison must use the reserved paired candidate replay")
        parity_bytes = args.prefix_parity.read_bytes()
        parity = pd.read_csv(BytesIO(parity_bytes))
        prefix_digest = sha256(parity_bytes).hexdigest()
        if set(parity["model"]) != {model.name for model in selection.arms.values()}:
            raise ValueError(
                "S-2 prefix parity must identify only the two reserved models"
            )
    elif args.pin or args.prefix_parity:
        parser.error("--pin and --prefix-parity apply only to the S-2 comparison")
    players, outcomes = _actuals(season)
    champion, champ_scores, champ_trace, champ_forecasts = _load_run(
        args.champion, season, players, outcomes
    )
    expected_champion, _, champion_source = champion_factory()
    if (
        champion != expected_champion
        or champ_scores.at[0, "source_sha256"] != champion_source
    ):
        raise ValueError("Comparison must use the confirmed Champion")
    champ_binding = _binding(champ_scores)
    if selection is not None:
        if (
            champ_binding["model_version_hash"] != selection.arms["champion"].version
            or champ_binding["protocol_hash"] != reserved_protocol
        ):
            raise ValueError(
                "S-2 Champion does not match the reserved model and protocol"
            )
        assert parity is not None
        validate_prefix_parity(parity, champ_binding, [1])
    elif not s1_protocol_matches(
        champ_binding["protocol_hash"],
        args.champion.resolve().parent.parent / "seed/seed_2024-25",
    ):
        raise ValueError(
            "Dev Champion protocol no longer matches the archive and staged seed"
        )
    applicability = guard_applicability_for_season(season)
    applicable = {
        name: semantics
        for name, semantics in GUARD_SEMANTICS.items()
        if applicability[name] == "required"
    }
    margins = (
        selection.margins
        if selection is not None
        else derive_s1_guard_margins(champ_forecasts)
    )
    margins_bytes = (
        json.dumps(margins, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    margins_digest = sha256(margins_bytes).hexdigest()
    protocol = {
        "guard_specs": {
            name: {
                "forecast_field": sem[0],
                "outcome_field": sem[1],
                "loss": sem[2],
                "margin": margins[name],
                "alpha": 0.05,
                "direction": "lower_is_better",
            }
            for name, sem in applicable.items()
        },
        "projection_evaluation": {
            "applicability": {season: dict.fromkeys(applicable, "required")},
            "leads": list(range(6)),
            "weights": [1.0] * 6,
        },
    }
    results, guard_rows, pairs = [], [], []
    compared = {champion}
    for directory in args.candidate:
        model, scores, trace, forecasts = _load_run(
            directory, season, players, outcomes
        )
        if (
            model in compared
            or trace.records[0].pre_state != champ_trace.records[0].pre_state
            or any(
                scores.at[0, name] != champ_scores.at[0, name]
                for name in ("anchor_id", "protocol_hash")
            )
        ):
            raise ValueError(
                "Candidate must use an independent trajectory with the same native opening state and protocol"
            )
        compared.add(model)
        binding = _binding(scores)
        if selection is not None:
            expected = selection.arms["candidate"]
            if (
                model != expected.name
                or binding["model_version_hash"] != expected.version
                or binding["source_sha256"] != expected.source_digest
            ):
                raise ValueError("S-2 candidate does not match the reserved variant")
            assert parity is not None
            validate_prefix_parity(parity, binding, [1])
        elif not s1_protocol_matches(
            binding["protocol_hash"],
            directory.resolve().parent.parent / "seed/seed_2024-25",
        ):
            raise ValueError(
                f"Dev {model} protocol no longer matches the archive and staged seed"
            )
        paired = [
            pair_replay_score(season, a, b)
            for a, b in zip(trace.records, champ_trace.records, strict=True)
        ]
        pairs.extend(
            {"model": model, **asdict(score), "delta_net": score.delta_net}
            for score in paired
        )
        guards = _guards_from_rows(
            {"candidate_name": model, "former_champion": champion},
            protocol,
            {(season, model): forecasts, (season, champion): champ_forecasts},
            cluster_by_gw=True,
        )
        tiered_guards = evaluate_tiered_projection_guards(season, guards)
        guard_rows.extend(
            {"season": season, "model": model, "evaluation": "rolling", **asdict(guard)} for guard in guards
        )
        segments = pd.DataFrame(
            {
                "segment": [row.segment for row in paired],
                "delta": [row.delta_net for row in paired],
            }
        )
        means = segments.groupby("segment")["delta"].mean().to_dict()
        segment_pass = evaluate_milp_segment_floors(means)
        bootstrap = run_stored_score_bootstrap(paired, StatisticalProtocolConfig())
        delta = sum(row.delta_net for row in paired)
        results.append(
            {
                "season": season,
                "model": model,
                "champion": champion,
                "candidate_net": sum(row.candidate_net_points for row in paired),
                "champion_net": sum(row.champion_net_points for row in paired),
                "delta_net": delta,
                "projection_guards_ok": tiered_guards.passed,
                "tiered_projection_guards_ok": tiered_guards.passed,
                "hard_core_guards_ok": tiered_guards.hard_core_passed,
                "micro_event_tail_ok": tiered_guards.micro_event_tail_passed,
                "legacy_all_guards_ok": all(guard.passed for guard in guards),
                "projection_guard_blocking": list(tiered_guards.blocking_reasons),
                "projection_guard_diagnostics": list(tiered_guards.diagnostic_notes),
                "segment_guards_ok": all(segment_pass.values()),
                "segment_mean_delta": means,
                "segment_pass": segment_pass,
                "historical_mbb": asdict(bootstrap),
                "anchor_id": scores.at[0, "anchor_id"],
                "opening_state_hash": trace.records[0].pre_state_hash,
                "guard_margins_sha256": margins_digest,
                **{key: value for key, value in binding.items() if key != "model"},
                **{
                    f"champion_{key}": value
                    for key, value in champ_binding.items()
                    if key != "model"
                },
                **(
                    {
                        "pin_sha256": selection.pin_digest,
                        "prefix_parity_sha256": prefix_digest,
                    }
                    if selection
                    else {}
                ),
            }
        )
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(pairs).to_csv(args.out / "paired_weekly_scores.csv", index=False)
    (args.out / "guard_margins.json").write_bytes(margins_bytes)
    paired_summaries: list[dict[str, Any]] = []
    paired_scores: dict[str, pd.DataFrame] = {}
    outcomes_by_gw: dict[int, OutcomeBatch] = {}
    result_by_model = {row["model"]: row for row in results}
    if args.paired_candidate:
        outcomes_by_gw, proc_by_gw, blend_by_gw = _process_maps_for_season(season)
        champ_records_map = {rec.deadline: rec for rec in champ_trace.records}
        champ_wide = _wide_from_replay_dir(args.champion)
        paired_compared = {champion}
        for pdir in args.paired_candidate:
            p_model, p_scores, p_records, p_wide, p_forecasts = _load_paired_dir(
                pdir, season, players, outcomes, champ_records_map
            )
            if p_model in paired_compared:
                raise ValueError(f"Duplicate paired candidate model {p_model}")
            paired_compared.add(p_model)
            p_binding = _binding(p_scores)
            if str(p_scores.at[0, "anchor_id"]) != str(champ_scores.at[0, "anchor_id"]):
                raise ValueError("Paired candidate anchor_id differs from Champion")
            if str(p_binding["protocol_hash"]) != str(champ_binding["protocol_hash"]):
                raise ValueError("Paired candidate protocol_hash differs from Champion")
            if selection is not None:
                expected = selection.arms["candidate"]
                if (
                    p_model != expected.name
                    or p_binding["model_version_hash"] != expected.version
                    or p_binding["source_sha256"] != expected.source_digest
                    or p_binding["protocol_hash"] != reserved_protocol
                ):
                    raise ValueError("S-2 paired candidate does not match the reserved variant")
            elif not s1_protocol_matches(
                p_binding["protocol_hash"],
                pdir.resolve().parent.parent / "seed/seed_2024-25",
            ):
                raise ValueError(f"Dev paired {p_model} protocol no longer matches the archive and staged seed")

            rolling = result_by_model.get(p_model)
            if rolling is not None and any(
                rolling[field] != p_binding[field] for field in ("model_version_hash", "source_sha256", "protocol_hash")
            ):
                raise ValueError(f"Paired and rolling variants differ for {p_model}")
            if rolling is not None and rolling["forecast_hashes"] != p_binding["forecast_hashes"]:
                raise ValueError(f"Paired and rolling forecast inputs differ for {p_model}")
            if selection is not None and rolling is None:
                assert parity is not None
                validate_prefix_parity(parity, p_binding, [1])
            p_guards = _guards_from_rows(
                {"candidate_name": p_model, "former_champion": champion},
                protocol,
                {(season, p_model): p_forecasts, (season, champion): champ_forecasts},
                cluster_by_gw=True,
            )
            guard_rows.extend(
                {"season": season, "model": p_model, "evaluation": "paired", **asdict(guard)} for guard in p_guards
            )
            cand_guards = evaluate_tiered_projection_guards(season, p_guards)
            paired_scores[p_model] = p_scores

            p_report = evaluate_paired_common_state(
                season,
                p_model,
                champion,
                p_records,
                champ_records_map,
                p_wide,
                champ_wide,
                outcomes_by_gw,
                proc_by_gw,
                blend_by_gw,
            )
            if season == DEV_SEASON:
                gate = evaluate_s1_dev_gate(p_report, cand_guards)
                gate_payload: dict[str, Any] = {
                    "s1_dev_gate_status": gate.status,
                    "s1_dev_gate": asdict(gate),
                }
                if rolling is None:
                    rolling = {
                        "season": season, "champion": champion, "anchor_id": p_scores.at[0, "anchor_id"],
                        "opening_state_hash": champ_trace.records[0].pre_state_hash,
                        "guard_margins_sha256": margins_digest, **p_binding,
                        **{f"champion_{field}": value for field, value in champ_binding.items() if field != "model"},
                    }
                    results.append(rolling)
                    result_by_model[p_model] = rolling
                rolling.update(
                    s1_dev_gate_status=gate.status,
                    delta_blend50=p_report.sum_delta_blend50,
                    delta_realized_paired=p_report.sum_delta_realized,
                    paired_nonzero_gws_blend50=gate.nonzero_delta_gws_blend50,
                    paired_p_sup_blend50=gate.p_value_superiority_blend50,
                    paired_projection_guards_ok=cand_guards.passed,
                )
            else:
                s2_gate = evaluate_s2_filter_gate(p_report, cand_guards)
                gate_payload = {
                    "s2_filter_gate_passed": s2_gate.passed,
                    "s2_filter_gate": asdict(s2_gate),
                }
            paired_summaries.append(
                {
                    "season": season,
                    "model": p_model,
                    "champion": champion,
                    "sum_delta_realized": p_report.sum_delta_realized,
                    "sum_delta_process": p_report.sum_delta_process,
                    "sum_delta_blend50": p_report.sum_delta_blend50,
                    "sum_delta_hgw_decayed_realized": p_report.sum_delta_hgw_decayed_realized,
                    "sum_delta_hgw_decayed_process": p_report.sum_delta_hgw_decayed_process,
                    "sum_delta_hgw_decayed_blend50": p_report.sum_delta_hgw_decayed_blend50,
                    "nonzero_delta_gws_blend50": p_report.nonzero_delta_gws_blend50,
                    "hac_p_sup_blend50": p_report.hac_blend50.p_value_superiority,
                    "tiered_projection_guards_ok": cand_guards.passed,
                    "hard_core_guards_ok": cand_guards.hard_core_passed,
                    "micro_event_tail_ok": cand_guards.micro_event_tail_passed,
                    **gate_payload,
                }
            )
    guardrails: dict[str, dict[str, Any]] = {}
    for path in args.guardrail_k3:
        model, guardrail = _load_guardrail(path, season, players, outcomes, champ_scores, paired_scores, outcomes_by_gw)
        if model in guardrails:
            raise ValueError(f"Duplicate K=3 guardrail for {model}")
        guardrails[model] = guardrail
    if guardrails:
        (args.out / "guardrail_summary.json").write_text(
            json.dumps(guardrails, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    for summary in paired_summaries:
        model = summary["model"]
        passed = guardrails.get(model, {}).get("passed")
        summary["guardrail_passed"] = passed
        if season == FILTER_SEASON:
            summary["historical_filter_passed"] = passed is True and summary["s2_filter_gate_passed"]
        if model in result_by_model:
            result_by_model[model]["guardrail_passed"] = passed
    if paired_summaries:
        (args.out / "paired_summary.json").write_text(
            json.dumps(paired_summaries, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    pd.DataFrame(guard_rows).to_csv(args.out / "projection_guards.csv", index=False)
    (args.out / "summary.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
