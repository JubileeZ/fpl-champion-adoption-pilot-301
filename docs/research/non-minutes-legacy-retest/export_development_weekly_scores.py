"""Export certified Development common-state scores for one Candidate and Champion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import cast

import pandas as pd

from backtesting.paired_decision_eval import assert_historical_eval_season, evaluate_paired_common_state
from backtesting.season_rules import Chip
from commands.run_stage_a_and_b import CONFIG_ROOT
from compare_historical_replays import (
    DAYS,
    _actuals,
    _load_paired_dir,
    _load_run,
    _process_maps_for_season,
    _wide_from_replay_dir,
)
from run_s1_replay import (
    SEASON as DEV_SEASON,
    _load_champion_pre_states,
    champion_factory,
    model_version_hash,
    s1_protocol_matches,
)


def export_development_weekly_scores(champion_dir: Path, candidate_dir: Path, out: Path) -> None:
    """Verify a complete common-state replay and export immediate score triples."""
    assert_historical_eval_season(DEV_SEASON, purpose="dev")
    champion_dir = champion_dir.resolve()
    candidate_dir = candidate_dir.resolve()
    players, actuals = _actuals(DEV_SEASON)
    champion, champion_scores, trace, _ = _load_run(champion_dir, DEV_SEASON, players, actuals)
    expected_champion, _, champion_source = champion_factory()
    if champion != expected_champion or champion_scores.at[0, "source_sha256"] != champion_source:
        raise ValueError("Development export requires the current Confirmed Champion")

    protocol = str(champion_scores.at[0, "protocol_hash"])
    if not s1_protocol_matches(protocol, champion_dir.parent.parent / "seed/seed_2024-25"):
        raise ValueError("Champion protocol does not match the staged Development inputs")
    manifest = json.loads((CONFIG_ROOT / "dev_mirror_2025_26_manifest.json").read_bytes())
    calendar: tuple[tuple[int, Chip], ...] = tuple(
        (int(row["gameweek"]), cast(Chip, row["chip"])) for row in manifest["shared_chip_calendar"]
    )
    anchor_id, _ = _load_champion_pre_states(
        champion_dir, len(DAYS), expected_protocol=protocol, season=DEV_SEASON, calendar=calendar,
    )
    champion_records = {record.deadline: record for record in trace.records}
    candidate, candidate_scores, candidate_records, candidate_wide, _ = _load_paired_dir(
        candidate_dir, DEV_SEASON, players, actuals, champion_records,
    )
    if candidate == champion or str(candidate_scores.at[0, "anchor_id"]) != anchor_id:
        raise ValueError("Development export requires a distinct Candidate on the Champion anchor")
    if str(candidate_scores.at[0, "protocol_hash"]) != protocol or not s1_protocol_matches(
        protocol, candidate_dir.parent.parent / "seed/seed_2024-25",
    ):
        raise ValueError("Candidate protocol does not match the shared staged Development inputs")
    candidate_source = str(candidate_scores.at[0, "source_sha256"])
    candidate_version = str(candidate_scores.at[0, "model_version_hash"])
    if candidate_version != model_version_hash(candidate, candidate_source):
        raise ValueError("Candidate version does not match the current model closure")

    champion_identity = str(champion_scores.at[0, "evaluation_identity"])
    candidate_identity = str(candidate_scores.at[0, "evaluation_identity"])
    if candidate_identity == champion_identity:
        raise ValueError("Development export requires distinct evaluation identities")
    outcomes, process, blend50 = _process_maps_for_season(DEV_SEASON)
    report = evaluate_paired_common_state(
        DEV_SEASON, candidate, champion, candidate_records, champion_records,
        candidate_wide, _wide_from_replay_dir(champion_dir), outcomes, process, blend50, purpose="dev",
    )
    if report.gameweeks != tuple(DAYS):
        raise ValueError("Development export requires every Gameweek")
    rows = [
        {
            "season": DEV_SEASON,
            "model": candidate,
            "champion": champion,
            "anchor_id": anchor_id,
            "protocol_hash": protocol,
            "champion_evaluation_identity": champion_identity,
            "candidate_evaluation_identity": candidate_identity,
            "candidate_source_sha256": candidate_source,
            "candidate_model_version_hash": candidate_version,
            "gameweek": week.gameweek,
            "pre_state_hash": week.pre_state_hash,
            "chip": week.chip,
            "champion_checkpoint_id": champion_records[week.gameweek].checkpoint_id,
            "candidate_checkpoint_id": candidate_records[week.gameweek].checkpoint_id,
            "champion_realized": week.champion_1gw.realized,
            "champion_process": week.champion_1gw.process,
            "champion_blend50": week.champion_1gw.blend50,
            "candidate_realized": week.candidate_1gw.realized,
            "candidate_process": week.candidate_1gw.process,
            "candidate_blend50": week.candidate_1gw.blend50,
        }
        for week in report.comparisons
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--champion", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    export_development_weekly_scores(args.champion, args.candidate, args.out)


if __name__ == "__main__":
    main()
