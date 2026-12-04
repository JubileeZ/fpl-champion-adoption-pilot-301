from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


def _score_file(path: Path, name: str, *, improve: bool, mismatched_week: int = 0) -> Path:
    columns = (
        "season", "model", "champion", "anchor_id", "protocol_hash",
        "champion_evaluation_identity", "candidate_evaluation_identity", "candidate_source_sha256",
        "candidate_model_version_hash", "gameweek", "pre_state_hash", "champion_checkpoint_id", "chip",
        "champion_realized", "champion_process", "champion_blend50",
        "candidate_realized", "candidate_process", "candidate_blend50",
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for week in range(1, 39):
            state = f"state-{week}" if week != mismatched_week else "other-state"
            improving_week = improve and week == 10
            writer.writerow((
                "2025-26", name, "champion", "anchor", "protocol", "champion-run", f"{name}-run", f"{name}-source",
                f"{name}-version", week, state, f"champion-{week}", "", 50, 52, 51,
                51, 55 if improving_week else 53, 53 if improving_week else 52,
            ))
    return path


@pytest.mark.parametrize("mismatched_week", [0, 10])
def test_head_to_head_cli_uses_the_same_champion_weekly_states(
    tmp_path: Path, mismatched_week: int
) -> None:
    repo = Path(__file__).resolve().parents[1]
    runner = repo / "docs/research/non-minutes-legacy-retest/compare_development_arms.py"
    incumbent = _score_file(tmp_path / "incumbent.csv", "incumbent", improve=False)
    challenger = _score_file(
        tmp_path / "challenger.csv", "challenger", improve=True, mismatched_week=mismatched_week
    )
    result = subprocess.run(
        [sys.executable, str(runner), str(challenger), str(incumbent)],
        capture_output=True, check=False, text=True, cwd=repo,
        env={**os.environ, "PYTHONPATH": str(repo)},
    )
    if mismatched_week:
        assert result.returncode != 0
        assert "Common-state provenance differs at GW10" in result.stderr
    else:
        assert result.returncode == 0, result.stderr
        report = json.loads(result.stdout)
        assert report["challenger"] == "challenger"
        assert report["incumbent"] == "incumbent"
        assert report["challenger_evaluation_identity"] == "challenger-run"
        assert report["incumbent_source_sha256"] == "incumbent-source"
        assert report["sum_delta_blend50"] == 1.0
        assert report["sum_delta_realized"] == 0.0
        assert report["nonzero_gameweeks"] == 1
        assert report["incremental_score_passes"] is True
