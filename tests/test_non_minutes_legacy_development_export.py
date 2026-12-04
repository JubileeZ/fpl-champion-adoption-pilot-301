"""The Development export refuses stale or incomplete replay inventories."""

from __future__ import annotations

from importlib import import_module
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest


def test_development_export_cli_help_with_documented_import_path(monkeypatch: pytest.MonkeyPatch) -> None:
    repo = Path(__file__).resolve().parents[1]
    research = repo / "docs/research"
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(repo), str(research / "candidate-ideation"))))
    script = research / "non-minutes-legacy-retest/export_development_weekly_scores.py"
    result = subprocess.run(
        [sys.executable, "-B", str(script), "--help"], cwd=repo,
        check=True, capture_output=True, text=True, timeout=60,
    )

    assert all(option in result.stdout for option in ("--champion", "--candidate", "--out"))


@pytest.mark.parametrize("season, weeks", [("2025-26", 37), ("2024-25", 38)])
def test_export_rejects_partial_or_non_development_inventory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, season: str, weeks: int,
) -> None:
    research = Path(__file__).resolve().parents[1] / "docs/research"
    monkeypatch.syspath_prepend(str(research / "candidate-ideation"))
    monkeypatch.syspath_prepend(str(research / "non-minutes-legacy-retest"))
    exporter = import_module("export_development_weekly_scores")
    monkeypatch.setattr(exporter, "_actuals", lambda _: (set(), {}))
    champion = tmp_path / "champion"
    champion.mkdir()
    pd.DataFrame({"gameweek": range(1, weeks + 1), "season": season}).to_csv(
        champion / "scores.csv", index=False,
    )
    output = tmp_path / "development.csv"

    with pytest.raises(ValueError, match="Whole-season score inventory required"):
        exporter.export_development_weekly_scores(champion, tmp_path / "candidate", output)

    assert not output.exists()
