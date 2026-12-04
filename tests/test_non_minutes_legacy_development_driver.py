from __future__ import annotations

from importlib import import_module
from pathlib import Path

import pytest


def test_interrupted_paired_inventory_remains_eligible_for_resume(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    research = Path(__file__).resolve().parents[1] / "docs/research"
    monkeypatch.syspath_prepend(str(research / "candidate-ideation"))
    monkeypatch.syspath_prepend(str(research / "non-minutes-legacy-retest"))
    driver = import_module("run_development_shortlist")
    scores = tmp_path / "paired_scores.csv"
    metadata = tmp_path / "paired_meta.json"
    header = "gameweek,projection_sha256\n"
    rows = [f"{gw},{'a' * 64}\n" for gw in range(1, 39)]

    scores.write_text(header + rows[0], encoding="utf-8")
    assert not driver.complete_replay_inventory(tmp_path, paired=True)

    scores.write_text(header + "".join(rows), encoding="utf-8")
    assert not driver.complete_replay_inventory(tmp_path, paired=True)

    metadata.write_text('{"through_gw": 38}', encoding="utf-8")
    assert driver.complete_replay_inventory(tmp_path, paired=True)
    assert not driver.complete_replay_inventory(tmp_path, paired=True, expected={"model": "variant"})

    scores.write_text(header + "".join(rows[:-1]) + "38,a", encoding="utf-8")
    assert not driver.complete_replay_inventory(tmp_path, paired=True)

    scores.write_text(header + "".join(rows), encoding="utf-8")
    metadata.write_text('{"through_gw":', encoding="utf-8")
    assert not driver.complete_replay_inventory(tmp_path, paired=True)
