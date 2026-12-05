"""Exercise issue #294's reuse of the retained paired evidence."""

from importlib import import_module
import json
from pathlib import Path
import shutil
from types import ModuleType

import pandas as pd
import pytest


@pytest.fixture
def followup(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    research = Path(__file__).resolve().parents[1] / "docs/research"
    monkeypatch.syspath_prepend(str(research / "candidate-ideation"))
    monkeypatch.syspath_prepend(str(research / "non-minutes-legacy-retest"))
    return import_module("run_minutes_goals_followup")


def test_verify_retained_uses_the_registered_pair_and_both_removals(
    followup: ModuleType, monkeypatch: pytest.MonkeyPatch,
) -> None:
    champion = pd.read_csv(followup.RETAINED / "champion_score_receipts.csv")
    models = (followup.PAIR, *followup.REMOVALS)
    versions = {followup.CHAMPION: champion.at[0, "model_version_hash"]}
    for name in models:
        scores = pd.read_csv(followup.RETAINED / name / "paired_scores.csv")
        versions[name] = scores.at[0, "model_version_hash"]

    # The replay core's version pin includes raw checkout bytes. Audit the
    # internally consistent retained versions in this cross-platform test.
    monkeypatch.setattr(followup, "model_version_hash", lambda name, _source: versions[name])
    _, scores, report = followup.verify_retained(
        champion.at[0, "protocol_hash"], champion.at[0, "source_sha256"],
    )
    assert tuple(scores) == models
    assert report["s1_dev_gate_status"] == "finalist_eligible"
    comparisons = followup.leave_one_out()
    assert comparisons[followup.MINUTES]["sum_delta_blend50"] == pytest.approx(4.34)
    assert comparisons[followup.GOALS]["sum_delta_blend50"] == pytest.approx(9.755)
    assert all(row["positive_leave_one_out_blend50"] for row in comparisons.values())


def test_verify_retained_rejects_changed_evidence(
    followup: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    destination = tmp_path / "retained"
    shutil.copytree(followup.RETAINED, destination)
    monkeypatch.setattr(followup, "RETAINED", destination)
    candidate = destination / followup.PAIR / "paired_scores.csv"
    candidate.write_bytes(candidate.read_bytes() + b"\n")
    decision = json.loads((destination / "decision.json").read_bytes())
    with pytest.raises(ValueError, match="artifact checksum mismatch"):
        followup.verify_retained(decision["protocol_hash"], "")
