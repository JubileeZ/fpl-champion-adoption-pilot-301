"""Tests for S-2 frozen bundle pin verification and cross-OS closure binding."""

from __future__ import annotations

from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import shutil
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parents[1]
IDEATION = REPO / "docs/research/candidate-ideation"
PIN_PATH = REPO / "docs/research/non-minutes-legacy-retest/evidence/issue-294/development_selection.json"


@pytest.fixture
def s2_runner(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(IDEATION))
    return import_module("run_s2_filter")


def _stage_pin_copy(tmp_path: Path) -> Path:
    issue_292_src = REPO / "docs/research/non-minutes-legacy-retest/evidence/issue-292/bundle_292_minutes_goals"
    issue_294_src = REPO / "docs/research/non-minutes-legacy-retest/evidence/issue-294"
    root = tmp_path / "evidence"
    shutil.copytree(issue_292_src, root / "issue-292/bundle_292_minutes_goals")
    shutil.copytree(issue_294_src, root / "issue-294")
    return root / "issue-294/development_selection.json"


def _rewrite_digest(pin_path: Path, key: str, payload_bytes: bytes) -> None:
    pin = json.loads(pin_path.read_text(encoding="utf-8"))
    target = pin_path.parent / pin[key]["path"]
    target.write_bytes(payload_bytes)
    pin[key]["sha256"] = sha256(payload_bytes).hexdigest()
    pin_path.write_text(json.dumps(pin, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def test_bundle_lane_resolution_and_verified_selection(s2_runner: ModuleType) -> None:
    proto = REPO / "docs/research/non-minutes-legacy-retest/evidence/issue-292/bundle_292_minutes_goals/prototypes.py"
    resolved, lane = s2_runner.resolve_prototype_lane(proto)
    assert resolved == proto.resolve()
    assert lane == "bundle_292_minutes_goals"

    selection = s2_runner._verified_selection(PIN_PATH)
    assert selection.lane == "bundle_292_minutes_goals"
    assert selection.arms["champion"].name == "def_xg_shrink_challenger"
    assert selection.arms["candidate"].name == "bundle_292_minutes_goals"
    assert selection.arms["champion"].version != json.loads(PIN_PATH.read_text())["champion_model_version_hash"] or selection.arms["champion"].source_digest == sha256((REPO / "models/def_xg_shrink_challenger.py").read_bytes()).hexdigest()


def test_verified_selection_fails_closed_on_followup_or_closure_tamper(
    s2_runner: ModuleType, tmp_path: Path,
) -> None:
    # 1. Tampered development_followup digest
    pin_path = _stage_pin_copy(tmp_path / "c1")
    followup = pin_path.parent / "decision.json"
    followup.write_bytes(followup.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="development_followup"):
        s2_runner._verified_selection(pin_path)

    # 2. Rolling guardrail failed in followup
    pin_path = _stage_pin_copy(tmp_path / "c2")
    decision = json.loads((pin_path.parent / "decision.json").read_text(encoding="utf-8"))
    decision["rolling_guardrail"]["passed"] = False
    _rewrite_digest(pin_path, "development_followup", (json.dumps(decision, indent=2) + "\n").encode("utf-8"))
    with pytest.raises(ValueError, match="guardrail"):
        s2_runner._verified_selection(pin_path)

    # 3. Mismatched selected model in followup
    pin_path = _stage_pin_copy(tmp_path / "c3")
    decision = json.loads((pin_path.parent / "decision.json").read_text(encoding="utf-8"))
    decision["selected"] = "other_model"
    _rewrite_digest(pin_path, "development_followup", (json.dumps(decision, indent=2) + "\n").encode("utf-8"))
    with pytest.raises(ValueError, match="followup"):
        s2_runner._verified_selection(pin_path)

    # 4. Tampered champion_source_sha256 (neither native LF nor CRLF)
    pin_path = _stage_pin_copy(tmp_path / "c4")
    summary_path = pin_path.parent / "../issue-292/bundle_292_minutes_goals/summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary[0]["champion_source_sha256"] = "0" * 64
    _rewrite_digest(pin_path, "development_summary", (json.dumps(summary, indent=2) + "\n").encode("utf-8"))
    with pytest.raises(ValueError, match="Champion"):
        s2_runner._verified_selection(pin_path)

    # 5. Tampered parameter in pin
    pin_path = _stage_pin_copy(tmp_path / "c5")
    pin = json.loads(pin_path.read_text(encoding="utf-8"))
    pin["parameters"]["k"] = 99.0
    pin_path.write_text(json.dumps(pin, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="parameters"):
        s2_runner._verified_selection(pin_path)
