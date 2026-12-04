"""A frozen composition loads through the historical replay registry."""

from functools import partial
from hashlib import sha256
from importlib import import_module
from pathlib import Path
import sys

import pandas as pd
import pytest


RESEARCH = Path(__file__).resolve().parents[1] / "docs/research"
TOPIC = RESEARCH / "non-minutes-legacy-retest"
NAME = "legacy_defence_goals"
DEFENCE = "ext_23_a20_k4"
GOALS = "ext_38_k08_d16"


def test_registered_three_lever_bundle_loads_the_exact_variants(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.syspath_prepend(str(RESEARCH / "candidate-ideation"))
    monkeypatch.syspath_prepend(str(TOPIC))
    writer = import_module("freeze_development_composition")
    replay = import_module("run_s1_replay")
    target = tmp_path / "prototypes.py"

    digest = writer.freeze_development_composition(
        NAME, ["ext_23_a24_k6", "hdecay_070", GOALS], target,
    )
    model = replay.reviewed_grid(target, digest)[NAME]()
    assert (model.alpha_cs, model.k_cs, model.horizon_decay, model.k, model.k_def) == (
        0.24, 6.0, 0.70, 8.0, 16.0,
    )


def test_bundle_selection_requires_each_removal_and_breaks_ties_for_fewer_members(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(RESEARCH / "candidate-ideation"))
    monkeypatch.syspath_prepend(str(TOPIC))
    runner = import_module("run_development_bundle")
    full, pair = runner.SELECTABLE
    reports = {
        full: {"sum_delta_blend50": 20.000000000000004, "s1_dev_gate_status": "finalist_eligible", "guardrail_passed": True},
        pair: {"sum_delta_blend50": 20.0, "s1_dev_gate_status": "finalist_eligible", "guardrail_passed": True},
    }
    marginal = {
        full: {"first": 2.0, "second": 3.0, "third": 4.0},
        pair: {"first": 2.0, "second": 3.0},
    }
    assert runner.select_bundle(reports, marginal) == pair
    marginal[pair]["second"] = 1e-15
    assert runner.select_bundle(reports, marginal) == full
    reports[full]["guardrail_passed"] = False
    assert runner.select_bundle(reports, marginal) is None


def test_frozen_composition_has_reproducible_bytes_and_one_reviewed_arm(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.syspath_prepend(str(RESEARCH / "candidate-ideation"))
    monkeypatch.syspath_prepend(str(TOPIC))
    writer = import_module("freeze_development_composition")
    replay = import_module("run_s1_replay")
    first = tmp_path / "first" / "prototypes.py"
    second = tmp_path / "second" / "prototypes.py"

    digest = writer.freeze_development_composition(NAME, [DEFENCE, GOALS], first)
    assert writer.freeze_development_composition(NAME, [GOALS, DEFENCE], second) == digest
    assert writer.freeze_development_composition(NAME, [DEFENCE, GOALS], first) == digest
    assert first.read_bytes() == second.read_bytes()
    assert sha256(first.read_bytes()).hexdigest() == digest

    grid = replay.reviewed_grid(first, digest)
    assert set(grid) == {NAME}
    model = grid[NAME]()
    assert model.name == NAME
    assert model.alpha_cs == 0.20
    assert model.k == 8.0


def test_standard_leakage_audit_accepts_the_combined_feature_manifest(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.syspath_prepend(str(RESEARCH / "candidate-ideation"))
    monkeypatch.syspath_prepend(str(TOPIC))
    smoke_root = RESEARCH.parents[1] / ".agents/skills/explore-candidate"
    monkeypatch.syspath_prepend(str(smoke_root))
    writer = import_module("freeze_development_composition")
    smoke = import_module("smoke")
    target = tmp_path / "prototypes.py"
    writer.freeze_development_composition(NAME, [GOALS, DEFENCE], target)

    composed = smoke.load_prototypes(target)
    assert smoke.audit(target, composed) == []
    defence = smoke.load_prototypes(TOPIC / "prototypes/defence/prototypes.py")
    goals = smoke.load_prototypes(TOPIC / "prototypes/two_part_goals/prototypes.py")
    expected = tuple(dict.fromkeys((*defence.FEATURES[DEFENCE], *goals.FEATURES[GOALS])))
    assert composed.FEATURES == {NAME: expected}

    # Exercise CLI role discovery without reading fixture metadata from the sealed archive.
    archive = tmp_path / "archive"
    processed = archive / "2025-26/processed"
    processed.mkdir(parents=True)
    pd.DataFrame({"gameweek_id": [1], "finished": [True]}).to_parquet(processed / "fixtures.parquet")
    monkeypatch.setattr(smoke, "resolve_seasons", partial(smoke.resolve_seasons, archive))
    monkeypatch.setattr(sys, "argv", [str(smoke_root / "smoke.py"), str(target), "--audit_only"])
    assert smoke.main() == 0
    assert "AUDIT PASS" in capsys.readouterr().out


@pytest.mark.parametrize(
    "members", [[DEFENCE, DEFENCE], [DEFENCE, "ext_23_a24_k6"], [DEFENCE, "ext_20_t15_k800"], [DEFENCE, "unknown"]],
)
def test_ineligible_members_cannot_create_a_composition(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, members: list[str],
) -> None:
    monkeypatch.syspath_prepend(str(RESEARCH / "candidate-ideation"))
    monkeypatch.syspath_prepend(str(TOPIC))
    writer = import_module("freeze_development_composition")
    target = tmp_path / "prototypes.py"

    with pytest.raises(ValueError, match="distinct frozen component-eligible levers"):
        writer.freeze_development_composition(NAME, members, target)
    assert not target.exists()


def test_frozen_composition_cannot_overwrite_a_different_source(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.syspath_prepend(str(RESEARCH / "candidate-ideation"))
    monkeypatch.syspath_prepend(str(TOPIC))
    writer = import_module("freeze_development_composition")
    target = tmp_path / "prototypes.py"
    writer.freeze_development_composition(NAME, [DEFENCE, GOALS], target)
    original = target.read_bytes()

    with pytest.raises(FileExistsError, match="Different composition source already exists"):
        writer.freeze_development_composition("another_legacy_composition", [DEFENCE, GOALS], target)
    assert target.read_bytes() == original


@pytest.mark.parametrize("path", ["compose_development_model.py", "prototypes/defence/prototypes.py"])
def test_reviewed_loader_rejects_a_changed_frozen_dependency(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, path: str,
) -> None:
    monkeypatch.syspath_prepend(str(RESEARCH / "candidate-ideation"))
    monkeypatch.syspath_prepend(str(TOPIC))
    writer = import_module("freeze_development_composition")
    replay = import_module("run_s1_replay")
    commands = import_module("commands.run_stage_a_and_b")
    target = tmp_path / "prototypes.py"
    digest = writer.freeze_development_composition(NAME, [DEFENCE, GOALS], target)
    fake_repo = tmp_path / "repo"
    fake_topic = fake_repo / TOPIC.relative_to(RESEARCH.parents[1])
    fake_topic.mkdir(parents=True)
    helper = "compose_development_model.py"
    (fake_topic / helper).write_bytes((TOPIC / helper).read_bytes())
    changed = fake_topic / path
    changed.parent.mkdir(parents=True, exist_ok=True)
    changed.write_bytes(b"# changed source\n")
    monkeypatch.setattr(commands, "REPO", fake_repo)

    with pytest.raises(ValueError, match="Frozen composition dependency changed"):
        replay.reviewed_grid(target, digest)
