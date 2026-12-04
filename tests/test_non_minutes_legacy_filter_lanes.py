"""The frozen research paths keep their hypothesis families' original reservations."""

from importlib import import_module
from pathlib import Path

import pytest


REPO = Path(__file__).resolve().parents[1]
IDEATION = REPO / "docs/research/candidate-ideation"
RETEST = REPO / "docs/research/non-minutes-legacy-retest/prototypes"


@pytest.mark.parametrize(
    ("retest_lane", "legacy_lane"),
    [("assists", "static_assists_a"), ("defence", "ext_23"), ("two_part_goals", "ext_38"),
     ("defender_goals", "ext_20")],
)
def test_retest_path_reuses_existing_family_reservation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, retest_lane: str, legacy_lane: str,
) -> None:
    monkeypatch.syspath_prepend(str(IDEATION))
    runner = import_module("run_s2_filter")
    monkeypatch.setattr(runner, "_LOOKS", tmp_path.resolve())
    original = IDEATION / "prototypes" / legacy_lane / "prototypes.py"
    retest = RETEST / retest_lane / "prototypes.py"
    original_source, original_lane = runner.resolve_prototype_lane(original)
    retest_source, actual_lane = runner.resolve_prototype_lane(retest)

    assert original_source == original.resolve()
    assert retest_source == retest.resolve()
    assert original_lane == actual_lane == legacy_lane
    original_selection = runner.FrozenSelection("old_pin", "core", original_lane, {}, {})
    retest_selection = runner.FrozenSelection("new_pin", "core", actual_lane, {}, {})
    original_selection.attempt_dir.mkdir()
    reservation = original_selection.attempt_dir / "attempt.json"
    runner._reserve_json(reservation, {"pin": original_selection.pin_digest})
    with pytest.raises(ValueError, match="Incompatible S-2 look already reserved"):
        runner._reserve_json(retest_selection.attempt_dir / "attempt.json", {"pin": retest_selection.pin_digest})


@pytest.mark.parametrize(
    "source",
    [
        REPO / "docs/research/other-topic/prototypes/defence/prototypes.py",
        RETEST / "ext_38/prototypes.py",
        RETEST / "defence/other.py",
        IDEATION / "prototypes/ext_38/nested/prototypes.py",
    ],
)
def test_unlisted_paths_cannot_resolve_by_lane_name(
    monkeypatch: pytest.MonkeyPatch, source: Path,
) -> None:
    monkeypatch.syspath_prepend(str(IDEATION))
    runner = import_module("run_s2_filter")
    with pytest.raises(ValueError, match="canonical prototype lane"):
        runner.resolve_prototype_lane(source)
