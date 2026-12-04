"""Exercise the frozen EXT-20 defender goals lever through fixture predictions."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pandas as pd

from models.def_xg_shrink_challenger import DefXgShrinkChallengerModel

RESEARCH = Path(__file__).resolve().parents[1] / "docs/research"
LEGACY = RESEARCH / "candidate-ideation/prototypes/ext_20/prototypes.py"
RETEST = RESEARCH / "non-minutes-legacy-retest/prototypes/defender_goals/prototypes.py"
VARIANT = "ext_20_t15_k800"


def _prototypes(path: Path) -> dict[str, type[DefXgShrinkChallengerModel]]:
    spec = spec_from_file_location(path.parent.name, path)
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.PROTOTYPES


def test_frozen_ext20_matches_legacy_and_can_change_projected_minutes() -> None:
    grid = _prototypes(RETEST)
    assert list(grid) == [VARIANT]
    challenger = grid[VARIANT]()
    legacy = _prototypes(LEGACY)[VARIANT]()
    champion = DefXgShrinkChallengerModel()

    # Recent high-threat defender on a favorable fixture. Applying the
    # attacking-role rate can carry his xG+xA over the inherited minutes tilt.
    history = pd.DataFrame(
        [
            {
                "player_id": player, "gameweek_id": week, "fixture_id": week,
                "minutes": 90, "starts": 1, "expected_goals": xg, "threat": threat,
            }
            for week in range(1, 9)
            for player, xg, threat in [(1, 0.50, 40.0), (2, 0.04, 4.0), (3, 0.04, 4.0), (4, 0.20, 18.0)]
        ]
    )
    features = pd.DataFrame(
        {
            "player_id": [1, 2, 3, 4], "position_id": [2, 2, 2, 3],
            "club_id": [1, 1, 2, 2], "opponent_id": [2, 2, 1, 1],
            "is_home": [True, True, False, False], "difficulty": 3.0,
            "gameweek_id": 9, "fixture_id": 9, "native_rules_version": "2025-26",
            "p_start": 0.84, "p_sub_in": 0.08, "p_dnp": 0.08,
            "xmins_if_start": 85.0, "xmins_if_sub_in": 20.0,
            "p_60_if_start": 1.0, "p_60_if_sub_in": 0.0,
            "per90_xg": [0.55, 0.04, 0.04, 0.20], "per90_xa": [0.25, 0.04, 0.04, 0.20],
            "per90_goals_conceded": 1.2, "attack_multiplier": 1.0, "defence_multiplier": 1.0,
        }
    )
    features.attrs["issue_gameweek"] = 9
    for model in (challenger, legacy, champion):
        model.fit(history)

    prediction = challenger.predict(features, 1)
    pd.testing.assert_frame_equal(prediction, legacy.predict(features, 1), check_exact=True)
    baseline = champion.predict(features, 1)
    keys = ["player_id", "gameweek_id", "fixture_id"]
    pd.testing.assert_frame_equal(prediction[keys], baseline[keys], check_exact=True)

    baseline_defender = baseline.set_index("player_id").loc[1]
    candidate_defender = prediction.set_index("player_id").loc[1]
    assert candidate_defender["xp_goals"] > baseline_defender["xp_goals"]
    assert candidate_defender["projected_minutes"] > baseline_defender["projected_minutes"]
    assert candidate_defender["xp_assists"] > baseline_defender["xp_assists"]
    assert not prediction["xp_bonus"].equals(baseline["xp_bonus"])
