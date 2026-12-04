"""Fixture Projection parity and isolation for the frozen EXT-38 goal arm."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pandas as pd
import pytest

from models.def_xg_shrink_challenger import DefXgShrinkChallengerModel


RESEARCH = Path(__file__).resolve().parents[1] / "docs/research"
LEGACY = RESEARCH / "candidate-ideation/prototypes/ext_38/prototypes.py"
RETEST = RESEARCH / "non-minutes-legacy-retest/prototypes/two_part_goals/prototypes.py"
VARIANT = "ext_38_k08_d16"
PLAYERS = [(1, 1, 1), (2, 1, 2), (3, 1, 3), (4, 2, 2), (5, 2, 3), (6, 2, 4)]
GOAL_FIELDS = ["xp_goals", "xp_bonus", "projected_points"]


def _variant_grid(path: Path) -> dict[str, type[DefXgShrinkChallengerModel]]:
    spec = spec_from_file_location(path.parent.name, path)
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.PROTOTYPES


def _issue_features() -> pd.DataFrame:
    rows: list[dict[str, int | float | bool]] = []
    for week, fixture in [(5, 10), (6, 11)]:
        for player, club, position in PLAYERS:
            rows.append({
                "player_id": player,
                "position_id": position,
                "club_id": club,
                "fixture_id": fixture,
                "gameweek_id": week,
                "opponent_id": 3 - club,
                "is_home": club == 1,
                "difficulty": 3.0,
                "p_dnp": 0.05,
                "p_start": 0.75,
                "p_sub_in": 0.2,
                "xmins_if_start": 84.0,
                "xmins_if_sub_in": 20.0,
                "p_60_if_start": 0.95,
                "per90_xg": 0.3 if position > 1 else 0.0,
                "per90_xa": 0.14,
                "per90_goals_conceded": 1.2,
                "per90_saves": 2.5 if position == 1 else 0.0,
                "per90_defensive_contribution": 8.0,
            })
    features = pd.DataFrame(rows)
    features.attrs["issue_gameweek"] = 5
    return features


def _completed_history() -> pd.DataFrame:
    return pd.DataFrame([
        {
            "player_id": player,
            "gameweek_id": week,
            "fixture_id": week,
            "opponent_club_id": 3 - club,
            "was_home": club == 1,
            "minutes": minutes,
            "starts": int(minutes >= 55),
            "expected_goals": (0.2 + 0.1 * player) if position > 1 and week % 2 == 0 else 0.0,
            "expected_assists": 0.15,
            "creativity": 12.0,
        }
        for week, minutes in enumerate([90, 25, 55, 85], start=1)
        for player, club, position in PLAYERS
    ])


@pytest.mark.parametrize("with_history", [False, True], ids=["cold-start", "causal-history"])
def test_two_part_goal_arm_matches_legacy_and_isolates_goals(with_history: bool) -> None:
    grid = _variant_grid(RETEST)
    assert set(grid) == {VARIANT}
    retest = grid[VARIANT]()
    legacy = _variant_grid(LEGACY)[VARIANT]()
    champion = DefXgShrinkChallengerModel()
    features = _issue_features()
    history = _completed_history() if with_history else pd.DataFrame()
    for model in (retest, legacy, champion):
        model.fit(history)

    forecast = retest.predict(features, 2)
    pd.testing.assert_frame_equal(forecast, legacy.predict(features, 2), check_exact=True)
    baseline = champion.predict(features, 2)
    if not with_history:
        pd.testing.assert_frame_equal(forecast, baseline, check_exact=True)
        return

    pd.testing.assert_frame_equal(
        forecast.drop(columns=GOAL_FIELDS), baseline.drop(columns=GOAL_FIELDS), check_exact=True
    )
    goalkeeper = forecast["player_id"].eq(1)
    pd.testing.assert_series_equal(
        forecast.loc[goalkeeper, "xp_goals"], baseline.loc[goalkeeper, "xp_goals"], check_exact=True
    )
    for player in (2, 3, 6):
        selected = forecast["player_id"].eq(player)
        assert not forecast.loc[selected, "xp_goals"].equals(baseline.loc[selected, "xp_goals"])
    for derived in ("xp_bonus", "projected_points"):
        assert not forecast[derived].equals(baseline[derived])
