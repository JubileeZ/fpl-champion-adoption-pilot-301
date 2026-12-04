"""Fixture Projection parity and isolation for the frozen EXT-23 variant."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pandas as pd
import pytest

from models.def_xg_shrink_challenger import DefXgShrinkChallengerModel


RESEARCH = Path(__file__).resolve().parents[1] / "docs/research"
LEGACY = RESEARCH / "candidate-ideation/prototypes/ext_23/prototypes.py"
RETEST = RESEARCH / "non-minutes-legacy-retest/prototypes/defence/prototypes.py"
VARIANT = "ext_23_a20_k4"
CHANGED_FIELDS = {"xp_clean_sheet", "xp_conceded", "xp_bonus", "projected_points"}


def _variant_grid(path: Path) -> dict[str, type[DefXgShrinkChallengerModel]]:
    spec = spec_from_file_location(path.parent.name, path)
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.PROTOTYPES


def _fixture_features() -> pd.DataFrame:
    rows: list[dict[str, int | float | bool]] = []
    for week, fixture in [(3, 10), (4, 11)]:
        for player, club in [(1, 1), (2, 1), (3, 2), (4, 2)]:
            rows.append({
                "player_id": player,
                "position_id": player,
                "club_id": club,
                "fixture_id": fixture,
                "gameweek_id": week,
                "opponent_id": 3 - club,
                "is_home": club == 1,
                "difficulty": 5.0 if club == 1 else 2.0,
                "p_dnp": 0.1,
                "p_start": 0.85,
                "p_sub_in": 0.05,
                "xmins_if_start": 88.0,
                "xmins_if_sub_in": 15.0,
                "p_60_if_start": 0.95,
                "per90_xg": player * 0.1,
                "per90_xa": player * 0.05,
                "per90_goals_conceded": 1.2,
                "per90_saves": 2.5,
                "per90_defensive_contribution": 8.0,
                "per90_yellow_cards": 0.15,
            })
    features = pd.DataFrame(rows)
    features.attrs["issue_gameweek"] = 3
    return features


def _prior_fixtures() -> pd.DataFrame:
    return pd.DataFrame([
        {
            "player_id": player,
            "gameweek_id": week,
            "fixture_id": week,
            "opponent_club_id": 3 - club,
            "was_home": club == 1,
            "minutes": 90,
            "starts": 1,
            "expected_goals": 0.2 if club == 1 else 1.0,
            "expected_assists": 0.2,
            "creativity": 12.0,
        }
        for week in [1, 2]
        for player, club in [(1, 1), (2, 1), (3, 2), (4, 2)]
    ])


@pytest.mark.parametrize("with_history", [False, True], ids=["cold-start", "known-opponent"])
def test_frozen_ext23_matches_legacy_and_changes_only_defence_and_derived_points(with_history: bool) -> None:
    grid = _variant_grid(RETEST)
    assert set(grid) == {VARIANT}
    challenger = grid[VARIANT]()
    legacy = _variant_grid(LEGACY)[VARIANT]()
    champion = DefXgShrinkChallengerModel()
    history = _prior_fixtures() if with_history else pd.DataFrame()
    features = _fixture_features()
    for model in (challenger, legacy, champion):
        model.fit(history)

    candidate = challenger.predict(features, 2)
    pd.testing.assert_frame_equal(candidate, legacy.predict(features, 2), check_exact=True)

    baseline = champion.predict(features, 2)
    pd.testing.assert_frame_equal(
        candidate.drop(columns=list(CHANGED_FIELDS)),
        baseline.drop(columns=list(CHANGED_FIELDS)),
        check_exact=True,
    )
    defender = candidate["player_id"].eq(2)
    assert (candidate.loc[defender, "xp_clean_sheet"] < baseline.loc[defender, "xp_clean_sheet"]).all()
    assert (candidate.loc[defender, "xp_conceded"] < baseline.loc[defender, "xp_conceded"]).all()
    assert not candidate["xp_bonus"].equals(baseline["xp_bonus"])
    assert not candidate["projected_points"].equals(baseline["projected_points"])
