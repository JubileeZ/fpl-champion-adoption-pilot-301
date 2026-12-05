"""Sequential Development additions through the real historical forecast seam."""

from datetime import datetime, timezone
from hashlib import sha256
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backtesting.walkforward import LEDGER_COMPONENTS
from models.base import BaseModel


RESEARCH = Path(__file__).resolve().parents[1] / "docs/research"
TOPIC = RESEARCH / "non-minutes-legacy-retest"
ASSISTS = "static_assists_a"
DEFENCE = "ext_23_a20_k4"
GOALS = "ext_38_k08_d16"


def _features(gw: int) -> pd.DataFrame:
    fixture = 10 + gw
    features = pd.DataFrame({
        "player_id": [1, 2, 3, 4], "code": [101, 102, 103, 104],
        "club_id": [1, 1, 2, 2], "position_id": [1, 2, 3, 4],
        "fixture_id": fixture, "gameweek_id": gw,
        "opponent_id": [2, 2, 1, 1], "is_home": [True, True, False, False],
        "native_rules_version": "2025-26", "now_cost": 55,
        "difficulty": [5.0, 5.0, 2.0, 2.0],
        "p_start": 0.80, "p_sub_in": 0.10, "p_dnp": 0.10,
        "xmins_if_start": 85.0, "xmins_if_sub_in": 20.0,
        "p_60_if_start": 1.0, "p_60_if_sub_in": 0.0,
        "per90_xg": [0.0, 0.30, 0.32, 0.35], "per90_xa": 0.15,
        "per90_goals_conceded": 1.2,
        "attack_multiplier": 1.0, "defence_multiplier": 1.0,
    })
    features.attrs["issue_gameweek"] = gw
    return features


def _gameweek_one_history() -> pd.DataFrame:
    return pd.DataFrame({
        "player_id": [1, 2, 3, 4], "gameweek_id": 1, "fixture_id": 11,
        "opponent_club_id": [2, 2, 1, 1], "was_home": [True, True, False, False],
        "kickoff_time": "2025-08-16T15:00:00Z", "minutes": [90, 90, 68, 20],
        "starts": [1, 1, 1, 0], "expected_goals": [0.0, 0.8, 0.4, 0.1],
        "expected_assists": [0.0, 0.06, 0.30, 0.03],
        "goals_scored": [0, 1, 0, 0], "assists": [0, 0, 1, 0], "creativity": 12.0,
    })


def test_registered_bundle_propagates_minutes_into_defence_and_goals(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.syspath_prepend(str(RESEARCH / "candidate-ideation"))
    monkeypatch.syspath_prepend(str(TOPIC))
    runner = import_module("run_development_bundle")
    writer = import_module("freeze_development_composition")
    replay = import_module("run_s1_replay")
    # Give the learned-start model 512 eligible player-Gameweeks.
    history = pd.concat([
        _gameweek_one_history().assign(
            player_id=lambda frame: frame["player_id"] + group * 4,
            fixture_id=gw + group * 10, gameweek_id=gw,
            opponent_club_id=lambda frame: frame["opponent_club_id"] + group * 2,
        )
        for group in range(32) for gw in range(1, 8)
    ], ignore_index=True)
    features = pd.concat([
        _features(gw).assign(
            player_id=lambda frame: frame["player_id"] + group * 4,
            code=lambda frame: frame["code"] + group * 4,
            fixture_id=gw + group * 10,
            club_id=lambda frame: frame["club_id"] + group * 2,
            opponent_id=lambda frame: frame["opponent_id"] + group * 2,
        )
        for group in range(32) for gw in (8, 9)
    ], ignore_index=True)
    features.attrs["issue_gameweek"] = 8

    def issue(name: str, members: tuple[str, ...]) -> pd.DataFrame:
        source = tmp_path / name / "prototypes.py"
        digest = writer.freeze_development_composition(name, members, source, standalone=len(members) == 1)
        model = replay.reviewed_grid(source, digest)[name]()
        return replay.issue_forecast(model, features.copy(), history, 2, [])

    combined = {name: issue(name, members) for name, members in runner.BUNDLES.items()}
    full = combined["bundle_292_all3"]
    no_defence = combined["bundle_292_minutes_goals"]
    no_minutes = combined["bundle_292_defence_goals"]
    no_goals = combined["bundle_292_defence_minutes"]
    pd.testing.assert_series_equal(full["projected_minutes"], no_defence["projected_minutes"])
    pd.testing.assert_series_equal(full["projected_minutes"], no_goals["projected_minutes"])
    assert not full["xp_clean_sheet"].equals(no_defence["xp_clean_sheet"])
    assert not full["xp_goals"].equals(no_goals["xp_goals"])
    current = full["gameweek_id"].eq(8)
    pd.testing.assert_series_equal(full.loc[current, "p_start"], no_minutes.loc[current, "p_start"])
    for field in ("p_start", "projected_minutes", "xp_clean_sheet", "xp_goals", "xp_bonus", "projected_points"):
        assert not full.loc[~current, field].equals(no_minutes.loc[~current, field])
    np.testing.assert_allclose(full["projected_points"], full[list(LEDGER_COMPONENTS)].sum(axis=1), atol=1e-9)


def test_component_additions_retain_fixture_keys_minutes_and_existing_components(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(RESEARCH / "candidate-ideation"))
    monkeypatch.syspath_prepend(str(TOPIC))
    monkeypatch.delenv("STATIC_ATTACK_FILTER_SOURCE_ROOT", raising=False)
    counts = import_module("prototypes.static_attack_counts.prototypes")
    panel = import_module("prototypes.ext_40.panel")
    replay = import_module("run_s1_replay")
    composition = import_module("compose_development_model")
    source = panel.SourcePanel(
        "2024-25", "fixture-test-source", datetime(2025, 5, 25, tzinfo=timezone.utc), {},
        pd.DataFrame({
            "index_gw": [38], "identity": [103], "position_id": [3],
            "minutes": [90], "expected_assists": [0.65],
        }),
        pd.DataFrame(),
    )
    coefficients = np.zeros((6, 3))
    coefficients.setflags(write=False)

    def test_head(component: str, _: str) -> object:
        assert component == "assists"
        return counts.BoundCountHead("2025-26", source, coefficients, frozenset({3}))

    monkeypatch.setattr(counts, "load_development_head", test_head)
    arms: dict[str, type[BaseModel]] = {}
    for variant, lane in [(ASSISTS, "assists"), (DEFENCE, "defence"), (GOALS, "two_part_goals")]:
        path = TOPIC / "prototypes" / lane / "prototypes.py"
        arms[variant] = replay.reviewed_grid(path, sha256(path.read_bytes()).hexdigest())[variant]

    # Supply members in addition order, even when the historical hooks need a different base order.
    linked = composition.compose_development_model("defence_assists", {
        DEFENCE: arms[DEFENCE], ASSISTS: arms[ASSISTS],
    })
    augmented = composition.compose_development_model("defence_assists_goals", {
        DEFENCE: arms[DEFENCE], ASSISTS: arms[ASSISTS], GOALS: arms[GOALS],
    })
    assert linked().name == "defence_assists"
    assert augmented().name == "defence_assists_goals"

    def issue(constructor: type[BaseModel]) -> pd.DataFrame:
        prior: list[tuple[int, pd.DataFrame]] = []
        replay.issue_forecast(constructor(), _features(1), pd.DataFrame(columns=["gameweek_id"]), 1, prior)
        return replay.issue_forecast(constructor(), _features(2), _gameweek_one_history(), 1, prior)

    assists = issue(arms[ASSISTS])
    defence = issue(arms[DEFENCE])
    goals = issue(arms[GOALS])
    incumbent = issue(linked)
    combined = issue(augmented)

    defence_outputs = ["xp_clean_sheet", "xp_conceded", "xp_bonus", "projected_points"]
    pd.testing.assert_frame_equal(
        incumbent.drop(columns=defence_outputs), assists.drop(columns=defence_outputs), check_exact=True,
    )
    pd.testing.assert_frame_equal(
        incumbent[defence_outputs[:-1]], defence[defence_outputs[:-1]], check_exact=True,
    )
    assert not incumbent["xp_clean_sheet"].equals(assists["xp_clean_sheet"])
    assert not incumbent["xp_conceded"].equals(assists["xp_conceded"])
    goal_outputs = ["xp_goals", "xp_bonus", "projected_points"]
    pd.testing.assert_frame_equal(
        combined.drop(columns=goal_outputs), incumbent.drop(columns=goal_outputs), check_exact=True,
    )
    pd.testing.assert_series_equal(combined["xp_goals"], goals["xp_goals"], check_exact=True)
    assert not combined["xp_goals"].equals(incumbent["xp_goals"])
    assert not combined["xp_bonus"].equals(incumbent["xp_bonus"])
    np.testing.assert_allclose(combined["projected_points"], combined[list(LEDGER_COMPONENTS)].sum(axis=1), atol=1e-9)
