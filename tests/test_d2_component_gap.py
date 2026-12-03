"""D2 native-season context and component attribution regression checks."""

import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def diagnostic(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    topic = Path(__file__).resolve().parents[1] / "docs/research/champion-component-gap"
    monkeypatch.syspath_prepend(str(topic))
    spec = importlib.util.spec_from_file_location("d2_runner", topic / "d2_runner.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_d2_native_context_uses_supported_season_rules(diagnostic: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    from models.native_scoring_context import native_scoring_context
    from models.scoring_matrix import event_points

    monkeypatch.setattr(diagnostic, "build_features", lambda *args, **kwargs: pd.DataFrame({"player_id": [1]}))
    frame = diagnostic.native_features(Path("data/archive/2024-25/processed"))
    version = native_scoring_context(frame)
    assert event_points("defensive_contributions", "D", 1, rules_version=version) == 0
    assert event_points("goals", "GK", 1, rules_version=version) == 10


def test_d2_reconciles_and_rejects_appearance_drift(diagnostic: ModuleType) -> None:
    frame = pd.DataFrame({name: [0.0, 0.0] for name in diagnostic.COMPONENTS})
    for name in diagnostic.COMPONENTS:
        frame[f"actual_{name}"] = 0.0
    frame["player_id"] = [1, 2]
    frame["gameweek_id"] = 1
    frame["now_cost"] = 50
    frame["projected_minutes"] = frame["actual_minutes"] = 90
    frame["xp_minutes"] = frame["actual_xp_minutes"] = 2
    frame["xp_goals"] = [1, 2]
    frame["actual_xp_goals"] = [0, 4]
    frame["projected_points"] = frame[list(diagnostic.COMPONENTS)].sum(axis=1)
    frame["actual_points"] = frame[[f"actual_{name}" for name in diagnostic.COMPONENTS]].sum(axis=1)
    assert diagnostic.validate_evaluation(frame)["actual_ledger_max_error"] == 0
    partition = diagnostic._slice_rows(
        frame, model="test", evaluation_season="2025-26", gw_start=1, gw_end=1,
        seed_season="2024-25", snapshot_backed=False, pool="all_players", position="ALL",
    )
    assert np.isclose(sum(row["mse_share"] for row in partition), 1)
    frame.loc[0, "projected_minutes"] = 89
    with pytest.raises(ValueError, match="Oracle parity"):
        diagnostic.validate_evaluation(frame)


def test_d2_rejects_active_season_before_io(diagnostic: ModuleType) -> None:
    with pytest.raises(ValueError, match="prohibits"):
        diagnostic.run("2026-27", 1, Path("unused"))


def test_oracle_roster_repairs_transfer_fixture_preserving_price(diagnostic: ModuleType) -> None:
    players = pd.DataFrame({"player_id": [1], "position_id": [3], "club_id": [2], "now_cost": [60]})
    fixtures = pd.DataFrame({"id": [10, 20], "home_club_id": [2, 5], "away_club_id": [3, 6]})
    performance = pd.DataFrame({"player_id": [1, 1], "gameweek_id": [1, 2], "fixture_id": [10, 20], "was_home": [True, True], "price": [55, 60]})
    original = diagnostic.point_in_time_players(players, performance, fixtures, 2)
    reconstructed = diagnostic.oracle_roster(players, performance, fixtures, 2)
    assert original.club_id.iloc[0] == 2
    assert reconstructed.club_id.iloc[0] == 5
    assert reconstructed.now_cost.iloc[0] == original.now_cost.iloc[0] == 55


def test_pool_attribution_weights_disjoint_slices(diagnostic: ModuleType) -> None:
    components = pd.DataFrame({
        "pool": ["appeared"] * 3, "position": ["ALL", "DEF", "MID"],
        "price_tier": ["all"] * 3, "sample_count": [10, 4, 6],
        "total_mse": [5.0, 2.5, 20 / 3], "mse_contrib": [5.0, 2.5, 20 / 3],
    })
    weighted = diagnostic.add_pool_attribution(components)
    assert weighted.mse_share_pool.tolist() == pytest.approx([1.0, 0.2, 0.8])
    assert weighted.slice_error_mass_share.tolist() == pytest.approx([1.0, 0.2, 0.8])
