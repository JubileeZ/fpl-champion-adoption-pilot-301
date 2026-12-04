"""Check the frozen assists lever through the historical issue forecast entry point."""

from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models.def_xg_shrink_challenger import DefXgShrinkChallengerModel

RESEARCH = Path(__file__).resolve().parents[1] / "docs/research"
PROTOTYPE = RESEARCH / "non-minutes-legacy-retest/prototypes/assists/prototypes.py"


def test_static_assists_changes_only_assists_and_total_at_historical_issue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(RESEARCH / "candidate-ideation"))
    monkeypatch.delenv("STATIC_ATTACK_FILTER_SOURCE_ROOT", raising=False)
    counts = import_module("prototypes.static_attack_counts.prototypes")
    panel = import_module("prototypes.ext_40.panel")
    replay = import_module("run_s1_replay")

    # Only the receipt-backed training input is replaced. Forecast construction,
    # Champion allocation, and applying the frozen count head use the real pipeline.
    source = panel.SourcePanel(
        season="2024-25",
        digest="synthetic_source",
        last_available=datetime(2025, 5, 25, tzinfo=timezone.utc),
        training={},
        carry=pd.DataFrame(
            {
                "index_gw": [38],
                "identity": [101],
                "position_id": [3],
                "minutes": [90],
                "expected_assists": [0.65],
            }
        ),
        inventory=pd.DataFrame(),
    )
    coefficients = np.zeros((6, 3))
    coefficients.setflags(write=False)

    def open_test_head(component: str, digest: str) -> object:
        assert component == "assists"
        assert digest == "e5f8ea7821b3d3de9e68bea34ac6ced9ac4743e71dc32cda93d01f7626648a21"
        return counts.BoundCountHead("2025-26", source, coefficients, frozenset({3}))

    monkeypatch.setattr(counts, "load_development_head", open_test_head)
    grid = replay.reviewed_grid(PROTOTYPE, sha256(PROTOTYPE.read_bytes()).hexdigest())
    assert list(grid) == ["static_assists_a"]
    candidate = grid["static_assists_a"]()
    assert candidate.penalty == 0.03

    features = pd.DataFrame(
        {
            "player_id": [1, 1, 2, 3, 4], "code": [101, 101, 102, 103, 104],
            "club_id": [1, 1, 2, 3, 4], "position_id": [3, 3, 2, 1, 3],
            "fixture_id": [11, 12, -1, 11, 12], "gameweek_id": 1,
            "opponent_id": [3, 4, 0, 1, 1], "is_home": [True, True, False, False, False],
            "native_rules_version": "2025-26", "now_cost": 60, "difficulty": 3.0,
            "p_start": [0.8, 0.8, 0.0, 0.8, 0.0], "p_sub_in": 0.0,
            "p_dnp": [0.2, 0.2, 1.0, 0.2, 1.0], "xmins_if_start": 85.0,
            "xmins_if_sub_in": 20.0, "p_60_if_start": 1.0, "p_60_if_sub_in": 0.0,
            "per90_xg": 0.30, "per90_xa": 0.15, "per90_goals_conceded": 1.2,
            "attack_multiplier": 1.0, "defence_multiplier": 1.0,
        }
    )
    features.attrs["issue_gameweek"] = 1
    history = pd.DataFrame(columns=["gameweek_id"])
    baseline = replay.issue_forecast(DefXgShrinkChallengerModel(), features, history, 1, [])
    prior_forecasts: list[tuple[int, pd.DataFrame]] = []
    prediction = replay.issue_forecast(candidate, features, history, 1, prior_forecasts)

    unchanged = baseline.columns.drop(["xp_assists", "projected_points"])
    pd.testing.assert_frame_equal(prediction[unchanged], baseline[unchanged], check_exact=True)
    assert prediction["xp_assists"].ne(baseline["xp_assists"]).to_list() == [True, True, False, False, False]
    np.testing.assert_allclose(
        prediction["projected_points"] - baseline["projected_points"],
        prediction["xp_assists"] - baseline["xp_assists"],
        atol=1e-9,
    )
    assert len(prior_forecasts) == 1
    assert prior_forecasts[0][0] == 1
    assert prior_forecasts[0][1]["gameweek_id"].to_list() == [1] * len(features)
