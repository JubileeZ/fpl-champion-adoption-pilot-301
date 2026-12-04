"""TDD seam tests for E1 Layer 1 pure-history minutes prototypes."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

from backtesting.walkforward import LEDGER_COMPONENTS
from models.def_xg_shrink_challenger import DefXgShrinkChallengerModel
from models.participation_state_hybrid import ORACLE_STATE_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
PROTOTYPE_PATH = ROOT / "docs/research/candidate-ideation/prototypes/e1_layer1_minutes/prototypes.py"

EXPECTED_VARIANTS = (
    "xmins_robust_med",
    "xmins_robust_mean",
    "tsw_prior_s025",
    "tsw_prior_s000",
    "hdecay_070",
    "hdecay_085",
    "m1_gkp_soft_w50",
    "m1_gkp_soft_w35",
)


def _load_module() -> ModuleType:
    assert PROTOTYPE_PATH.is_file(), f"Missing prototype module: {PROTOTYPE_PATH}"
    spec = importlib.util.spec_from_file_location("e1_layer1_minutes_prototypes", PROTOTYPE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _synthetic_history() -> pd.DataFrame:
    """Create 6 GWs of causal match history with starts, early exits, and club GKPs."""
    rows: list[dict[str, object]] = []
    # Club 1 vs Club 2 fixtures across GW1..6 (fixture_id 1..6)
    for gw in range(1, 7):
        fid = gw
        # Outfield starters + early-exit player on Club 1
        # Player 10: 5 starts (~85m) + 1 early injury exit (12m in GW5) -> triggers xmins_outlier_robust
        p10_mins = 12 if gw == 5 else 85
        rows.append({"player_id": 10, "fixture_id": fid, "gameweek_id": gw, "was_home": True, "opponent_club_id": 2, "minutes": p10_mins, "starts": 1, "expected_goals": 0.3, "goals_scored": 0})
        # Player 11: 6 consecutive starts -> triggers tsw_prior_dilution & learned_start
        rows.append({"player_id": 11, "fixture_id": fid, "gameweek_id": gw, "was_home": True, "opponent_club_id": 2, "minutes": 88, "starts": 1, "expected_goals": 0.2, "goals_scored": 0})
        # Player 12: rotation MID
        rows.append({"player_id": 12, "fixture_id": fid, "gameweek_id": gw, "was_home": True, "opponent_club_id": 2, "minutes": 20 if gw % 2 else 75, "starts": 0 if gw % 2 else 1, "expected_goals": 0.1, "goals_scored": 0})
        # Club 1 GKPs: GKP 1 (#1 started GW1..5, missed GW6), GKP 2 (#2 started GW6), GKP 3 (#3 zero mins)
        rows.append({"player_id": 1, "fixture_id": fid, "gameweek_id": gw, "was_home": True, "opponent_club_id": 2, "minutes": 0 if gw == 6 else 90, "starts": 0 if gw == 6 else 1, "expected_goals": 0.0, "goals_scored": 0})
        rows.append({"player_id": 2, "fixture_id": fid, "gameweek_id": gw, "was_home": True, "opponent_club_id": 2, "minutes": 90 if gw == 6 else 0, "starts": 1 if gw == 6 else 0, "expected_goals": 0.0, "goals_scored": 0})
        rows.append({"player_id": 3, "fixture_id": fid, "gameweek_id": gw, "was_home": True, "opponent_club_id": 2, "minutes": 0, "starts": 0, "expected_goals": 0.0, "goals_scored": 0})
        # Club 2 filler (>= 500 rows with has_pos=True across GW4..6 for learned_start_probabilities)
        for p in range(20, 200):
            rows.append({"player_id": p, "fixture_id": fid, "gameweek_id": gw, "was_home": False, "opponent_club_id": 1, "minutes": 80 if p < 31 else 0, "starts": 1 if p < 31 else 0, "expected_goals": 0.05, "goals_scored": 0})
    return pd.DataFrame(rows)


def _synthetic_features(target_gw: int = 7, horizon: int = 3) -> pd.DataFrame:
    players: list[tuple[int, int, int, int, float, float, float, float, float, float]] = [
        (1, 1, 1, 50, 30.0, 0.25, 0.70, 0.05, 88.0, 0.95),
        (2, 1, 1, 40, 2.0, 0.70, 0.25, 0.05, 85.0, 0.90),
        (3, 1, 1, 40, 0.0, 0.85, 0.10, 0.05, 82.0, 0.80),
        (10, 1, 3, 75, 25.0, 0.15, 0.78, 0.07, 72.0, 0.80),
        (11, 1, 2, 60, 35.0, 0.18, 0.76, 0.06, 86.0, 0.95),
        (12, 1, 3, 55, 10.0, 0.35, 0.45, 0.20, 74.0, 0.75),
    ]
    for p in range(20, 200):
        players.append((p, 2, 2 + (p % 3), 50, 10.0, 0.30 if p < 31 else 0.85, 0.60 if p < 31 else 0.05, 0.10, 82.0, 0.90))
    rows: list[dict[str, object]] = []
    for step in range(horizon):
        gw = target_gw + step
        fid = 100 + gw
        for pid, cid, pos, cost, n_hist, pdnp, pstart, psub, xs, p60s in players:
            rows.append({
                "player_id": pid,
                "club_id": cid,
                "position_id": pos,
                "fixture_id": fid,
                "gameweek_id": gw,
                "opponent_id": 2 if cid == 1 else 1,
                "is_home": cid == 1,
                "difficulty": 3.0,
                "now_cost": cost,
                "n_starts_historical": n_hist,
                "p_dnp": pdnp,
                "p_start": pstart,
                "p_sub_in": psub,
                "p_dnp_prior": 0.45,
                "p_start_prior": 0.40,
                "p_sub_in_prior": 0.15,
                "xmins_if_start": xs,
                "xmins_if_sub_in": 18.0,
                "p_60_if_start": p60s,
                "p_60_if_sub_in": 0.0,
                "appearance_probability": 1.0 - pdnp,
                "avg_mins_3gw": xs * pstart,
                "per90_xg": 0.25 if pos >= 3 else 0.02,
                "per90_xa": 0.18 if pos >= 3 else 0.04,
                "per90_goals_conceded": 1.2,
                "per90_saves": 3.0 if pos == 1 else 0.0,
                "per90_bps": 22.0,
                "per90_defcon": 8.0,
                "per90_yellow_cards": 0.1,
                "per90_red_cards": 0.0,
                "per90_penalties_saved": 0.0,
                "per90_penalties_missed": 0.0,
                "per90_own_goals": 0.0,
                "attack_multiplier": 1.0,
                "defence_multiplier": 1.0,
                "is_immediate_next_gw": step == 0,
                "has_availability_snapshot": True,
                "status": "a",
                "chance_of_playing": 100.0,
                "news": "",
            })
    df = pd.DataFrame(rows)
    df.attrs["issue_gameweek"] = target_gw
    return df


@pytest.mark.parametrize("variant", EXPECTED_VARIANTS)
def test_prototype_contract_causality_and_non_inertness(variant: str) -> None:
    mod = _load_module()
    assert set(EXPECTED_VARIANTS) <= set(mod.PROTOTYPES)
    cls = mod.PROTOTYPES[variant]

    hist = _synthetic_history()
    feat = _synthetic_features(target_gw=7, horizon=3)

    champ = DefXgShrinkChallengerModel()
    champ.fit(hist)
    champ_pred = champ.predict(feat, 3)

    cand = cls()
    assert cand.name == variant
    cand.fit(hist)
    pred = cand.predict(feat, 3)

    # 1. Valid bounds and component reconciliation
    assert pred["projected_minutes"].between(0.0, 90.0).all()
    assert np.allclose(pred[list(LEDGER_COMPONENTS)].sum(axis=1), pred["projected_points"], atol=1e-4, rtol=0)

    # 2. Non-inert vs Champion on synthetic fixture panel
    assert not np.allclose(pred["projected_minutes"], champ_pred["projected_minutes"], atol=1e-5)

    # 3. Zero availability metadata dependence (status/chance_of_playing > 0/news ignored)
    feat_avail = feat.copy()
    feat_avail.attrs["issue_gameweek"] = 7
    feat_avail["status"] = "d"
    feat_avail["chance_of_playing"] = 50.0
    feat_avail["news"] = "Knock - 50%"
    cand_avail = cls()
    cand_avail.fit(hist)
    pred_avail = cand_avail.predict(feat_avail, 3)
    pd.testing.assert_frame_equal(pred, pred_avail, check_exact=False, atol=1e-10)

    # 4. Causal horizon isolation: GW7 predictions with horizon=3 match horizon=1 (GW8/9 rows do not leak into GW7)
    feat_gw7 = feat[feat["gameweek_id"] == 7].copy()
    feat_gw7.attrs["issue_gameweek"] = 7
    pred_gw7_only = cand.predict(feat_gw7, 1)
    pred_gw7_from_h3 = pred[pred["gameweek_id"] == 7].reset_index(drop=True)
    pd.testing.assert_frame_equal(pred_gw7_from_h3, pred_gw7_only.reset_index(drop=True), check_exact=False, atol=1e-10)

    # 5. Oracle Participation State exact parity with Champion
    feat_oracle = feat.copy()
    feat_oracle.attrs["issue_gameweek"] = 7
    for col, val in zip(ORACLE_STATE_COLUMNS, (0.8, 0.1, 0.1, 76.0, 0.9), strict=True):
        feat_oracle[col] = val
    pred_oracle_champ = champ.predict(feat_oracle, 3)
    pred_oracle_cand = cand.predict(feat_oracle, 3)
    pd.testing.assert_frame_equal(pred_oracle_cand, pred_oracle_champ, check_exact=True)
