"""TDD seam tests for E2 Complementary Bundle prototypes (E1 Layer 1 pure-history minutes)."""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

from backtesting.walkforward import LEDGER_COMPONENTS
from models.def_xg_shrink_challenger import DefXgShrinkChallengerModel
from models.participation_state_hybrid import ORACLE_STATE_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
BUNDLE_PROTOTYPE_PATH = ROOT / "docs/research/candidate-ideation/prototypes/e1_minutes_bundle/prototypes.py"
E1_PROTOTYPE_PATH = ROOT / "docs/research/candidate-ideation/prototypes/e1_layer1_minutes/prototypes.py"

EXPECTED_VARIANTS = (
    "e1_bundle_all3",
    "e1_bundle_no_gkp",
    "e1_bundle_no_xmins",
    "e1_bundle_no_hdecay",
)


def _load_module(path: Path, mod_name: str) -> ModuleType:
    assert path.is_file(), f"Missing prototype module: {path}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _synthetic_history() -> pd.DataFrame:
    """Create 6 GWs of causal match history with starts, early exits, and club GKPs."""
    rows: list[dict[str, object]] = []
    for gw in range(1, 7):
        fid = gw
        # GKP 1 (#1 started GW1..5, missed GW6; GW4 was early exit 20m to test xmins_robust + m1_gkp composition)
        gkp1_mins = 0 if gw == 6 else (20 if gw == 4 else 90)
        gkp1_starts = 0 if gw == 6 else 1
        rows.append({"player_id": 1, "fixture_id": fid, "gameweek_id": gw, "was_home": True, "opponent_club_id": 2, "minutes": gkp1_mins, "starts": gkp1_starts, "expected_goals": 0.0, "goals_scored": 0})
        rows.append({"player_id": 2, "fixture_id": fid, "gameweek_id": gw, "was_home": True, "opponent_club_id": 2, "minutes": 90 if gw == 6 else 0, "starts": 1 if gw == 6 else 0, "expected_goals": 0.0, "goals_scored": 0})
        rows.append({"player_id": 3, "fixture_id": fid, "gameweek_id": gw, "was_home": True, "opponent_club_id": 2, "minutes": 0, "starts": 0, "expected_goals": 0.0, "goals_scored": 0})
        # Outfield early-exit player 10 (5 normal ~85m + 1 early exit 12m in GW5)
        rows.append({"player_id": 10, "fixture_id": fid, "gameweek_id": gw, "was_home": True, "opponent_club_id": 2, "minutes": 12 if gw == 5 else 85, "starts": 1, "expected_goals": 0.3, "goals_scored": 0})
        # Outfield steady starter 11
        rows.append({"player_id": 11, "fixture_id": fid, "gameweek_id": gw, "was_home": True, "opponent_club_id": 2, "minutes": 88, "starts": 1, "expected_goals": 0.2, "goals_scored": 0})
        # Rotation MID 12
        rows.append({"player_id": 12, "fixture_id": fid, "gameweek_id": gw, "was_home": True, "opponent_club_id": 2, "minutes": 20 if gw % 2 else 75, "starts": 0 if gw % 2 else 1, "expected_goals": 0.1, "goals_scored": 0})
        # Club 2 filler for learned_start_probabilities
        for p in range(20, 200):
            rows.append({"player_id": p, "fixture_id": fid, "gameweek_id": gw, "was_home": False, "opponent_club_id": 1, "minutes": 80 if p < 31 else 0, "starts": 1 if p < 31 else 0, "expected_goals": 0.05, "goals_scored": 0})
    return pd.DataFrame(rows)


def _synthetic_features(target_gw: int = 7, horizon: int = 3) -> pd.DataFrame:
    players: list[tuple[int, int, int, int, float, float, float, float, float, float]] = [
        (1, 1, 1, 50, 30.0, 0.25, 0.70, 0.05, 76.0, 0.85),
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
                "status": "d",
                "chance_of_playing": 50.0,
                "news": "Knock - 50%",
            })
    df = pd.DataFrame(rows)
    df.attrs["issue_gameweek"] = target_gw
    return df


def test_single_flag_equivalence_with_e1_prototypes_and_champion() -> None:
    bundle_mod = _load_module(BUNDLE_PROTOTYPE_PATH, "e1_minutes_bundle_prototypes")
    e1_mod = _load_module(E1_PROTOTYPE_PATH, "e1_layer1_minutes_prototypes")
    hist = _synthetic_history()
    feat = _synthetic_features(target_gw=7, horizon=3)

    base_cls = bundle_mod._MinutesComplementaryBundleModel

    class _AllOff(base_cls):
        variant_name = "all_off"

    class _OnlyHdecay(base_cls):
        variant_name = "only_hdecay"
        enable_hdecay = True

    class _OnlyXmins(base_cls):
        variant_name = "only_xmins"
        enable_xmins_robust = True

    class _OnlyGkp(base_cls):
        variant_name = "only_gkp"
        enable_m1_gkp_soft = True

    pairs = [
        (_AllOff(), DefXgShrinkChallengerModel()),
        (_OnlyHdecay(), e1_mod.PROTOTYPES["hdecay_070"]()),
        (_OnlyXmins(), e1_mod.PROTOTYPES["xmins_robust_med"]()),
        (_OnlyGkp(), e1_mod.PROTOTYPES["m1_gkp_soft_w50"]()),
    ]
    for bundle_model, ref_model in pairs:
        bundle_model.fit(hist)
        ref_model.fit(hist)
        pred_b = bundle_model.predict(feat, 3)
        pred_r = ref_model.predict(feat, 3)
        pd.testing.assert_frame_equal(pred_b, pred_r, check_exact=True)


def test_cross_lever_composition_propagates_hdecay_and_xmins_into_gkp() -> None:
    bundle_mod = _load_module(BUNDLE_PROTOTYPE_PATH, "e1_minutes_bundle_prototypes")
    hist = _synthetic_history()
    feat = _synthetic_features(target_gw=7, horizon=3)

    all3 = bundle_mod.PROTOTYPES["e1_bundle_all3"]()
    no_hdecay = bundle_mod.PROTOTYPES["e1_bundle_no_hdecay"]()
    no_xmins = bundle_mod.PROTOTYPES["e1_bundle_no_xmins"]()
    for model in (all3, no_hdecay, no_xmins):
        model.fit(hist)

    pred_all3 = all3.predict(feat, 3)
    pred_no_hdecay = no_hdecay.predict(feat, 3)
    pred_no_xmins = no_xmins.predict(feat, 3)

    # At horizon > 0 (GW8/9), hdecay=0.70 must change GKP projections (GKP 1 missed GW6 -> uses native_mins with hdecay)
    gkp_h1_all3 = pred_all3[(pred_all3["player_id"] == 1) & (pred_all3["gameweek_id"] == 8)]["projected_minutes"].to_numpy()
    gkp_h1_noh = pred_no_hdecay[(pred_no_hdecay["player_id"] == 1) & (pred_no_hdecay["gameweek_id"] == 8)]["projected_minutes"].to_numpy()
    assert not np.allclose(gkp_h1_all3, gkp_h1_noh, atol=1e-6)

    # xmins_robust_med removes GKP 1's GW4 20m early exit -> GKP 1 native_mins & projected_minutes differ vs no_xmins
    gkp_all3 = pred_all3[pred_all3["player_id"] == 1]["projected_minutes"].to_numpy()
    gkp_nox = pred_no_xmins[pred_no_xmins["player_id"] == 1]["projected_minutes"].to_numpy()
    assert not np.allclose(gkp_all3, gkp_nox, atol=1e-6)


@pytest.mark.parametrize("variant", EXPECTED_VARIANTS)
def test_bundle_variants_oracle_parity_reconcile_and_reviewed_grid(variant: str) -> None:
    bundle_mod = _load_module(BUNDLE_PROTOTYPE_PATH, "e1_minutes_bundle_prototypes")
    assert set(EXPECTED_VARIANTS) <= set(bundle_mod.PROTOTYPES)
    cls = bundle_mod.PROTOTYPES[variant]

    hist = _synthetic_history()
    feat = _synthetic_features(target_gw=7, horizon=3)

    champ = DefXgShrinkChallengerModel()
    champ.fit(hist)
    champ_pred = champ.predict(feat, 3)

    cand = cls()
    assert cand.name == variant
    cand.fit(hist)
    pred = cand.predict(feat, 3)

    assert pred["projected_minutes"].between(0.0, 90.0).all()
    assert np.allclose(pred[list(LEDGER_COMPONENTS)].sum(axis=1), pred["projected_points"], atol=1e-4, rtol=0)
    assert not np.allclose(pred["projected_minutes"], champ_pred["projected_minutes"], atol=1e-5)

    # Exact Oracle Participation State parity
    feat_oracle = feat.copy()
    feat_oracle.attrs["issue_gameweek"] = 7
    for col, val in zip(ORACLE_STATE_COLUMNS, (0.8, 0.1, 0.1, 76.0, 0.9), strict=True):
        feat_oracle[col] = val
    pd.testing.assert_frame_equal(cand.predict(feat_oracle, 3), champ.predict(feat_oracle, 3), check_exact=True)


def test_reviewed_grid_loads_bundle_prototypes_cleanly() -> None:
    ideation_dir = str(ROOT / "docs/research/candidate-ideation")
    added = False
    if ideation_dir not in sys.path:
        sys.path.insert(0, ideation_dir)
        added = True
    try:
        from run_s1_replay import reviewed_grid

        digest = hashlib.sha256(BUNDLE_PROTOTYPE_PATH.read_bytes()).hexdigest()
        grid = reviewed_grid(BUNDLE_PROTOTYPE_PATH, digest)
        assert set(grid) == set(EXPECTED_VARIANTS)
        for name, constructor in grid.items():
            assert constructor().name == name
    finally:
        if added:
            sys.path.remove(ideation_dir)
