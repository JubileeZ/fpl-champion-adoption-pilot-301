"""TDD tests for #283 causal scoring-rate screens (MID assists & premium-FWD goals)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

_RUNNER_PATH: Path = Path(__file__).resolve().parents[1] / "docs/research/champion-component-gap/scoring_rate_screens_283.py"


def _load_runner() -> ModuleType:
    spec = importlib.util.spec_from_file_location("scoring_rate_screens_283", _RUNNER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_MOD = _load_runner()
assign_deciles = _MOD.assign_deciles
compute_fwd_goals_lofo = _MOD.compute_fwd_goals_lofo
compute_fwd_goals_tail_sgw_dgw = _MOD.compute_fwd_goals_tail_sgw_dgw
compute_mid_assists_calibration = _MOD.compute_mid_assists_calibration
evaluate_mid_gap_predictability = _MOD.evaluate_mid_gap_predictability
join_causal_forecasts_with_actuals = _MOD.join_causal_forecasts_with_actuals


def _sample_fixture_panel() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build synthetic causal forecast rows and post-fixture actuals (MID + FWD)."""
    rows: list[dict[str, object]] = []
    perf_rows: list[dict[str, object]] = []
    # Create 10 MID players across GW1..8, 1 fixture per GW, plus 1 DGW player in GW6
    for gw in range(1, 9):
        for idx in range(10):
            pid = 100 + idx
            fid = gw * 100 + idx
            xp_a = 0.09 + 0.06 * idx
            rows.append({
                "player_id": pid,
                "player_name": f"MID_{idx}",
                "position_id": 3,
                "club_id": 1 + (idx % 4),
                "opponent_id": 10 + (idx % 4),
                "is_home": bool(idx % 2),
                "fixture_id": fid,
                "gameweek_id": gw,
                "now_cost": 45 if idx < 3 else (65 if idx < 7 else 85),
                "projected_minutes": 75.0 + idx,
                "per90_xg": 0.15,
                "per90_xa": 0.08 + 0.05 * idx,
                "attack_multiplier": 1.05,
                "xp_goals": 0.4,
                "xp_assists": xp_a * 3.0,
            })
            perf_rows.append({
                "player_id": pid,
                "fixture_id": fid,
                "gameweek_id": gw,
                "opponent_club_id": 10 + (idx % 4),
                "was_home": bool(idx % 2),
                "minutes": 0 if (gw == 4 and idx == 0) else 80,
                "goals_scored": 0,
                "assists": 1 if idx >= 8 and gw % 2 == 0 else (1 if idx == 5 and gw == 7 else 0),
                "expected_goals": 0.15,
                "expected_assists": 0.07 + 0.045 * idx,
                "creativity": 18.0 + 4.0 * idx,
            })
    # Add 5 >7.5m FWDs across GW1..8, plus 1 <7.5m FWD, plus a DGW in GW7
    for gw in range(1, 9):
        for idx in range(6):
            pid = 200 + idx
            fids = [gw * 1000 + idx]
            if gw == 7 and idx == 0:
                fids.append(gw * 1000 + 50 + idx)
            for fid in fids:
                # Overpredict strongly on pid=200 (0 actual goals) vs negative bias (-0.10) elsewhere
                fg = 0.85 if idx == 0 else 0.35 + 0.02 * idx
                rows.append({
                    "player_id": pid,
                    "player_name": f"FWD_{idx}",
                    "position_id": 4,
                    "club_id": 5 + idx,
                    "opponent_id": 15 + idx,
                    "is_home": True,
                    "fixture_id": fid,
                    "gameweek_id": gw,
                    "now_cost": 65 if idx == 5 else 80 + idx * 5,
                    "projected_minutes": 85.0,
                    "per90_xg": fg,
                    "per90_xa": 0.05,
                    "attack_multiplier": 1.0,
                    "xp_goals": fg * 4.0,
                    "xp_assists": 0.15,
                })
                perf_rows.append({
                    "player_id": pid,
                    "fixture_id": fid,
                    "gameweek_id": gw,
                    "opponent_club_id": 15 + idx,
                    "was_home": True,
                    "minutes": 85,
                    "goals_scored": 0 if idx == 0 else (1 if gw % 2 == 0 else 0),
                    "assists": 0,
                    "expected_goals": 0.55 if idx == 0 else 0.45,
                    "expected_assists": 0.05,
                    "creativity": 10.0,
                })
    return pd.DataFrame(rows), pd.DataFrame(perf_rows)


def test_join_causal_forecasts_integrity_and_price_band() -> None:
    pred_df, perf_df = _sample_fixture_panel()
    joined, stats = join_causal_forecasts_with_actuals(pred_df, perf_df)
    assert not joined.duplicated(["player_id", "fixture_id", "gameweek_id"]).any()
    assert stats["unmatched_played_rows"] == 0
    # FWD 200 in GW7 has 2 fixtures -> DGW; in GW1 has 1 -> SGW
    fwd200_gw7 = joined[(joined["player_id"] == 200) & (joined["gameweek_id"] == 7)]
    fwd200_gw1 = joined[(joined["player_id"] == 200) & (joined["gameweek_id"] == 1)]
    assert (fwd200_gw7["gw_schedule_type"] == "DGW").all()
    assert (fwd200_gw1["gw_schedule_type"] == "SGW").all()
    assert set(joined[joined["position_id"] == 4]["price_tier"].unique()) == {"5.1-7.5", ">7.5"}
    # Check DNPs zero-filled when missing from perf
    extra = pred_df.iloc[[0]].copy()
    extra["player_id"] = 999
    extra["fixture_id"] = 99999
    joined2, _ = join_causal_forecasts_with_actuals(pd.concat([pred_df, extra], ignore_index=True), perf_df)
    row999 = joined2[joined2["player_id"] == 999].iloc[0]
    assert row999["actual_minutes"] == 0.0
    assert row999["actual_assists"] == 0.0


def test_mid_assists_calibration_exact_identities() -> None:
    pred_df, perf_df = _sample_fixture_panel()
    joined, _ = join_causal_forecasts_with_actuals(pred_df, perf_df)
    cal = compute_mid_assists_calibration(joined)
    all_slice = cal[
        (cal["pool"] == "all_mid_fixtures") & (cal["price_tier"] == "all") & (cal["forecast_decile"] == "all")
    ].iloc[0]
    mids = joined[joined["position_id"] == 3]
    assert int(all_slice["n_fixtures"]) == len(mids)
    assert all_slice["bias_vs_xa"] == pytest.approx(float((mids["forecast_assists"] - mids["actual_xa"]).mean()))
    assert all_slice["bias_vs_actual"] == pytest.approx(float((mids["forecast_assists"] - mids["actual_assists"]).mean()))
    assert all_slice["actual_minus_xa"] == pytest.approx(float((mids["actual_assists"] - mids["actual_xa"]).mean()))
    deciles = assign_deciles(mids["forecast_assists"])
    assert set(deciles.unique()) == set(range(1, 11))


def test_mid_gap_predictability_is_strictly_causal() -> None:
    pred_df, perf_df = _sample_fixture_panel()
    joined, _ = join_causal_forecasts_with_actuals(pred_df, perf_df)
    out_a = evaluate_mid_gap_predictability(joined, eval_start_gw=5, min_train_rows=10, min_train_gws=2)

    # Mutate GW >= 6 outcomes wildly; GW5 predictions inside GW5..5 slice must remain bit-identical
    mutated_perf = perf_df.copy()
    mutated_perf.loc[mutated_perf["gameweek_id"] >= 6, "assists"] = 9.0
    mutated_perf.loc[mutated_perf["gameweek_id"] >= 6, "expected_assists"] = 0.01
    joined_b, _ = join_causal_forecasts_with_actuals(pred_df, mutated_perf)
    out_b = evaluate_mid_gap_predictability(joined_b, eval_start_gw=5, eval_end_gw=5, min_train_rows=10, min_train_gws=2)
    out_a_gw5 = evaluate_mid_gap_predictability(joined, eval_start_gw=5, eval_end_gw=5, min_train_rows=10, min_train_gws=2)

    for col in ("mean_pred", "mse_vs_actual", "mae_vs_actual"):
        np.testing.assert_allclose(out_a_gw5[col].to_numpy(float), out_b[col].to_numpy(float), atol=1e-12)
    assert {"champion_xa_glm", "mid_pooled_ratio", "mid_pooled_additive", "player_shrunk_gap_k900", "causal_ridge_gap_proxy", "causal_poisson_official_assists"} <= set(out_a["method"])


def test_fwd_goals_sgw_dgw_and_lofo_detects_single_player_driver() -> None:
    pred_df, perf_df = _sample_fixture_panel()
    joined, _ = join_causal_forecasts_with_actuals(pred_df, perf_df)
    tail_df = compute_fwd_goals_tail_sgw_dgw(joined)
    sgw_top10 = tail_df[
        (tail_df["band"] == ">7.5")
        & (tail_df["pool"] == "all_fixtures")
        & (tail_df["slice_scope"] == "top_10pct")
        & (tail_df["schedule_type"] == "SGW")
    ].iloc[0]
    dgw_full = tail_df[
        (tail_df["band"] == ">7.5")
        & (tail_df["pool"] == "all_fixtures")
        & (tail_df["slice_scope"] == "full_band")
        & (tail_df["schedule_type"] == "DGW")
    ].iloc[0]
    assert int(sgw_top10["n_fixtures"]) > 0
    assert int(dgw_full["n_fixtures"]) == 2

    lofo_df = compute_fwd_goals_lofo(joined)
    full_band_lofo = lofo_df[
        (lofo_df["pool"] == "all_fixtures") & (lofo_df["slice_scope"] == "full_band") & (lofo_df["dropped_player_id"].notna())
    ]
    row_drop_200 = full_band_lofo[full_band_lofo["dropped_player_id"] == 200].iloc[0]
    row_drop_201 = full_band_lofo[full_band_lofo["dropped_player_id"] == 201].iloc[0]
    # Dropping overpredicted FWD_0 (pid=200) turns remaining bias <= 0 (persists=False)
    assert bool(row_drop_200["overprediction_persists"]) is False
    assert bool(row_drop_201["overprediction_persists"]) is True
