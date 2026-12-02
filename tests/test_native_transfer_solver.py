from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pandas as pd
import pytest

from backtesting.native_transfer_solver import native_strategic_solve
from backtesting.replay_state import Lineup, Player, ReplayState, initial_state, state_hash
from backtesting.rolling_replay import get_strategic_replay_options, validate_decision_legality
from models.scoring_matrix import Position


def native_problem(season: str = "2024-25", deadline: int = 2, horizon: int = 6) -> tuple[ReplayState, pd.DataFrame]:
    positions = cast(list[Position], ["GK"] * 2 + ["D"] * 5 + ["M"] * 5 + ["F"] * 3)
    squad = tuple(Player(i, position, (i - 1) % 6 + 1, 50, 50) for i, position in enumerate(positions, 1))
    opening = initial_state(season, squad)
    state = opening if deadline == 1 else replace(opening, deadline=deadline, free_transfers=1, parent_hash=state_hash(opening))
    rows = []
    for player in [*squad, Player(16, "M", 6, 50, 50), Player(17, "D", 5, 50, 50)]:
        row = {"player_id": player.player_id, "position_id": {"GK": 1, "D": 2, "M": 3, "F": 4}[player.position],
               "club_id": player.club, "now_cost": player.market, "purchase_eligible": True}
        row.update({f"{gw}_{suffix}": (90.0 if suffix == "xMins" else (25.0 if player.player_id == 16 else 5.0))
                    for gw in range(deadline, deadline + horizon) for suffix in ("Pts", "xMins")})
        rows.append(row)
    return state, pd.DataFrame(rows)


def test_actual_six_week_transfer_solve_and_certificate() -> None:
    state, forecasts = native_problem()
    options = get_strategic_replay_options(6)
    decision, certificate = native_strategic_solve(state, 6, forecasts, options)
    validate_decision_legality(state, decision)
    assert 16 in {p.player_id for _, p in decision.transfers}
    assert len(certificate.strategic_audit["plans"]) == 6
    assert certificate.termination_status == "OPTIMAL"
    assert certificate.objective == pytest.approx(certificate.objective_bound)
    assert certificate.relative_gap == pytest.approx(0)
    assert certificate.runtime_seconds > 0
    assert certificate.solver_version.startswith("highs-")


@pytest.mark.parametrize("season,cap", [("2023-24", 2), ("2024-25", 5)])
def test_solver_uses_native_ft_cap_and_chip_reset(season: str, cap: int) -> None:
    state, forecasts = native_problem(season)
    state = replace(state, free_transfers=cap)
    options = get_strategic_replay_options(6, rules_version=season)
    options["chip_calendar"] = ((2, "wildcard"), (4, "free_hit"))
    decision, certificate = native_strategic_solve(state, 6, forecasts, options)
    assert decision.chip == "wildcard"
    plans = certificate.strategic_audit["plans"]
    assert plans[1]["free_transfers"] == (1 if season == "2023-24" else cap)
    assert all(1 <= plan["free_transfers"] <= cap for plan in plans)
    assert plans[3]["free_transfers"] == (1 if season == "2023-24" else plans[2]["free_transfers"])


def test_native_gw1_lock_and_shared_captain_chip() -> None:
    state, forecasts = native_problem(deadline=1)
    options = get_strategic_replay_options(6)
    options["chip_calendar"] = ((1, "triple_captain"),)
    decision, _ = native_strategic_solve(state, 6, forecasts, options)
    assert not decision.transfers
    assert decision.chip == "triple_captain"
    assert isinstance(decision.lineup, Lineup)
    validate_decision_legality(state, decision)


def test_native_solver_rejects_padding_and_unavailable_player() -> None:
    state, forecasts = native_problem(horizon=1)
    with pytest.raises(ValueError, match="every target"):
        native_strategic_solve(state, 6, forecasts, get_strategic_replay_options(6))
    forecasts.loc[forecasts.player_id == 16, "purchase_eligible"] = False
    decision, _ = native_strategic_solve(state, 1, forecasts, get_strategic_replay_options(1))
    assert 16 not in {p.player_id for _, p in decision.transfers}


def test_future_horizon_changes_immediate_transfer_despite_current_loss() -> None:
    state, forecasts = native_problem()
    for pid, position, club in ((18, 4, 4), (19, 3, 3)):
        row = forecasts.iloc[-1].to_dict()
        row.update(player_id=pid, position_id=position, club_id=club)
        forecasts = pd.concat([forecasts, pd.DataFrame([row])], ignore_index=True)
    for gw in range(2, 8):
        forecasts.loc[forecasts.player_id >= 16, f"{gw}_Pts"] = 0.0 if gw == 2 else 100.0
    immediate, _ = native_strategic_solve(state, 1, forecasts, get_strategic_replay_options(1))
    planned, cert = native_strategic_solve(state, 6, forecasts, get_strategic_replay_options(6))
    assert not immediate.transfers
    assert len(planned.transfers) == 2
    assert len(cert.strategic_audit["plans"]) == 6


def test_native_profit_rounding_and_unaffordable_purchase() -> None:
    state, forecasts = native_problem(horizon=1)
    changed = tuple(replace(p, purchase=43, market=50) if p.player_id == 8 else p for p in state.squad)
    state = replace(state, squad=changed, bank=0)
    forecasts.loc[forecasts.player_id.isin([9, 10, 11, 12]), "2_Pts"] = 100.0
    forecasts.loc[forecasts.player_id == 16, "now_cost"] = 47
    decision, _ = native_strategic_solve(state, 1, forecasts, get_strategic_replay_options(1))
    assert not decision.transfers
    forecasts.loc[forecasts.player_id == 16, "now_cost"] = 46
    decision, cert = native_strategic_solve(state, 1, forecasts, get_strategic_replay_options(1))
    assert [(sold, bought.player_id) for sold, bought in decision.transfers] == [(8, 16)]
    assert cert.strategic_audit["plans"][0]["bank"] == 0


@pytest.mark.parametrize(
    "case_name,opt_overrides",
    [
        ("default_ramp_35_65", {}),
        (
            "custom_floor_and_width",
            {"starter_xmins_floor": 70.0, "bench_cover_xmins": 60.0, "xmins_ramp_width": 20.0},
        ),
        ("legacy_binary_step", {"xmins_ramp_width": 0.0}),
    ],
)
def test_native_undominated_pruning_interior_ramp_parity(
    case_name: str,
    opt_overrides: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify _exact_undominated_ids preserves 0% optimality across interior [35m, 65m] xMins."""
    from backtesting import native_transfer_solver as nts

    del case_name
    state, forecasts = native_problem(horizon=2)
    extra_rows = []
    next_id = 18
    for idx, xm in enumerate((30.0, 40.0, 45.0, 50.0, 55.0, 60.0, 65.0, 90.0)):
        for pos_id in (2, 3, 4):
            row = {
                "player_id": next_id,
                "position_id": pos_id,
                "club_id": 6,
                "now_cost": 45 + (idx % 3) * 5,
                "purchase_eligible": True,
                "2_Pts": 4.0 + 0.3 * (idx % 5),
                "2_xMins": xm,
                "3_Pts": 4.2 + 0.3 * (idx % 5),
                "3_xMins": xm,
            }
            extra_rows.append(row)
            next_id += 1
    full_forecasts = pd.concat([forecasts, pd.DataFrame(extra_rows)], ignore_index=True)
    options = {**get_strategic_replay_options(2), **opt_overrides}

    _, cert_pruned = native_strategic_solve(state, 2, full_forecasts, options)
    monkeypatch.setattr(
        nts,
        "_exact_undominated_ids",
        lambda _s, players, *_a, **_k: sorted(players),
    )
    _, cert_unpruned = native_strategic_solve(state, 2, full_forecasts, options)
    assert cert_pruned.objective == pytest.approx(cert_unpruned.objective, abs=1e-6)


def test_native_and_live_solver_interior_ramp_objective_parity(tmp_path: Path) -> None:
    """Native replay MILP and live solver MILP match on interior xMins ramp penalties and soft cover."""
    from commands.solve import build_my_data_from_parent_state
    from dashboard.planner import Planner
    from dashboard.planner_service import PlannerPaths, solver_options
    from solver.scenarios import ARM_STRATEGIC, apply_scenario_arm
    from solver.solver import prep_data, solve_multi_period_fpl

    state, forecasts = native_problem(season="2025-26", deadline=2, horizon=1)
    # Set interior xMins: DEFs 3..7 (5 players) -> 50m; MIDs 8..12 -> 60m; GK 1..2 & FWDs 13..15 -> 90m.
    # Make DEFs 5..7 & MIDs 8..12 high xP=20.0, others low xP=2.0 so XI is forced cleanly.
    for pid in range(1, 18):
        pts = 20.0 if 5 <= pid <= 12 or pid == 1 else 2.0
        if pid in (5, 6, 7):
            xm = 50.0
        elif 8 <= pid <= 12:
            xm = 60.0
        else:
            xm = 90.0
        forecasts.loc[forecasts.player_id == pid, "2_Pts"] = pts
        forecasts.loc[forecasts.player_id == pid, "2_xMins"] = xm
    forecasts.loc[forecasts.player_id >= 16, "2_Pts"] = 1.0

    # Native solve (1 GW, no transfers needed since unowned <= 1.0)
    nat_opts = {**get_strategic_replay_options(1, rules_version="2025-26"), "weekly_hit_limit": 0}
    nat_dec, nat_cert = native_strategic_solve(state, 1, forecasts, nat_opts)

    # Equivalent live solve at GW2
    pos_map = {1: "G", 2: "D", 3: "M", 4: "F"}
    dataset = {
        "players": [
            {
                "id": int(r["player_id"]),
                "name": f"P{int(r['player_id'])}",
                "pos_id": int(r["position_id"]),
                "pos": pos_map[int(r["position_id"])],
                "team_id": int(r["club_id"]),
                "price": float(r["now_cost"]) / 10.0,
                "selling_price": float(r["now_cost"]) / 10.0,
                "projections": {"gw2": {"total_xp": float(r["2_Pts"]), "xmins": float(r["2_xMins"]), "p_appear": 1.0}},
            }
            for r in forecasts.to_dict(orient="records")
        ],
        "meta": {"owned_squad_ids": list(range(1, 16)), "itb": 0.0, "free_transfers": 1, "transfer_plan_start": 2},
    }
    planner = Planner(dataset)
    planner.change_horizon(2, 2)
    processed = tmp_path / "processed"
    processed.mkdir()
    pd.DataFrame(
        [{"id": p["id"], "position_id": p["pos_id"], "now_cost": int(round(p["price"] * 10))} for p in dataset["players"]]
    ).to_parquet(processed / "players.parquet")
    paths = PlannerPaths(tmp_path / "dataset.json", processed, tmp_path / "storage")
    live_opts = solver_options(planner, paths)
    proj_csv = tmp_path / "live_proj.csv"
    pd.DataFrame(
        [
            {
                "ID": p["id"],
                "Name": p["name"],
                "Pos": p["pos"],
                "Price": p["price"],
                "Team": f"Club{p['team_id']}",
                "2_Pts": p["projections"]["gw2"]["total_xp"],
                "2_xMins": p["projections"]["gw2"]["xmins"],
            }
            for p in dataset["players"]
        ]
    ).to_csv(proj_csv, index=False)
    live_opts.update(
        fpl_bootstrap={
            "elements": [
                {"id": p["id"], "web_name": p["name"], "team": p["team_id"], "element_type": p["pos_id"], "now_cost": 50}
                for p in dataset["players"]
            ],
            "teams": [{"id": c, "name": f"Club{c}", "short_name": f"C{c}"} for c in range(1, 7)],
            "events": [{"id": 2, "is_next": True, "finished": False}],
            "element_types": [
                {"id": pos, "singular_name_short": label, "squad_min_play": lo, "squad_max_play": hi, "squad_select": cnt}
                for pos, label, lo, hi, cnt in [(1, "GKP", 1, 1, 2), (2, "DEF", 3, 5, 5), (3, "MID", 2, 5, 5), (4, "FWD", 1, 3, 3)]
            ],
        },
        fpl_fixtures=[],
        projections_path=str(proj_csv),
        override_next_gw=2,
        xmin_lb=0,
        keep_top_ev_percent=100,
        secs=5,
        verbose=False,
    )
    live_opts = apply_scenario_arm(live_opts, ARM_STRATEGIC, horizon=1)
    my_data = build_my_data_from_parent_state(live_opts["parent_state"], processed)
    live_sol = solve_multi_period_fpl(prep_data(my_data, live_opts), live_opts)[0]

    assert not nat_dec.transfers
    # Both agree on exact ramped penalty: 3*(5.0) + 5*(5/3) = 23.3333 pts and 0 bench cover slack
    assert live_sol["strategic_audit"]["total_slack_penalty"] == pytest.approx(15.0 + 25.0 / 3.0, abs=1e-2)
    # Native objective = total_xp (plus bench weights + spare FT delta - penalty), verify penalty offset vs ramp_width=0.0 matches live
    nat_bin_opts = {**nat_opts, "xmins_ramp_width": 0.0}
    _, nat_bin_cert = native_strategic_solve(state, 1, forecasts, nat_bin_opts)
    live_bin_opts = apply_scenario_arm(live_opts, ARM_STRATEGIC, horizon=1, strategic_options={"xmins_ramp_width": 0.0})
    live_bin_sol = solve_multi_period_fpl(prep_data(my_data, live_bin_opts), live_bin_opts)[0]
    assert (nat_cert.objective - nat_bin_cert.objective) == pytest.approx(
        live_sol["score"] - live_bin_sol["score"], abs=1e-4
    )


def test_replay_solver_identity_tracks_xmins_risk_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import inspect
    from backtesting.rolling_replay import replay_solver_identity
    from solver import xmins_risk

    fake_risk = tmp_path / "xmins_risk.py"
    fake_risk.write_bytes(Path(inspect.getfile(xmins_risk)).read_bytes())
    orig_getfile = inspect.getfile
    monkeypatch.setattr(
        inspect,
        "getfile",
        lambda obj: str(fake_risk) if obj is xmins_risk else orig_getfile(obj),
    )
    id_before = replay_solver_identity(native_strategic_solve)
    fake_risk.write_text("# modified risk ramp\n", encoding="utf-8")
    assert replay_solver_identity(native_strategic_solve) != id_before
