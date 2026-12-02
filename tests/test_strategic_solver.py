import pandas as pd
import pytest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from commands.solve import build_my_data_from_parent_state, main
from dashboard.planner import Planner
from dashboard.planner_service import PlannerPaths, solver_options
from solver.scenarios import (
    ARM_STRATEGIC,
    DEFAULT_STRATEGIC_OPTIONS,
    apply_scenario_arm,
)
from solver.solver import prep_data, solve_multi_period_fpl
from solver.transfer_plan import format_strategic_audit_lines, serialize_transfer_plan
from test_streamlit_planner import dataset


def test_format_strategic_audit_lines_clean_and_slacked() -> None:
    # 1. Clean audit (no slacks, passes all constraints)
    clean_audit = {
        "enabled": True,
        "parameters": {
            "hit_friction": 1.8,
            "effective_hit_cost": 5.8,
            "starter_xmins_floor": 65.0,
            "starter_xmins_penalty": 10.0,
            "bench_cover_min": 12,
            "bench_cover_xmins": 65.0,
            "bench_cover_penalty": 1.5,
            "def_stack_cap": 2,
            "def_stack_penalty": 1.2,
            "gk_transfer_friction": 1.5,
        },
        "total_hits": 0,
        "total_slack_penalty": 0.0,
        "sub_floor_starters": [],
        "bench_cover_shortfalls": [],
        "def_stack_breaches": [],
        "gk_transfers_penalized": [],
    }
    lines = format_strategic_audit_lines(clean_audit)
    assert any("STRATEGIC VARIANCE AUDIT" in line for line in lines)
    assert any("Starter xMins Floor: Passed" in line for line in lines)
    assert any("Net Strategic Variance Slack Penalties: 0.00 pts" in line for line in lines)

    # 2. Slacked audit (slacks incurred)
    slacked_audit = {
        "enabled": True,
        "parameters": {
            "hit_friction": 1.8,
            "effective_hit_cost": 5.8,
            "starter_xmins_floor": 65.0,
            "starter_xmins_penalty": 10.0,
            "bench_cover_min": 12,
            "bench_cover_xmins": 65.0,
            "bench_cover_penalty": 1.5,
            "def_stack_cap": 2,
            "def_stack_penalty": 1.2,
            "gk_transfer_friction": 1.5,
        },
        "total_hits": 1,
        "total_slack_penalty": 12.7,
        "sub_floor_starters": [{"gw": 6, "name": "Player 7", "xmins": 45.0}],
        "bench_cover_shortfalls": [{"gw": 6, "nailed_count": 11, "target": 12}],
        "def_stack_breaches": [{"gw": 6, "club": "Club 1", "count": 3, "cap": 2}],
        "gk_transfers_penalized": [{"gw": 6, "name": "GK 1"}],
    }
    slacked_lines = format_strategic_audit_lines(slacked_audit)
    joined = "\n".join(slacked_lines)
    assert "Net Strategic Variance Slack Penalties: 12.70 pts" in joined
    assert "GW6 Player 7 (45m)" in joined
    assert "GW6 (11/12)" in joined
    assert "GW6 Club 1 (3>2)" in joined
    assert "GW6 GK 1" in joined

    # 3. Ramped audit preserves legacy substrings while surfacing ramped penalty, effective_cover, and ramp window
    ramped_clean = {
        **clean_audit,
        "parameters": {**clean_audit["parameters"], "xmins_ramp_width": 30.0},
    }
    ramped_clean_joined = "\n".join(format_strategic_audit_lines(ramped_clean))
    assert "Starter xMins Floor: Passed" in ramped_clean_joined
    assert "[35m, 65m]" in ramped_clean_joined

    ramped_slacked = {
        **slacked_audit,
        "parameters": {**slacked_audit["parameters"], "xmins_ramp_width": 30.0},
        "sub_floor_starters": [{"gw": 6, "name": "Player 7", "xmins": 50.0, "penalty": 5.0}],
        "bench_cover_shortfalls": [{"gw": 6, "nailed_count": 10, "effective_cover": 11.33, "target": 12}],
    }
    ramped_slacked_joined = "\n".join(format_strategic_audit_lines(ramped_slacked))
    assert "GW6 Player 7 (50m, -5.00 pts)" in ramped_slacked_joined
    assert "GW6 (10/12, eff 11.33/12)" in ramped_slacked_joined


def test_real_milp_strategic_audit_generated(tmp_path: Path) -> None:
    data = dataset()
    planner = Planner(data)
    planner.change_horizon(6, 6)
    processed = tmp_path / "processed"
    processed.mkdir()
    players = [{"id": row["id"], "position_id": row["pos_id"], "now_cost": 50} for row in data["players"]]
    pd.DataFrame(players).to_parquet(processed / "players.parquet")
    paths = PlannerPaths(tmp_path / "dataset.json", processed, tmp_path / "storage")
    options = solver_options(planner, paths)

    projection_path = tmp_path / "projections.csv"
    pd.DataFrame([
        {
            "ID": row["id"],
            "Name": row["name"],
            "Pos": row["pos"],
            "Price": row["price"],
            "Team": f"Club{row['team_id']}",
            "6_Pts": row["projections"]["gw6"]["total_xp"],
            "6_xMins": 90.0,
        }
        for row in data["players"]
    ]).to_csv(projection_path, index=False)

    bootstrap: dict[str, Any] = {
        "elements": [
            {
                "id": row["id"],
                "web_name": row["name"],
                "team": row["team_id"],
                "element_type": row["pos_id"],
                "now_cost": 50,
            }
            for row in data["players"]
        ],
        "teams": [{"id": club, "name": f"Club{club}", "short_name": f"C{club}"} for club in range(5)],
        "events": [{"id": 6, "is_next": True, "finished": False}],
        "element_types": [
            {"id": pos, "singular_name_short": label, "squad_min_play": low, "squad_max_play": high, "squad_select": count}
            for pos, label, low, high, count in [(1, "GKP", 1, 1, 2), (2, "DEF", 3, 5, 5), (3, "MID", 2, 5, 5), (4, "FWD", 1, 3, 3)]
        ],
    }
    options.update(
        fpl_bootstrap=bootstrap,
        fpl_fixtures=[],
        projections_path=str(projection_path),
        override_next_gw=6,
        xmin_lb=0,
        keep_top_ev_percent=100,
        secs=5,
        verbose=False,
    )
    # Apply strategic arm
    options = apply_scenario_arm(options, ARM_STRATEGIC)

    my_data = build_my_data_from_parent_state(options["parent_state"], processed)
    prepared = prep_data(my_data, options)
    solution = solve_multi_period_fpl(prepared, options)[0]

    assert "strategic_audit" in solution
    audit = solution["strategic_audit"]
    assert audit["enabled"] is True
    assert audit["parameters"]["starter_xmins_floor"] == 65.0
    assert audit["parameters"]["def_stack_cap"] == 2
    assert isinstance(audit["total_slack_penalty"], float)

    # Test serialization retains strategic_audit
    plan = serialize_transfer_plan(solution, champion="test_model", horizon=1, next_gw=6, decay_base=0.85)
    assert "strategic_audit" in plan["meta"]
    assert plan["meta"]["strategic_audit"] == audit


def test_solve_cli_arm_flags(capsys: pytest.CaptureFixture[str]) -> None:
    plan = {
        "meta": {"solver_objective": 12.0, "strategic_audit": {"total_slack_penalty": 0.0, "slacks": {}}},
        "summary": "CLI Plan",
    }
    # 1. Default arm is strategic (scales by default horizon H=10)
    with patch("commands.solve.load_settings", return_value={"datasource": "linear_baseline", "horizon": 5}), \
         patch("commands.solve.execute_transfer_plan", return_value=plan) as mock_exec, \
         patch("sys.argv", ["commands.solve", "--target_gw", "6"]):
        main()
        opts = mock_exec.call_args.args[0]
        assert opts["strategic_mode"] is True
        assert opts["weekly_hit_limit"] == 1
        assert opts["strategic_options"]["starter_xmins_floor"] == 65.0
        assert opts["strategic_options"]["def_stack_cap"] == 2
        assert opts["horizon_scale"] == pytest.approx(1.4437, rel=1e-3)
        assert "2" in opts["ft_value_list"]

    # 1b. At H=5, scale is 1.0 and options equal DEFAULT_STRATEGIC_OPTIONS
    with patch("commands.solve.load_settings", return_value={"datasource": "linear_baseline", "horizon": 5}), \
         patch("commands.solve.execute_transfer_plan", return_value=plan) as mock_exec, \
         patch("sys.argv", ["commands.solve", "--target_gw", "6", "--horizon", "5"]):
        main()
        opts = mock_exec.call_args.args[0]
        assert opts["strategic_mode"] is True
        assert opts["weekly_hit_limit"] == 1
        assert opts["strategic_options"] == DEFAULT_STRATEGIC_OPTIONS

    # 2. Explicit arm unconstrained
    with patch("commands.solve.load_settings", return_value={"datasource": "linear_baseline", "horizon": 5}), \
         patch("commands.solve.execute_transfer_plan", return_value=plan) as mock_exec, \
         patch("sys.argv", ["commands.solve", "--arm", "unconstrained", "--target_gw", "6"]):
        main()
        opts = mock_exec.call_args.args[0]
        assert opts["strategic_mode"] is False
        assert opts["weekly_hit_limit"] == 1
        assert opts.get("strategic_options") is None

    # 3. Custom strategic parameter flags (both canonical and --strategic-* aliases, plus --arm no-hit)
    with patch("commands.solve.load_settings", return_value={"datasource": "linear_baseline", "horizon": 5}), \
         patch("commands.solve.execute_transfer_plan", return_value=plan) as mock_exec, \
         patch(
             "sys.argv",
             [
                 "commands.solve",
                 "--hit-friction", "3.5",
                 "--def-stack-cap", "1",
                 "--bench-cover-penalty", "2.0",
                 "--def-stack-penalty", "1.8",
                 "--xmins-ramp-width", "0.0",
                 "--horizon", "5",
                 "--target_gw", "6",
             ],
         ):
        main()
        opts = mock_exec.call_args.args[0]
        assert opts["strategic_mode"] is True
        assert opts["strategic_options"]["hit_friction"] == 3.5
        assert opts["strategic_options"]["def_stack_cap"] == 1
        assert opts["strategic_options"]["bench_cover_penalty"] == 2.0
        assert opts["strategic_options"]["def_stack_penalty"] == 1.8
        assert opts["strategic_options"]["xmins_ramp_width"] == 0.0

    with patch("commands.solve.load_settings", return_value={"datasource": "linear_baseline", "horizon": 5}), \
         patch("commands.solve.execute_transfer_plan", return_value=plan) as mock_exec, \
         patch(
             "sys.argv",
             [
                 "commands.solve",
                 "--strategic-xmins-ramp-width", "15.0",
                 "--horizon", "5",
                 "--target_gw", "6",
             ],
         ):
        main()
        opts = mock_exec.call_args.args[0]
        assert opts["strategic_options"]["xmins_ramp_width"] == 15.0

    with patch("commands.solve.load_settings", return_value={"datasource": "linear_baseline", "horizon": 5}), \
         patch("commands.solve.execute_transfer_plan", return_value=plan) as mock_exec, \
         patch("sys.argv", ["commands.solve", "--arm", "no-hit", "--target_gw", "6"]):
        main()
        opts = mock_exec.call_args.args[0]
        assert opts["strategic_mode"] is False
        assert opts["weekly_hit_limit"] == 0

    # 4. --scenarios --spare-ft-hold-weight 0.0 forwards spare_ft_hold_weight inside strategic_options
    scenarios_payload = {
        "scenarios": [
            {
                "name": "Strategic",
                "rank": 1,
                "horizon_egs": 100.0,
                "plan": {"meta": {"solver_objective": 10.0}, "weeks": [], "summary": "S"},
            }
        ]
    }
    with patch("commands.solve.load_settings", return_value={"datasource": "linear_baseline", "horizon": 10}), \
         patch("commands.transfer_plan_scenarios.execute_transfer_plan_scenarios", return_value=scenarios_payload) as mock_scen, \
         patch("sys.argv", ["commands.solve", "--scenarios", "--spare-ft-hold-weight", "0.0", "--target_gw", "6"]):
        main()
        scen_strat = mock_scen.call_args.kwargs["strategic_options"]
        assert scen_strat["spare_ft_hold_weight"] == 0.0


def test_milp_rules_1_to_5_and_waivers(tmp_path: Path) -> None:
    data = dataset()
    # Add an unowned GK (id=17) on Club 1 so GK transfer 1 -> 17 preserves position and club limits
    data["players"].append(
        {
            "id": 17,
            "name": "Player 17",
            "pos_id": 1,
            "pos": "G",
            "team_id": 1,
            "price": 5.0,
            "selling_price": 4.5,
            "projections": {"gw6": {"total_xp": 8.0, "xmins": 90.0, "p_appear": 1.0}},
        }
    )
    planner = Planner(data)
    planner.change_horizon(6, 6)
    processed = tmp_path / "processed"
    processed.mkdir()
    players = [{"id": row["id"], "position_id": row["pos_id"], "now_cost": 50} for row in data["players"]]
    pd.DataFrame(players).to_parquet(processed / "players.parquet")
    paths = PlannerPaths(tmp_path / "dataset.json", processed, tmp_path / "storage")
    base_options = solver_options(planner, paths)

    # Set up projections where:
    # - Owned players 8..15 have low xMins (45.0) so <12 nailed players exist (triggers Rule 2 & Rule 3)
    # - Owned GK1 (id=1, Club 1) and DEF6 (id=6, Club 1) have 20.0 pts so both start, breaching def_stack_cap=1 (Rule 4)
    # - Unowned GK17 (id=17, Club 1) has 8.0 pts vs GK1 (2.0 pts) for GK transfer tests (Rule 5)
    proj_rows = []
    for row in data["players"]:
        pid = int(row["id"])
        pts = float(row["projections"]["gw6"]["total_xp"])
        xmins = 45.0 if 8 <= pid <= 15 else 90.0
        if pid in (1, 6):
            pts = 20.0
            xmins = 90.0
        proj_rows.append(
            {
                "ID": pid,
                "Name": row["name"],
                "Pos": row["pos"],
                "Price": row["price"],
                "Team": f"Club{row['team_id']}",
                "6_Pts": pts,
                "6_xMins": xmins,
            }
        )
    projection_path = tmp_path / "projections_rules.csv"
    pd.DataFrame(proj_rows).to_csv(projection_path, index=False)

    bootstrap: dict[str, Any] = {
        "elements": [
            {
                "id": row["id"],
                "web_name": row["name"],
                "team": row["team_id"],
                "element_type": row["pos_id"],
                "now_cost": 50,
            }
            for row in data["players"]
        ],
        "teams": [{"id": club, "name": f"Club{club}", "short_name": f"C{club}"} for club in range(5)],
        "events": [{"id": 6, "is_next": True, "finished": False}],
        "element_types": [
            {"id": pos, "singular_name_short": label, "squad_min_play": low, "squad_max_play": high, "squad_select": count}
            for pos, label, low, high, count in [(1, "GKP", 1, 1, 2), (2, "DEF", 3, 5, 5), (3, "MID", 2, 5, 5), (4, "FWD", 1, 3, 3)]
        ],
    }
    base_options.update(
        fpl_bootstrap=bootstrap,
        fpl_fixtures=[],
        projections_path=str(projection_path),
        override_next_gw=6,
        xmin_lb=0,
        keep_top_ev_percent=100,
        secs=5,
        verbose=False,
    )
    my_data = build_my_data_from_parent_state(base_options["parent_state"], processed)

    # Solve Strategic arm with no transfers allowed and def_stack_cap=1 (crisis slacks on Rule 2, 3, 4 exercised)
    strat_opts = apply_scenario_arm(base_options, ARM_STRATEGIC, strategic_options={"def_stack_cap": 1})
    strat_opts["num_transfers"] = 0
    prepared = prep_data(my_data, strat_opts)
    strat_sol = solve_multi_period_fpl(prepared, strat_opts)[0]
    audit = strat_sol["strategic_audit"]
    assert audit["enabled"] is True
    assert len(audit["sub_floor_starters"]) > 0
    assert len(audit["bench_cover_shortfalls"]) == 1
    assert len(audit["def_stack_breaches"]) == 1
    assert audit["total_slack_penalty"] > 0.0

    # Rule 5: Book GK transfer (buy id=17, sell id=1) without chip -> penalized; with Wildcard -> waived!
    gk_normal_opts = apply_scenario_arm(base_options, ARM_STRATEGIC)
    gk_normal_opts["booked_transfers"] = [{"gw": 6, "transfer_in": 17, "transfer_out": 1}]
    gk_normal_sol = solve_multi_period_fpl(prep_data(my_data, gk_normal_opts), gk_normal_opts)[0]
    assert len(gk_normal_sol["strategic_audit"]["gk_transfers_penalized"]) == 1

    gk_wc_opts = apply_scenario_arm(base_options, ARM_STRATEGIC)
    gk_wc_opts["use_wc"] = [6]
    gk_wc_opts["force_keep_gws"] = [[17, 6]]
    gk_wc_sol = solve_multi_period_fpl(prep_data(my_data, gk_wc_opts), gk_wc_opts)[0]
    assert gk_wc_sol["strategic_audit"]["gk_transfers_penalized"] == []


def test_xmins_override_updates_egs_lookup_via_target_to_states(tmp_path: Path) -> None:
    from commands.transfer_plan_scenarios import execute_transfer_plan_scenarios

    p_dir = tmp_path / "processed"
    p_dir.mkdir()
    pd.DataFrame([{"id": 10, "status": "a"}]).to_parquet(p_dir / "players.parquet")
    pd.DataFrame([{"player_id": 10, "is_captain": True, "lineup_index": 11}]).to_parquet(p_dir / "user_picks.parquet")
    pd.DataFrame([{"free_transfers": 1, "bank": 0.0}]).to_parquet(p_dir / "user_state.parquet")

    ext_csv = tmp_path / "custom_ext.csv"
    pd.DataFrame([{"ID": 10, "Pos": "F", "5_Pts": 6.0, "5_xMins": 45.0}]).to_csv(ext_csv, index=False)

    def fake_solve(_options: dict, **_kwargs: object) -> dict:
        return {
            "meta": {"next_gw": 5, "horizon": 1},
            "weeks": [{"gw": 5, "lineup_ids": [10], "bench_ids": [], "captain_id": 10, "vice_id": 10, "hits": 0}],
        }

    with patch("commands.transfer_plan_scenarios.DATA_DIR", tmp_path):
        res = execute_transfer_plan_scenarios(
            processed_dir=p_dir,
            target_gw=5,
            horizon=1,
            dataset={"players": [{"id": 10, "pos": "F", "projections": {"gw5": {"total_xp": 6.0, "xmins": 90.0}}}]},
            execute_plan=fake_solve,
            scenarios_path=tmp_path / "scenarios.json",
            solution_path=tmp_path / "solution.json",
            datasource="custom_ext",
            xmins_override=ext_csv,
            force=True,
        )
    assert res["meta"]["status"] == "ok"
    assert len(res["scenarios"]) == 3
    # Captaincy doubles 6.0 -> 12.0 EGS
    assert res["scenarios"][0]["horizon_egs"] == pytest.approx(12.0)


def test_planner_update_and_reset_strategic_options_invalidates_recommendations() -> None:
    data = dataset()
    planner = Planner(data)
    snap = planner.snapshot()
    week_plan = {
        "meta": {"next_gw": 6, "horizon": 1},
        "weeks": [
            {
                "gw": gw,
                "squad_ids": list(range(1, 16)),
                "lineup_ids": [1, 3, 4, 5, 8, 9, 10, 11, 13, 14, 15],
                "bench_ids": [2, 6, 7, 12],
                "captain_id": 13,
                "vice_id": 14,
                "hits": 0,
                "buy": [],
                "sell": [],
            }
            for gw in range(planner.state["start"], planner.state["end"] + 1)
        ],
    }
    accepted = planner.accept_recommendations(
        {"strategic": week_plan, "unconstrained": week_plan, "no_hit": week_plan},
        snap,
        planner.data_digest,
    )
    assert accepted is True
    assert planner.recommendation_valid() is True
    assert planner.week(6)["needs_recalculation"] is False

    assert planner.state["strategic_options"]["xmins_ramp_width"] == 30.0
    planner.update_strategic_options({"hit_friction": 3.2, "def_stack_cap": 1, "xmins_ramp_width": 0.0})
    assert planner.state["strategic_options"]["hit_friction"] == 3.2
    assert planner.state["strategic_options"]["def_stack_cap"] == 1
    assert planner.state["strategic_options"]["xmins_ramp_width"] == 0.0
    assert planner.recommendation_valid() is False
    assert planner.week(6)["needs_recalculation"] is True

    planner.reset_strategic_options()
    assert planner.state["strategic_options"] == DEFAULT_STRATEGIC_OPTIONS
    assert planner.state["strategic_options"]["xmins_ramp_width"] == 30.0
    assert planner.recommendation_valid() is True
    assert planner.week(6)["needs_recalculation"] is False


def test_solve_request_planner_service_runs_all_3_arms(tmp_path: Path) -> None:
    from dashboard.planner_service import make_solve_request, solve_request

    data = dataset()
    planner = Planner(data)
    processed = tmp_path / "processed"
    processed.mkdir()
    players = [{"id": row["id"], "position_id": row["pos_id"], "now_cost": 50} for row in data["players"]]
    pd.DataFrame(players).to_parquet(processed / "players.parquet")
    pd.DataFrame([{"player_id": 1, "gameweek_id": 1, "minutes": 90, "starts": 1}]).to_parquet(processed / "player_performances.parquet")
    pd.DataFrame([
        {
            "player_id": pid,
            "purchase_price": 50,
            "selling_price": 50,
            "lineup_index": i,
            "multiplier": 1,
            "is_captain": i == 1,
            "is_vice_captain": i == 2,
        }
        for i, pid in enumerate(range(1, 16), 1)
    ]).to_parquet(processed / "user_picks.parquet")
    pd.DataFrame([{"entry_id": 1, "bank": 10, "free_transfers": 1, "value": 1000, "active_chip": None}]).to_parquet(processed / "user_state.parquet")
    paths = PlannerPaths(tmp_path / "dataset.json", processed, tmp_path / "storage")
    req = make_solve_request(planner, paths)

    with patch("commands.solve.execute_transfer_plan", return_value={"weeks": [{"gw": 6}]}):
        result = solve_request(req, paths)
    assert set(result["plans"].keys()) == {"strategic", "unconstrained", "no_hit"}
    assert result["errors"] == {}


def test_strategic_post_transfer_ft_valuation_and_roll_hurdle(tmp_path: Path) -> None:
    data = dataset()
    # Add two unowned forwards (id=16, id=17) on Club 0 at price 5.0 matching owned FWD id=15 (price 5.0)
    for extra_id in (16, 17):
        data["players"].append(
            {
                "id": extra_id,
                "name": f"Player {extra_id}",
                "pos_id": 4,
                "pos": "F",
                "team_id": 0,
                "price": 5.0,
                "selling_price": 5.0,
                "projections": {
                    "gw6": {"total_xp": 6.0, "xmins": 90.0, "p_appear": 1.0},
                    "gw7": {"total_xp": 6.0, "xmins": 90.0, "p_appear": 1.0},
                },
            }
        )
    processed = tmp_path / "processed"
    processed.mkdir()
    players = [{"id": row["id"], "position_id": row["pos_id"], "now_cost": 50} for row in data["players"]]
    pd.DataFrame(players).to_parquet(processed / "players.parquet")

    bootstrap: dict[str, Any] = {
        "elements": [
            {
                "id": row["id"],
                "web_name": row["name"],
                "team": row["team_id"],
                "element_type": row["pos_id"],
                "now_cost": 50,
            }
            for row in data["players"]
        ],
        "teams": [{"id": club, "name": f"Club{club}", "short_name": f"C{club}"} for club in range(5)],
        "events": [
            {"id": 6, "is_next": True, "finished": False},
            {"id": 7, "is_next": False, "finished": False},
        ],
        "element_types": [
            {"id": pos, "singular_name_short": label, "squad_min_play": low, "squad_max_play": high, "squad_select": count}
            for pos, label, low, high, count in [(1, "GKP", 1, 1, 2), (2, "DEF", 3, 5, 5), (3, "MID", 2, 5, 5), (4, "FWD", 1, 3, 3)]
        ],
    }

    def _solve_scenario(gw6_16: float, gw7_16: float, gw6_17: float = 6.0, gw7_17: float = 6.0, horizon: int = 1, ft: int = 1) -> dict[str, Any]:
        planner = Planner(data)
        planner.change_horizon(6, 6 + horizon - 1)
        paths = PlannerPaths(tmp_path / "dataset.json", processed, tmp_path / "storage")
        opts = solver_options(planner, paths)
        opts["parent_state"]["free_transfers"] = ft

        proj_rows = []
        for row in data["players"]:
            pid = int(row["id"])
            base_pts = 10.0 if pid == 13 else (9.0 if pid == 14 else 6.0)
            p6 = gw6_16 if pid == 16 else (gw6_17 if pid == 17 else base_pts)
            p7 = gw7_16 if pid == 16 else (gw7_17 if pid == 17 else base_pts)
            proj_rows.append(
                {
                    "ID": pid,
                    "Name": row["name"],
                    "Pos": row["pos"],
                    "Price": row["price"],
                    "Team": f"Club{row['team_id']}",
                    "6_Pts": p6,
                    "6_xMins": 90.0,
                    "7_Pts": p7,
                    "7_xMins": 90.0,
                }
            )
        proj_path = tmp_path / f"proj_h{horizon}_ft{ft}_{gw6_16}_{gw7_16}_{gw7_17}.csv"
        pd.DataFrame(proj_rows).to_csv(proj_path, index=False)
        opts.update(
            fpl_bootstrap=bootstrap,
            fpl_fixtures=[],
            projections_path=str(proj_path),
            override_next_gw=6,
            horizon=horizon,
            xmin_lb=0,
            keep_top_ev_percent=100,
            secs=5,
            verbose=False,
        )
        opts = apply_scenario_arm(opts, ARM_STRATEGIC, horizon=horizon)
        my_data = build_my_data_from_parent_state(opts["parent_state"], processed)
        sol = solve_multi_period_fpl(prep_data(my_data, opts), opts)[0]
        return serialize_transfer_plan(sol, champion="test_model", horizon=horizon, next_gw=6, decay_base=0.85)

    # (a) H=1 with 1 FT: marginal +0.8 xP upgrade (6.8 vs 6.0) rolls; +3.5 xP upgrade (9.5 vs 6.0 > 2.4+0.6=3.0) is bought
    plan_h1_marginal = _solve_scenario(gw6_16=6.8, gw7_16=6.0, horizon=1, ft=1)
    assert plan_h1_marginal["weeks"][0]["transfer_count"] == 0.0

    plan_h1_strong = _solve_scenario(gw6_16=9.5, gw7_16=6.0, horizon=1, ft=1)
    assert plan_h1_strong["weeks"][0]["transfer_count"] == 1.0

    # (b) H=2 with 1 FT: Player 16 has +0.8 xP in GW6 and +4.0 xP in GW7 -> roll in GW6 (0 transfers), buy in GW7 (1 transfer)
    plan_h2_roll = _solve_scenario(gw6_16=6.8, gw7_16=10.0, horizon=2, ft=1)
    assert plan_h2_roll["weeks"][0]["transfer_count"] == 0.0
    assert plan_h2_roll["weeks"][1]["transfer_count"] == 1.0

    # (c) Horizon boundary (final week w=H) with 2 FTs: one strong upgrade (+4.0 xP) and one tiny upgrade (+0.6 xP)
    # Solver must NOT dump both FTs at horizon end; it spends 1 FT (keeping post-transfer bank at 2 FTs)
    plan_boundary = _solve_scenario(gw6_16=6.0, gw7_16=10.0, gw6_17=6.0, gw7_17=6.6, horizon=2, ft=1)
    assert plan_boundary["weeks"][0]["transfer_count"] == 0.0
    assert plan_boundary["weeks"][1]["transfer_count"] == 1.0


def test_strategic_chip_weeks_preserve_ft_zero_hold_credit_and_refund_fh(tmp_path: Path) -> None:
    data = dataset()
    data["players"].append(
        {
            "id": 16,
            "name": "Player 16",
            "pos_id": 4,
            "pos": "F",
            "team_id": 0,
            "price": 5.0,
            "selling_price": 5.0,
            "projections": {
                "gw6": {"total_xp": 10.0, "xmins": 90.0, "p_appear": 1.0},
                "gw7": {"total_xp": 10.0, "xmins": 90.0, "p_appear": 1.0},
            },
        }
    )
    processed = tmp_path / "processed"
    processed.mkdir()
    players = [{"id": row["id"], "position_id": row["pos_id"], "now_cost": 50} for row in data["players"]]
    pd.DataFrame(players).to_parquet(processed / "players.parquet")

    bootstrap: dict[str, Any] = {
        "elements": [
            {
                "id": row["id"],
                "web_name": row["name"],
                "team": row["team_id"],
                "element_type": row["pos_id"],
                "now_cost": 50,
            }
            for row in data["players"]
        ],
        "teams": [{"id": club, "name": f"Club{club}", "short_name": f"C{club}"} for club in range(5)],
        "events": [
            {"id": 6, "is_next": True, "finished": False},
            {"id": 7, "is_next": False, "finished": False},
        ],
        "element_types": [
            {"id": pos, "singular_name_short": label, "squad_min_play": low, "squad_max_play": high, "squad_select": count}
            for pos, label, low, high, count in [(1, "GKP", 1, 1, 2), (2, "DEF", 3, 5, 5), (3, "MID", 2, 5, 5), (4, "FWD", 1, 3, 3)]
        ],
    }

    proj_rows = []
    for row in data["players"]:
        pid = int(row["id"])
        pts = 10.0 if pid == 16 else (9.0 if pid in (13, 14) else 6.0)
        proj_rows.append(
            {
                "ID": pid,
                "Name": row["name"],
                "Pos": row["pos"],
                "Price": row["price"],
                "Team": f"Club{row['team_id']}",
                "6_Pts": pts,
                "6_xMins": 90.0,
                "7_Pts": pts,
                "7_xMins": 90.0,
            }
        )
    proj_path = tmp_path / "proj_chips.csv"
    pd.DataFrame(proj_rows).to_csv(proj_path, index=False)

    def _run_chip_solve(chip_opt: str, extra_opts: dict[str, Any] | None = None, *, limit: int = 2, made: int = 1) -> dict[str, Any]:
        planner = Planner(data)
        planner.change_horizon(6, 7)
        paths = PlannerPaths(tmp_path / "dataset.json", processed, tmp_path / "storage")
        opts = solver_options(planner, paths)
        opts.update(
            fpl_bootstrap=bootstrap,
            fpl_fixtures=[],
            projections_path=str(proj_path),
            override_next_gw=6,
            horizon=2,
            xmin_lb=0,
            keep_top_ev_percent=100,
            secs=5,
            verbose=False,
            itb_value=0.0,
        )
        if extra_opts:
            opts.update(extra_opts)
        opts = apply_scenario_arm(opts, ARM_STRATEGIC, horizon=2)
        my_data = build_my_data_from_parent_state(opts["parent_state"], processed)
        my_data["transfers"]["limit"] = limit
        my_data["transfers"]["made"] = made
        if chip_opt == "fh_gw6":
            opts["use_fh"] = [6]
            opts.setdefault("chip_limits", {})["fh"] = 1
        elif chip_opt == "wc_gw6":
            opts["use_wc"] = [6]
            opts.setdefault("chip_limits", {})["wc"] = 1
        elif chip_opt == "active_fh":
            my_data["chips"] = [{"name": "freehit", "status_for_entry": "active"}]
        sol = solve_multi_period_fpl(prep_data(my_data, opts), opts)[0]
        plan = serialize_transfer_plan(sol, champion="test_model", horizon=2, next_gw=6, decay_base=0.85, booked_chips={"use_fh": opts.get("use_fh", [])})
        plan["_opts"] = opts
        return plan

    # 1. FH on GW6 refunds made=1 (limit=2 -> ft=2), preserves ft_after=2, ft_used=0, and adds NO hold credit on GW6
    fh_plan = _run_chip_solve(
        "fh_gw6",
        extra_opts={"vcap_weight": 0.0, "bench_weights": {"0": 0.0, "1": 0.0, "2": 0.0, "3": 0.0}},
    )
    gw6_fh = fh_plan["weeks"][0]
    assert gw6_fh["chip"] == "FH"
    assert gw6_fh["ft"] == 2.0
    assert gw6_fh["ft_used"] == 0.0
    assert gw6_fh["ft_after"] == 2.0
    assert gw6_fh["objective"] == pytest.approx(gw6_fh["xp"], abs=0.01)

    # 2. Active freehit in my_data['chips'] auto-sets use_fh=[6] and preserves ft=2
    active_fh_plan = _run_chip_solve("active_fh", limit=2, made=2)
    assert active_fh_plan["_opts"]["use_fh"] == [6]
    assert active_fh_plan["_opts"]["chip_limits"]["fh"] == 1
    assert active_fh_plan["weeks"][0]["chip"] == "FH"
    assert active_fh_plan["weeks"][0]["ft"] == 2.0
    assert active_fh_plan["weeks"][0]["ft_used"] == 0.0
    assert active_fh_plan["weeks"][0]["ft_after"] == 2.0

    # Verify prep_data merges active FH into existing future bookings rather than overwriting them
    merge_opts = {
        "fpl_bootstrap": bootstrap,
        "fpl_fixtures": [],
        "projections_path": str(proj_path),
        "override_next_gw": 6,
        "horizon": 2,
        "xmin_lb": 0,
        "keep_top_ev_percent": 100,
        "use_fh": [25],
    }
    merge_my_data = {
        "picks": [{"element": pid, "purchase_price": 50, "selling_price": 50, "element_type": 1} for pid in range(1, 16)],
        "transfers": {"bank": 0, "limit": 2, "made": 0},
        "chips": [{"name": "freehit", "status_for_entry": "active"}],
    }
    prep_data(merge_my_data, merge_opts)
    assert merge_opts["use_fh"] == [6, 25]
    assert merge_opts["chip_limits"]["fh"] == 2

    # 3. WC on GW6 refunds made=1, allows squad swaps with transfer_count > 0, ft_used=0, hits=0, ft_after=2, zero hold credit
    wc_plan = _run_chip_solve(
        "wc_gw6",
        extra_opts={"vcap_weight": 0.0, "bench_weights": {"0": 0.0, "1": 0.0, "2": 0.0, "3": 0.0}},
        limit=2,
        made=1,
    )
    gw6_wc = wc_plan["weeks"][0]
    assert gw6_wc["chip"] == "WC"
    assert gw6_wc["ft"] == 2.0
    assert gw6_wc["transfer_count"] >= 1.0
    assert gw6_wc["ft_used"] == 0.0
    assert gw6_wc["hits"] == 0.0
    assert gw6_wc["ft_after"] == 2.0
    assert gw6_wc["objective"] == pytest.approx(gw6_wc["xp"], abs=0.01)

    # 4. 5-FT cap-overflow hold waiver: ft=5->5 (0 transfers) gets zero hold credit, whereas ft=4->5 gets unscaled 0.15 * 4.80 = 0.72
    no_tr_extra = {
        "vcap_weight": 0.0,
        "bench_weights": {"0": 0.0, "1": 0.0, "2": 0.0, "3": 0.0},
        "banned": [16],
    }
    plan_ft4_hold = _run_chip_solve("none", extra_opts=no_tr_extra, limit=4, made=0)
    plan_ft4_zero = _run_chip_solve("none", extra_opts={**no_tr_extra, "spare_ft_hold_weight": 0.0}, limit=4, made=0)
    assert plan_ft4_hold["meta"]["solver_objective"] - plan_ft4_zero["meta"]["solver_objective"] == pytest.approx(
        0.15 * (2.4 + 1.44 + 0.72 + 0.24),
        abs=1e-3,
    )

    plan_ft5_hold = _run_chip_solve("none", extra_opts=no_tr_extra, limit=5, made=0)
    plan_ft5_zero = _run_chip_solve("none", extra_opts={**no_tr_extra, "spare_ft_hold_weight": 0.0}, limit=5, made=0)
    assert plan_ft5_hold["meta"]["solver_objective"] == pytest.approx(
        plan_ft5_zero["meta"]["solver_objective"],
        abs=1e-4,
    )


def test_multi_set_free_hit_across_gw19_and_gw20(tmp_path: Path) -> None:
    from solver.solver import _resolve_chip_limits

    data = dataset()
    data["players"].append(
        {
            "id": 16,
            "name": "Player 16",
            "pos_id": 4,
            "pos": "F",
            "team_id": 0,
            "price": 5.0,
            "selling_price": 5.0,
            "projections": {
                f"gw{gw}": {"total_xp": 15.0 if gw in (19, 20) else 2.0, "xmins": 90.0, "p_appear": 1.0}
                for gw in (18, 19, 20, 21)
            },
        }
    )

    bootstrap: dict[str, Any] = {
        "elements": [
            {
                "id": row["id"],
                "web_name": row["name"],
                "team": row["team_id"],
                "element_type": row["pos_id"],
                "now_cost": 50,
            }
            for row in data["players"]
        ],
        "teams": [{"id": club, "name": f"Club{club}", "short_name": f"C{club}"} for club in range(5)],
        "events": [{"id": gw, "is_next": gw == 18, "finished": False} for gw in (18, 19, 20, 21)],
        "element_types": [
            {"id": pos, "singular_name_short": label, "squad_min_play": low, "squad_max_play": high, "squad_select": count}
            for pos, label, low, high, count in [(1, "GKP", 1, 1, 2), (2, "DEF", 3, 5, 5), (3, "MID", 2, 5, 5), (4, "FWD", 1, 3, 3)]
        ],
    }

    proj_rows = []
    for row in data["players"]:
        pid = int(row["id"])
        rec: dict[str, Any] = {
            "ID": pid,
            "Name": row["name"],
            "Pos": row["pos"],
            "Price": row["price"],
            "Team": f"Club{row['team_id']}",
        }
        for gw in (18, 19, 20, 21):
            rec[f"{gw}_Pts"] = (15.0 if gw in (19, 20) else 2.0) if pid == 16 else 6.0
            rec[f"{gw}_xMins"] = 90.0
        proj_rows.append(rec)
    proj_path = tmp_path / "proj_multi_fh.csv"
    pd.DataFrame(proj_rows).to_csv(proj_path, index=False)

    opts: dict[str, Any] = {
        "fpl_bootstrap": bootstrap,
        "fpl_fixtures": [],
        "projections_path": str(proj_path),
        "override_next_gw": 18,
        "horizon": 4,
        "xmin_lb": 0,
        "keep_top_ev_percent": 100,
        "secs": 10,
        "verbose": False,
        "itb_value": 0.0,
        "use_fh": [19, 20],
        "chip_limits": {"fh": 2},
    }
    opts = apply_scenario_arm(opts, ARM_STRATEGIC, horizon=4)
    my_data = {
        "picks": [
            {"element": row["id"], "purchase_price": 50, "selling_price": 50, "element_type": row["pos_id"]}
            for row in data["players"]
            if row["id"] <= 15
        ],
        "transfers": {"bank": 50, "limit": 1, "made": 0},
        "chips": [
            {"chip": "fh", "name": "freehit", "status": "available", "chip_set": 1, "start_event": 2, "stop_event": 19},
            {"chip": "fh", "name": "freehit", "status": "available", "chip_set": 2, "start_event": 20, "stop_event": 38},
        ],
    }
    sol = solve_multi_period_fpl(prep_data(my_data, opts), opts)[0]
    plan = serialize_transfer_plan(
        sol,
        champion="test_model",
        horizon=4,
        next_gw=18,
        decay_base=0.85,
        booked_chips={"use_fh": [19, 20]},
    )

    weeks = {int(w["gw"]): w for w in plan["weeks"]}
    assert weeks[18]["chip"] is None
    assert weeks[19]["chip"] == "FH"
    assert weeks[20]["chip"] == "FH"
    assert weeks[21]["chip"] is None
    assert weeks[19]["ft_used"] == 0.0
    assert weeks[20]["ft_used"] == 0.0
    assert weeks[19]["ft_after"] == weeks[19]["ft"]
    assert weeks[20]["ft_after"] == weeks[20]["ft"]
    assert 16 in weeks[19]["squad_ids"]
    assert 16 in weeks[20]["squad_ids"]
    assert 16 not in weeks[21]["squad_ids"]

    # Combine 4 chips across Set 1 + Set 2 in one solve: FH [19, 20] + TC [18, 21]
    opts_multi = dict(opts)
    opts_multi["use_tc"] = [18, 21]
    opts_multi["chip_limits"] = {"fh": 2, "tc": 2}
    my_data_multi = dict(my_data)
    my_data_multi["chips"] = [
        *my_data["chips"],
        {"chip": "tc", "name": "3xc", "status": "available", "chip_set": 1, "start_event": 1, "stop_event": 19},
        {"chip": "tc", "name": "3xc", "status": "available", "chip_set": 2, "start_event": 20, "stop_event": 38},
    ]
    sol_multi = solve_multi_period_fpl(prep_data(my_data_multi, opts_multi), opts_multi)[0]
    plan_multi = serialize_transfer_plan(
        sol_multi,
        champion="test_model",
        horizon=4,
        next_gw=18,
        decay_base=0.85,
        booked_chips={"use_fh": [19, 20], "use_tc": [18, 21]},
    )
    weeks_multi = {int(w["gw"]): w for w in plan_multi["weeks"]}
    assert weeks_multi[18]["chip"] == "TC"
    assert weeks_multi[19]["chip"] == "FH"
    assert weeks_multi[20]["chip"] == "FH"
    assert weeks_multi[21]["chip"] == "TC"
    tc_picks = sol_multi["picks"][sol_multi["picks"]["week"].isin([18, 21])]
    assert (tc_picks["chip"] == "TC").all()
    assert plan_multi["meta"]["total_xp"] == pytest.approx(sum(w["xp"] for w in plan_multi["weeks"]), abs=0.05)

    # prep_data rejects active chip conflicting with booked chip in same GW or same Chip Set
    conflict_opts_gw = dict(opts, use_bb=[18], use_fh=[])
    conflict_my_data = {
        "picks": my_data["picks"],
        "transfers": {"bank": 50, "limit": 1, "made": 0},
        "chips": [{"name": "freehit", "status_for_entry": "active"}],
    }
    with pytest.raises(ValueError, match="conflicts with booked use_bb"):
        prep_data(conflict_my_data, conflict_opts_gw)

    conflict_opts_set = dict(opts, use_fh=[19])
    with pytest.raises(ValueError, match="Chip Set 1"):
        prep_data(conflict_my_data, conflict_opts_set)

    # _resolve_chip_limits does not inflate pre-existing chip_limits or clobber 2-set use_fh
    resolved = _resolve_chip_limits(
        {
            "use_fh": [14, 20],
            "enabled_chip_windows": [{"chip": "bb", "chip_set": 1, "gws": [12, 13]}],
        },
        {"bb": 1, "fh": 1},
        {"fh": [14, 20]},
        {},
    )
    assert resolved["bb"] == 1
    assert resolved["fh"] == 2


def test_live_milp_capped_xmins_risk_ramp_and_binary_fallback(tmp_path: Path) -> None:
    from solver.solver import _is_strategic_solver_options

    assert _is_strategic_solver_options({"xmins_ramp_width": 30.0}) is True

    data = dataset()
    planner = Planner(data)
    planner.change_horizon(6, 6)
    processed = tmp_path / "processed"
    processed.mkdir()
    players = [{"id": row["id"], "position_id": row["pos_id"], "now_cost": 50} for row in data["players"]]
    pd.DataFrame(players).to_parquet(processed / "players.parquet")
    paths = PlannerPaths(tmp_path / "dataset.json", processed, tmp_path / "storage")
    base_options = solver_options(planner, paths)

    # Interior xMins on starters & bench (with num_transfers=0):
    # - DEFs 5..7 (3 required starters): 50m (ramp penalty = 5.0, cover = 0.5)
    # - MIDs 8..12 (5 starters): 60m (ramp penalty = 5/3 = 1.67, cover = 5/6 = 0.8333)
    # - GK 1..2, DEFs 3..4, FWDs 13..15: 90m (penalty = 0.0, cover = 1.0)
    # Make 5..12 high xP (20.0) and 3,4,13..15 low xP (2.0) so 5..12 always start in both ramp & binary.
    proj_rows = []
    for row in data["players"]:
        pid = int(row["id"])
        pts = 20.0 if 5 <= pid <= 12 or pid == 1 else 2.0
        if pid in (5, 6, 7):
            xmins = 50.0
        elif 8 <= pid <= 12:
            xmins = 60.0
        else:
            xmins = 90.0
        proj_rows.append(
            {
                "ID": pid,
                "Name": row["name"],
                "Pos": row["pos"],
                "Price": row["price"],
                "Team": f"Club{row['team_id']}",
                "6_Pts": pts,
                "6_xMins": xmins,
            }
        )
    projection_path = tmp_path / "projections_ramp.csv"
    pd.DataFrame(proj_rows).to_csv(projection_path, index=False)

    bootstrap: dict[str, Any] = {
        "elements": [
            {
                "id": row["id"],
                "web_name": row["name"],
                "team": row["team_id"],
                "element_type": row["pos_id"],
                "now_cost": 50,
            }
            for row in data["players"]
        ],
        "teams": [{"id": club, "name": f"Club{club}", "short_name": f"C{club}"} for club in range(5)],
        "events": [{"id": 6, "is_next": True, "finished": False}],
        "element_types": [
            {"id": pos, "singular_name_short": label, "squad_min_play": low, "squad_max_play": high, "squad_select": count}
            for pos, label, low, high, count in [(1, "GKP", 1, 1, 2), (2, "DEF", 3, 5, 5), (3, "MID", 2, 5, 5), (4, "FWD", 1, 3, 3)]
        ],
    }
    base_options.update(
        fpl_bootstrap=bootstrap,
        fpl_fixtures=[],
        projections_path=str(projection_path),
        override_next_gw=6,
        xmin_lb=0,
        keep_top_ev_percent=100,
        secs=5,
        verbose=False,
        num_transfers=0,
    )
    my_data = build_my_data_from_parent_state(base_options["parent_state"], processed)

    # 1. Default [35m, 65m] ramp (xmins_ramp_width=30.0)
    ramp_opts = apply_scenario_arm(base_options, ARM_STRATEGIC)
    ramp_sol = solve_multi_period_fpl(prep_data(my_data, ramp_opts), ramp_opts)[0]
    audit = ramp_sol["strategic_audit"]
    assert audit["parameters"]["xmins_ramp_width"] == 30.0
    pen_by_id = {e["player_id"]: e["penalty"] for e in audit["sub_floor_starters"]}
    assert pen_by_id[5] == pytest.approx(5.0, abs=1e-2)
    assert pen_by_id[8] == pytest.approx(10.0 / 6.0, abs=1e-2)
    # 7 nailed (1..4, 13..15) + 3*(0.5) + 5*(5/6) = 7 + 1.5 + 4.1667 = 12.6667 >= 12 -> 0 bench cover shortfall!
    assert audit["bench_cover_shortfalls"] == []
    assert audit["weeks"][6]["bench_cover_nailed"] == 7
    assert audit["weeks"][6]["bench_cover_effective"] == pytest.approx(7 + 1.5 + 25.0 / 6.0, abs=1e-2)

    # 2. Legacy binary step (xmins_ramp_width=0.0)
    bin_opts = apply_scenario_arm(base_options, ARM_STRATEGIC, strategic_options={"xmins_ramp_width": 0.0})
    bin_sol = solve_multi_period_fpl(prep_data(my_data, bin_opts), bin_opts)[0]
    bin_audit = bin_sol["strategic_audit"]
    assert bin_audit["parameters"]["xmins_ramp_width"] == 0.0
    bin_pen_by_id = {e["player_id"]: e["penalty"] for e in bin_audit["sub_floor_starters"]}
    assert bin_pen_by_id[5] == pytest.approx(10.0, abs=1e-2)
    assert bin_pen_by_id[8] == pytest.approx(10.0, abs=1e-2)
    # Binary: 7 nailed -> shortfall = 5 -> penalty 7.5
    assert len(bin_audit["bench_cover_shortfalls"]) == 1
    assert bin_audit["bench_cover_shortfalls"][0]["nailed_count"] == 7
    assert bin_audit["bench_cover_shortfalls"][0]["effective_cover"] == pytest.approx(7.0, abs=1e-2)
    assert bin_audit["bench_cover_shortfalls"][0]["penalty"] == pytest.approx(7.5, abs=1e-2)

