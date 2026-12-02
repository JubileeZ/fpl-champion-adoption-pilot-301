"""Single editable plan with player inspection and automatic legal Starting XI."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
import json
from typing import Any

import streamlit as st

from dashboard.planner import POSITION_NAMES, Planner, PlanStore, digest
from dashboard.planner_jobs import PlannerJobs
from dashboard.planner_service import (PlannerPaths, import_cached_recommendations, load_dataset,
                                       make_solve_request, player_history, refresh_request,
                                       solve_request, source_digest)
from models.planner_selection import STALE_CHECKOUT_MESSAGE
from solver.scenarios import ARM_NAMES, DEFAULT_STRATEGIC_OPTIONS
from solver.transfer_plan import format_strategic_audit_lines
from dashboard.presentation import availability, data_age, fixture, utc_time


def save(planner: Planner, store: PlanStore) -> bool:
    st.session_state["planner"] = planner
    try:
        store.save(planner.state, expected_digest=st.session_state.get("draft_digest", digest(store.load())))
        st.session_state["draft_digest"] = digest(planner.state)
        st.session_state["save_error"] = None
        return True
    except ValueError as exc:
        st.session_state["save_error"] = str(exc)
        st.session_state["stale_browser"] = True
        return False
    except OSError:
        st.session_state["save_error"] = "Draft not saved. Check writable storage and retry saving before closing browser."
        return False


def edit(planner: Planner, store: PlanStore, action: Callable[[], None]) -> None:
    try:
        action()
        save(planner, store)
        st.rerun()
    except ValueError as exc:
        st.error(str(exc))


def confirm_reset(planner: Planner, store: PlanStore, scenario: str | None = None) -> None:
    scenario = st.session_state.get("reset_scenario", scenario)
    planner = st.session_state["planner"]
    st.write(f"Use {ARM_NAMES[scenario or planner.state['scenario']]} and replace manual transfers, chip bookings, and lineup overrides with its solver recommendation or an unsolved hold draft.")
    if st.button("Replace edits", key="confirm-reset", type="primary"):
        planner.reset(scenario)
        st.session_state.pop("reset_scenario", None)
        save(planner, store)
        st.rerun()
    if st.button("Keep my edits", key="cancel-reset", shortcut="Esc"):
        st.session_state.pop("reset_scenario", None)
        st.rerun()


def confirm_new_plan(dataset: dict[str, Any], store: PlanStore) -> None:
    st.write("Your saved draft remains in memory until you confirm. Starting again replaces manual choices with the refreshed User Squad.")
    if st.button("Start new plan", key="confirm-new", type="primary"):
        st.session_state.pop("new_plan_confirmation", None)
        save(Planner(dataset), store)
        st.session_state.pop("selected_player", None)
        st.session_state.pop("replacement", None)
        st.rerun()
    if st.button("Keep saved draft", key="cancel-new", shortcut="Esc"):
        st.session_state.pop("new_plan_confirmation", None)
        st.rerun()


@st.fragment(run_every=2)
def job_status(paths: PlannerPaths, store: PlanStore, jobs: PlannerJobs) -> None:
    planner = st.session_state["planner"]
    job_id = planner.state.get("job_id")
    if not job_id:
        return
    try:
        job = jobs.status(job_id)
    except (ValueError, OSError) as exc:
        st.error(str(exc))
        return
    if job["status"] == "running":
        st.info("Working. Solver jobs can take up to 20 minutes per scenario; you can inspect or edit your draft while waiting.")
        return
    if planner.state.get("handled_job") != job_id:
        if job["status"] == "finished" and job["request"].get("kind") == "solve":
            result = job["result"]
            unchanged = source_digest(paths) == job["request"]["source_digest"]
            accepted = planner.accept_recommendations(result["plans"], job["request"]["snapshot"] if unchanged else "stale",
                                                       job["request"]["data_digest"])
            st.session_state["job_notice"] = "Solver recommendation ready." if accepted else "Draft or data changed during solve. Results retained separately; your current edits were preserved."
            st.session_state["arm_errors"] = result.get("errors", {})
        elif job["status"] == "finished":
            st.session_state["job_notice"] = "Refresh complete. Start a new plan from refreshed User Squad to use updated inputs."
        else:
            st.session_state["job_notice"] = job.get("error") or "Job interrupted; retry when ready."
        planner.state["handled_job"] = job_id
        save(planner, store)
        st.rerun()
    if job["status"] in ("failed", "interrupted"):
        st.error(job.get("error") or "Job failed; last usable plan retained.")


def begin_job(planner: Planner, store: PlanStore, jobs: PlannerJobs, paths: PlannerPaths, refresh: bool = False) -> None:
    try:
        if not save(planner, store):
            return
        request = {"kind": "refresh"} if refresh else make_solve_request(planner, paths)
        worker = (lambda payload: refresh_request(payload, paths)) if refresh else (lambda payload: solve_request(payload, paths))
        job_id = jobs.start(request, worker)
        planner.state["job_id"] = job_id
        planner.state.pop("handled_job", None)
        save(planner, store)
        st.session_state.pop("job_notice", None)
        st.rerun()
    except (ValueError, OSError) as exc:
        st.error(str(exc))


def player_button(planner: Planner, pid: int, gw: int, week: dict[str, Any]) -> None:
    player = planner.players.get(pid)
    if player is None:
        st.warning(f"Player {pid} absent from data. Refresh required.")
        return
    projection = planner.player_projections(pid).get(f"gw{gw}", {})
    score = f"{float(projection['total_xp']):.1f} xP" if projection.get("total_xp") is not None else "Projection unavailable"
    role = " · C" if pid == week["captain_id"] else " · V" if pid == week["vice_id"] else ""
    if st.button(f"{player['name']} · {score}{role}", key=f"player-{pid}", width="stretch"):
        st.session_state["selected_player"] = pid
        st.session_state.pop("replacement", None)
        st.rerun()
    st.caption(f"{player.get('team', '')} · {player.get('pos', '')} · £{float(player['price']):.1f}m")
    if player.get("status", "a") != "a" or (player.get("chance") is not None and player["chance"] < 100):
        st.caption(availability(player))
        if player.get("news"):
            st.caption(player["news"])


def pitch(planner: Planner, gw: int, week: dict[str, Any]) -> None:
    with st.container(key="pitch"):
        st.subheader("Starting XI")
        for position in (1, 2, 3, 4):
            players = [pid for pid in week["lineup_ids"] if pid in planner.players and planner.players[pid]["pos_id"] == position]
            st.caption(POSITION_NAMES[position])
            if not players:
                st.write("Incomplete selection")
            else:
                for column, pid in zip(st.columns(len(players)), players, strict=True):
                    with column:
                        player_button(planner, pid, gw, week)
    with st.container(key="bench"):
        st.subheader("Bench and replacement slots")
        bench = week["bench_ids"]
        if bench:
            for column, pid in zip(st.columns(len(bench)), bench, strict=True):
                with column:
                    player_button(planner, pid, gw, week)
        for outgoing in week["vacancies"]:
            player = planner.players.get(outgoing)
            if player is None:
                st.warning("Vacant slot's Player missing from current data. Refresh required.")
                continue
            if st.button(f"Add {POSITION_NAMES[player['pos_id']]} · replacing {player['name']}", key=f"vacancy-{outgoing}"):
                origin = next((int(key) for key, moves in planner.state["edits"].items()
                               if any(move["out"] == outgoing and move["in"] is None for move in moves)), gw)
                planner.state["selected_gw"] = origin
                st.session_state["replacement"] = outgoing
                st.session_state.pop("selected_player", None)
                st.rerun()


def replacement_panel(planner: Planner, store: PlanStore, gw: int, outgoing: int) -> None:
    player = planner.players.get(outgoing)
    if player is None:
        st.info("Select a current Player or replacement vacancy.")
        return
    st.subheader(f"Replace {player['name']}")
    query = st.text_input("Find replacement", placeholder="Player or Club", key=f"search-{outgoing}")
    candidates = [pid for pid in planner.candidates(gw, outgoing) if query.casefold() in
                  f"{planner.players[pid]['name']} {planner.players[pid].get('team', '')}".casefold()]
    st.caption("Eligible Players by selected-week projection; Position, budget, uniqueness, and Club limit applied.")
    if not candidates:
        st.info("No eligible replacement. Change search or sell another Player to increase budget.")
    for pid in candidates[:20]:
        candidate = planner.players[pid]
        if st.button(f"Add {candidate['name']} · £{candidate['price']:.1f}m · {planner.xp(pid, gw):.1f} xP", key=f"buy-{pid}", width="stretch"):
            try:
                planner.buy(gw, outgoing, pid)
                save(planner, store)
                st.session_state["selected_player"] = pid
                st.session_state.pop("replacement", None)
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
    if outgoing in planner.week(gw)["vacancies"] and st.button("Undo sale", key="undo-sale"):
        edit(planner, store, lambda: planner.undo_sale(gw, outgoing))
    if st.button("Close replacement search", key="close-search"):
        close_inspection()
        st.rerun()


def details_panel(planner: Planner, store: PlanStore, paths: PlannerPaths, gw: int) -> None:
    if st.session_state.get("replacement") is not None:
        replacement_panel(planner, store, gw, st.session_state["replacement"])
        return
    pid = st.session_state.get("selected_player")
    player = planner.players.get(int(pid)) if pid is not None else None
    if player is None:
        st.subheader("Player details")
        st.info("Click a Player to inspect stats and projections, or a vacant bench slot to add a replacement.")
        return
    pid = int(player["id"])
    st.subheader(player.get("full_name") or player["name"])
    st.caption(f"{player.get('team_full') or player.get('team', '')} · {POSITION_NAMES[player['pos_id']]}")
    projection = planner.player_projections(pid).get(f"gw{gw}", {})
    columns = st.columns(2)
    columns[0].metric(f"GW{gw} projected points", f"{projection['total_xp']:.2f}" if projection.get("total_xp") is not None else "Unavailable")
    columns[1].metric("Expected minutes", f"{projection['xmins']:.0f}" if projection.get("xmins") is not None else "Unavailable")
    st.write(f"Purchase Price: £{player['price']:.1f}m")
    if player.get("selling_price") is not None and pid in planner.state["base_ids"]:
        st.write(f"Selling Price: £{player['selling_price']:.1f}m")
    st.write(availability(player))
    if player.get("news"):
        st.write(player["news"])
    owned = pid in planner.week(gw)["squad_ids"]
    if owned:
        if st.button(f"Sell from GW{gw}", key="sell-player"):
            st.session_state.pop("selected_player", None)
            edit(planner, store, lambda: planner.sell(gw, pid))
        benched = pid in planner.state["overrides"].get(str(gw), {}).get("bench", [])
        if st.button("Clear bench override" if benched else "Bench this week", key="bench-player"):
            edit(planner, store, lambda: planner.override(gw, "bench", pid))
        if st.button("Replace Player", key="replace-player"):
            st.session_state["replacement"] = pid
            st.rerun()
        for label, kind in (("Set captain", "captain"), ("Set vice-captain", "vice")):
            if st.button(label, key=f"set-{kind}"):
                edit(planner, store, lambda kind=kind: planner.override(gw, kind, pid))
        if st.button("Clear captain and vice overrides", key="clear-captains"):
            planner.override(gw, "captain", None)
            edit(planner, store, lambda: planner.override(gw, "vice", None))
    st.write("Upcoming projections")
    rows = [{"GW": week_id, "Fixture": fixture(cell), "Adjusted difficulty": cell.get("difficulty"),
             "xP": cell.get("total_xp"), "xMins": cell.get("xmins")}
            for week_id in range(gw, planner.state["end"] + 1)
            for cell in [planner.player_projections(pid).get(f"gw{week_id}", {})]]
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption("Adjusted difficulty: official 1–5, home −0.25 / away +0.25; lower is easier. Double Gameweeks show mean difficulty.")
    with st.expander("Recent points and minutes"):
        history = player_history(paths, pid)
        if history:
            st.dataframe(history, hide_index=True, width="stretch")
        else:
            st.caption("Recent match history unavailable.")
    with st.expander("Projection components"):
        components = {key.removeprefix("xp_").replace("_", " "): value for key, value in projection.items() if key.startswith("xp_")}
        if components:
            st.dataframe([{"Component": key, "xP": value} for key, value in components.items()], hide_index=True)
        else:
            st.caption("Projection components unavailable for this model.")


def close_inspection() -> None:
    st.session_state.pop("selected_player", None)
    st.session_state.pop("replacement", None)


@st.dialog("Player inspection", width="large", on_dismiss=close_inspection)
def player_inspection(planner: Planner, store: PlanStore, paths: PlannerPaths, gw: int) -> None:
    with st.container(key="player-inspection"):
        if st.button("Back to squad", key="close-details"):
            close_inspection()
            st.rerun()
        details_panel(planner, store, paths, gw)


def load_planner(paths: PlannerPaths, store: PlanStore) -> Planner:
    try:
        dataset = load_dataset(paths)
        previous = st.session_state.get("planner")
        saved = store.load() if previous is None else None
        if previous is None:
            st.session_state["draft_digest"] = digest(saved)
        planner = Planner(dataset, previous.state if previous else saved)
        if import_cached_recommendations(planner, paths):
            save(planner, store)
        st.session_state["planner"] = planner
        return planner
    except (ValueError, OSError) as exc:
        st.error(f"Cannot open saved plan/projections: {exc}")
        st.stop()
        raise


def scout_transfer_review(planner: Planner, store: PlanStore, gw: int) -> None:
    incoming = st.session_state.get("scout-transfer")
    if incoming is None:
        return
    player = planner.players.get(incoming)
    with st.container(border=True):
        st.subheader("Review scouted transfer")
        if player is None:
            st.warning("Scouted Player unavailable in current data. Choose another Player in Explorer.")
        else:
            st.write(f"Prepare {player['name']} · {availability(player)} · £{player['price']:.1f}m for GW{gw}.")
            st.caption("Uses Transfer Planner projections and policy. Explorer model, horizon and What-If changes stay separate. Nothing saved until you apply.")
            options = [pid for pid in [*planner.week(gw)["squad_ids"], *planner.week(gw)["vacancies"]]
                       if pid in planner.players and planner.players[pid]["pos_id"] == player["pos_id"] and pid != incoming]
            if options:
                outgoing = st.selectbox("Outgoing Player", options, format_func=lambda pid: planner.players[pid]["name"], key=f"scout-outgoing-{incoming}-{gw}")
                assert outgoing is not None
                eligible = incoming in planner.candidates(gw, outgoing)
                if eligible:
                    preview = Planner(planner.dataset, planner.state)
                    preview.buy(gw, outgoing, incoming)
                    week = preview.week(gw)
                    st.write(f"Sell {planner.players[outgoing]['name']} · Add {player['name']} · Bank £{week['bank']:.1f}m · Hit cost −{week['hits'] * 4} points")
                    for conflict in week["conflicts"]:
                        st.warning(conflict)
                    st.caption("Later recommendations may need recalculation after this transfer.")
                    if st.button("Apply transfer to saved draft", key="scout-apply", disabled=not week["complete"] or planner.stale):
                        planner.buy(gw, outgoing, incoming)
                        if save(planner, store):
                            st.session_state.pop("scout-transfer", None)
                        st.rerun()
                else:
                    st.warning("Replacement unavailable under current ownership, Position, bank, or Club limit. Choose another outgoing Player or review policy.")
            else:
                st.warning("No outgoing Player of this Position available.")
        if st.button("Cancel prepared transfer", key="scout-cancel"):
            st.session_state.pop("scout-transfer", None)
            st.rerun()


@st.cache_data(show_spinner="Comparing appearance-aware outcomes across the horizon…", max_entries=16)
def policy_comparison(dataset: dict[str, Any], state: dict[str, Any], include_expected: bool) -> list[dict[str, Any]]:
    return Planner(dataset, state).comparison(include_expected=include_expected)


_STRAT_WIDGET_KEYS = (
    "strat-hit-friction",
    "strat-starter-floor",
    "strat-starter-pen",
    "strat-xmins-ramp-width",
    "strat-bench-min",
    "strat-bench-xmins",
    "strat-bench-pen",
    "strat-stack-cap",
    "strat-stack-pen",
    "strat-gk-friction",
)


def strategic_options_panel(planner: Planner, store: PlanStore | None = None) -> None:
    with st.expander("Strategic Solver Options", key="strategic-options", expanded=False):
        st.caption("Quantitative variance constraints applied to the Strategic arm.")
        strat = dict(DEFAULT_STRATEGIC_OPTIONS)
        strat.update(planner.state.get("strategic_options") or {})
        col1, col2, col3 = st.columns(3)
        new_hit_friction = col1.number_input(
            "Hit friction buffer (pts)",
            min_value=0.0,
            max_value=10.0,
            value=float(strat.get("hit_friction", 1.8)),
            step=0.1,
            key="strat-hit-friction",
        )
        new_starter_floor = col2.number_input(
            "Starter xMins floor",
            min_value=0.0,
            max_value=90.0,
            value=float(strat.get("starter_xmins_floor", 65.0)),
            step=5.0,
            key="strat-starter-floor",
        )
        new_starter_pen = col3.number_input(
            "Starter xMins penalty (pts/starter)",
            min_value=0.0,
            max_value=50.0,
            value=float(strat.get("starter_xmins_penalty", 10.0)),
            step=1.0,
            key="strat-starter-pen",
        )
        col4, col5, col6 = st.columns(3)
        new_bench_min = col4.number_input(
            "First-bench cover count (players)",
            min_value=0,
            max_value=15,
            value=int(strat.get("bench_cover_min", 12)),
            step=1,
            key="strat-bench-min",
        )
        new_bench_xmins = col5.number_input(
            "First-bench cover xMins",
            min_value=0.0,
            max_value=90.0,
            value=float(strat.get("bench_cover_xmins", 65.0)),
            step=5.0,
            key="strat-bench-xmins",
        )
        new_bench_pen = col6.number_input(
            "First-bench cover penalty (pts)",
            min_value=0.0,
            max_value=10.0,
            value=float(strat.get("bench_cover_penalty", 1.5)),
            step=0.5,
            key="strat-bench-pen",
        )
        col7, col8, col9 = st.columns(3)
        new_stack_cap = col7.number_input(
            "Defensive club stack cap",
            min_value=1,
            max_value=5,
            value=int(strat.get("def_stack_cap", 2)),
            step=1,
            key="strat-stack-cap",
        )
        new_stack_pen = col8.number_input(
            "Defensive stack penalty (pts)",
            min_value=0.0,
            max_value=10.0,
            value=float(strat.get("def_stack_penalty", 1.2)),
            step=0.2,
            key="strat-stack-pen",
        )
        new_gk_friction = col9.number_input(
            "GK transfer friction (pts)",
            min_value=0.0,
            max_value=10.0,
            value=float(strat.get("gk_transfer_friction", 1.5)),
            step=0.5,
            key="strat-gk-friction",
        )
        col10, _, _ = st.columns(3)
        new_ramp_width = col10.number_input(
            "xMins risk ramp width (m)",
            min_value=0.0,
            max_value=90.0,
            value=float(strat.get("xmins_ramp_width", 30.0)),
            step=5.0,
            key="strat-xmins-ramp-width",
            help="Linear ramp width below floor (default 30m = [35m, 65m]; 0m = legacy binary step).",
        )
        updated_strat = {
            "hit_friction": float(new_hit_friction),
            "starter_xmins_floor": float(new_starter_floor),
            "starter_xmins_penalty": float(new_starter_pen),
            "xmins_ramp_width": float(new_ramp_width),
            "bench_cover_min": int(new_bench_min),
            "bench_cover_xmins": float(new_bench_xmins),
            "bench_cover_penalty": float(new_bench_pen),
            "def_stack_cap": int(new_stack_cap),
            "def_stack_penalty": float(new_stack_pen),
            "gk_transfer_friction": float(new_gk_friction),
        }
        btn_cols = st.columns(2)
        if btn_cols[0].button("Apply strategic options", key="strat-apply-btn"):
            if store is not None:
                edit(planner, store, lambda: planner.update_strategic_options(updated_strat))
            else:
                planner.update_strategic_options(updated_strat)
        if btn_cols[1].button("Reset to Research Baseline", key="strat-reset-btn"):
            for k in _STRAT_WIDGET_KEYS:
                st.session_state.pop(k, None)
            if store is not None:
                edit(planner, store, planner.reset_strategic_options)
            else:
                planner.reset_strategic_options()


def main(paths: PlannerPaths, store: PlanStore, jobs: PlannerJobs) -> None:
    planner = st.session_state["planner"]
    dataset = planner.dataset
    busy = jobs.active() is not None
    with st.container(key="planner-heading", horizontal=True, vertical_alignment="center"):
        with st.container():
            st.title("Transfer Planner")
            st.caption("Inspect Players, plan transfers, and select a legal XI.")
        if st.button("Refresh", key="refresh-data", disabled=busy):
            begin_job(planner, store, jobs, paths, refresh=True)
    if st.session_state.get("save_error"):
        st.error(st.session_state["save_error"])
        if st.session_state.get("stale_browser") and st.button("Reload latest draft", key="reload-draft"):
            st.session_state.pop("planner", None)
            st.session_state.pop("stale_browser", None)
            st.session_state.pop("save_error", None)
            st.rerun()
        if not st.session_state.get("stale_browser") and st.button("Retry saving draft", key="retry-save"):
            save(planner, store)
            st.rerun()
    if st.session_state.get("job_notice"):
        st.info(st.session_state["job_notice"])
    for arm, error in st.session_state.get("arm_errors", {}).items():
        st.warning(f"{ARM_NAMES[arm]} unavailable: {error}")
    if planner.state.get("unapplied_result"):
        with st.expander("Solver results retained from an earlier draft"):
            st.caption("Computed for different draft/data. Current edits preserved; regenerate to apply current choices.")
            st.download_button("Download retained solver results", data=json.dumps(planner.state["unapplied_result"], indent=2),
                               file_name="retained-solver-results.json", mime="application/json", key="download-retained")
    if not planner.players or len(planner.state["base_ids"]) != 15:
        st.info("Refresh to load projections and your User Squad. FPL_EMAIL and FPL_PASSWORD must be configured for squad ingestion.")
        st.stop()
    if planner.stale:
        st.warning("Saved draft uses older data. Review it, or start from refreshed User Squad before solving.")
        if st.button("Use refreshed User Squad", key="new-plan"):
            st.session_state["new_plan_confirmation"] = True
            st.rerun()
    if st.session_state.get("new_plan_confirmation"):
        with st.container(border=True):
            confirm_new_plan(dataset, store)
    controls = st.columns([1, 1, 2])
    controls[0].write(f"Start: GW{planner.state['start']} · upcoming deadline")
    end = controls[1].number_input("Horizon end", min_value=planner.state["start"], max_value=min(planner.state["start"] + 9, 38),
                                    value=planner.state["end"], step=1, key="horizon-end")
    if end != planner.state["end"]:
        edit(planner, store, lambda: planner.change_horizon(planner.state["start"], end))
    meta = dataset.get("meta") or {}
    dual_models = meta.get("models") or []
    if len(dual_models) > 1:
        active_model = planner.state.get("model") if planner.state.get("model") in dual_models else dual_models[0]
        confirmed_champ = meta.get("confirmed_champion")
        provisional_active = meta.get("provisional_active")
        model_labels = {
            confirmed_champ: "Confirmed Champion",
            provisional_active: "Provisional Active",
        }
        chosen_model = controls[0].selectbox(
            "Transfer Plan model",
            dual_models,
            index=dual_models.index(active_model),
            format_func=lambda model: f"{model} ({model_labels[model]})" if model in model_labels else model,
            key="planner-model-select",
        )
        if chosen_model != planner.state.get("model"):
            edit(planner, store, lambda: planner.set_model(chosen_model))
    scenario = controls[2].selectbox("Preview policy", list(ARM_NAMES), index=list(ARM_NAMES).index(planner.state["scenario"]),
                                    format_func=lambda arm: ARM_NAMES[arm], key="scenario-policy")
    controls[2].caption(f"Active saved policy: {ARM_NAMES[planner.state['scenario']]}")
    if scenario != planner.state["scenario"]:
        preview = planner.policy_preview(scenario)
        controls[2].caption(f"Previewing {ARM_NAMES[scenario]}; saved draft unchanged.")
        if preview and preview.week(planner.state["start"])["complete"]:
            controls[2].write(f"First GW lineup after hits: {preview.week(planner.state['start'])['projected_points']:.2f}")
        else:
            controls[2].caption("Recommendation unavailable for this horizon. Adoption creates an unsolved hold draft.")
    if scenario != planner.state["scenario"] and controls[2].button("Adopt preview policy", key="switch-scenario"):
        if planner.state["edits"] or planner.state["overrides"] or planner.state["chips"]:
            st.session_state["reset_scenario"] = scenario
            st.rerun()
        else:
            edit(planner, store, lambda: planner.reset(scenario))
    gws = list(range(planner.state["start"], planner.state["end"] + 1))
    selected = planner.state.get("selected_gw", gws[0])
    gw = st.selectbox("Gameweek", gws, index=gws.index(selected) if selected in gws else 0,
                      format_func=lambda value: f"GW{value}", key=f"gameweek-{planner.state['start']}-{planner.state['end']}-{selected}")
    if gw != planner.state.get("selected_gw"):
        planner.state["selected_gw"] = gw
        save(planner, store)
    week = planner.week(gw)
    label = "Needs recalculation" if week["needs_recalculation"] else "Draft" if planner.state["edits"] or planner.state["overrides"] else "Solver recommendation" if week["has_recommendation"] else "Unsolved hold draft"
    st.write(f"**{ARM_NAMES[planner.state['scenario']]} · GW{gw} · {label}**")
    preflight_meta = dataset.get("meta", {}).get("planner_preflight")
    if isinstance(preflight_meta, dict):
        f_status = preflight_meta.get("freshness_status")
        if f_status == "stale_remote_changed":
            st.error(STALE_CHECKOUT_MESSAGE)
        elif f_status == "unverified":
            st.warning(
                "Remote protected main freshness is unverified (GitHub unreachable). "
                "Serving locally recorded Confirmed Champion only."
            )
        comp_scores = preflight_meta.get("comparable_scores") or {}
        scores_txt = (
            ", ".join(f"{m}: {float(s):.1f}" for m, s in comp_scores.items())
            if isinstance(comp_scores, dict) and comp_scores
            else "none"
        )
        settled_gw_val = preflight_meta.get("latest_settled_gw", 0)
        verified_gw_val = preflight_meta.get("verified_prefix_end_gw", 0)
        eff_mod = preflight_meta.get("effective_model") or planner.active_model
        sel_reason = preflight_meta.get("selection_reason")
        excl_mods = preflight_meta.get("excluded_models") or []
        fb_reason = preflight_meta.get("fallback_reason")
        reason_txt = f" ({sel_reason})" if sel_reason else ""
        excl_txt = f" · Excluded: {', '.join(excl_mods)}" if excl_mods else ""
        fb_txt = f" · fallback: {fb_reason}" if fb_reason else ""
        st.caption(
            f"Serving model: {eff_mod}{reason_txt} · Freshness: {f_status or 'verified_current'} · "
            f"Settled: GW{settled_gw_val} (verified prefix GW1..{verified_gw_val}) · "
            f"Comparable net points: {scores_txt}{excl_txt}{fb_txt}"
        )
    deadline = utc_time(dataset.get("meta", {}).get("transfer_plan_deadline"))
    st.caption(f"GW{planner.state['start']} deadline: {deadline:%d %b %Y, %H:%M UTC}" if deadline else "Deadline time unavailable; refresh before acting.")
    st.caption(data_age(dataset.get("meta", {}).get("projection_generated_at")))
    inputs_updated = utc_time(dataset.get("meta", {}).get("inputs_updated_at"))
    st.caption(f"Oldest Player/User Squad/Gameweek input file update: {inputs_updated:%d %b %Y, %H:%M UTC}. File age may differ from upstream freshness." if inputs_updated else "Input data age unavailable; refresh before acting.")
    if deadline:
        if deadline <= datetime.now(timezone.utc):
            st.warning("Displayed deadline has passed. Refresh before preparing transfers.")
    active_result = planner.state["recommendations"].get(planner.state["scenario"], {})
    with st.container(key="decision-summary"):
        st.write(f"**{'Ready to review' if week['complete'] and not week['needs_recalculation'] else 'Needs attention'}** · Active {ARM_NAMES[planner.state['scenario']]} · GW{gw}")
        captain = planner.players.get(week["captain_id"], {}).get("name", "Unselected")
        vice = planner.players.get(week["vice_id"], {}).get("name", "Unselected")
        st.write(f"Captain: {captain} · Vice-captain: {vice}")
        st.write(f"Transfers: {len(week['transfers'])} · Hit cost: −{4 * week['hits']} points · Bank: £{week['bank']:.1f}m · Free Transfers: {week['ft']}")
        st.write(f"Lineup projection after hits: {week['projected_points']:.2f}" if week["complete"] else "Lineup projection unavailable until conflicts resolved.")
        strategic_audit = active_result.get("plan", {}).get("meta", {}).get("strategic_audit")
        if strategic_audit:
            audit_lines = format_strategic_audit_lines(strategic_audit)
            if audit_lines:
                with st.expander("Strategic Variance Audit", expanded=False):
                    for line in audit_lines:
                        st.text(line)
    comparison = st.expander("Compare policies and rolling a transfer", key="policy-comparison", on_change="rerun")
    if comparison.open:
        with comparison:
            st.caption(f"GW{planner.state['start']}–{planner.state['end']}. Read-only comparison; no draft changes.")
            include_expected = st.checkbox("Include Expected GW Score", key="comparison-expected", help="Enumerates appearance and autosub outcomes for every plan/week. May take several minutes; results are cached until draft or data changes.")
            st.dataframe(policy_comparison(dataset, planner.state, include_expected), hide_index=True, width="stretch")
            if not include_expected:
                st.caption("Lineup comparison ready. Include Expected GW Score to calculate appearance-aware first-week and horizon totals.")
            st.caption("Roll keeps your current User Squad, books no chips, and selects a legal XI/captain each week. Free Transfers accumulate to five.")
            st.caption("Lineup points sum starting projections plus captain and chip points, minus hits. Expected GW Score also models appearances, substitutes and vice-captain fallback.")
            st.caption("Strategic balances projection upside against variance (1.8 pt hit hurdle, 65m starter floor, bench cover, 2-defender club cap, 1.5 pt GK transfer friction). Unconstrained maximizes pure expected points with up to 1 hit per week. No Hit forbids points hits.")
            st.caption("Solver objective weights future weeks, bench, retained Free Transfers and bank. It differs from these unweighted totals; a lower first-week score may improve later weeks.")
    strategic_options_panel(planner, store)
    stop_note = active_result.get("plan", {}).get("meta", {}).get("solver_objective_note")
    if stop_note:
        st.caption(stop_note)
    for conflict in dict.fromkeys(week["conflicts"]):
        st.warning(conflict)
    scout_transfer_review(planner, store, gw)
    stale_remote = (
        isinstance(preflight_meta, dict)
        and preflight_meta.get("freshness_status") == "stale_remote_changed"
    )
    excluded_active = (
        isinstance(preflight_meta, dict)
        and (planner.active_model or "") in set(preflight_meta.get("excluded_models") or ())
    )
    unverified_non_champ = (
        isinstance(preflight_meta, dict)
        and preflight_meta.get("freshness_status") == "unverified"
        and bool(preflight_meta.get("confirmed_champion"))
        and (planner.active_model or preflight_meta.get("effective_model")) != preflight_meta.get("confirmed_champion")
    )
    actions = st.columns(3)
    if actions[0].button("Generate plan", key="generate-plan", type="primary", disabled=busy or planner.stale or stale_remote or excluded_active or unverified_non_champ or not all(row["complete"] for row in planner.weeks())):
        begin_job(planner, store, jobs, paths)
    if actions[1].button("Optimize remaining transfers", key="optimize-plan", disabled=busy or planner.stale or stale_remote or excluded_active or unverified_non_champ or not all(row["complete"] for row in planner.weeks())):
        begin_job(planner, store, jobs, paths)
    if actions[2].button("Reset to solver", key="reset-plan", disabled=not planner.recommendation_valid()):
        st.session_state["reset_scenario"] = planner.state["scenario"]
        st.rerun()
    if "reset_scenario" in st.session_state:
        with st.container(border=True):
            confirm_reset(planner, store)
    with st.container(key="workspace"):
        with st.container(key="squad-board"):
            pitch(planner, gw, week)
            st.subheader("Transfers")
            if not week["transfers"]:
                st.caption("No transfers planned for selected Gameweek.")
            for move in week["transfers"]:
                outgoing = planner.players.get(move["out"], {}).get("name", f"Player {move['out']}")
                incoming = planner.players.get(move["in"], {}).get("name", "Replacement pending")
                st.write(f"Sell {outgoing} · Add {incoming}")
            st.write(f"{'Provisional bank' if week['vacancies'] else 'Bank'}: £{week['bank']:.1f}m · Free Transfers: {week['ft']} · Hits: {week['hits']} (−{week['hits'] * 4} points)")
            st.write(f"Projected lineup points after Hits: {week['projected_points']:.2f}")
            if week["complete"]:
                st.caption(f"Expected GW Score, including appearance uncertainty: {planner.expected_score(gw):.2f}")
            chips = [row["chip"] for row in dataset.get("meta", {}).get("transfer_plan_available_chips", []) if gw in row["gws"]]
            options = [None, *dict.fromkeys(chips)]
            chip = st.selectbox("Booked chip", options, index=options.index(week["chip"]) if week["chip"] in options else 0,
                                format_func=lambda value: {None: "None", "wc": "Wildcard", "bb": "Bench Boost", "fh": "Free Hit", "tc": "Triple Captain"}[value], key=f"chip-{gw}-{week['chip']}")
            if chip != week["chip"]:
                edit(planner, store, lambda: planner.set_chip(gw, chip))
    if st.session_state.get("selected_player") is not None or st.session_state.get("replacement") is not None:
        player_inspection(planner, store, paths, gw)
