import argparse
from datetime import UTC, datetime
import json
import logging
import sys
import pandas as pd
from pathlib import Path
from typing import Any, cast

# Set up path to include root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from clients.env_loader import load_env, configure_utf8_stdio
load_env()
configure_utf8_stdio()

from features.builder import resolve_operational_processed_dir
from models import get_active_transfer_plan_model_name
from models.planner_selection import (
    StaleCheckoutError,
    resolve_weekly_planner_model,
)
from projections.exporter import pad_solver_csv_horizon
from solver.parallelism import recommended_live_solver_threads
from solver.paths import DATA_DIR
from solver.planning import (
    MAX_PLANNING_HORIZON,
    MIN_PLANNING_HORIZON,
    PLAYABLE_CHIP_STATUSES,
    RECOMMENDED_MAX_HORIZON,
    available_chips,
    chip_set_for_gw,
    chip_status_map,
    clamp_planning_horizon,
    normalize_chip_key,
    planning_gameweeks,
    resolve_default_target_gw,
    solver_options_from_plan,
)
from solver.utils import DEFAULT_PLANNING_HORIZON, load_settings
from solver.solver import prep_data, solve_multi_period_fpl
from solver.scenarios import (
    ARM_NO_HIT,
    DEFAULT_STRATEGIC_OPTIONS,
    apply_scenario_arm,
    normalize_arm_key,
)
from solver.transfer_plan import (
    LIVE_SOLVER_REL_GAP,
    format_strategic_audit_lines,
    serialize_transfer_plan,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHIP_KEYS: tuple[str, ...] = ("use_wc", "use_bb", "use_fh", "use_tc")
SUPPORTED_DYNAMIC_OVERRIDES = frozenset({
    "allowed_chip_gws",
    "banned",
    "banned_next_gw",
    "bench_cover_min",
    "bench_cover_penalty",
    "bench_cover_xmins",
    "bench_weights",
    "booked_transfers",
    "chip_limits",
    "def_stack_cap",
    "def_stack_penalty",
    "delete_tmp",
    "double_defense_pick",
    "ev_per_price_cutoff",
    "export_debug",
    "force_ft_state_lb",
    "force_ft_state_ub",
    "enabled_chip_windows",
    "force_ban_gws",
    "force_keep_gws",
    "forced_chip_gws",
    "ft_use_penalty",
    "ft_value",
    "ft_value_list",
    "future_transfer_limit",
    "gap",
    "gk_transfer_friction",
    "hit_friction",
    "hit_limit",
    "hide_transfers",
    "itb_loss_per_transfer",
    "itb_value",
    "iteration_criteria",
    "iteration_difference",
    "iteration_target",
    "keep",
    "keep_top_ev_percent",
    "locked",
    "locked_next_gw",
    "max_defenders_per_team",
    "max_players_from_team",
    "no_chip_gws",
    "no_future_transfer",
    "no_hit",
    "no_opposing_play",
    "no_transfer_by_position",
    "no_transfer_gws",
    "no_transfer_last_gws",
    "no_trs_except_wc",
    "num_iterations",
    "num_transfers",
    "objective",
    "only_booked_transfers",
    "opposing_play_group",
    "opposing_play_penalty",
    "pick_prices",
    "price_changes",
    "presolve",
    "random_seed",
    "randomized",
    "randomization_seed",
    "randomization_strength",
    "report_decay_base",
    "secs",
    "solver",
    "spare_ft_hold_weight",
    "starter_xmins_floor",
    "starter_xmins_penalty",
    "strategic_bench_cover_min",
    "strategic_bench_cover_penalty",
    "strategic_bench_cover_xmins",
    "strategic_def_stack_penalty",
    "strategic_defensive_stack_cap",
    "strategic_gk_friction_penalty",
    "strategic_hit_buffer",
    "strategic_options",
    "strategic_starter_min_xmins",
    "strategic_starter_xmins_penalty",
    "team_id",
    "team_data",
    "transfer_itb_buffer",
    "use_bb",
    "use_cmd",
    "use_fh",
    "use_tc",
    "use_wc",
    "vcap_weight",
    "verbose",
    "weekly_hit_limit",
    "xmin_lb",
    "xmins_ramp_width",
    "strategic_xmins_ramp_width",
})
BOOLEAN_DYNAMIC_OVERRIDES = frozenset({
    "delete_tmp",
    "double_defense_pick",
    "export_debug",
    "hide_transfers",
    "no_future_transfer",
    "no_hit",
    "no_opposing_play",
    "no_trs_except_wc",
    "only_booked_transfers",
    "randomized",
    "use_cmd",
    "verbose",
})


def _option_list_values(value: object, option_key: str) -> list[object]:
    if value is None:
        return []
    if isinstance(value, (str, int, float)):
        return [value]
    try:
        return list(value)  # type: ignore[arg-type]
    except TypeError as exc:
        raise ValueError(f"{option_key} must be a list") from exc


def validate_booked_chips(
    options: dict[str, object],
    next_gw: int,
    horizon: int,
    *,
    user_chips: list[dict[str, Any]] | None = None,
) -> None:
    """Validate booked chips before any solver/API work is started."""
    if next_gw < 1 or next_gw > 38:
        raise ValueError(f"next gameweek must be between 1 and 38, got {next_gw}")
    if horizon < 1:
        raise ValueError(f"horizon must be at least 1, got {horizon}")

    chip_status = chip_status_map(user_chips) if user_chips else {}

    planning_gameweeks = set(range(next_gw, min(39, next_gw + horizon)))
    used_gameweeks: dict[int, str] = {}
    for chip_key in CHIP_KEYS:
        seen_for_chip: set[int] = set()
        seen_sets_for_chip: dict[int, int] = {}
        short = normalize_chip_key(chip_key.removeprefix("use_"))
        for raw_gameweek in _option_list_values(options.get(chip_key), chip_key):
            if isinstance(raw_gameweek, bool):
                raise ValueError(f"{chip_key} contains invalid gameweek {raw_gameweek!r}")
            try:
                gameweek = int(cast(Any, raw_gameweek))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{chip_key} contains invalid gameweek {raw_gameweek!r}") from exc
            if gameweek not in planning_gameweeks:
                first_gw = min(planning_gameweeks)
                last_gw = max(planning_gameweeks)
                raise ValueError(
                    f"{chip_key} uses GW{gameweek}, outside planning horizon GW{first_gw}-GW{last_gw}"
                )
            if gameweek in seen_for_chip:
                raise ValueError(f"{chip_key} is booked more than once for GW{gameweek}")
            cset = chip_set_for_gw(gameweek)
            if cset in seen_sets_for_chip:
                raise ValueError(
                    f"{chip_key} is booked more than once in Chip Set {cset} "
                    f"(GW{seen_sets_for_chip[cset]} and GW{gameweek})"
                )
            if chip_status and short is not None:
                status = chip_status.get((short, cset))
                if status not in PLAYABLE_CHIP_STATUSES:
                    detail = f"status: {status}" if status is not None else "missing from chip inventory"
                    raise ValueError(
                        f"{chip_key} Set {cset} (GW{gameweek}) is not available ({detail})"
                    )
            if gameweek in used_gameweeks:
                raise ValueError(
                    f"{chip_key} conflicts with {used_gameweeks[gameweek]}: "
                    f"at most one chip may be booked in GW{gameweek}"
                )
            seen_for_chip.add(gameweek)
            seen_sets_for_chip[cset] = gameweek
            used_gameweeks[gameweek] = chip_key


def booked_chips_from_options(options: dict[str, object]) -> dict[str, list[int]]:
    chips: dict[str, list[int]] = {}
    for chip_key in CHIP_KEYS:
        chips[chip_key] = []
        for raw in _option_list_values(options.get(chip_key), chip_key):
            try:
                chips[chip_key].append(int(cast(Any, raw)))
            except (TypeError, ValueError):
                continue
    return chips


def transfer_plan_options_for_dashboard(
    booked_chips: dict[str, list[int]],
    horizon: int,
    *,
    enabled_chips: list[dict[str, object]] | None = None,
    force_keep: list[dict[str, object]] | None = None,
    force_ban: list[dict[str, object]] | None = None,
    available: list[dict[str, object]] | None = None,
    target_gw: int = 1,
    datasource: str | None = None,
) -> dict[str, object]:
    options = load_settings()
    horizon = clamp_planning_horizon(horizon)
    gws = planning_gameweeks(target_gw, horizon)
    chips = solver_options_from_plan(
        booked_chips=booked_chips,
        enabled_chips=enabled_chips or [],
        force_keep=force_keep or [],
        force_ban=force_ban or [],
        planning_gws=gws,
        available=available if available is not None else available_chips(gws, []),
        horizon=horizon,
    )
    options.update(chips)
    keep_ids = {int(pid) for pid, _gw in chips.get("force_keep_gws") or []}
    existing_keep = {int(pid) for pid in (options.get("keep") or [])}
    options["keep"] = list(existing_keep | keep_ids)
    options["datasource"] = datasource or get_active_transfer_plan_model_name()
    return options


def execute_transfer_plan(
    options: dict[str, Any],
    *,
    processed_dir: Path,
    target_gw: int,
    solution_path: Path,
) -> dict:
    """Run MILP and write a JSON-safe Transfer Plan."""
    horizon = clamp_planning_horizon(int(options.get("horizon", DEFAULT_PLANNING_HORIZON)))
    options["horizon"] = horizon
    if "gap" not in options:
        options["gap"] = LIVE_SOLVER_REL_GAP
    if "threads" not in options and options.get("parallel") != "off":
        t = recommended_live_solver_threads(concurrent_arms=1)
        options["threads"] = t
        options["parallel"] = "on" if t > 1 else "off"
    validate_booked_chips(options, target_gw, horizon)
    options["override_next_gw"] = target_gw

    if options.get("preseason", False):
        logger.info(f"Solving for Preseason starting from GW {target_gw}...")
        my_data = {"picks": [], "chips": [], "transfers": {"limit": None, "cost": 4, "bank": 1000, "value": 0}}
    elif options.get("parent_state") or options.get("parentNode"):
        logger.info(f"Loading squad picks and state from parent node for GW {target_gw}...")
        parent_data = cast(dict[str, Any], options.get("parent_state") or options.get("parentNode") or {})
        my_data = build_my_data_from_parent_state(parent_data, processed_dir)
    else:
        logger.info("Loading current squad picks and state from processed Parquet...")
        my_data = build_my_data_from_parquet(processed_dir)
    if not options.get("preseason", False) and my_data.get("chips"):
        validate_booked_chips(options, target_gw, horizon, user_chips=my_data["chips"])

    logger.info(f"Preparing solver data using projections from '{options['datasource']}.csv'...")
    pad_solver_csv_horizon(DATA_DIR / f"{options['datasource']}.csv", target_gw, horizon)
    for key, filename in (("fpl_bootstrap", "bootstrap_static.json"), ("fpl_fixtures", "fixtures_all.json")):
        if key not in options:
            raw_path = DATA_DIR / "raw" / filename
            if raw_path.exists():
                try:
                    options[key] = json.loads(raw_path.read_text(encoding="utf-8"))
                except Exception:
                    pass
    solver_data = prep_data(my_data, options)
    logger.info("Executing MILP solver...")
    solutions = solve_multi_period_fpl(solver_data, options)
    best_sol = solutions[0] if isinstance(solutions, list) and solutions else {}
    plan = serialize_transfer_plan(
        best_sol,
        champion=str(options.get("datasource") or get_active_transfer_plan_model_name()),
        horizon=horizon,
        next_gw=target_gw,
        decay_base=float(options.get("decay_base", 0.85)),
        booked_chips=booked_chips_from_options(options),
        preflight=options.get("planner_preflight"),
        base_model=str(options["base_model"]) if options.get("base_model") else None,
        target_gw_deadline=str(options["target_gw_deadline"]) if options.get("target_gw_deadline") else None,
    )
    solution_path.parent.mkdir(parents=True, exist_ok=True)
    with open(solution_path, "w", encoding="utf-8") as f:
        json.dump(plan, f, indent=2)
    logger.info(f"Saved Transfer Plan to {solution_path}")
    return plan


LIST_DYNAMIC_OVERRIDES = frozenset(CHIP_KEYS) | {"locked", "banned", "keep"}


def _parse_list_tokens(raw_tokens: list[str]) -> list[int | str]:
    items: list[int | str] = []
    for token in raw_tokens:
        for part in str(token).split(","):
            stripped = part.strip()
            if stripped:
                items.append(int(stripped) if stripped.isdigit() else stripped)
    return items


def _apply_dynamic_overrides(options: dict[str, object], unknown: list[str]) -> None:
    """Apply supported solver overrides and reject typos before solving."""
    seen_list_keys: set[str] = set()
    i = 0
    while i < len(unknown):
        arg = unknown[i]
        if not arg.startswith("--"):
            raise ValueError(f"Unsupported positional argument: {arg}")
        key = arg[2:]
        value: str | None = None
        if "=" in key:
            key, value = key.split("=", 1)
        key = key.replace("-", "_")
        if key not in SUPPORTED_DYNAMIC_OVERRIDES:
            raise ValueError(f"Unsupported solver option '--{key}'")
        if key in LIST_DYNAMIC_OVERRIDES:
            raw_tokens: list[str] = []
            if value is not None:
                raw_tokens.append(value)
            else:
                while i + 1 < len(unknown) and not unknown[i + 1].startswith("--"):
                    raw_tokens.append(unknown[i + 1])
                    i += 1
            if not raw_tokens:
                raise ValueError(f"Solver option '--{key}' requires a value")
            parsed_items = _parse_list_tokens(raw_tokens)
            if key not in seen_list_keys:
                options[key] = parsed_items
                seen_list_keys.add(key)
            else:
                existing = options.get(key)
                if isinstance(existing, list):
                    existing.extend(parsed_items)
                else:
                    options[key] = _option_list_values(existing, key) + parsed_items
            i += 1
            continue
        if value is None and i + 1 < len(unknown) and not unknown[i + 1].startswith("--"):
            value = unknown[i + 1]
            i += 1
        if value is None:
            if key in BOOLEAN_DYNAMIC_OVERRIDES:
                options[key] = True
            else:
                raise ValueError(f"Solver option '--{key}' requires a value")
        elif value.lower() in {"true", "false"}:
            options[key] = value.lower() == "true"
        elif value.isdigit():
            options[key] = int(value)
        else:
            try:
                options[key] = float(value)
            except ValueError:
                options[key] = value
        i += 1
    if options.get("no_hit"):
        options["weekly_hit_limit"] = 0



def _load_user_chips(processed_dir: Path) -> list[dict[str, object]]:
    chips_path = processed_dir / "user_chips.parquet"
    chips: list[dict[str, object]] = []
    if not chips_path.exists():
        return chips
    try:
        df_chips = pd.read_parquet(chips_path)
    except Exception:
        return chips
    for _, chip_row in df_chips.iterrows():
        name = str(chip_row.get("name") or chip_row.get("chip") or "")
        status = str(chip_row.get("status") or "")
        chips.append({
            "chip": chip_row.get("chip"),
            "name": name,
            "status": status,
            "status_for_entry": status,
            "chip_set": chip_row.get("chip_set"),
            "start_event": chip_row.get("start_event"),
            "stop_event": chip_row.get("stop_event"),
            "number": chip_row.get("number"),
        })
    return chips


def build_my_data_from_parquet(processed_dir: Path) -> dict:
    """Loads squad picks and user state from processed Parquet files to form the my_data dict."""
    picks_path = processed_dir / "user_picks.parquet"
    state_path = processed_dir / "user_state.parquet"
    players_path = processed_dir / "players.parquet"
    
    if not picks_path.exists() or not state_path.exists() or not players_path.exists():
        raise FileNotFoundError(
            "Squad picks or state Parquet files not found. "
            "Please run 'python -m commands.refresh_data' with FPL credentials set to retrieve your team squad."
        )
        
    df_picks = pd.read_parquet(picks_path)
    df_state = pd.read_parquet(state_path)
    df_players = pd.read_parquet(players_path)
    chips = _load_user_chips(processed_dir)
    
    # Map player_id to position_id
    player_pos_map = df_players.set_index("id")["position_id"].to_dict()
    
    picks_list = []
    for row in df_picks.to_dict(orient="records"):
        pid = int(row["player_id"])
        picks_list.append({
            "element": pid,
            "purchase_price": int(row["purchase_price"]),
            "selling_price": int(row["selling_price"]),
            "element_type": player_pos_map.get(pid, 3)
        })
        
    state_row = df_state.to_dict(orient="records")[0]
    
    # Transfers limit/free transfers (preserve pre-transfer limit + made when stored)
    raw_ft = state_row.get("free_transfers")
    raw_limit = state_row.get("free_transfers_limit")
    raw_made = state_row.get("transfers_made")
    if raw_limit is not None and not bool(pd.isna(raw_limit)):
        limit: int | None = int(raw_limit)
        made = 0 if raw_made is None or bool(pd.isna(raw_made)) else int(raw_made)
    else:
        limit = None if raw_ft is None or bool(pd.isna(raw_ft)) else int(raw_ft)
        made = 0
    
    return {
        "chips": chips,
        "picks": picks_list,
        "team_id": int(state_row["entry_id"]),
        "transfers": {
            "bank": int(state_row["bank"]),
            "limit": limit,
            "made": made,
        }
    }


def build_my_data_from_parent_state(parent_state: dict[str, Any], processed_dir: Path) -> dict:
    """Builds my_data dictionary using a parent decision node's accumulated squad and bank state."""
    players_path = processed_dir / "players.parquet"
    picks_path = processed_dir / "user_picks.parquet"

    if not players_path.exists():
        raise FileNotFoundError(f"Players Parquet not found in {processed_dir}")

    df_players = pd.read_parquet(players_path)
    player_pos_map = df_players.set_index("id")["position_id"].to_dict()
    player_cost_map = (
        df_players.set_index("id")["now_cost"].to_dict()
        if "now_cost" in df_players.columns
        else {}
    )

    live_sell_map: dict[int, int] = {}
    if picks_path.exists():
        try:
            df_picks = pd.read_parquet(picks_path)
            for r in df_picks.to_dict(orient="records"):
                live_sell_map[int(r["player_id"])] = int(r["selling_price"])
        except Exception:
            pass

    # Extract player IDs from parent node lineup slots
    raw_slots = (parent_state.get("lineup") or {}).get("slots") or parent_state.get("slots")
    slot_pids: list[int] = []
    if isinstance(raw_slots, dict):
        for pid in raw_slots.values():
            try:
                slot_pids.append(int(pid))
            except (ValueError, TypeError):
                pass
    elif isinstance(raw_slots, list):
        for pid in raw_slots:
            try:
                slot_pids.append(int(pid))
            except (ValueError, TypeError):
                pass

    if len(slot_pids) < 15:
        logger.warning(
            f"Parent state had {len(slot_pids)} players (<15); falling back to live parquet squad."
        )
        return build_my_data_from_parquet(processed_dir)

    picks_list = []
    for pid in slot_pids[:15]:
        cost = player_cost_map.get(pid, 50)
        sell_price = live_sell_map.get(pid, cost)
        picks_list.append({
            "element": pid,
            "purchase_price": cost,
            "selling_price": sell_price,
            "element_type": player_pos_map.get(pid, 3),
        })

    eval_data = parent_state.get("evaluation") or {}
    bank_millions = float(
        eval_data.get("bankRemaining")
        or parent_state.get("bankRemaining")
        or parent_state.get("bank")
        or 0.0
    )
    bank_tenths = max(0, int(round(bank_millions * 10)))
    free_transfers = int(eval_data.get("freeTransfersNext", parent_state.get("freeTransfersNext", parent_state.get("ft", 1))))
    free_transfers = max(0, min(5, free_transfers))
    raw_limit = eval_data.get("freeTransfersLimit", parent_state.get("freeTransfersLimit"))
    raw_made = eval_data.get("transfersMade", parent_state.get("transfersMade", 0))
    ft_limit = max(0, min(5, int(raw_limit))) if raw_limit is not None else free_transfers
    ft_made = max(0, int(raw_made or 0)) if raw_limit is not None else 0

    chips = _load_user_chips(processed_dir)

    return {
        "chips": chips,
        "picks": picks_list,
        "team_id": 1,
        "transfers": {
            "bank": bank_tenths,
            "limit": ft_limit,
            "made": ft_made,
        },
    }


def _print_plan_audit(plan: dict[str, Any]) -> None:
    audit_lines = format_strategic_audit_lines((plan.get("meta") or {}).get("strategic_audit"))
    if audit_lines:
        print("\n".join(audit_lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the FPL MILP optimization solver.")
    parser.add_argument(
        "--horizon",
        type=int,
        default=DEFAULT_PLANNING_HORIZON,
        help=f"Planning Horizon length ({MIN_PLANNING_HORIZON}-{MAX_PLANNING_HORIZON}, default {DEFAULT_PLANNING_HORIZON})",
    )
    parser.add_argument(
        "--model",
        type=str,
        help="Projections model name to use as datasource (default: Provisional Active else Confirmed Champion)",
    )
    parser.add_argument(
        "--champion",
        action="store_true",
        help="Explicitly use active Confirmed Champion model projections",
    )
    parser.add_argument(
        "--arm",
        choices=["strategic", "unconstrained", "no_hit", "no-hit", "optimal", "conservative"],
        default="strategic",
        help="Scenario arm to solve when not running --scenarios (default: strategic)",
    )
    parser.add_argument(
        "--no_hit",
        "--no-hit",
        action="store_true",
        default=False,
        help="Disallow points hits across the horizon (sets arm to no_hit, weekly_hit_limit=0)",
    )
    parser.add_argument(
        "--allow_hits",
        "--allow-hits",
        action="store_true",
        default=False,
        help="Allow points hits across the horizon (sets weekly_hit_limit=1 unless --hit-limit specified)",
    )
    parser.add_argument(
        "--hit_limit",
        "--hit-limit",
        "--weekly_hit_limit",
        "--weekly-hit-limit",
        type=int,
        default=None,
        help="Maximum allowed hits per gameweek",
    )
    parser.add_argument(
        "--hit-friction",
        "--strategic-hit-buffer",
        dest="hit_friction",
        type=float,
        default=None,
        help="Strategic variance control: minimum net-gain hurdle (pts) for paid transfers (default: 1.8)",
    )
    parser.add_argument(
        "--starter-xmins-floor",
        "--strategic-starter-min-xmins",
        dest="starter_xmins_floor",
        type=float,
        default=None,
        help="Strategic variance control: expected minutes floor for starting XI (default: 65.0)",
    )
    parser.add_argument(
        "--starter-xmins-penalty",
        "--strategic-starter-xmins-penalty",
        dest="starter_xmins_penalty",
        type=float,
        default=None,
        help="Strategic variance control: objective penalty per starter below floor (default: 10.0)",
    )
    parser.add_argument(
        "--xmins-ramp-width",
        "--xmins_ramp_width",
        "--strategic-xmins-ramp-width",
        dest="xmins_ramp_width",
        type=float,
        default=None,
        help="Strategic variance control: linear xMins risk ramp width below floor (default: 30.0 = [35m, 65m]; 0 = legacy binary step)",
    )
    parser.add_argument(
        "--bench-cover-min",
        "--strategic-bench-cover-min",
        dest="bench_cover_min",
        type=int,
        default=None,
        help="Strategic variance control: minimum active squad players with xMins >= bench_cover_xmins (default: 12)",
    )
    parser.add_argument(
        "--bench-cover-xmins",
        "--strategic-bench-cover-xmins",
        dest="bench_cover_xmins",
        type=float,
        default=None,
        help="Strategic variance control: minimum xMins for 1st outfield bench player (default: 65.0)",
    )
    parser.add_argument(
        "--bench-cover-penalty",
        "--strategic-bench-cover-penalty",
        dest="bench_cover_penalty",
        type=float,
        default=None,
        help="Strategic variance control: objective penalty per bench cover shortfall (default: 1.5)",
    )
    parser.add_argument(
        "--def-stack-cap",
        "--strategic-defensive-stack-cap",
        dest="def_stack_cap",
        type=int,
        default=None,
        help="Strategic variance control: max starting defenders + GK from same club (default: 2)",
    )
    parser.add_argument(
        "--def-stack-penalty",
        "--strategic-def-stack-penalty",
        dest="def_stack_penalty",
        type=float,
        default=None,
        help="Strategic variance control: objective penalty per defensive club stack breach (default: 1.2)",
    )
    parser.add_argument(
        "--gk-transfer-friction",
        "--strategic-gk-friction-penalty",
        dest="gk_transfer_friction",
        type=float,
        default=None,
        help="Strategic variance control: penalty (pts) per non-chip GK transfer (default: 1.5)",
    )
    parser.add_argument(
        "--spare-ft-hold-weight",
        "--spare_ft_hold_weight",
        dest="spare_ft_hold_weight",
        type=float,
        default=None,
        help="Strategic FT control: weekly unscaled spare-FT hold weight (default: 0.15)",
    )
    parser.add_argument("--decay_base", type=float, help="Decay multiplier for later gameweeks")
    parser.add_argument("--hit_cost", type=float, help="Points cost applied to each paid transfer")
    parser.add_argument(
        "--gap",
        type=float,
        default=0.0,
        help="Relative Solver Objective gap (default 0.0 = full proof)",
    )
    parser.add_argument("--preseason", action="store_true", help="Solve for a blank preseason squad selection")
    parser.add_argument(
        "--single",
        action="store_true",
        default=True,
        help="Solve a single transfer plan (default: True)",
    )
    parser.add_argument(
        "--scenarios",
        action="store_true",
        default=False,
        help="Solve all 3 canonical arms (Strategic, Unconstrained, No Hit) instead of a single arm",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-solve even if input digest matches cache",
    )
    parser.add_argument("--target_gw", type=int, help="Target Gameweek to start optimization from")
    parser.add_argument(
        "--xmins_override",
        "--xmins-override",
        type=Path,
        default=None,
        dest="xmins_override",
        help="Optional CSV of external player xMins predictions to project and solve against",
    )
    parser.add_argument(
        "--pin-reviewed-model",
        "--pin_reviewed_model",
        type=str,
        default=None,
        dest="pin_reviewed_model",
        help="Pin the reviewed base model for an injury-audit minutes-correction rerun",
    )
    parser.add_argument(
        "--rerun",
        action="store_true",
        default=False,
        help="Mark this invocation as a Step 6 injury-audit rerun pinning meta.reviewed_base_model from data/solution.json",
    )
    parser.add_argument(
        "--evidence-dir",
        "--evidence_dir",
        type=Path,
        default=None,
        dest="evidence_dir",
        help="Optional validation evidence directory containing latest_scorecard.json and exclusions.jsonl",
    )
    parser.add_argument(
        "--check-remote-main",
        "--check_remote_main",
        action="store_true",
        default=False,
        dest="check_remote_main",
        help="Verify local config/model_selection.json against protected origin/main before solving",
    )
    parser.add_argument(
        "--remote-main-path",
        "--remote_main_path",
        type=Path,
        default=None,
        dest="remote_main_path",
        help="Optional path to remote main checkout or selection JSON for freshness verification",
    )
    args, unknown = parser.parse_known_args()
    
    # 1. Load configuration settings
    options = load_settings()
    
    # Apply CLI overrides
    clamped_horizon = clamp_planning_horizon(args.horizon)
    if clamped_horizon != args.horizon:
        logger.warning(
            "--horizon %s exceeds max %s; using %s",
            args.horizon,
            MAX_PLANNING_HORIZON,
            clamped_horizon,
        )
    if clamped_horizon > RECOMMENDED_MAX_HORIZON and (args.gap is None or args.gap == 0.0):
        logger.info(
            "Planning horizon %s exceeds recommended boundary (%s GW). Consider --gap 0.002 to reduce solve time.",
            clamped_horizon,
            RECOMMENDED_MAX_HORIZON,
        )
    options["horizon"] = clamped_horizon
    try:
        _apply_dynamic_overrides(options, unknown)
    except ValueError as exc:
        parser.error(str(exc))

    if args.decay_base is not None:
        options["decay_base"] = args.decay_base

    strategic_cli_overrides = {
        k: getattr(args, k)
        for k in DEFAULT_STRATEGIC_OPTIONS
        if getattr(args, k, None) is not None
    }
    selected_arm = ARM_NO_HIT if args.no_hit else normalize_arm_key(args.arm)
    options = apply_scenario_arm(options, selected_arm, strategic_options=strategic_cli_overrides)

    # Explicit hit overrides from CLI
    if args.hit_limit is not None:
        options["weekly_hit_limit"] = args.hit_limit
    elif args.allow_hits:
        options["weekly_hit_limit"] = 1

    if args.preseason:
        options["preseason"] = True
    if args.hit_cost is not None:
        options["hit_cost"] = args.hit_cost
    options["gap"] = args.gap if args.gap is not None else 0.0

    processed_dir = resolve_operational_processed_dir(PROJECT_ROOT)

    # Load target gameweek from processed parquet
    if args.target_gw is not None:
        target_gw = args.target_gw
    elif options.get("preseason", False):
        target_gw = 1
    else:
        target_gw = resolve_default_target_gw(processed_dir)
        
    options["override_next_gw"] = target_gw

    target_gw_deadline: str | None = None
    gw_parquet = processed_dir / "gameweeks.parquet"
    if gw_parquet.is_file():
        try:
            df_gw = pd.read_parquet(gw_parquet)
            if {"id", "deadline_time"}.issubset(df_gw.columns):
                dl_rows = df_gw.loc[df_gw["id"] == int(target_gw), "deadline_time"]
                if not dl_rows.empty and pd.notna(dl_rows.iloc[0]):
                    target_gw_deadline = str(dl_rows.iloc[0])
        except Exception:
            target_gw_deadline = None

    is_rerun = bool(args.rerun or args.pin_reviewed_model)
    prior_sol_path = (PROJECT_ROOT / "data" / "solution.json") if is_rerun else None
    try:
        preflight = resolve_weekly_planner_model(
            evidence_dir=args.evidence_dir,
            processed_dir=processed_dir,
            override_model=args.model,
            force_champion=bool(args.champion),
            pinned_review_model=args.pin_reviewed_model,
            is_rerun=is_rerun,
            target_gw=target_gw,
            prior_solution_path=prior_sol_path,
            remote_main_path=args.remote_main_path,
            check_remote=True if args.check_remote_main else None,
            sync_evidence=(args.evidence_dir is None),
            now_utc=datetime.now(UTC),
        )
    except StaleCheckoutError as exc:
        logger.error(str(exc))
        print(str(exc), file=sys.stderr)
        sys.exit(1)
    except ValueError as exc:
        parser.error(str(exc))

    for line in preflight.format_preflight_lines():
        logger.info(line)

    base_model = preflight.effective_model
    options["datasource"] = base_model
    options["base_model"] = base_model
    options["planner_preflight"] = preflight
    if target_gw_deadline is not None:
        options["target_gw_deadline"] = target_gw_deadline

    if args.xmins_override is not None:
        from commands.run_model import generate_model_projections

        datasource_stem = f"{base_model}_external_xmins"
        logger.info(
            "Generating projections using external xMins from %s for datasource '%s'...",
            args.xmins_override,
            datasource_stem,
        )
        generate_model_projections(
            model_name=base_model,
            target_gw=target_gw,
            horizon=options["horizon"],
            xmins_override=args.xmins_override,
            output_name=datasource_stem,
            processed_dir=processed_dir,
        )
        options["datasource"] = datasource_stem

    if not args.scenarios:
        try:
            plan = execute_transfer_plan(
                options,
                processed_dir=processed_dir,
                target_gw=target_gw,
                solution_path=PROJECT_ROOT / "data" / "solution.json",
            )
        except ValueError as exc:
            logger.error(f"Invalid chip configuration: {exc}")
            sys.exit(1)
        except FileNotFoundError as e:
            logger.error(e)
            sys.exit(1)
        except Exception as e:
            logger.error(f"Failed to prepare or solve Transfer Plan: {e}")
            sys.exit(1)

        logger.info("Solver run complete!")
        note = (plan.get("meta") or {}).get("solver_objective_note")
        if note:
            print(note)
        if plan.get("summary"):
            print("\n" + "="*50)
            print("RECOMMENDED SQUAD & TRANSFER PLAN")
            print("="*50)
            print(plan["summary"])
            print("="*50 + "\n")
        _print_plan_audit(plan)
    else:
        from commands.transfer_plan_scenarios import UserSquadRequired, execute_transfer_plan_scenarios

        def on_progress(partial: dict[str, Any]) -> None:
            meta = partial.get("meta") or {}
            done = len(meta.get("completed_arms") or [])
            total = len(meta.get("arms") or [])
            scenarios = partial.get("scenarios") or []
            if scenarios:
                latest = scenarios[-1]
                print(
                    f"[{done}/{total}] Solved {latest.get('name', 'Arm')} · "
                    f"Σ Expected GW Score: {float(latest.get('horizon_egs') or 0.0):.1f}"
                )

        try:
            validate_booked_chips(options, target_gw, options["horizon"])
            booked = booked_chips_from_options(options)
            scenario_kwargs: dict[str, Any] = {
                "processed_dir": processed_dir,
                "target_gw": target_gw,
                "horizon": options["horizon"],
                "force": args.force,
                "gap": options["gap"],
                "on_progress": on_progress,
                "datasource": str(options["datasource"]),
                "xmins_override": args.xmins_override,
                "strategic_options": options.get("strategic_options"),
                "preflight": preflight,
            }
            if any(booked.values()):
                scenario_kwargs["booked_chips"] = booked
            payload = execute_transfer_plan_scenarios(**scenario_kwargs)
        except ValueError as exc:
            logger.error(f"Invalid chip configuration: {exc}")
            sys.exit(1)
        except UserSquadRequired as exc:
            logger.warning(f"{exc}")
            print(f"\n{exc}\nRun with --preseason for a blank squad, or refresh with FPL credentials.\n")
            sys.exit(1)
        except Exception as e:
            logger.error(f"Failed to execute 3-arm Transfer Plan: {e}")
            sys.exit(1)

        from_cache = payload.get("from_cache", False)
        if from_cache:
            digest_str = str(payload.get("meta", {}).get("data_digest", ""))[:8]
            print(f"Loaded cached 3-arm Transfer Plan (proven gap 0.0, digest: {digest_str}).")

        scenarios = payload.get("scenarios") or []
        print("\n" + "=" * 50)
        print("TRANSFER PLAN SCENARIOS (3 ARMS RANKED)")
        print("=" * 50)
        for s in scenarios:
            name = str(s.get("name"))
            rank = s.get("rank")
            score = float(s.get("horizon_egs") or 0.0)
            plan_obj = s.get("plan") or {}
            weeks = plan_obj.get("weeks") or []
            w1 = weeks[0] if weeks else {}
            buys = [str(b.get("name") or "") for b in (w1.get("buy") or []) if isinstance(b, dict) and b.get("name")]
            sells = [str(b.get("name") or "") for b in (w1.get("sell") or []) if isinstance(b, dict) and b.get("name")]
            moves = f"+{', '.join(buys)} / -{', '.join(sells)}" if buys or sells else "Roll FT"
            print(f"Rank {rank}: {name:<14} | Σ EGS: {score:5.1f} | Hits: {w1.get('hits', 0)} | Start: {moves}")
        print("=" * 50 + "\n")

        if scenarios:
            top_plan = scenarios[0].get("plan") or {}
            if top_plan.get("summary"):
                print("=" * 50)
                print(f"RECOMMENDED SQUAD & PLAN ({scenarios[0].get('name', 'Rank 1')})")
                print("=" * 50)
                print(top_plan["summary"])
                print("=" * 50 + "\n")
            _print_plan_audit(top_plan)


if __name__ == "__main__":
    main()
