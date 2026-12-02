"""JSON-safe Transfer Plan from a MILP solution."""

from __future__ import annotations

import math
from typing import Any, Mapping, cast

import pandas as pd

from models.planner_selection import strip_external_xmins_suffix

LIVE_SOLVER_REL_GAP = 0.0
PROVEN_SOLVER_REL_GAP = 1e-4
WITHIN_ONE_PERCENT = "Within 1% of the best Solver Objective."


def solver_objective_stop_note(
    rel_gap: float | None,
    *,
    target_gap: float,
    model_status: str,
    time_limit_secs: int,
) -> str | None:
    """Sentence when a live Transfer Plan stops short of a proven Solver Objective."""
    if rel_gap is None:
        return None
    gap = float(rel_gap)
    if not math.isfinite(gap) or gap <= PROVEN_SOLVER_REL_GAP:
        return None
    target = float(target_gap)
    if gap <= target + 1e-12:
        if abs(target - 0.01) < 1e-12:
            return WITHIN_ONE_PERCENT
        shown = f"{target * 100:.1f}".rstrip("0").rstrip(".")
        return f"Within {shown}% of the best Solver Objective."
    if model_status == "Time limit reached":
        minutes = max(int(time_limit_secs) // 60, 0)
        return f"Stopped at {minutes} min, {gap * 100:.1f}% from the best Solver Objective."
    return None


def _json_value(value: Any) -> Any:
    if value is None:
        return None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        return round(float(value), 4)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, str):
        return value
    return value


def _chip(raw: Any) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip()
    return text or None


def _player_move(row: pd.Series) -> dict[str, Any]:
    return {"id": _json_value(row["id"]), "name": str(row["name"])}


def serialize_transfer_plan(
    solution: dict[str, Any],
    *,
    champion: str,
    horizon: int,
    next_gw: int,
    decay_base: float,
    booked_chips: dict[str, list[int]] | None = None,
    preflight: Any | None = None,
    base_model: str | None = None,
    target_gw_deadline: str | None = None,
) -> dict[str, Any]:
    picks = solution.get("picks")
    if not isinstance(picks, pd.DataFrame) or picks.empty or "week" not in picks.columns:
        weeks: list[dict[str, Any]] = []
    else:
        weeks = _weeks_from_picks(picks, solution.get("statistics") or {})

    chips = booked_chips or {}
    meta: dict[str, Any] = {
        "champion": champion,
        "horizon": int(horizon),
        "next_gw": int(next_gw),
        "decay_base": _json_value(decay_base),
        "solver_objective": _json_value(solution.get("score")),
        "total_xp": _json_value(solution.get("total_xp")),
        "booked_chips": {
            "use_wc": [int(g) for g in chips.get("use_wc", [])],
            "use_bb": [int(g) for g in chips.get("use_bb", [])],
            "use_fh": [int(g) for g in chips.get("use_fh", [])],
            "use_tc": [int(g) for g in chips.get("use_tc", [])],
        },
    }
    if preflight is not None or base_model is not None:
        to_dict_fn = getattr(preflight, "to_dict", None)
        if callable(to_dict_fn):
            p_dict: dict[str, Any] = dict(cast(Mapping[str, Any], to_dict_fn()))
        elif isinstance(preflight, Mapping):
            p_dict = {str(k): v for k, v in preflight.items()}
        else:
            p_dict = {}
        raw_base = base_model or p_dict.get("effective_model") or champion
        clean_base = strip_external_xmins_suffix(str(raw_base))
        meta["reviewed_base_model"] = clean_base
        meta["base_model"] = clean_base
        meta["model_override"] = bool(p_dict.get("override_applied", False))
        meta["pinned_for_rerun"] = bool(p_dict.get("pinned_for_rerun", False))
        meta["selection_reason"] = p_dict.get("selection_reason")
        meta["freshness_status"] = p_dict.get("freshness_status")
        meta["comparable_scores"] = {
            str(k): _json_value(v) for k, v in dict(p_dict.get("comparable_scores") or {}).items()
        }
        meta["latest_settled_gw"] = p_dict.get("latest_settled_gw")
        meta["verified_prefix_end_gw"] = p_dict.get("verified_prefix_end_gw")
        meta["scorecard_hash"] = p_dict.get("scorecard_hash")
        meta["fallback_reason"] = p_dict.get("fallback_reason")
        if p_dict.get("confirmed_champion"):
            meta["confirmed_champion"] = str(p_dict["confirmed_champion"])
    if target_gw_deadline is not None:
        meta["target_gw_deadline"] = str(target_gw_deadline)
    if solution.get("strategic_audit"):
        meta["strategic_audit"] = solution["strategic_audit"]
    note = solver_objective_stop_note(
        solution.get("solver_rel_gap"),
        target_gap=float(solution.get("solver_gap_target") or 0),
        model_status=str(solution.get("solver_model_status") or ""),
        time_limit_secs=int(solution.get("solver_time_limit_secs") or 0),
    )
    if note:
        meta["solver_objective_note"] = note
    return {
        "meta": meta,
        "weeks": weeks,
        "summary": str(solution.get("summary") or ""),
    }


def format_strategic_audit_lines(audit: Mapping[str, Any] | None) -> list[str]:
    """Format human-readable CLI / UI audit summary lines from strategic_audit."""
    if not audit or not audit.get("enabled"):
        return []
    params = audit.get("parameters") or {}
    lines = [
        "=" * 50,
        "STRATEGIC VARIANCE AUDIT",
        "=" * 50,
    ]
    eff_hurdle = params.get("effective_hit_cost", 5.8)
    hits = audit.get("total_hits", 0)
    scale = float(params.get("horizon_scale", 1.0))
    scale_note = f" (scale: {scale:.2f}x)" if abs(scale - 1.0) > 0.01 else ""
    lines.append(f"• Hit Hurdle: {eff_hurdle:.1f} xP ({hits} paid hits across horizon){scale_note}")

    ft_sched = params.get("ft_schedule")
    if ft_sched and isinstance(ft_sched, dict):
        sched_str = ", ".join(
            f"{k}FT={float(v):.1f}"
            for k, v in sorted(ft_sched.items(), key=lambda x: int(x[0]) if str(x[0]).isdigit() else str(x[0]))
        )
        lines.append(f"• Free Transfer Values: {sched_str}")

    sub_floor = audit.get("sub_floor_starters") or []
    floor_val = float(params.get("starter_xmins_floor", 65.0))
    ramp_w = float(params.get("xmins_ramp_width", 0.0) or 0.0)
    if sub_floor:
        details = ", ".join(
            f"GW{e.get('gw')} {e.get('name', 'Player')} ({e.get('xmins', 0):.0f}m"
            + (f", -{float(e['penalty']):.2f} pts" if e.get("penalty") is not None else "")
            + ")"
            for e in sub_floor
        )
        lines.append(f"• Starter xMins Floor: Sub-floor starters incurred ({details})")
    elif ramp_w > 0.0:
        lines.append(
            f"• Starter xMins Floor: Passed (all starters ≥ {floor_val:.0f}m; "
            f"[{max(0.0, floor_val - ramp_w):.0f}m, {floor_val:.0f}m] ramp)"
        )
    else:
        lines.append(f"• Starter xMins Floor: Passed (all starters ≥ {floor_val:.0f}m)")

    bench_short = audit.get("bench_cover_shortfalls") or []
    bcover_xmins = float(params.get("bench_cover_xmins", 65.0))
    if bench_short:
        details = ", ".join(
            f"GW{e.get('gw')} ({e.get('nailed_count', 0)}/{e.get('target', 12)}"
            + (f", eff {float(e['effective_cover']):.2f}/{e.get('target', 12)}" if e.get("effective_cover") is not None else "")
            + ")"
            for e in bench_short
        )
        lines.append(f"• First-Bench Cover: Shortfall incurred ({details})")
    elif ramp_w > 0.0:
        lines.append(
            f"• First-Bench Cover: Met (≥{params.get('bench_cover_min', 12)} effective cover on "
            f"[{max(0.0, bcover_xmins - ramp_w):.0f}m, {bcover_xmins:.0f}m] ramp)"
        )
    else:
        lines.append(f"• First-Bench Cover: Met (≥{params.get('bench_cover_min', 12)} players projected ≥{bcover_xmins:.0f}m)")

    def_stacks = audit.get("def_stack_breaches") or []
    if def_stacks:
        details = ", ".join(f"GW{e.get('gw')} {e.get('club', 'Club')} ({e.get('count', 0)}>{e.get('cap', 2)})" for e in def_stacks)
        lines.append(f"• Defensive Stack Cap: Stack breach incurred ({details})")
    else:
        lines.append(f"• Defensive Stack Cap: Met (max {params.get('def_stack_cap', 2)} DEF/GKP starters per Club)")

    gk_tr = audit.get("gk_transfers_penalized") or []
    if gk_tr:
        details = ", ".join(f"GW{e.get('gw')} {e.get('name', 'GK')}" for e in gk_tr)
        lines.append(f"• GK Transfer Friction: GK transfers penalized ({details})")
    else:
        lines.append("• GK Transfer Friction: Met (0 lateral GK transfers penalized)")

    total_slack = float(audit.get("total_slack_penalty") or 0.0)
    lines.append(f"• Net Strategic Variance Slack Penalties: {total_slack:.2f} pts")
    lines.append("=" * 50)
    return lines


def _weeks_from_picks(picks: pd.DataFrame, statistics: dict[Any, Any]) -> list[dict[str, Any]]:
    weeks: list[dict[str, Any]] = []
    for gw, group in picks.groupby("week", sort=True):
        gw_int = int(cast(Any, gw))
        stats = statistics.get(gw_int) or statistics.get(gw) or {}
        squad = group[group["squad"] == 1]
        lineup = group[group["lineup"] == 1]
        bench = group[group["bench"] >= 0]
        captains = group[group["captain"] == 1]
        vices = group[group["vicecaptain"] == 1]
        buys = group[group["transfer_in"] == 1]
        sells = group[group["transfer_out"] == 1]
        chip = _chip(stats.get("chip"))
        if chip is None and len(group):
            chip = _chip(group["chip"].iloc[0])
        xp = stats.get("xP")
        if xp is None:
            xp = lineup["xp_cont"].sum() if "xp_cont" in lineup else 0
        cap_ids = captains["id"].tolist()
        vice_ids = vices["id"].tolist()
        def _week_val(key: str, default: float) -> Any:
            if key in stats:
                return stats[key]
            if key in group.columns and len(group):
                return group[key].iloc[0]
            return default

        ft_before = _json_value(stats.get("ft", group["ft"].iloc[0] if len(group) else 0))
        transfer_count = _json_value(stats.get("nt", group["transfer_count"].iloc[0] if len(group) else 0))
        is_free_chip = chip in ("WC", "FH")
        ft_used_val = _week_val("ft_used", 0.0 if is_free_chip else float(transfer_count or 0.0))
        ft_before_int = int(round(float(ft_before or 0.0)))
        ft_used_int = int(round(float(ft_used_val or 0.0)))
        fallback_after = float(ft_before_int) if is_free_chip else float(min(5, max(1, ft_before_int - ft_used_int + 1)))
        ft_after_val = _week_val("ft_after", fallback_after)
        weeks.append(
            {
                "gw": gw_int,
                "chip": chip,
                "ft": ft_before,
                "ft_used": _json_value(ft_used_val),
                "ft_after": _json_value(ft_after_val),
                "hits": _json_value(stats.get("pt", 0)),
                "transfer_count": transfer_count,
                "itb": _json_value(stats.get("itb")),
                "xp": _json_value(xp),
                "objective": _json_value(stats.get("obj")),
                "buy": [_player_move(row) for _, row in buys.iterrows()],
                "sell": [_player_move(row) for _, row in sells.iterrows()],
                "squad_ids": [int(i) for i in squad["id"].tolist()],
                "lineup_ids": [int(i) for i in lineup["id"].tolist()],
                "bench_ids": [int(i) for i in bench["id"].tolist()],
                "captain_id": int(cap_ids[0]) if cap_ids else None,
                "vice_id": int(vice_ids[0]) if vice_ids else None,
            }
        )
    return weeks
