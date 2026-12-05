"""Complete the issue #294 Development checks for the exact minutes + goals pair."""

from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pandas as pd

from audit_development_projection_effects import _read_receipts
from backtesting.confirmation_registry import ConfirmationRegistry
from backtesting.historical_qualification import get_guardrail_calendars
from backtesting.rolling_replay import ReplayDeadlineRecord
from backtesting.season_rules import load_season_lifecycle
from compare_development_arms import _TOLERANCE, _read_arm, compare_development_arms
from compare_historical_replays import _actuals, _binding, _load_guardrail, _process_maps_for_season
from historical_replay_inputs import PREFIX_END, stage_s1_inputs
from run_development_bundle import (
    ARM_EVIDENCE, CHAMPION, GAMEWEEKS, GOALS, LEDGER, MECHANISMS, MINUTES, TOPIC, _admitted, _write_json,
)
from run_s1_replay import (
    SEASON, champion_factory, execute_guardrail_k3, model_version_hash, reviewed_grid, s1_protocol_hash,
)
from run_s2_filter import historical_run_lock, is_sha256, validate_prefix_parity


PAIR = "bundle_292_minutes_goals"
REMOVALS = {MINUTES: GOALS, GOALS: MINUTES}
RETAINED = TOPIC / "evidence" / "issue-292"
RETAINED_DECISION_SHA256 = "04bbb04a36507c4a5123f2cde2c3570e3707175a0ba26f300f5d8c53ed9be6ee"
SOLVER_PROFILE = {
    "target_gap": 0.0, "time_limit_seconds": 600.0, "starter_xmins_floor": 65.0,
    "xmins_ramp_width": 30.0, "bench_cover_xmins": 65.0,
}


def _digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _ledger_rows() -> dict[str, dict[str, str]]:
    with LEDGER.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    registry = ConfirmationRegistry()
    checked = {}
    for name in (MINUTES, GOALS, PAIR):
        matching = [row for row in rows if row["tried_as"] == name and row["baseline"] == CHAMPION]
        if len(matching) != 1 or "zero s-2 looks" not in matching[0]["result"].lower():
            raise ValueError(f"Expected unambiguous zero-look Candidate Ledger row for {name}")
        registry.check_candidate_ledger_safety(name, MECHANISMS.get(name, matching[0]["lever"]), ledger_csv_path=LEDGER)
        checked[name] = matching[0]
    return checked


def _verify_weekly(
    path: Path, name: str, champion: pd.DataFrame, protocol: str, source: str,
) -> pd.DataFrame:
    receipt_rows, _ = _read_receipts(path / "paired_scores.csv", name)
    _, weekly = _read_arm(path / "common_state_weekly_scores.csv", SEASON)
    version = model_version_hash(name, source)
    for record, row, baseline in zip(receipt_rows, weekly, champion.to_dict("records"), strict=True):
        if (
            row["model"] != name or row["champion"] != CHAMPION
            or row["champion_checkpoint_id"] != baseline["checkpoint_id"]
            or row["champion_evaluation_identity"] != baseline["evaluation_identity"]
            or float(row["champion_realized"]) != baseline["net_points"]
            or row["candidate_checkpoint_id"] != record["checkpoint_id"]
            or row["candidate_evaluation_identity"] != record["evaluation_identity"]
            or float(row["candidate_realized"]) != int(record["net_points"])
            or row["pre_state_hash"] != record["pre_state_hash"]
            or row["anchor_id"] != record["anchor_id"] or row["anchor_id"] != baseline["anchor_id"]
            or row["protocol_hash"] != protocol or record["protocol_hash"] != protocol
            or row["candidate_source_sha256"] != source or record["source_sha256"] != source
            or row["candidate_model_version_hash"] != version or record["model_version_hash"] != version
        ):
            raise ValueError(f"Retained paired provenance mismatch: {name} GW{row['gameweek']}")
    scores = pd.DataFrame(receipt_rows)
    parity = pd.read_csv(path / "prefix_parity.csv")
    for arm in (champion, scores):
        validate_prefix_parity(parity, _binding(arm), list(range(1, PREFIX_END + 1)))
    return scores


def verify_retained(protocol: str, champion_source: str) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict[str, Any]]:
    path = RETAINED / "decision.json"
    if _digest(path) != RETAINED_DECISION_SHA256:
        raise ValueError("Issue #292 decision does not match the registered retained receipt")
    decision = json.loads(path.read_bytes())
    if (decision["season"], decision["champion"], decision["protocol_hash"]) != (SEASON, CHAMPION, protocol):
        raise ValueError("Retained paired evidence uses a different Development protocol or Champion")
    for relative in (
        "registered_batch.json", "champion_score_receipts.csv",
        *(f"{name}/{file}" for name in (PAIR, *REMOVALS) for file in ARM_EVIDENCE),
    ):
        if _digest(RETAINED / relative) != decision["evidence_sha256"][relative]:
            raise ValueError(f"Issue #292 artifact checksum mismatch: {relative}")
    registration = json.loads((RETAINED / "registered_batch.json").read_bytes())
    if registration["bundles"][PAIR] != list(REMOVALS) or PAIR in registration["selection_ablations"]:
        raise ValueError("Issue #292 did not register the exact pair as an ablation")
    champion = pd.read_csv(RETAINED / "champion_score_receipts.csv")
    if tuple(champion["gameweek"]) != GAMEWEEKS or any(
        any(actual != value for actual in champion[key].to_list()) for key, value in {
            "season": SEASON, "model": CHAMPION, "source_sha256": champion_source, "protocol_hash": protocol,
            "model_version_hash": model_version_hash(CHAMPION, champion_source),
        }.items()
    ) or any(
        any(not is_sha256(value) for value in champion[key].to_list())
        for key in ("checkpoint_id", "forecast_hash", "evaluation_identity", "projection_sha256")
    ):
        raise ValueError("Retained Champion score receipts do not match the current Development baseline")
    scores = {}
    for name in (PAIR, *REMOVALS):
        arm = RETAINED / name
        source = _digest(arm / "prototypes.py")
        if reviewed_grid(arm / "prototypes.py", source)[name]().name != name:
            raise ValueError(f"Retained source identity does not match {name}")
        scores[name] = _verify_weekly(arm, name, champion, protocol, source)
        report, = json.loads((arm / "paired_summary.json").read_bytes())
        if report != decision["configurations"][name] or not _admitted(report):
            raise ValueError(f"Missing compatible paired and tiered-guard evidence for {name}")
    return champion, scores, decision["configurations"][PAIR]


def leave_one_out() -> dict[str, dict[str, Any]]:
    pair = RETAINED / PAIR / "common_state_weekly_scores.csv"
    result = {}
    for removed, remaining in REMOVALS.items():
        comparison = compare_development_arms(pair, RETAINED / remaining / pair.name)
        result[removed] = {
            **comparison,
            "positive_leave_one_out_blend50": float(comparison["sum_delta_blend50"]) > _TOLERANCE,
        }
    return result


def _retain_rolling(
    out: Path, champion_dirs: dict[str, Path], candidate_dirs: dict[str, Path],
) -> dict[str, Any]:
    paths = {}
    for calendar, schedule in get_guardrail_calendars(SEASON).items():
        combined: dict[str, Any] = {"schedule": schedule}
        for name, directory in ((CHAMPION, champion_dirs[calendar]), (PAIR, candidate_dirs[calendar])):
            rows = pd.read_csv(directory / "scores.csv").to_dict("records")
            for row in rows:
                week = row["gameweek"]
                checkpoint, = directory.glob(f"checkpoint_gw_{week}_*.json")
                record = ReplayDeadlineRecord.from_dict(json.loads(checkpoint.read_bytes()))
                certificate = record.certificate.to_dict()
                audit = certificate.pop("strategic_audit")
                if any(audit.get(key) != value for key, value in SOLVER_PROFILE.items()):
                    raise ValueError(f"Unexpected rolling solver settings for {name}, {calendar}, GW{week}")
                row["pre_state_hash"] = record.pre_state_hash
                row["chip"] = record.decision.chip
                row["certificate"] = {
                    **certificate,
                    "strategic_audit": {key: audit[key] for key in SOLVER_PROFILE},
                }
                row["checkpoint_sha256"] = _digest(checkpoint)
            combined[name] = rows
        combined["weekly_realized_delta"] = [
            right["net_points"] - left["net_points"]
            for left, right in zip(combined[CHAMPION], combined[PAIR], strict=True)
        ]
        path = out / f"{calendar}.json"
        _write_json(path, combined)
        paths[path.name] = _digest(path)
    return paths


def run_followup(work: Path, out: Path, *, verify_only: bool = False) -> None:
    lifecycle = load_season_lifecycle()
    name, champion_factory_fn, champion_source = champion_factory()
    if lifecycle.season_for_role("development") != SEASON or name != CHAMPION:
        raise ValueError("Issue #294 requires its declared Development season and Confirmed Champion")
    if work == out:
        raise ValueError("Use distinct working and evidence directories")
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    with historical_run_lock(work / ".issue-294.lock"), historical_run_lock(out / ".issue-294.lock"):
        ledger_rows = _ledger_rows()
        manifest, seed = stage_s1_inputs(work)
        protocol = s1_protocol_hash(seed)
        champion, candidate, paired = verify_retained(protocol, champion_source)
        comparisons = leave_one_out()
        registration = {
            "issue": 294, "season": SEASON, "champion": CHAMPION, "selectable": [PAIR],
            "leave_one_out_arms": REMOVALS, "registered_calendars": get_guardrail_calendars(SEASON),
            "issue_292_decision_sha256": RETAINED_DECISION_SHA256,
            "protocol_hash": protocol, "source_sha256": candidate[PAIR].at[0, "source_sha256"],
        }
        snapshot_path = out / "registered_followup.json"
        if snapshot_path.exists():
            prior = json.loads(snapshot_path.read_bytes())
            if any(prior[key] != json.loads(json.dumps(value)) for key, value in registration.items()):
                raise ValueError("Cannot change a registered issue #294 follow-up")
        else:
            _write_json(snapshot_path, {**registration, "ledger_rows": ledger_rows})
        _write_json(out / "leave_one_out.json", comparisons)
        print("Retained paired evidence verified; leave-one-out evidence recorded.", flush=True)
        if verify_only:
            return
        if paired["s1_dev_gate_status"] != "finalist_eligible" or not all(
            entry["positive_leave_one_out_blend50"] for entry in comparisons.values()
        ):
            raise ValueError("The pair must clear the paired and marginal gates before rolling")
        candidate_source = candidate[PAIR].at[0, "source_sha256"]
        factory = reviewed_grid(RETAINED / PAIR / "prototypes.py", candidate_source)[PAIR]
        champion_dirs = execute_guardrail_k3(
            name, champion_factory_fn, champion_source, work, SEASON, manifest, seed, len(GAMEWEEKS),
            model_version_hash(name, champion_source), protocol, purpose="dev",
        )
        candidate_dirs = execute_guardrail_k3(
            PAIR, factory, candidate_source, work, SEASON, manifest, seed, len(GAMEWEEKS),
            model_version_hash(PAIR, candidate_source), protocol, purpose="dev",
        )
        with TemporaryDirectory(prefix="calendar-map-", dir=work) as scratch:
            mapping = Path(scratch) / "calendars.json"
            _write_json(mapping, {
                calendar: {"champion_dir": str(directory), "candidate_dir": str(candidate_dirs[calendar])}
                for calendar, directory in champion_dirs.items()
            })
            players, outcomes = _actuals(SEASON)
            outcome_batches, _, _ = _process_maps_for_season(SEASON)
            _, guardrail = _load_guardrail(mapping, SEASON, players, outcomes, champion, candidate, outcome_batches)
        evidence = _retain_rolling(out, champion_dirs, candidate_dirs)
        evidence.update({
            "registered_followup.json": _digest(snapshot_path),
            "leave_one_out.json": _digest(out / "leave_one_out.json"),
        })
        selected = PAIR if guardrail["passed"] else None
        _write_json(out / "decision.json", {
            **registration, "selected": selected, "historical_filter_looks_spent": 0,
            "paired": paired, "rolling_guardrail": guardrail, "evidence_sha256": evidence,
        })
        print(f"Development selection: {selected or 'no qualifying bundle'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    run_followup(args.work.resolve(), args.out.resolve(), verify_only=args.verify_only)


if __name__ == "__main__":
    main()
