"""Run the registered clean-sheet, future-start and goals bundle comparisons."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from subprocess import CalledProcessError
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import Any

import numpy as np

from audit_development_projection_effects import _FIELDS, _read_projection, _read_receipts
from audit_historical_prefix import audit_prefix
from backtesting.confirmation_registry import ConfirmationRegistry
from backtesting.season_rules import load_season_lifecycle
from compare_development_arms import _TOLERANCE, compare_development_arms
from export_development_weekly_scores import export_development_weekly_scores
from freeze_development_composition import MEMBER_PINS, freeze_development_composition
from historical_replay_inputs import PREFIX_END, stage_s1_inputs
from models.base import BaseModel
from run_development_shortlist import (
    GAMEWEEKS, IDEATION, TOPIC, _run, complete_replay_inventory,
)
from run_s1_replay import (
    SEASON, champion_factory, execute_guardrail_k3, execute_paired_common_state,
    model_version_hash, replay_directory, reviewed_grid, s1_protocol_hash,
)
from run_s2_filter import historical_run_lock


DEFENCE = "ext_23_a24_k6"
MINUTES = "hdecay_070"
GOALS = "ext_38_k08_d16"
STANDALONES = (DEFENCE, MINUTES, GOALS)
BUNDLES = {
    "bundle_292_all3": STANDALONES,
    "bundle_292_defence_minutes": (DEFENCE, MINUTES),
    "bundle_292_defence_goals": (DEFENCE, GOALS),
    "bundle_292_minutes_goals": (MINUTES, GOALS),
}
SELECTABLE = ("bundle_292_all3", "bundle_292_defence_minutes")
CHAMPION = "def_xg_shrink_challenger"
THROUGH = len(GAMEWEEKS)
LEDGER = TOPIC.parent / "candidate-ledger" / "candidate_ledger.csv"
MECHANISMS = {
    DEFENCE: "asymmetric log-linear defensive quality decay",
    MINUTES: "starter-tenure decay rate",
    GOALS: "two-part fixture xg",
}
ARM_EVIDENCE = (
    "prototypes.py", "prefix_parity.csv", "paired_scores.csv", "paired_summary.json",
    "summary.json", "guard_margins.json", "projection_guards.csv", "common_state_weekly_scores.csv",
)


@dataclass(frozen=True)
class Replay:
    name: str
    digest: str
    version: str
    factory: Callable[[], BaseModel]
    paired: Path
    evidence: Path

    def report(self) -> dict[str, Any]:
        summary, = json.loads((self.evidence / "paired_summary.json").read_bytes())
        if summary["model"] != self.name:
            raise ValueError(f"Unexpected paired summary for {self.name}")
        return summary


def _write_json(path: Path, value: object) -> None:
    payload = (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()
    handle = NamedTemporaryFile(dir=path.parent, delete=False)
    staged = Path(handle.name)
    try:
        with handle:
            handle.write(payload)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def _check_ledger() -> dict[str, dict[str, str]]:
    with LEDGER.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    registry = ConfirmationRegistry()
    reviewed_rows: dict[str, dict[str, str]] = {}
    for member, mechanism in MECHANISMS.items():
        registry.check_candidate_ledger_safety(member, mechanism, ledger_csv_path=LEDGER)
        matching = [
            row for row in rows
            if re.search(rf"\b{re.escape(member)}\b", row["tried_as"]) and row["baseline"] == CHAMPION
        ]
        if len(matching) != 1 or not re.search(r"\b(no|zero) s-2 looks?\b", matching[0]["result"], re.IGNORECASE):
            raise ValueError(f"Candidate Ledger lacks unambiguous zero-look evidence for {member}")
        reviewed_rows[member] = matching[0]
    return reviewed_rows


def _prepare_replay(
    name: str, members: tuple[str, ...], work: Path, out: Path, protocol: str,
) -> Replay:
    evidence = out / name
    source = evidence / "prototypes.py"
    digest = freeze_development_composition(name, members, source, standalone=len(members) == 1)
    version = model_version_hash(name, digest)
    return Replay(
        name, digest, version, reviewed_grid(source, digest)[name],
        replay_directory(work, name, THROUGH, version, protocol, paired=True), evidence,
    )


def _compare(arm: Replay, champion: Path, *, calendars: Path | None = None) -> None:
    options = () if calendars is None else ("--guardrail-k3", str(calendars))
    _run(
        IDEATION / "compare_historical_replays.py", "--champion", str(champion),
        "--paired-candidate", str(arm.paired), "--out", str(arm.evidence), *options,
    )


def _run_paired(
    arm: Replay, work: Path, champion: Path, manifest: dict[str, Any], seed: Path,
    protocol: str, champion_constructor: Callable[[], BaseModel], *, standalone: bool,
) -> None:
    identity = {
        "model": arm.name, "model_version_hash": arm.version,
        "source_sha256": arm.digest, "protocol_hash": protocol,
    }
    if not complete_replay_inventory(arm.paired, paired=True, expected=identity):
        execute_paired_common_state(
            arm.name, arm.factory, arm.digest, work, SEASON, manifest, seed, champion,
            THROUGH, arm.version, protocol, purpose="dev",
        )
    reference = arm.factory
    if standalone:
        relative_source, _ = MEMBER_PINS[arm.name]
        frozen = TOPIC / relative_source
        reference = reviewed_grid(frozen, sha256(frozen.read_bytes()).hexdigest())[arm.name]
    with TemporaryDirectory(prefix="parity-", dir=work) as temporary:
        audit_prefix(
            SEASON, PREFIX_END,
            [(CHAMPION, champion_constructor, champion), (arm.name, reference, arm.paired)],
            Path(temporary), expected_protocol=protocol,
        ).to_csv(arm.evidence / "prefix_parity.csv", index=False)
    _compare(arm, champion)
    export_development_weekly_scores(champion, arm.paired, arm.evidence / "common_state_weekly_scores.csv")
    (arm.evidence / "paired_scores.csv").write_bytes((arm.paired / "paired_scores.csv").read_bytes())


def _admitted(standalone: Mapping[str, Any]) -> bool:
    return (
        standalone["sum_delta_blend50"] > 0.0
        and standalone["sum_delta_realized"] >= 0.0
        and standalone["tiered_projection_guards_ok"] is True
    )


def _register(
    standalones: Mapping[str, dict[str, Any]], ledger_rows: Mapping[str, dict[str, str]],
    out: Path, protocol: str,
) -> dict[str, dict[str, str]]:
    if excluded := [name for name, report in standalones.items() if not _admitted(report)]:
        raise ValueError(f"ADR 0075 admission failed: {', '.join(excluded)}")
    passers = tuple(name for name in STANDALONES if standalones[name]["s1_dev_gate_status"] == "finalist_eligible")
    names_by_members = {members: name for name, members in BUNDLES.items()}
    names_by_members.update({(name,): name for name in STANDALONES})
    selectable: dict[str, None] = dict.fromkeys(SELECTABLE)
    if len(passers) > 1:
        selectable[names_by_members[passers]] = None
    ablations = {
        name: {
            member: names_by_members[tuple(other for other in BUNDLES[name] if other != member)]
            for member in BUNDLES[name]
        }
        for name in selectable
    }
    path = out / "registered_batch.json"
    batch = {
        "season": SEASON, "champion": CHAMPION, "protocol_hash": protocol,
        "ledger_rows": ledger_rows, "historical_filter_looks_spent_by_members": 0,
        "adr_0075_pool_admission": {
            name: {"admitted": True, "standalone_report": report} for name, report in standalones.items()
        },
        "standalone_passers": list(passers),
        "planned_replay_order": list(BUNDLES), "bundles": {name: list(members) for name, members in BUNDLES.items()},
        "selection_ablations": ablations,
    }
    if path.exists() and json.loads(path.read_bytes()) != batch:
        raise ValueError("Registered Development batch differs from the replay evidence")
    _write_json(path, batch)
    return ablations


def select_bundle(
    reports: Mapping[str, dict[str, Any]], marginal_points: Mapping[str, Mapping[str, float]],
) -> str | None:
    eligible = [
        name for name, margins in marginal_points.items()
        if reports[name]["s1_dev_gate_status"] == "finalist_eligible"
        and reports[name]["guardrail_passed"] is True
        and all(delta > _TOLERANCE for delta in margins.values())
    ]
    if not eligible:
        return None
    best = max(reports[name]["sum_delta_blend50"] for name in eligible)
    return min(
        (name for name in eligible if best - reports[name]["sum_delta_blend50"] <= _TOLERANCE),
        key=lambda name: len(BUNDLES[name]),
    )


def _audit_marginal_projection(
    bundle: Replay, ablation: Replay, member: str,
) -> dict[str, Any]:
    full, full_digest = _read_receipts(bundle.paired / "paired_scores.csv", bundle.name)
    reduced, reduced_digest = _read_receipts(ablation.paired / "paired_scores.csv", ablation.name)
    changed: dict[str, dict[str, int]] = {}
    for week, left, right in zip(GAMEWEEKS, full, reduced, strict=True):
        if any(left[key] != right[key] for key in ("protocol_hash", "anchor_id", "pre_state_hash")):
            raise ValueError(f"Projection audit requires common Development states at GW{week}")
        together = _read_projection(bundle.paired, week, left["projection_sha256"])
        without = _read_projection(ablation.paired, week, right["projection_sha256"])
        if not together.index.equals(without.index):
            raise ValueError(f"Projection populations differ at GW{week}")
        real = together.index.get_level_values("fixture_id") >= 0
        current = together.index.get_level_values("gameweek_id") == week
        for column in _FIELDS:
            differs = real & ~np.isclose(together[column], without[column], rtol=0.0, atol=1e-12)
            if differs.any():
                counts = changed.setdefault(column, {"current_rows": 0, "future_rows": 0})
                counts["current_rows"] += int((differs & current).sum())
                counts["future_rows"] += int((differs & ~current).sum())

    required = {
        DEFENCE: {"xp_clean_sheet", "xp_conceded"},
        MINUTES: {"projected_minutes", "p_start"},
        GOALS: {"xp_goals"},
    }[member]
    allowed = set(_FIELDS) if member == MINUTES else required | {"xp_bonus", "projected_points"}
    inactive = required.difference(changed)
    if member == MINUTES:
        inactive.update(field for field in required if not changed.get(field, {}).get("future_rows"))
        if any(counts["current_rows"] for counts in changed.values()):
            raise ValueError(f"Future-start decay affected current-Gameweek projections in {bundle.name}")
    if inactive or set(changed).difference(allowed):
        raise ValueError(
            f"Unexpected {member} projection effects in {bundle.name}: "
            f"inactive {sorted(inactive)}, unexpected {sorted(set(changed).difference(allowed))}"
        )
    return {
        "removed": member, "ablation": ablation.name, "changed_fields": changed,
        "bundle_score_receipts_sha256": full_digest, "ablation_score_receipts_sha256": reduced_digest,
    }


def _finish_batch(
    work: Path, champion: Path, out: Path, manifest: dict[str, Any], seed: Path, protocol: str,
    champion_constructor: Callable[[], BaseModel], champion_version: str, champion_digest: str,
    arms: Mapping[str, Replay], ablations: Mapping[str, dict[str, str]],
) -> None:
    comparisons: dict[str, dict[str, dict[str, Any]]] = {}
    for bundle, removals in ablations.items():
        full = arms[bundle]
        comparisons[bundle] = {}
        effects = {}
        for member, reduced in removals.items():
            ablation = arms[reduced]
            result = compare_development_arms(
                full.evidence / "common_state_weekly_scores.csv",
                ablation.evidence / "common_state_weekly_scores.csv",
            )
            comparisons[bundle][member] = {
                **result,
                "positive_leave_one_out_blend50": float(result["sum_delta_blend50"]) > _TOLERANCE,
            }
            effects[member] = _audit_marginal_projection(full, ablation, member)
        _write_json(full.evidence / "projection_interactions.json", effects)
    _write_json(out / "leave_one_out.json", comparisons)
    margins = {
        bundle: {member: result["sum_delta_blend50"] for member, result in rows.items()}
        for bundle, rows in comparisons.items()
    }
    # Full Development gate applies only to the registered selectable bundles.
    eligible = [
        name for name, marginal in margins.items()
        if arms[name].report()["s1_dev_gate_status"] == "finalist_eligible"
        and all(delta > _TOLERANCE for delta in marginal.values())
    ]
    if eligible:
        champion_calendars = execute_guardrail_k3(
            CHAMPION, champion_constructor, champion_digest, work, SEASON, manifest,
            seed, THROUGH, champion_version, protocol, purpose="dev",
        )
        for name in eligible:
            arm = arms[name]
            candidate_calendars = execute_guardrail_k3(
                name, arm.factory, arm.digest, work, SEASON, manifest, seed, THROUGH,
                arm.version, protocol, purpose="dev",
            )
            with TemporaryDirectory(prefix="calendar-map-", dir=work) as temporary:
                path = Path(temporary) / "calendars.json"
                _write_json(
                    path, {
                        calendar: {"champion_dir": str(directory), "candidate_dir": str(candidate_calendars[calendar])}
                        for calendar, directory in champion_calendars.items()
                    },
                )
                _compare(arm, champion, calendars=path)
    reports = {name: arm.report() for name, arm in arms.items()}
    selected = select_bundle(reports, margins)
    paths = [out / path for path in ("registered_batch.json", "champion_score_receipts.csv", "leave_one_out.json")]
    paths.extend(arm.evidence / filename for arm in arms.values() for filename in ARM_EVIDENCE)
    paths.extend(arms[name].evidence / "projection_interactions.json" for name in ablations)
    paths.extend(arms[name].evidence / "guardrail_summary.json" for name in eligible)
    evidence = {path.relative_to(out).as_posix(): sha256(path.read_bytes()).hexdigest() for path in paths}
    decision = {
        "season": SEASON, "champion": CHAMPION, "protocol_hash": protocol,
        "selected": selected, "historical_filter_looks_spent": 0,
        "eligible_for_rolling_guardrail": eligible, "configurations": reports,
        "leave_one_out_blend50": margins, "evidence_sha256": evidence,
    }
    _write_json(out / "decision.json", decision)
    print(f"Development selection: {selected or 'no qualifying bundle'}", flush=True)


def run_development_bundle(work: Path, champion: Path, out: Path) -> None:
    work, champion, out = work.resolve(), champion.resolve(), out.resolve()
    lifecycle = load_season_lifecycle()
    if (
        lifecycle.season_for_role("development") != SEASON
        or lifecycle.season_for_role("historical_filter") != "2024-25"
        or lifecycle.season_for_role("active_validation") != "2026-27"
    ):
        raise ValueError("Registered season roles have changed")
    name, factory, digest = champion_factory()
    if name != CHAMPION or champion.parent != work / "replays":
        raise ValueError("The registered Confirmed Champion bank is required")
    ledger_rows = _check_ledger()
    out.mkdir(parents=True, exist_ok=True)
    with historical_run_lock(work / ".bundle-292.lock"), historical_run_lock(out / ".bundle-292-output.lock"):
        (out / "decision.json").unlink(missing_ok=True)
        manifest, seed = stage_s1_inputs(work)
        protocol = s1_protocol_hash(seed)
        version = model_version_hash(name, digest)
        identity = {
            "model": name, "model_version_hash": version,
            "source_sha256": digest, "protocol_hash": protocol,
        }
        if not complete_replay_inventory(champion, paired=False, expected=identity):
            raise ValueError("The registered Champion replay bank is incomplete or mismatched")
        (out / "champion_score_receipts.csv").write_bytes((champion / "scores.csv").read_bytes())
        arms: dict[str, Replay] = {}
        for arm_name, members in {**{member: (member,) for member in STANDALONES}, **BUNDLES}.items():
            arms[arm_name] = _prepare_replay(arm_name, members, work, out, protocol)
        for member in STANDALONES:
            _run_paired(arms[member], work, champion, manifest, seed, protocol, factory, standalone=True)
        ablations = _register(
            {member: arms[member].report() for member in STANDALONES}, ledger_rows, out, protocol,
        )
        blocked: dict[str, str] = {}
        blocker_path = out / "blocked_replays.json"
        blocker_path.unlink(missing_ok=True)
        for bundle in BUNDLES:
            try:
                _run_paired(arms[bundle], work, champion, manifest, seed, protocol, factory, standalone=False)
            except (AssertionError, CalledProcessError, FileNotFoundError, RuntimeError, ValueError) as error:
                blocked[bundle] = str(error)
                _write_json(blocker_path, blocked)
                print(f"{bundle} replay blocked: {error}", flush=True)
        if blocked:
            raise RuntimeError(f"Registered Development batch incomplete: {', '.join(blocked)}")
        _finish_batch(work, champion, out, manifest, seed, protocol, factory, version, digest, arms, ablations)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--champion", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run_development_bundle(args.work, args.champion, args.out)


if __name__ == "__main__":
    main()
