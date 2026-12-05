"""Run the untuned S-2 look for an exact S-1-selected, prefix-verified variant."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from typing import Any

import pandas as pd

from backtesting.historical_qualification import (
    S1_MAX_P_SUPERIORITY,
    S1_MIN_NONZERO_GWS,
    S1_MPES_BLEND50_THRESHOLD,
)
from backtesting.promotion_evidence import GUARD_SEMANTICS
from commands.run_stage_a_and_b import CONFIG_ROOT, REPO
from models.base import BaseModel
from run_s1_replay import (
    SEASON as DEV_SEASON,
    champion_factory,
    core_closure_hash,
    execute_guardrail_k3,
    execute_paired_common_state,
    execute_replay,
    model_version_hash,
    protocol_data_files,
    protocol_source_files,
    replay_directory,
    reviewed_grid,
)
from s2_historical_replay_inputs import AMENDMENTS, SEASON, stage_s2_inputs

DAYS = list(range(1, 39))
_PROTOTYPES = REPO / "docs/research/candidate-ideation/prototypes"
_RETEST_PROTOTYPES = REPO / "docs/research/non-minutes-legacy-retest/prototypes"
_RETEST_LANES = {
    _RETEST_PROTOTYPES / "assists/prototypes.py": "static_assists_a",
    _RETEST_PROTOTYPES / "defence/prototypes.py": "ext_23",
    _RETEST_PROTOTYPES / "two_part_goals/prototypes.py": "ext_38",
    _RETEST_PROTOTYPES / "defender_goals/prototypes.py": "ext_20",
    REPO / "docs/research/non-minutes-legacy-retest/evidence/issue-292/bundle_292_minutes_goals/prototypes.py": "bundle_292_minutes_goals",
}
_LOOKS = REPO / ".tmp/agent/explore-candidate/pre-slate/s2_filter"
_SHA256 = re.compile(r"[a-f0-9]{64}")


def is_sha256(value: object) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def validate_prefix_parity(
    parity: pd.DataFrame, binding: dict[str, Any], prefix: list[int]
) -> None:
    model = binding["model"]
    scope = parity.loc[parity["model"].eq(model)].sort_values("origin_gw")
    if scope["origin_gw"].to_list() != prefix:
        raise ValueError(f"Missing or duplicate admitted prefix rows for {model}")
    for row in scope.itertuples(index=False):
        gw = str(row.origin_gw)
        if (
            row.solver_forecast_hash_match is not True
            or row.settled_outcome_match is not True
            or not 0 <= row.maximum_absolute_component_diff <= 1e-10
            or row.evaluation_identity != binding["evaluation_identity"]
            or row.protocol_hash != binding["protocol_hash"]
            or row.model_version_hash != binding["model_version_hash"]
            or row.checkpoint_id != binding["checkpoint_ids"][gw]
            or row.solver_input_sha256 != row.checkpoint_forecast_sha256
            or row.checkpoint_forecast_sha256 != binding["forecast_hashes"][gw]
        ):
            raise ValueError(f"Admitted prefix evidence mismatch for {model} GW{gw}")


@dataclass(frozen=True)
class ReviewedModel:
    name: str
    factory: Callable[[], BaseModel]
    source_digest: str
    version: str


@dataclass(frozen=True)
class FrozenSelection:
    pin_digest: str
    core_hash: str
    lane: str
    arms: dict[str, ReviewedModel]
    margins: dict[str, float]

    @property
    def attempt_dir(self) -> Path:
        directory = _LOOKS / self.lane
        if directory.resolve() != directory:
            raise ValueError(f"S-2 reservation path must be canonical: {directory}")
        return directory


def champion_binding(row: dict[str, Any]) -> dict[str, Any]:
    fields = (
        "evaluation_identity",
        "model_version_hash",
        "protocol_hash",
        "source_sha256",
        "checkpoint_ids",
        "forecast_hashes",
    )
    return {"model": row["champion"], **{key: row[f"champion_{key}"] for key in fields}}


def _validate_run_provenance(run: dict[str, Any]) -> None:
    fields = (
        "evaluation_identity",
        "model_version_hash",
        "protocol_hash",
        "source_sha256",
    )
    if not all(is_sha256(run[key]) for key in fields):
        raise ValueError(f"Missing replay provenance digest for {run['model']}")
    for field in ("checkpoint_ids", "forecast_hashes"):
        evidence = run[field]
        if (
            not isinstance(evidence, dict)
            or set(evidence) != {str(day) for day in DAYS}
            or not all(is_sha256(digest) for digest in evidence.values())
        ):
            raise ValueError(f"Incomplete {field} for {run['model']}")


def select_development_finalist(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Select the S-1 variant authorized to reserve the family's single S-2 look."""
    if not results or any("s1_dev_gate_status" not in row for row in results):
        raise ValueError("S-2 requires paired S-1 Dev gate results for every reviewed variant")
    qualifies = []
    for row in results:
        if row["s1_dev_gate_status"] != "finalist_eligible":
            continue
        blend = row.get("delta_blend50")
        realized = row.get("delta_realized_paired")
        weeks = row.get("paired_nonzero_gws_blend50")
        p_sup = row.get("paired_p_sup_blend50")
        if not (
            type(blend) in (int, float) and math.isfinite(blend) and blend >= S1_MPES_BLEND50_THRESHOLD
            and type(realized) in (int, float) and math.isfinite(realized) and realized >= 0
            and type(weeks) is int and S1_MIN_NONZERO_GWS <= weeks <= len(DAYS)
            and type(p_sup) in (int, float) and 0 <= p_sup <= S1_MAX_P_SUPERIORITY
            and row.get("paired_projection_guards_ok") is True
        ):
            raise ValueError(f"Invalid ADR 0074 S-1 Dev gate result for {row['model']}")
        if row.get("guardrail_passed") is not False:
            qualifies.append(row)
    if not qualifies:
        raise ValueError("No S-1 grid variant passed the ADR 0074 S-1 Dev gate")
    chosen = min(qualifies, key=lambda row: (-row["delta_blend50"], -row["delta_realized_paired"], row["model"]))
    if chosen.get("guardrail_passed") is not True:
        raise ValueError(f"S-2 requires a passing S-1 K=3 guardrail for {chosen['model']}")
    return chosen


def resolve_prototype_lane(path: Path) -> tuple[Path, str]:
    """Bind a reviewed source path to its existing hypothesis-family reservation."""
    source = path.resolve()
    if path in _RETEST_LANES:
        if source == path:
            return source, _RETEST_LANES[path]
    elif source.name == "prototypes.py" and source.parent.parent == _PROTOTYPES:
        return source, source.parent.name
    raise ValueError("Pinned candidate source must identify a canonical prototype lane")


def _allowed_source_digests(path: Path) -> set[str]:
    """Return raw, LF-normalized, and CRLF-normalized SHA-256 digests for cross-OS checks."""
    raw = path.read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    return {
        sha256(raw).hexdigest(),
        sha256(lf).hexdigest(),
        sha256(lf.replace(b"\n", b"\r\n")).hexdigest(),
    }


def _verified_selection(path: Path) -> FrozenSelection:
    path = path.resolve()
    raw_pin = path.read_bytes()
    pin = json.loads(raw_pin)
    champion, champion_constructor, champion_source = champion_factory()
    if pin["schema_version"] != 1 or pin["champion"] != champion:
        raise ValueError("Stale or incompatible Dev selection")
    source, lane = resolve_prototype_lane(REPO / pin["prototype_path"])
    grid = reviewed_grid(source, pin["source_sha256"])
    if champion in grid:
        raise ValueError("Reviewed grid collides with the confirmed Champion")

    evidence: dict[str, bytes] = {}
    for name in (
        "development_summary",
        "development_guard_margins",
        "development_prefix_parity",
    ):
        ref = pin[name]
        payload = (path.parent / ref["path"]).read_bytes()
        if sha256(payload).hexdigest() != ref["sha256"]:
            raise ValueError(f"Pinned evidence mismatch: {name}")
        evidence[name] = payload

    followup: dict[str, Any] | None = None
    if "development_followup" in pin:
        ref = pin["development_followup"]
        followup_bytes = (path.parent / ref["path"]).read_bytes()
        if sha256(followup_bytes).hexdigest() != ref["sha256"]:
            raise ValueError("Pinned evidence mismatch: development_followup")
        followup = json.loads(followup_bytes)
        assert followup is not None
        if (
            followup.get("season") != DEV_SEASON
            or followup.get("champion") != champion
            or followup.get("selected") != pin["model"]
            or followup.get("source_sha256") != pin["source_sha256"]
            or followup.get("protocol_hash") != pin["protocol_hash"]
            or followup.get("paired", {}).get("s1_dev_gate_status") != "finalist_eligible"
        ):
            raise ValueError("Invalid development_followup evidence")
        if followup.get("rolling_guardrail", {}).get("passed") is not True:
            raise ValueError("S-2 requires a passing S-1 K=3 guardrail in development_followup")

    results = json.loads(evidence["development_summary"])
    if followup is not None:
        for row in results:
            if row.get("model") == followup["selected"] and row.get("guardrail_passed") is None:
                row["guardrail_passed"] = True

    names = [row["model"] for row in results]
    if len(names) != len(grid) or set(names) != set(grid):
        raise ValueError(
            "Dev summary must include exactly one row per reviewed constructor"
        )
    core_hash = core_closure_hash()
    champion_version = model_version_hash(champion, champion_source, core_hash)
    champ_run = champion_binding(results[0])
    _validate_run_provenance(champ_run)
    native_closure = (
        champ_run["source_sha256"] == champion_source
        and champ_run["model_version_hash"] == champion_version
    )
    if not native_closure:
        allowed_champ_sources = _allowed_source_digests(REPO / "models" / f"{champion}.py")
        if not (
            followup is not None
            and champ_run["source_sha256"] in allowed_champ_sources
            and champ_run["model_version_hash"] == pin["champion_model_version_hash"]
        ):
            raise ValueError("Confirmed Champion model closure differs from its S-1 run")
    anchor_id = results[0]["anchor_id"]
    opening_hash = results[0]["opening_state_hash"]
    margins_digest = sha256(evidence["development_guard_margins"]).hexdigest()
    if not isinstance(anchor_id, str) or not anchor_id or not is_sha256(opening_hash):
        raise ValueError("Missing Dev opening anchor identity")
    identities = {champ_run["evaluation_identity"]}
    for row in results:
        _validate_run_provenance(row)
        if (
            row["season"] != DEV_SEASON
            or champion_binding(row) != champ_run
            or row["champion"] != champion
            or row["anchor_id"] != anchor_id
            or row["opening_state_hash"] != opening_hash
            or row["protocol_hash"] != champ_run["protocol_hash"]
            or row["evaluation_identity"] in identities
        ):
            raise ValueError(
                "Dev comparison requires a common opening anchor and exactly one Champion run"
            )
        identities.add(row["evaluation_identity"])
        if row["guard_margins_sha256"] != margins_digest:
            raise ValueError(
                "Pinned guard margins differ from the retained Dev comparison"
            )
        expected_cand_version = (
            model_version_hash(row["model"], row["source_sha256"], core_hash)
            if native_closure
            else pin["model_version_hash"]
        )
        if row["source_sha256"] != pin["source_sha256"] or row["model_version_hash"] != expected_cand_version:
            raise ValueError(f"{row['model']} model closure differs from its S-1 run")

    chosen = select_development_finalist(results)
    if any(
        pin[key] != chosen[key]
        for key in (
            "model",
            "source_sha256",
            "evaluation_identity",
            "protocol_hash",
            "model_version_hash",
            "champion_evaluation_identity",
            "champion_model_version_hash",
        )
    ):
        raise ValueError(
            "Pin must identify the best eligible S-1 variant and its exact evidence"
        )

    parity = pd.read_csv(BytesIO(evidence["development_prefix_parity"]))
    for binding in (chosen, champ_run):
        validate_prefix_parity(parity, binding, list(range(1, 8)))
    margins = json.loads(evidence["development_guard_margins"])
    if set(margins) != set(GUARD_SEMANTICS) or not all(
        type(value) in (int, float) and math.isfinite(value) and value >= 0
        for value in margins.values()
    ):
        raise ValueError("Incomplete or invalid pinned Development guard margins")
    constructor = grid[pin["model"]]
    instance = constructor()
    if not pin["parameters"] or any(
        getattr(instance, param, None) != value
        for param, value in pin["parameters"].items()
    ):
        raise ValueError(
            "Pinned candidate parameters differ from the reviewed constructor"
        )
    host_candidate_version = model_version_hash(pin["model"], pin["source_sha256"], core_hash)
    return FrozenSelection(
        sha256(raw_pin).hexdigest(),
        core_hash,
        lane,
        {
            "champion": ReviewedModel(
                champion, champion_constructor, champion_source, champion_version
            ),
            "candidate": ReviewedModel(
                pin["model"],
                constructor,
                pin["source_sha256"],
                host_candidate_version,
            ),
        },
        margins,
    )


def _file_digests(paths: list[Path]) -> dict[str, str]:
    return {path.name: sha256(path.read_bytes()).hexdigest() for path in paths}


def attempt_identity(selection: FrozenSelection) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "season": SEASON,
        "lane": selection.lane,
        "pin_sha256": selection.pin_digest,
        "core_closure_hash": selection.core_hash,
        "arms": {
            arm: {
                "model": model.name,
                "model_version_hash": model.version,
                "source_sha256": model.source_digest,
            }
            for arm, model in selection.arms.items()
        },
        "protocol_source_digests": _file_digests(
            [
                Path(__file__),
                Path(__file__).with_name("run_s1_replay.py"),
                Path(__file__).with_name("s2_historical_replay_inputs.py"),
                Path(__file__).with_name("historical_replay_inputs.py"),
                Path(__file__).with_name("compare_historical_replays.py"),
                Path(__file__).with_name("audit_historical_prefix.py"),
                *protocol_source_files(),
            ]
        ),
        "initial_manifest_digests": _file_digests(
            [AMENDMENTS, CONFIG_ROOT / "dev_mirror_2024_25_manifest.json"]
        ),
        "required_deadlines": DAYS,
    }


def _canonical_bytes(payload: dict[str, Any]) -> bytes:
    return (
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False).encode() + b"\n"
    )


def _protocol_hash(attempt_digest: str, seed: Path) -> str:
    paths = protocol_data_files(SEASON, seed)
    return sha256(
        bytes.fromhex(attempt_digest)
        + b"".join(sha256(path.read_bytes()).digest() for path in paths)
    ).hexdigest()


@contextmanager
def historical_run_lock(path: Path) -> Iterator[None]:
    """Acquire the existing runner lock without waiting or removing its file."""
    with path.open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            try:
                yield
            finally:
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            return

        import fcntl

        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def _reserve_json(path: Path, payload: dict[str, Any]) -> None:
    """Install a fully written reservation atomically without replacing a prior look."""
    encoded = _canonical_bytes(payload)
    handle = NamedTemporaryFile(dir=path.parent, delete=False)
    temporary = Path(handle.name)
    try:
        with handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            if os.name == "nt":
                # Windows rename fails when the destination already exists.
                temporary.rename(path)
            else:
                os.link(temporary, path)
        except FileExistsError:
            if path.is_symlink() or path.read_bytes() != encoded:
                raise ValueError(
                    f"Incompatible S-2 look already reserved at {path}"
                ) from None
    finally:
        temporary.unlink(missing_ok=True)


def verified_s2_directories(
    selection: FrozenSelection,
    *,
    require_both_input_inventories: bool = False,
) -> tuple[dict[str, Path], str]:
    directory = selection.attempt_dir
    attempt = directory / "attempt.json"
    if attempt.is_symlink() or attempt.read_bytes() != _canonical_bytes(
        attempt_identity(selection)
    ):
        raise ValueError("S-2 reservation differs from the pinned attempt")
    protocol_path = directory / "protocol.json"
    if protocol_path.is_symlink():
        raise ValueError("S-2 shared protocol must reside under its reservation")
    protocol = json.loads(protocol_path.read_bytes())
    if protocol["attempt_sha256"] != sha256(
        attempt.read_bytes()
    ).hexdigest() or not is_sha256(protocol["protocol_hash"]):
        raise ValueError("S-2 protocol differs from the reserved attempt")
    result = {
        arm: replay_directory(
            directory / arm, model.name, 38, model.version, protocol["protocol_hash"]
        )
        for arm, model in selection.arms.items()
    }
    if any(path.resolve() != path for path in result.values()):
        raise ValueError("S-2 replay paths must remain under their reserved arms")
    if require_both_input_inventories:
        for arm in result:
            seed = directory / arm / "seed/seed_2023-24"
            if (
                _protocol_hash(protocol["attempt_sha256"], seed)
                != protocol["protocol_hash"]
            ):
                raise ValueError(
                    f"S-2 {arm} archive or staged seed changed after reservation"
                )
    return result, protocol["protocol_hash"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pin", type=Path, required=True)
    parser.add_argument(
        "--work",
        type=Path,
        help="Optional compatibility check for the canonical lane folder",
    )
    parser.add_argument("--arm", choices=("champion", "candidate"), required=True)
    parser.add_argument(
        "--mode",
        choices=("rolling", "paired", "guardrail-k3"),
        default="rolling",
        help="Execution mode under S-2 single-look reservation.",
    )
    parser.add_argument(
        "--champion-dir",
        type=Path,
        help="Reserved S-2 Champion rolling replay directory providing causal pre_states for --mode paired.",
    )
    args = parser.parse_args()
    if args.mode == "paired" and args.champion_dir is None:
        parser.error("--mode paired requires --champion-dir")
    selection = _verified_selection(args.pin)
    directory = selection.attempt_dir
    if args.work is not None and args.work.resolve() != directory:
        parser.error(f"S-2 work folder must be {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    attempt = attempt_identity(selection)
    _reserve_json(directory / "attempt.json", attempt)

    work = directory / args.arm
    if work.resolve() != work or (work / "replays").resolve() != work / "replays":
        raise ValueError("S-2 replay path must remain under its reserved arm")
    work.mkdir(exist_ok=True)
    with historical_run_lock(work / ".arm.lock"):
        manifest, seed = stage_s2_inputs(work)
        attempt_digest = sha256(_canonical_bytes(attempt)).hexdigest()
        _reserve_json(
            directory / "protocol.json",
            {
                "attempt_sha256": attempt_digest,
                "protocol_hash": _protocol_hash(attempt_digest, seed),
            },
        )
        directories, protocol = verified_s2_directories(selection)
        model = selection.arms[args.arm]
        if directories[args.arm].parent.parent != work:
            raise ValueError("Replay arm does not match its reservation")
        if args.mode == "paired":
            champ_dir = args.champion_dir.resolve()
            if champ_dir != directories["champion"]:
                raise ValueError("S-2 paired pre_states must come from reserved S-2 Champion replay")
            execute_paired_common_state(
                model.name,
                model.factory,
                model.source_digest,
                work,
                SEASON,
                manifest,
                seed,
                champ_dir,
                38,
                model.version,
                protocol,
                purpose="historical_filter",
            )
        elif args.mode == "guardrail-k3":
            execute_guardrail_k3(
                model.name,
                model.factory,
                model.source_digest,
                work,
                SEASON,
                manifest,
                seed,
                38,
                model.version,
                protocol,
                purpose="historical_filter",
            )
        else:
            execute_replay(
                model.name,
                model.factory,
                model.source_digest,
                work,
                SEASON,
                manifest,
                seed,
                38,
                model.version,
                protocol,
            )


if __name__ == "__main__":
    main()
