"""Run and verify the frozen single-lever Development arms, sequentially."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile

from commands.run_stage_a_and_b import REPO
from run_s1_replay import model_version_hash, replay_directory, s1_protocol_hash
from run_s2_filter import historical_run_lock, is_sha256


TOPIC = Path(__file__).resolve().parent
IDEATION = TOPIC.parent / "candidate-ideation"
GAMEWEEKS = tuple(range(1, 39))
EVIDENCE_FILES = (
    "prefix_parity.csv", "paired_summary.json", "summary.json", "guard_margins.json",
    "projection_guards.csv", "common_state_weekly_scores.csv", "projection_effects.json",
)


@dataclass(frozen=True)
class FrozenArm:
    variant: str
    lane: str
    reviewed_source_lf_sha256: str


SHORTLIST = (
    FrozenArm("static_assists_a", "assists", "99aac41065c2669280d072d21f1e032f400706b4e5b934f3bc0195bfb6efe11b"),
    FrozenArm("ext_23_a20_k4", "defence", "1c5e9bc7e9ae73af5f147298085637343ca1a1a01b0dd2deb060bc23d88c84bd"),
    FrozenArm("ext_38_k08_d16", "two_part_goals", "6c7059b14245c418ba70796370d3e3fd11a4156642fd82330381dce80309c735"),
    FrozenArm("ext_20_t15_k800", "defender_goals", "ed093392ce49d9f2f4ca779a9e087682c062b0997a1ec1240e28b82a3ece585a"),
)


def _run(script: Path, *args: str) -> None:
    environment = os.environ.copy()
    environment.pop("STATIC_ATTACK_FILTER_SOURCE_ROOT", None)
    subprocess.run(
        [sys.executable, "-B", "-u", str(script), *args], cwd=REPO, env=environment, check=True,
    )


def complete_replay_inventory(
    directory: Path, *, paired: bool, expected: Mapping[str, str] | None = None,
) -> bool:
    """Detect an interrupted score or metadata write before resuming checkpoints."""
    identity = expected or {}
    filename = "paired_scores.csv" if paired else "scores.csv"
    try:
        with (directory / filename).open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if tuple(int(row["gameweek"]) for row in rows) != GAMEWEEKS:
            return False
        if any(not is_sha256(row.get("projection_sha256")) for row in rows) or any(
            row.get(key) != value for row in rows for key, value in identity.items()
        ):
            return False
        if paired:
            metadata = json.loads((directory / "paired_meta.json").read_bytes())
            return isinstance(metadata, dict) and metadata.get("through_gw") == len(GAMEWEEKS) and all(
                metadata.get(key) == identity[key]
                for key in ("model", "protocol_hash", "model_version_hash") if key in identity
            )
    except (FileNotFoundError, ValueError, TypeError, KeyError):
        return False
    return True


def _complete_evidence(out: Path, identity: Mapping[str, str]) -> None:
    payload = {
        **identity,
        "sha256": {name: sha256((out / name).read_bytes()).hexdigest() for name in EVIDENCE_FILES},
    }
    handle = NamedTemporaryFile(dir=out, delete=False)
    staged = Path(handle.name)
    try:
        with handle:
            handle.write((json.dumps(payload, indent=2, sort_keys=True) + "\n").encode())
        staged.replace(out / "complete.json")
    finally:
        staged.unlink(missing_ok=True)


def run_development_shortlist(work: Path, champion: Path, out: Path) -> None:
    work = work.resolve()
    champion = champion.resolve()
    out = out.resolve()
    if champion.parent != work / "replays" or not complete_replay_inventory(champion, paired=False):
        raise ValueError("A complete rolling Champion bank from this Development workspace is required")

    sources: list[tuple[FrozenArm, Path, str]] = []
    for arm in SHORTLIST:
        path = TOPIC / "prototypes" / arm.lane / "prototypes.py"
        payload = path.read_bytes()
        if sha256(payload.replace(b"\r\n", b"\n")).hexdigest() != arm.reviewed_source_lf_sha256:
            raise ValueError(f"Frozen {arm.variant} source changed after review")
        sources.append((arm, path, sha256(payload).hexdigest()))

    protocol = s1_protocol_hash(work / "seed" / "seed_2024-25")
    failed: list[str] = []
    with historical_run_lock(work / ".legacy-shortlist.lock"):
        for arm, source, digest in sources:
            variant_out = out / arm.variant / "paired"
            version = model_version_hash(arm.variant, digest)
            paired = replay_directory(
                work, arm.variant, len(GAMEWEEKS), version, protocol, paired=True,
            )
            identity = {
                "model": arm.variant, "protocol_hash": protocol,
                "model_version_hash": version, "source_sha256": digest,
            }
            (variant_out / "complete.json").unlink(missing_ok=True)
            try:
                if not complete_replay_inventory(paired, paired=True, expected=identity):
                    _run(
                        IDEATION / "run_s1_replay.py", "--work", str(work),
                        "--mode", "paired", "--champion-dir", str(champion),
                        "--prototype", str(source), "--variant", arm.variant,
                        "--reviewed-sha256", digest,
                    )
                _run(
                    IDEATION / "audit_historical_prefix.py", "--champion", str(champion),
                    "--candidate", str(paired), "--prototype", str(source),
                    "--reviewed-sha256", digest, "--out", str(variant_out / "prefix_parity.csv"),
                )
                _run(
                    TOPIC / "audit_development_projection_effects.py", "--champion", str(champion),
                    "--candidate", str(paired), "--variant", arm.variant,
                    "--out", str(variant_out / "projection_effects.json"),
                )
                _run(
                    IDEATION / "compare_historical_replays.py", "--champion", str(champion),
                    "--paired-candidate", str(paired), "--out", str(variant_out),
                )
                _run(
                    TOPIC / "export_development_weekly_scores.py", "--champion", str(champion),
                    "--candidate", str(paired), "--out", str(variant_out / "common_state_weekly_scores.csv"),
                )
                _complete_evidence(variant_out, identity)
            except subprocess.CalledProcessError as exc:
                print(f"{arm.variant} blocked at {Path(exc.cmd[3]).name} (exit {exc.returncode})", file=sys.stderr)
                failed.append(arm.variant)
    if failed:
        raise RuntimeError(f"Development evidence incomplete for {', '.join(failed)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--champion", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run_development_shortlist(args.work, args.champion, args.out)


if __name__ == "__main__":
    main()
