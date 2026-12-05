"""Scientific verdict test double for the disposable Gate 9 repository."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch

from backtesting import portable_evidence
from backtesting.promotion_evidence import CHECKPOINT_EVIDENCE_V2, content_hash
from commands.manage_champion_adoption import main as adoption_main
from models.selection import DEFAULT_CONFIG_PATH, ModelSelection, load_model_selection, save_model_selection

REPOSITORY = "JubileeZ/fpl-champion-adoption-pilot-301"
FIXTURE_VERSION = "gate9-synthetic-fixture-301"
SLATE = "synthetic-gate9-pilot-301"
SEASON = "2099-00"
CHAMPION = "def_xg_shrink_challenger"
CANDIDATE = "adaptive_causal_challenger"
PROTOCOL = {"fixture_only": True, "slate": SLATE, "season": SEASON}
PROTOCOL_HASH = content_hash(PROTOCOL)
SELECTION = ModelSelection(
    champion=CHAMPION,
    candidates=(CANDIDATE,),
    provisional_active=CANDIDATE,
    podium_frozen_season=SEASON,
    podium_sealed=True,
    frozen_protocol_hash=PROTOCOL_HASH,
)


def _assert_pilot_repository() -> None:
    expected = REPOSITORY.casefold()
    if os.environ.get("GITHUB_REPOSITORY", "").casefold() != expected:
        raise ValueError("Synthetic adoption is restricted to the pilot repository")
    remote = subprocess.check_output(
        ["git", "remote", "get-url", "origin"], cwd=DEFAULT_CONFIG_PATH.parent.parent, text=True,
    ).strip()
    if remote.removesuffix(".git").casefold() != f"https://github.com/{expected}":
        raise ValueError("Synthetic adoption requires the pilot repository as origin")


def _request() -> dict[str, Any]:
    return {
        "version": FIXTURE_VERSION,
        "fixture_only": True,
        "checkpoint_gw": 15,
        "selection_path": "selection.json",
        "registry_path": "registry.jsonl",
        "protocol": {"path": "protocol.json", "sha256": PROTOCOL_HASH},
        "parameters": {"path": "parameters.json", "sha256": content_hash({})},
    }


def _bundle() -> dict[str, Any]:
    closure = portable_evidence.compute_serving_model_closure((CHAMPION, CANDIDATE))
    bundle = {
        "version": FIXTURE_VERSION,
        "fixture_only": True,
        "checkpoint_gw": 15,
        "candidate_name": CANDIDATE,
        "former_champion": CHAMPION,
        "recommended_champion": CANDIDATE,
        "scientific_verdict": "synthetic",
        "execution_status": "synthetic",
        "empirical_admission": False,
        "request_path": "request.json",
        "selection_sha256": content_hash(asdict(SELECTION)),
        "serving_model_closure_hash": closure.serving_model_closure_hash,
        "model_runtime_bindings": closure.model_runtime_bindings,
        "protocol_hash": PROTOCOL_HASH,
    }
    return {**bundle, "bundle_hash": content_hash(bundle)}


def _verify_synthetic_bundle(bundle_path: Path, *, require_finalized: bool = True) -> dict[str, Any]:
    root = bundle_path.parent
    if (
        not require_finalized
        or json.loads(bundle_path.read_bytes()) != (bundle := _bundle())
        or json.loads((root / "request.json").read_bytes()) != _request()
        or json.loads((root / "protocol.json").read_bytes()) != PROTOCOL
        or json.loads((root / "parameters.json").read_bytes()) != {}
        or load_model_selection(root / "selection.json") != SELECTION
    ):
        raise ValueError("Expected the exact synthetic Gate 9 fixture")
    return {
        **bundle,
        "version": CHECKPOINT_EVIDENCE_V2,
        "scientific_verdict": "pass",
        "execution_status": "complete",
        "empirical_admission": True,
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")


def _seed(output: Path) -> int:
    if load_model_selection(DEFAULT_CONFIG_PATH) != SELECTION:
        raise ValueError("Pilot main must contain the synthetic sealed slate before seeding")
    with TemporaryDirectory(prefix="gate9-synthetic-fixture-") as tmp:
        root = Path(tmp)
        for name, payload in (
            ("bundle.json", _bundle()),
            ("request.json", _request()),
            ("protocol.json", PROTOCOL),
            ("parameters.json", {}),
        ):
            _write_json(root / name, payload)
        save_model_selection(SELECTION, root / "selection.json")
        (root / "registry.jsonl").touch()
        packed = portable_evidence.pack_checkpoint_snapshot(root / "bundle.json", output_dir=output / "snapshots")
    print(json.dumps({
        "slate_id": SLATE,
        "season": SEASON,
        "checkpoint_gw": "15",
        "candidate_name": CANDIDATE,
        "expected_champion": CHAMPION,
        "bundle_hash": packed["bundle_hash"],
        "archive_sha256": packed["archive_sha256"],
        "snapshot_archive": Path(packed["archive_path"]).relative_to(output.resolve()).as_posix(),
        "protocol_hash": PROTOCOL_HASH,
        "net_delta": "1.0",
    }, sort_keys=True))
    return 0


def main(argv: list[str]) -> int:
    _assert_pilot_repository()
    if len(argv) == 2 and argv[0] == "seed":
        with patch.object(portable_evidence, "_verify_bundle_in_dir", _verify_synthetic_bundle):
            return _seed(Path(argv[1]))
    if not argv or argv[0] not in {"prepare-adoption-pr", "verify-adoption-pr", "execute-protected-merge"}:
        raise ValueError("Expected seed or a pilot adoption verification command")
    if argv[0] == "execute-protected-merge":
        argv = [*argv, "--repo", REPOSITORY, "--require-live-checks", "--merge-via-github-api"]
    with patch.object(portable_evidence, "_verify_bundle_in_dir", _verify_synthetic_bundle):
        return adoption_main(argv)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
