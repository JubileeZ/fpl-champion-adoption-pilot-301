from __future__ import annotations

import hashlib
import json
import subprocess
import tarfile
from pathlib import Path

import pytest

from backtesting.portable_evidence import verify_checkpoint_snapshot_archive
from commands.manage_champion_adoption import main as adoption_main
from models.selection import save_model_selection
from tests import pilot_adoption_301 as pilot


def test_pilot_workflow_refuses_a_production_checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_REPOSITORY", "JubileeZ/fpl-jubilee-ascent")
    output = tmp_path / "evidence"

    with pytest.raises(ValueError, match="pilot repository"):
        pilot.main(["seed", str(output)])

    assert not output.exists()


def test_pilot_snapshot_is_synthetic_and_unlocks_only_the_pilot_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GITHUB_REPOSITORY", pilot.REPOSITORY)
    checkout = tmp_path / "checkout"
    subprocess.run(["git", "init", "--quiet", str(checkout)], check=True)
    subprocess.run(
        ["git", "remote", "add", "origin", "https://github.com/JubileeZ/fpl-jubilee-ascent.git"],
        cwd=checkout, check=True,
    )
    base_selection = checkout / "config" / "model_selection.json"
    save_model_selection(pilot.SELECTION, base_selection)
    monkeypatch.setattr(pilot, "DEFAULT_CONFIG_PATH", base_selection)
    root = tmp_path / "evidence"
    with pytest.raises(ValueError, match="pilot repository as origin"):
        pilot.main(["seed", str(root)])
    assert not root.exists()

    subprocess.run(
        ["git", "remote", "set-url", "origin", f"https://github.com/{pilot.REPOSITORY}.git"],
        cwd=checkout, check=True,
    )
    assert pilot.main(["seed", str(root)]) == 0
    dispatch = json.loads(capsys.readouterr().out)
    snapshot = root / dispatch["snapshot_archive"]
    assert hashlib.sha256(snapshot.read_bytes()).hexdigest() == dispatch["archive_sha256"]
    with tarfile.open(snapshot) as archive:
        stored = archive.extractfile("bundle.json")
        assert stored is not None
        raw_bundle = json.load(stored)
    assert raw_bundle["empirical_admission"] is False
    assert raw_bundle["scientific_verdict"] == "synthetic"
    args = [
        "enqueue-pass", "--evidence-root", str(root),
        "--slate-id", dispatch["slate_id"], "--season", dispatch["season"],
        "--checkpoint-gw", dispatch["checkpoint_gw"], "--candidate-name", dispatch["candidate_name"],
        "--expected-champion", dispatch["expected_champion"], "--bundle-hash", dispatch["bundle_hash"],
        "--archive-sha256", dispatch["archive_sha256"], "--snapshot-archive", dispatch["snapshot_archive"],
        "--protocol-hash", dispatch["protocol_hash"], "--net-delta", "1", "--podium-index", "0",
    ]
    assert adoption_main(args) == 0
    request = json.loads(capsys.readouterr().out)
    selection = tmp_path / "model_selection.json"
    selection.write_bytes(base_selection.read_bytes())
    prepare = [
        "prepare-adoption-pr", "--evidence-root", str(root), "--request-id", request["request_id"],
        "--approval-ref", "local-pilot-review", "--actor", "local-reviewer", "--selection-path", str(selection),
    ]
    with pytest.raises(ValueError, match="Unsupported verified checkpoint recommendation bundle"):
        verify_checkpoint_snapshot_archive(snapshot, expected_archive_sha256=dispatch["archive_sha256"])
    assert not selection.with_suffix(".adoption.json").exists()
    assert pilot.main(prepare) == 0
    assert json.loads(capsys.readouterr().out)["champion"] == dispatch["candidate_name"]
    assert pilot.main([
        "verify-adoption-pr", "--evidence-root", str(root), "--request-id", request["request_id"],
        "--slate-id", dispatch["slate_id"], "--selection-path", str(selection),
        "--base-selection-path", str(base_selection), "--changed-file", "config/model_selection.json",
        "--changed-file", "config/model_selection.adoption.json",
    ]) == 0
    assert json.loads(capsys.readouterr().out)["verified"] is True
