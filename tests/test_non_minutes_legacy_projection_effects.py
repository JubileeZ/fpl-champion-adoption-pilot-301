"""Checks using small, complete Development projection receipts."""

from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
from types import ModuleType

import pandas as pd
import pytest

from backtesting.walkforward import LEDGER_COMPONENTS


@pytest.fixture
def audit_module(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    research = Path(__file__).resolve().parents[1] / "docs/research"
    monkeypatch.syspath_prepend(str(research / "candidate-ideation"))
    monkeypatch.syspath_prepend(str(research / "non-minutes-legacy-retest"))
    return import_module("audit_development_projection_effects")


def _arm(
    directory: Path, model: str, changes: dict[str, float | int] | None = None, *,
    duplicate: bool = False, lead_only: bool = False,
) -> None:
    directory.joinpath("projections").mkdir(parents=True)
    is_champion = model == "def_xg_shrink_challenger"
    source = Path(__file__).resolve().parents[1] / "models" / f"{model}.py"
    source_hash = sha256(source.read_bytes()).hexdigest() if is_champion else "b" * 64
    rows = []
    for week in range(1, 39):
        row = {
            "player_id": 42, "gameweek_id": week, "fixture_id": week, "projected_minutes": 60.0,
            "projected_points": 1.0, "p_dnp": 0.25, "p_start": 0.5, "p_sub_in": 0.25,
            "xmins_if_start": 80.0, "xmins_if_sub_in": 20.0, "p_60_if_start": 0.5,
            "p_60_if_sub_in": 0.0, **dict.fromkeys(LEDGER_COMPONENTS, 1.0),
        }
        forecasts = [row]
        if week == 7 and lead_only:
            forecasts.append({**row, "gameweek_id": 8, "fixture_id": 8})
        if week == 7:
            forecasts[-1].update(changes or {})
            if duplicate:
                forecasts.append(row)
        path = directory / "projections" / f"gw{week:02d}.parquet"
        pd.DataFrame(forecasts).to_parquet(path, index=False)
        rows.append({
            "season": "2025-26", "model": model, "gameweek": week, "anchor_id": "shared-anchor",
            "protocol_hash": "a" * 64, "evaluation_identity": sha256(model.encode()).hexdigest(),
            "checkpoint_id": sha256(f"{model}/{week}".encode()).hexdigest(),
            "source_sha256": source_hash, "model_version_hash": ("c" if is_champion else "e") * 64,
            "projection_sha256": sha256(path.read_bytes()).hexdigest(),
            "forecast_hash": "d" * 64,
        })
    name = "scores.csv" if is_champion else "paired_scores.csv"
    pd.DataFrame(rows).to_csv(directory / name, index=False)


def test_audits_receipted_actual_target_activity(audit_module: ModuleType, tmp_path: Path) -> None:
    champion, candidate, result = (tmp_path / item for item in ("champion", "candidate", "report.json"))
    _arm(champion, "def_xg_shrink_challenger")
    _arm(candidate, "static_assists_a", {"xp_assists": 1.5, "projected_points": 1.5})
    champion_receipts = champion / "scores.csv"
    champion_payload = champion_receipts.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    champion_receipts.write_bytes(champion_payload)
    candidate_payload = (candidate / "paired_scores.csv").read_bytes()

    audit_module.audit_development_projection_effects(champion, candidate, "static_assists_a", result)

    report = json.loads(result.read_text(encoding="utf-8"))
    assert report["season"] == "2025-26"
    assert report["champion_score_receipts_sha256"] == sha256(champion_payload).hexdigest()
    assert report["candidate_score_receipts_sha256"] == sha256(candidate_payload).hexdigest()
    assert report["champion_model_version_hash"] == "c" * 64
    assert report["candidate_model_version_hash"] == "e" * 64
    assert report["target_activity"]["xp_assists"]["decision_gameweeks"] == [7]
    assert report["target_activity"]["xp_assists"]["changed_forecast_rows"] == 1
    assert report["target_activity"]["xp_assists"]["max_abs_delta"] == 0.5
    assert "projected_minutes" not in report["changed_columns"]
    assert report["component_eligible"] is True


@pytest.mark.parametrize(
    ("changes", "duplicate", "message"),
    [
        ({"xp_assists": float("inf")}, False, "Nonfinite"),
        ({"xp_assists": 1.5, "player_id": 43}, False, "populations differ"),
        ({"xp_assists": 1.5}, True, "Invalid fixture projection keys"),
    ],
)
def test_rejects_projections_with_invalid_integrity(
    audit_module: ModuleType, tmp_path: Path, changes: dict[str, float | int], duplicate: bool, message: str,
) -> None:
    champion, candidate, result = (tmp_path / item for item in ("champion", "candidate", "report.json"))
    _arm(champion, "def_xg_shrink_challenger")
    _arm(candidate, "static_assists_a", changes, duplicate=duplicate)

    with pytest.raises(ValueError, match=message):
        audit_module.audit_development_projection_effects(champion, candidate, "static_assists_a", result)

    assert not result.exists()


@pytest.mark.parametrize(
    ("changes", "unexpected", "target_active"),
    [({"xp_assists": 1.5, "projected_minutes": 61.0}, ["projected_minutes"], True), ({}, [], False)],
)
def test_reports_ineligible_but_integral_component_effects(
    audit_module: ModuleType, tmp_path: Path, changes: dict[str, float],
    unexpected: list[str], target_active: bool,
) -> None:
    champion, candidate, result = (tmp_path / item for item in ("champion", "candidate", "report.json"))
    _arm(champion, "def_xg_shrink_challenger")
    _arm(candidate, "static_assists_a", changes)

    audit_module.audit_development_projection_effects(champion, candidate, "static_assists_a", result)

    report = json.loads(result.read_text(encoding="utf-8"))
    assert report["audited_origin_gameweeks"] == 38
    assert report["component_eligible"] is False
    assert report["unexpected_output_changes"] == unexpected
    assert report["target_active"] is target_active


def test_retains_forward_fixture_support_without_counting_it_as_current_target_activity(
    audit_module: ModuleType, tmp_path: Path,
) -> None:
    champion, candidate, result = (tmp_path / item for item in ("champion", "candidate", "report.json"))
    _arm(champion, "def_xg_shrink_challenger", lead_only=True)
    _arm(candidate, "static_assists_a", {"xp_assists": 1.5}, lead_only=True)

    audit_module.audit_development_projection_effects(champion, candidate, "static_assists_a", result)

    report = json.loads(result.read_text(encoding="utf-8"))
    assert report["target_activity"]["xp_assists"]["forecast_origin_gameweeks"] == [7]
    assert report["target_activity"]["xp_assists"]["decision_gameweeks"] == []
    assert report["target_active"] is False
    assert report["component_eligible"] is False


def test_rejects_projection_that_differs_from_the_score_receipt(audit_module: ModuleType, tmp_path: Path) -> None:
    champion, candidate, result = (tmp_path / item for item in ("champion", "candidate", "report.json"))
    _arm(champion, "def_xg_shrink_challenger")
    _arm(candidate, "static_assists_a", {"xp_assists": 1.5})
    path = candidate / "projections/gw07.parquet"
    pd.read_parquet(path).assign(xp_assists=4.0).to_parquet(path, index=False)

    with pytest.raises(ValueError, match="projection checksum mismatch"):
        audit_module.audit_development_projection_effects(champion, candidate, "static_assists_a", result)


def test_reports_ext20_coupled_changes(audit_module: ModuleType, tmp_path: Path) -> None:
    champion, candidate, result = (tmp_path / item for item in ("champion", "candidate", "report.json"))
    _arm(champion, "def_xg_shrink_challenger")
    _arm(candidate, "ext_20_t15_k800", {"xp_goals": 1.5, "projected_minutes": 62.0, "xp_assists": 1.1})

    audit_module.audit_development_projection_effects(champion, candidate, "ext_20_t15_k800", result)

    report = json.loads(result.read_text(encoding="utf-8"))
    assert set(report["target_activity"]) == {"xp_goals"}
    assert report["component_eligible"] is False
    assert report["target_active"] is True
    assert report["changed_columns"]["projected_minutes"]["max_abs_delta"] == 2.0
    assert report["changed_columns"]["xp_assists"]["decision_gameweeks"] == [7]
