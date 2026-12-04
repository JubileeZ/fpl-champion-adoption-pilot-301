"""Compare two verified Development exports on the same Champion states."""

from __future__ import annotations

import argparse
import csv
import json
from math import fsum, isclose, isfinite
from pathlib import Path

from backtesting.evidence_statistics import run_kendall_pw_hac_test
from backtesting.paired_decision_eval import assert_historical_eval_season
from backtesting.season_rules import load_season_lifecycle


_COMMON_FIELDS = (
    "season", "champion", "anchor_id", "protocol_hash", "champion_evaluation_identity",
    "pre_state_hash", "champion_checkpoint_id", "chip",
    "champion_realized", "champion_process", "champion_blend50",
)
_SCORE_NAMES = ("realized", "process", "blend50")
_CANDIDATE_FIELDS = ("candidate_evaluation_identity", "candidate_source_sha256", "candidate_model_version_hash")
_TOLERANCE = 1e-12


def _read_arm(path: Path, season: str) -> tuple[str, list[dict[str, str]]]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {
            "model", "gameweek", *_COMMON_FIELDS, *_CANDIDATE_FIELDS,
            *(f"candidate_{name}" for name in _SCORE_NAMES),
        }
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing common-state export columns in {path}")
        rows = list(reader)
    if [int(row["gameweek"]) for row in rows] != list(range(1, 39)):
        raise ValueError(f"Expected every Development Gameweek exactly once in {path}")
    for key in (
        "model", "season", "champion", "anchor_id", "protocol_hash", "champion_evaluation_identity",
        *_CANDIDATE_FIELDS,
    ):
        if not rows[0][key] or any(row[key] != rows[0][key] for row in rows):
            raise ValueError(f"Missing or changing {key} in {path}")
    if rows[0]["season"] != season:
        raise ValueError(f"Expected Development season {season} in {path}")
    return rows[0]["model"], rows


def compare_development_arms(challenger: Path, incumbent: Path) -> dict[str, str | float | int | bool]:
    season = load_season_lifecycle().season_for_role("development")
    assert_historical_eval_season(season, purpose="dev")
    challenger_name, challenger_rows = _read_arm(challenger, season)
    incumbent_name, incumbent_rows = _read_arm(incumbent, season)
    if challenger_name == incumbent_name:
        raise ValueError("Head-to-head needs two distinct Development arms")
    if challenger_rows[0]["candidate_evaluation_identity"] == incumbent_rows[0]["candidate_evaluation_identity"]:
        raise ValueError("Head-to-head needs distinct evaluation identities")

    deltas: dict[str, list[float]] = {metric: [] for metric in _SCORE_NAMES}
    for gw, (left, right) in enumerate(zip(challenger_rows, incumbent_rows, strict=True), start=1):
        if not (left["pre_state_hash"] and left["champion_checkpoint_id"]) or any(
            left[key] != right[key] for key in _COMMON_FIELDS
        ):
            raise ValueError(f"Common-state provenance differs at GW{gw}")
        for row in (left, right):
            for arm in ("champion", "candidate"):
                realized, process, blend = (float(row[f"{arm}_{metric}"]) for metric in _SCORE_NAMES)
                if not all(map(isfinite, (realized, process, blend))) or not isclose(
                    blend, (realized + process) / 2, rel_tol=0.0, abs_tol=_TOLERANCE
                ):
                    raise ValueError(f"Invalid {arm} score at GW{gw}")
        for metric, values in deltas.items():
            values.append(float(left[f"candidate_{metric}"]) - float(right[f"candidate_{metric}"]))

    totals = {metric: fsum(values) for metric, values in deltas.items()}
    hac = run_kendall_pw_hac_test(deltas["blend50"], alpha=0.10)
    return {
        "season": season,
        "challenger": challenger_name,
        "incumbent": incumbent_name,
        "challenger_evaluation_identity": challenger_rows[0]["candidate_evaluation_identity"],
        "challenger_source_sha256": challenger_rows[0]["candidate_source_sha256"],
        "challenger_model_version_hash": challenger_rows[0]["candidate_model_version_hash"],
        "incumbent_evaluation_identity": incumbent_rows[0]["candidate_evaluation_identity"],
        "incumbent_source_sha256": incumbent_rows[0]["candidate_source_sha256"],
        "incumbent_model_version_hash": incumbent_rows[0]["candidate_model_version_hash"],
        "champion_evaluation_identity": challenger_rows[0]["champion_evaluation_identity"],
        "anchor_id": challenger_rows[0]["anchor_id"],
        "protocol_hash": challenger_rows[0]["protocol_hash"],
        **{f"sum_delta_{metric}": total for metric, total in totals.items()},
        "nonzero_gameweeks": sum(abs(value) > _TOLERANCE for value in deltas["blend50"]),
        "hac_p_sup_blend50": hac.p_value_superiority,
        "incremental_score_passes": totals["blend50"] > _TOLERANCE and totals["realized"] >= 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("challenger", type=Path)
    parser.add_argument("incumbent", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare_development_arms(args.challenger, args.incumbent), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
