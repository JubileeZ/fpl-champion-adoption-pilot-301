from datetime import UTC, datetime, timedelta
import json
import lzma
from pathlib import Path
import subprocess

import pandas as pd
import pytest

import commands.capture_availability_snapshot as capture_command
from features.availability_snapshots import (
    AVAILABILITY_HISTORY_COLUMNS,
    filter_causal_availability_history,
    is_inside_capture_window,
    load_availability_history_parquet,
    load_empirical_mirror_availability_history,
    resolve_latest_snapshot,
    sync_availability_history_cache,
    write_availability_snapshot,
)


DEADLINE = datetime(2026, 8, 1, 12, tzinfo=UTC)
PLAYERS = pd.DataFrame([{"id": 1, "club_id": 10, "chance_of_playing_next_round": 50}])
CLUBS = pd.DataFrame([{"id": 10, "strength": 4}])
FIXTURES = pd.DataFrame([{"id": 20, "event": 1, "team_h": 10, "team_a": 11}])


def test_capture_window_boundaries():
    assert is_inside_capture_window(DEADLINE, DEADLINE - timedelta(hours=48))
    assert is_inside_capture_window(DEADLINE, DEADLINE - timedelta(hours=1))
    assert not is_inside_capture_window(DEADLINE, DEADLINE)
    assert not is_inside_capture_window(DEADLINE, DEADLINE - timedelta(hours=49))


def test_writer_skips_unchanged_content_and_resolver_uses_latest_before_deadline(tmp_path: Path):
    first = write_availability_snapshot(
        tmp_path,
        "2026-27",
        1,
        DEADLINE,
        DEADLINE - timedelta(hours=24),
        PLAYERS,
        CLUBS,
        FIXTURES,
    )
    assert first is not None

    unchanged = write_availability_snapshot(
        tmp_path,
        "2026-27",
        1,
        DEADLINE,
        DEADLINE - timedelta(hours=12),
        PLAYERS,
        CLUBS,
        FIXTURES,
    )
    assert unchanged is None

    changed_players = PLAYERS.assign(chance_of_playing_next_round=0)
    changed = write_availability_snapshot(
        tmp_path,
        "2026-27",
        1,
        DEADLINE,
        DEADLINE - timedelta(hours=6),
        changed_players,
        CLUBS,
        FIXTURES,
    )
    assert changed is not None

    resolved = resolve_latest_snapshot(tmp_path, "2026-27", 1, DEADLINE)
    assert resolved is not None
    assert resolved["players"].iloc[0]["chance_of_playing_next_round"] == 0
    assert resolved["metadata"]["content_hash"] != ""

    assert resolve_latest_snapshot(tmp_path, "2026-27", 1, DEADLINE - timedelta(hours=7)) is None
    assert resolve_latest_snapshot(tmp_path, "2026-27", 1, DEADLINE - timedelta(hours=25)) is None


def test_writer_hashes_nested_list_columns(tmp_path: Path):
    nested_players = PLAYERS.assign(
        price_change_projections=[[{"offset": 1, "likelihood": 0}, {"offset": 0, "likelihood": 1}]],
        scout_risks=[[]],
    )
    nested_fixtures = FIXTURES.assign(stats=[[]])
    package = write_availability_snapshot(
        tmp_path,
        "2026-27",
        1,
        DEADLINE,
        DEADLINE - timedelta(hours=24),
        nested_players,
        CLUBS,
        nested_fixtures,
    )
    assert package is not None
    unchanged = write_availability_snapshot(
        tmp_path,
        "2026-27",
        1,
        DEADLINE,
        DEADLINE - timedelta(hours=12),
        nested_players,
        CLUBS,
        nested_fixtures,
    )
    assert unchanged is None


def test_resolver_rejects_tampered_snapshot_content(tmp_path: Path):
    package = write_availability_snapshot(
        tmp_path,
        "2026-27",
        1,
        DEADLINE,
        DEADLINE - timedelta(hours=24),
        PLAYERS,
        CLUBS,
        FIXTURES,
    )
    assert package is not None
    PLAYERS.assign(chance_of_playing_next_round=0).to_parquet(package / "players.parquet", index=False)

    assert resolve_latest_snapshot(tmp_path, "2026-27", 1, DEADLINE) is None


def test_writer_removes_failed_temporary_package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def fail_to_parquet(self: pd.DataFrame, *args: object, **kwargs: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", fail_to_parquet)

    with pytest.raises(OSError, match="disk full"):
        write_availability_snapshot(
            tmp_path,
            "2026-27",
            1,
            DEADLINE,
            DEADLINE - timedelta(hours=24),
            PLAYERS,
            CLUBS,
            FIXTURES,
        )

    assert not list(tmp_path.glob("2026-27/GW1/.*.tmp-*"))


@pytest.mark.asyncio
async def test_capture_command_uses_mocked_public_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    async def bootstrap(*args: object, **kwargs: object) -> dict[str, object]:
        return {
            "events": [
                {
                    "id": 1,
                    "is_next": True,
                    "deadline_time": "2026-08-01T12:00:00Z",
                }
            ],
            "elements": [{"id": 1, "team": 10, "element_type": 2}],
            "teams": [{"id": 10, "strength": 4}],
        }

    async def fixtures(*args: object, **kwargs: object) -> list[dict[str, object]]:
        return [{"id": 20, "event": 1, "team_h": 10, "team_a": 11}]

    monkeypatch.setattr(capture_command, "fetch_bootstrap_static", bootstrap)
    monkeypatch.setattr(capture_command, "fetch_gameweek_fixtures", fixtures)

    package = await capture_command.capture(
        "2026-27",
        tmp_path,
        captured_at=datetime(2026, 8, 1, 0, tzinfo=UTC),
    )

    assert package is not None
    assert (package / "players.parquet").exists()
    assert (package / "fixtures.parquet").exists()


def test_filter_causal_availability_history_and_parquet_fallback(tmp_path: Path) -> None:
    empty_default = load_availability_history_parquet(tmp_path / "missing_processed", target_gw=5)
    assert list(empty_default.columns) == list(AVAILABILITY_HISTORY_COLUMNS)
    assert empty_default.empty

    assert filter_causal_availability_history(None, target_gw=5).empty

    raw_df = pd.DataFrame([
        {"player_id": 10, "gameweek_id": 3, "status": "I", "chance_of_playing_next_round": 0.0, "news": "Knee"},
        {"player_id": 10, "gameweek_id": 5, "status": "a", "chance_of_playing_next_round": 100.0, "news": ""},
        {"player_id": 11, "gameweek_id": 6, "status": "d", "chance_of_playing_next_round": 50.0, "news": "Knock"},
    ])
    filtered = filter_causal_availability_history(raw_df, target_gw=5)
    assert list(filtered.columns) == list(AVAILABILITY_HISTORY_COLUMNS)
    assert filtered["gameweek_id"].tolist() == [3]
    assert filtered["status"].tolist() == ["i"]

    processed_dir = tmp_path / "processed"
    processed_dir.mkdir()
    raw_df.to_parquet(processed_dir / "availability_history.parquet", index=False)
    loaded = load_availability_history_parquet(processed_dir, target_gw=5)
    assert loaded["gameweek_id"].tolist() == [3]
    assert loaded["player_id"].tolist() == [10]


def test_load_empirical_mirror_availability_history_causal(tmp_path: Path) -> None:
    assert load_empirical_mirror_availability_history("2025-26", target_gw=1, mirrors_root=tmp_path).empty
    assert load_empirical_mirror_availability_history("2025-26", target_gw=5, mirrors_root=tmp_path).empty

    bootstraps_dir = tmp_path / "2025-26" / "bootstraps"
    bootstraps_dir.mkdir(parents=True)
    for gw, st, ch, news in (
        (1, "a", None, ""),
        (2, "i", 0, "Hamstring"),
        (3, "d", 75, "Knock"),
    ):
        payload = {
            "elements": [
                {"id": 7, "status": st, "chance_of_playing_next_round": ch, "news": news},
            ]
        }
        with lzma.open(bootstraps_dir / f"gw{gw:02d}.json.xz", "wt", encoding="utf-8") as fh:
            json.dump(payload, fh)

    causal = load_empirical_mirror_availability_history("2025-26", target_gw=3, mirrors_root=tmp_path)
    assert list(causal.columns) == list(AVAILABILITY_HISTORY_COLUMNS)
    assert causal["gameweek_id"].tolist() == [1, 2]
    assert causal["status"].tolist() == ["a", "i"]
    assert pd.isna(causal.loc[causal["gameweek_id"] == 1, "chance_of_playing_next_round"].iloc[0])
    assert causal.loc[causal["gameweek_id"] == 2, "news"].iloc[0] == "Hamstring"


def _write_snapshot_pkg(
    root: Path,
    season: str,
    gw: int,
    deadline: datetime,
    captured_at: datetime,
    players: pd.DataFrame,
) -> Path:
    captured_label = captured_at.strftime("%Y%m%dT%H%M%SZ")
    pkg = root / "data" / "availability-snapshots" / season / f"GW{gw}" / f"{captured_label}-deadbeef0000"
    pkg.mkdir(parents=True, exist_ok=True)
    players.to_parquet(pkg / "players.parquet", index=False)
    pd.DataFrame([{"id": 10}]).to_parquet(pkg / "clubs.parquet", index=False)
    pd.DataFrame([{"id": 20, "gameweek_id": gw}]).to_parquet(pkg / "fixtures.parquet", index=False)
    metadata = {
        "schema_version": "1",
        "season": season,
        "target_gameweek": gw,
        "deadline": deadline.isoformat().replace("+00:00", "Z"),
        "captured_at": captured_at.isoformat().replace("+00:00", "Z"),
        "content_hash": "deadbeef0000",
    }
    (pkg / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    return pkg


def test_sync_availability_history_cache_git_local_and_fallback(tmp_path: Path) -> None:
    empty_proc = tmp_path / "empty_proc"
    empty_proc.mkdir()
    assert (
        sync_availability_history_cache(
            "2026-27",
            empty_proc,
            snapshot_root=tmp_path / "no_snaps",
            project_root=tmp_path / "no_repo",
            fetch_remote=False,
        )
        is None
    )

    bare_repo = tmp_path / "origin.git"
    subprocess.run(["git", "init", "--bare", str(bare_repo)], check=True, capture_output=True)
    seed_repo = tmp_path / "seed_repo"
    subprocess.run(["git", "init", str(seed_repo)], check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=seed_repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=seed_repo, check=True)
    subprocess.run(["git", "checkout", "-b", "availability-snapshots"], cwd=seed_repo, check=True, capture_output=True)

    dl1 = datetime(2026, 8, 15, 11, 0, tzinfo=UTC)
    dl2 = datetime(2026, 8, 22, 11, 0, tzinfo=UTC)
    _write_snapshot_pkg(
        seed_repo,
        "2026-27",
        1,
        dl1,
        dl1 - timedelta(hours=10),
        pd.DataFrame([{"id": 1, "status": "d", "chance_of_playing_next_round": 75.0, "news": "Early"}]),
    )
    _write_snapshot_pkg(
        seed_repo,
        "2026-27",
        1,
        dl1,
        dl1 - timedelta(hours=2),
        pd.DataFrame([{"id": 1, "status": "i", "chance_of_playing_next_round": 0.0, "news": "Late pre-dl"}]),
    )
    _write_snapshot_pkg(
        seed_repo,
        "2026-27",
        2,
        dl2,
        dl2 - timedelta(hours=5),
        pd.DataFrame([{"id": 1, "status": "a", "chance_of_playing_next_round": 100.0, "news": "Git GW2"}]),
    )
    # Post-deadline package that must be ignored
    _write_snapshot_pkg(
        seed_repo,
        "2026-27",
        2,
        dl2,
        dl2 + timedelta(hours=1),
        pd.DataFrame([{"id": 1, "status": "u", "chance_of_playing_next_round": 0.0, "news": "Post-deadline"}]),
    )
    subprocess.run(["git", "add", "."], cwd=seed_repo, check=True)
    subprocess.run(["git", "commit", "-m", "snapshots"], cwd=seed_repo, check=True, capture_output=True)
    subprocess.run(["git", "remote", "add", "origin", str(bare_repo)], cwd=seed_repo, check=True)
    subprocess.run(["git", "push", "origin", "availability-snapshots"], cwd=seed_repo, check=True, capture_output=True)

    work_repo = tmp_path / "work_repo"
    subprocess.run(["git", "init", str(work_repo)], check=True, capture_output=True)
    subprocess.run(["git", "remote", "add", "origin", str(bare_repo)], cwd=work_repo, check=True)

    # Newer local GW2 package overrides Git GW2 while GW1 comes from Git branch
    local_snap_root = work_repo / "data" / "availability-snapshots"
    _write_snapshot_pkg(
        work_repo,
        "2026-27",
        2,
        dl2,
        dl2 - timedelta(hours=1),
        pd.DataFrame([{"id": 1, "status": "d", "chance_of_playing_next_round": 50.0, "news": "Local newer GW2"}]),
    )

    processed_dir = work_repo / "data" / "processed"
    processed_dir.mkdir(parents=True)
    out_path = sync_availability_history_cache(
        "2026-27",
        processed_dir,
        snapshot_root=local_snap_root,
        project_root=work_repo,
        fetch_remote=True,
    )
    assert out_path == processed_dir / "availability_history.parquet"
    assert out_path.exists()

    df = pd.read_parquet(out_path)
    assert list(df.columns) == list(AVAILABILITY_HISTORY_COLUMNS)
    assert df["gameweek_id"].tolist() == [1, 2]
    assert df.loc[df["gameweek_id"] == 1, "news"].iloc[0] == "Late pre-dl"
    assert df.loc[df["gameweek_id"] == 2, "news"].iloc[0] == "Local newer GW2"

    # Offline / local-only update for GW3 preserves GW1 and GW2 already cached
    dl3 = datetime(2026, 8, 29, 11, 0, tzinfo=UTC)
    _write_snapshot_pkg(
        work_repo,
        "2026-27",
        3,
        dl3,
        dl3 - timedelta(hours=3),
        pd.DataFrame([{"id": 1, "status": "a", "chance_of_playing_next_round": 100.0, "news": "Local GW3"}]),
    )
    subprocess.run(["git", "remote", "set-url", "origin", str(tmp_path / "missing_remote.git")], cwd=work_repo, check=True)
    out_path2 = sync_availability_history_cache(
        "2026-27",
        processed_dir,
        snapshot_root=local_snap_root,
        project_root=work_repo,
        fetch_remote=True,
    )
    assert out_path2 == out_path
    df2 = pd.read_parquet(out_path2)
    assert df2["gameweek_id"].tolist() == [1, 2, 3]
    assert load_availability_history_parquet(processed_dir, target_gw=3)["gameweek_id"].tolist() == [1, 2]
