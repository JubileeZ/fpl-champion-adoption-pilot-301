"""Immutable, point-in-time availability snapshot packages."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import lzma
import os
import re
import shutil
import subprocess
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd

SNAPSHOT_SCHEMA_VERSION = "1"
SNAPSHOT_ENTITIES = ("players", "clubs", "fixtures")
AVAILABILITY_HISTORY_COLUMNS: tuple[str, ...] = (
    "player_id",
    "gameweek_id",
    "status",
    "chance_of_playing_next_round",
    "news",
)
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_GW_DIR_RE = re.compile(r"^GW(\d+)$")
_MIRROR_GW_CACHE: dict[tuple[str, int, int], pd.DataFrame] = {}
_logger = logging.getLogger(__name__)


def _as_utc(value: datetime | str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00")) if isinstance(value, str) else value
    return (parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)).astimezone(UTC)


def is_inside_capture_window(deadline: datetime | str, captured_at: datetime | str) -> bool:
    """Return whether `captured_at` is in the inclusive 48-hour pre-deadline window."""
    deadline_utc = _as_utc(deadline)
    captured_utc = _as_utc(captured_at)
    return deadline_utc - timedelta(hours=48) <= captured_utc < deadline_utc


def _canonical_cell(value: object) -> object:
    """Serialize nested JSON so row sort stays hashable across FPL payload shapes."""
    if isinstance(value, dict):
        return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    if isinstance(value, (list, tuple)):
        return json.dumps(list(value), sort_keys=True, separators=(",", ":"), default=str)
    return value


def _canonical_frame(frame: pd.DataFrame) -> list[dict[str, object]]:
    if frame.empty:
        return []
    columns = sorted(frame.columns)
    normalized = frame.reindex(columns=columns).map(_canonical_cell)
    normalized = normalized.sort_values(columns, kind="mergesort", na_position="first").reset_index(drop=True)
    return json.loads(normalized.to_json(orient="records", date_format="iso"))


def canonical_content_hash(
    players: pd.DataFrame,
    clubs: pd.DataFrame,
    fixtures: pd.DataFrame,
) -> str:
    """Hash prediction-critical entities independent of row or column order."""
    payload = {
        "players": _canonical_frame(players),
        "clubs": _canonical_frame(clubs),
        "fixtures": _canonical_frame(fixtures),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _metadata_paths(snapshot_root: Path, season: str, target_gw: int) -> list[Path]:
    gameweek_root = snapshot_root / season / f"GW{target_gw}"
    if not gameweek_root.exists():
        return []
    return sorted(
        package / "metadata.json"
        for package in gameweek_root.iterdir()
        if package.is_dir() and (package / "metadata.json").exists()
    )


def write_availability_snapshot(
    snapshot_root: Path,
    season: str,
    target_gw: int,
    deadline: datetime | str,
    captured_at: datetime | str,
    players: pd.DataFrame,
    clubs: pd.DataFrame,
    fixtures: pd.DataFrame,
    source_endpoint_versions: dict[str, str] | None = None,
) -> Path | None:
    """Write a complete package only when inside the window and content changed."""
    deadline_utc = _as_utc(deadline)
    captured_utc = _as_utc(captured_at)
    if not is_inside_capture_window(deadline_utc, captured_utc):
        return None

    content_hash = canonical_content_hash(players, clubs, fixtures)
    for metadata_path in _metadata_paths(snapshot_root, season, target_gw):
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("content_hash") == content_hash:
            return None

    gameweek_root = snapshot_root / season / f"GW{target_gw}"
    gameweek_root.mkdir(parents=True, exist_ok=True)
    captured_label = captured_utc.strftime("%Y%m%dT%H%M%SZ")
    package_name = f"{captured_label}-{content_hash[:12]}"
    if (gameweek_root / package_name).exists():
        package_name = f"{package_name}-{uuid.uuid4().hex[:8]}"
    package_path = gameweek_root / package_name
    temporary_path = gameweek_root / f".{package_name}.tmp-{uuid.uuid4().hex}"
    temporary_path.mkdir()
    metadata = {
        "schema_version": SNAPSHOT_SCHEMA_VERSION,
        "source_endpoint_versions": source_endpoint_versions or {},
        "season": season,
        "target_gameweek": target_gw,
        "deadline": deadline_utc.isoformat().replace("+00:00", "Z"),
        "captured_at": captured_utc.isoformat().replace("+00:00", "Z"),
        "content_hash": content_hash,
        "snapshot_id": f"{season}-GW{target_gw}-{captured_label}-{content_hash[:12]}",
    }
    try:
        players.to_parquet(temporary_path / "players.parquet", index=False)
        clubs.to_parquet(temporary_path / "clubs.parquet", index=False)
        fixtures.to_parquet(temporary_path / "fixtures.parquet", index=False)
        (temporary_path / "metadata.json").write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        try:
            temporary_path.replace(package_path)
        except PermissionError:
            if os.name != "nt":
                raise
            shutil.copytree(temporary_path, package_path)
            shutil.rmtree(temporary_path, ignore_errors=True)  # DESTRUCTIVE: Windows cannot rename dir with open parquet handles.
    except Exception:
        if package_path.exists():
            shutil.rmtree(package_path, ignore_errors=True)  # DESTRUCTIVE: remove incomplete snapshot package.
        shutil.rmtree(temporary_path, ignore_errors=True)  # DESTRUCTIVE: remove failed temporary snapshot package.
        raise
    return package_path


def resolve_latest_snapshot(
    snapshot_root: Path,
    season: str,
    target_gw: int,
    deadline: datetime | str,
) -> dict[str, object] | None:
    """Load the latest complete package captured strictly before a deadline."""
    deadline_utc = _as_utc(deadline)
    candidates: list[tuple[datetime, Path, dict[str, object], pd.DataFrame, pd.DataFrame, pd.DataFrame]] = []
    for metadata_path in _metadata_paths(snapshot_root, season, target_gw):
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        try:
            captured_at = _as_utc(str(metadata["captured_at"]))
            snapshot_deadline = _as_utc(str(metadata["deadline"]))
        except (KeyError, TypeError, ValueError):
            continue
        if (
            metadata.get("schema_version") != SNAPSHOT_SCHEMA_VERSION
            or metadata.get("season") != season
            or metadata.get("target_gameweek") != target_gw
            or snapshot_deadline != deadline_utc
        ):
            continue
        if captured_at >= deadline_utc:
            continue
        package_path = metadata_path.parent
        if not all((package_path / f"{entity}.parquet").exists() for entity in SNAPSHOT_ENTITIES):
            continue
        players = pd.read_parquet(package_path / "players.parquet")
        clubs = pd.read_parquet(package_path / "clubs.parquet")
        fixtures = pd.read_parquet(package_path / "fixtures.parquet")
        if metadata.get("content_hash") != canonical_content_hash(players, clubs, fixtures):
            continue
        candidates.append((captured_at, package_path, metadata, players, clubs, fixtures))
    if not candidates:
        return None

    _, package_path, metadata, players, clubs, fixtures = max(candidates, key=lambda candidate: candidate[0])
    return {
        "path": package_path,
        "metadata": metadata,
        "players": players,
        "clubs": clubs,
        "fixtures": fixtures,
    }


def _empty_availability_history() -> pd.DataFrame:
    """Return empty causal availability history DataFrame with canonical schema."""
    return pd.DataFrame({
        "player_id": pd.Series(dtype="int64"),
        "gameweek_id": pd.Series(dtype="int64"),
        "status": pd.Series(dtype="object"),
        "chance_of_playing_next_round": pd.Series(dtype="float64"),
        "news": pd.Series(dtype="object"),
    })


def _normalize_availability_history(
    df_avail: pd.DataFrame | None,
    *,
    target_gw: int | None = None,
) -> pd.DataFrame:
    """Normalize availability columns/dtypes and optionally restrict to `gameweek_id < target_gw`."""
    if df_avail is None or df_avail.empty:
        return _empty_availability_history()
    if not {"player_id", "gameweek_id"}.issubset(df_avail.columns):
        return _empty_availability_history()

    df = df_avail.copy()
    df["gameweek_id"] = pd.to_numeric(df["gameweek_id"], errors="coerce")
    df["player_id"] = pd.to_numeric(df["player_id"], errors="coerce")
    mask = df["gameweek_id"].notna() & df["player_id"].notna()
    if target_gw is not None:
        mask = mask & (df["gameweek_id"] < int(target_gw))
    df = df.loc[mask].copy()
    if df.empty:
        return _empty_availability_history()

    df["player_id"] = df["player_id"].astype("int64")
    df["gameweek_id"] = df["gameweek_id"].astype("int64")
    raw_status = df["status"] if "status" in df.columns else pd.Series("a", index=df.index)
    df["status"] = raw_status.fillna("a").astype(str).str.strip().str.lower().replace("", "a")
    raw_chance = (
        df["chance_of_playing_next_round"]
        if "chance_of_playing_next_round" in df.columns
        else pd.Series(float("nan"), index=df.index)
    )
    df["chance_of_playing_next_round"] = pd.to_numeric(raw_chance, errors="coerce").astype("float64")
    raw_news = df["news"] if "news" in df.columns else pd.Series("", index=df.index)
    df["news"] = raw_news.fillna("").astype(str)
    return (
        df.loc[:, list(AVAILABILITY_HISTORY_COLUMNS)]
        .drop_duplicates(subset=["gameweek_id", "player_id"], keep="last")
        .sort_values(["gameweek_id", "player_id"], kind="stable")
        .reset_index(drop=True)
    )


def extract_availability_history_rows(players: pd.DataFrame, gameweek_id: int) -> pd.DataFrame:
    """Normalize snapshot/bootstrap player rows into canonical causal availability history rows."""
    if players.empty:
        return _empty_availability_history()
    id_col = "player_id" if "player_id" in players.columns else ("id" if "id" in players.columns else None)
    if id_col is None:
        return _empty_availability_history()
    sub = players.copy()
    if id_col != "player_id":
        sub["player_id"] = sub[id_col]
    sub["gameweek_id"] = int(gameweek_id)
    return _normalize_availability_history(sub)


def filter_causal_availability_history(df_avail: pd.DataFrame | None, target_gw: int) -> pd.DataFrame:
    """Return canonical causal availability rows strictly for `gameweek_id < target_gw`."""
    return _normalize_availability_history(df_avail, target_gw=target_gw)


def load_availability_history_parquet(processed_dir: Path, target_gw: int) -> pd.DataFrame:
    """Load `availability_history.parquet` filtered strictly to `gameweek_id < target_gw`."""
    hist_path = Path(processed_dir) / "availability_history.parquet"
    if not hist_path.is_file():
        return _empty_availability_history()
    try:
        raw = pd.read_parquet(hist_path)
    except Exception as exc:
        _logger.debug("Failed to read availability history parquet %s: %s", hist_path, exc)
        return _empty_availability_history()
    return filter_causal_availability_history(raw, target_gw)


def load_empirical_mirror_availability_history(
    season: str,
    target_gw: int,
    *,
    mirrors_root: Path | None = None,
) -> pd.DataFrame:
    """Load causal `< target_gw` availability history from empirical mirror `gw*.json.xz` bootstraps."""
    if int(target_gw) <= 1:
        return _empty_availability_history()
    base_dir = (Path(mirrors_root) if mirrors_root is not None else (_PROJECT_ROOT / "data" / "reports" / "empirical_mirrors"))
    boot_dir = base_dir / season / "bootstraps"
    if not boot_dir.is_dir():
        return _empty_availability_history()

    frames: list[pd.DataFrame] = []
    for gw in range(1, int(target_gw)):
        bp = boot_dir / f"gw{gw:02d}.json.xz"
        if not bp.is_file():
            continue
        stat = bp.stat()
        cache_key = (str(bp.resolve()), int(stat.st_mtime_ns), int(stat.st_size))
        cached = _MIRROR_GW_CACHE.get(cache_key)
        if cached is None:
            with lzma.open(bp, "rt", encoding="utf-8") as fh:
                payload = json.load(fh)
            elements = payload.get("elements") if isinstance(payload, dict) else []
            cached = extract_availability_history_rows(pd.DataFrame(elements or []), gw)
            _MIRROR_GW_CACHE[cache_key] = cached
        if not cached.empty:
            frames.append(cached)

    if not frames:
        return _empty_availability_history()
    return filter_causal_availability_history(pd.concat(frames, ignore_index=True), target_gw)


def _valid_predeadline_metadata(metadata: object, season: str, gw: int) -> datetime | None:
    """Return `captured_at` UTC iff snapshot metadata matches `(season, gw)` and predates `deadline`."""
    if not isinstance(metadata, dict):
        return None
    if metadata.get("schema_version") != SNAPSHOT_SCHEMA_VERSION:
        return None
    if metadata.get("season") != season or metadata.get("target_gameweek") != gw:
        return None
    try:
        captured_at = _as_utc(str(metadata["captured_at"]))
        deadline = _as_utc(str(metadata["deadline"]))
    except (KeyError, TypeError, ValueError):
        return None
    return captured_at if captured_at < deadline else None


def _collect_local_snapshot_winners(snapshot_root: Path, season: str) -> dict[int, tuple[datetime, Path]]:
    """Find latest valid pre-deadline local `players.parquet` per GW under `snapshot_root / season`."""
    season_dir = snapshot_root / season
    if not season_dir.is_dir():
        return {}
    winners: dict[int, tuple[datetime, Path]] = {}
    for gw_dir in sorted(season_dir.iterdir()):
        if not gw_dir.is_dir():
            continue
        match = _GW_DIR_RE.match(gw_dir.name)
        if not match:
            continue
        gw = int(match.group(1))
        for pkg in sorted(gw_dir.iterdir()):
            meta_path = pkg / "metadata.json"
            players_path = pkg / "players.parquet"
            if not pkg.is_dir() or not meta_path.is_file() or not players_path.is_file():
                continue
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            captured_at = _valid_predeadline_metadata(meta, season, gw)
            if captured_at is None:
                continue
            prev = winners.get(gw)
            if prev is None or captured_at > prev[0]:
                winners[gw] = (captured_at, players_path)
    return winners


def _collect_git_snapshot_winners(
    root: Path,
    season: str,
    remote_name: str,
    branch_name: str,
    *,
    fetch_remote: bool,
    timeout_secs: float,
) -> tuple[str | None, dict[int, tuple[datetime, str]]]:
    """Find latest valid pre-deadline `players.parquet` git object paths per GW."""
    if not (root / ".git").exists():
        return None, {}
    if fetch_remote:
        try:
            subprocess.run(
                ["git", "fetch", "--no-tags", remote_name, branch_name],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=timeout_secs,
                check=False,
            )
        except (subprocess.SubprocessError, OSError):
            pass

    ref = f"{remote_name}/{branch_name}"
    prefix = f"data/availability-snapshots/{season}"
    try:
        ls_proc = subprocess.run(
            ["git", "ls-tree", "-r", "--name-only", ref, "--", prefix],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=timeout_secs,
            check=True,
        )
    except (subprocess.SubprocessError, OSError):
        return None, {}

    packages: dict[tuple[int, str, str], set[str]] = {}
    for raw_line in ls_proc.stdout.splitlines():
        clean = raw_line.strip()
        if not clean.startswith(prefix + "/"):
            continue
        rel = clean[len(prefix) + 1 :]
        parts = rel.split("/")
        if len(parts) != 3:
            continue
        gw_part, pkg_name, fname = parts
        match = _GW_DIR_RE.match(gw_part)
        if not match or fname not in {"metadata.json", "players.parquet"}:
            continue
        packages.setdefault((int(match.group(1)), gw_part, pkg_name), set()).add(fname)

    winners: dict[int, tuple[datetime, str]] = {}
    for (gw, gw_part, pkg_name), fnames in sorted(packages.items()):
        if not {"metadata.json", "players.parquet"}.issubset(fnames):
            continue
        pkg_git_dir = f"{prefix}/{gw_part}/{pkg_name}"
        try:
            meta_proc = subprocess.run(
                ["git", "show", f"{ref}:{pkg_git_dir}/metadata.json"],
                cwd=root,
                capture_output=True,
                timeout=timeout_secs,
                check=True,
            )
            meta = json.loads(meta_proc.stdout.decode("utf-8"))
        except (subprocess.SubprocessError, OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        captured_at = _valid_predeadline_metadata(meta, season, gw)
        if captured_at is None:
            continue
        prev = winners.get(gw)
        if prev is None or captured_at > prev[0]:
            winners[gw] = (captured_at, f"{pkg_git_dir}/players.parquet")
    return ref, winners


def sync_availability_history_cache(
    season: str,
    processed_dir: Path,
    *,
    snapshot_root: Path | None = None,
    project_root: Path | None = None,
    remote_name: str = "origin",
    branch_name: str = "availability-snapshots",
    fetch_remote: bool = True,
    timeout_secs: float = 10.0,
) -> Path | None:
    """Sync pre-deadline availability snapshots from git branch + local captures into `availability_history.parquet`."""
    root = (project_root or _PROJECT_ROOT).resolve()
    snap_root = (snapshot_root or (root / "data" / "availability-snapshots")).resolve()
    proc_dir = Path(processed_dir).resolve()

    local_winners = _collect_local_snapshot_winners(snap_root, season)
    ref, git_winners = _collect_git_snapshot_winners(
        root, season, remote_name, branch_name, fetch_remote=fetch_remote, timeout_secs=timeout_secs
    )

    synced_frames: list[pd.DataFrame] = []
    all_gws = sorted(set(local_winners) | set(git_winners))
    for gw in all_gws:
        local_entry = local_winners.get(gw)
        git_entry = git_winners.get(gw)
        use_local = local_entry is not None and (git_entry is None or local_entry[0] >= git_entry[0])
        players_df: pd.DataFrame | None = None
        if use_local and local_entry is not None:
            try:
                players_df = pd.read_parquet(local_entry[1])
            except Exception:
                players_df = None
        elif git_entry is not None and ref is not None:
            try:
                proc = subprocess.run(
                    ["git", "show", f"{ref}:{git_entry[1]}"],
                    cwd=root,
                    capture_output=True,
                    timeout=timeout_secs,
                    check=True,
                )
                players_df = pd.read_parquet(io.BytesIO(proc.stdout))
            except Exception:
                players_df = None
        if players_df is not None and not players_df.empty:
            extracted = extract_availability_history_rows(players_df, gw)
            if not extracted.empty:
                synced_frames.append(extracted)

    dest = proc_dir / "availability_history.parquet"
    existing_df = _empty_availability_history()
    if dest.is_file():
        try:
            existing_df = _normalize_availability_history(pd.read_parquet(dest))
        except Exception:
            existing_df = _empty_availability_history()

    if not synced_frames and existing_df.empty:
        return None

    if synced_frames:
        fresh_df = pd.concat(synced_frames, ignore_index=True)
        fresh_gws = set(fresh_df["gameweek_id"].astype(int).tolist())
        kept_existing = existing_df[~existing_df["gameweek_id"].isin(fresh_gws)] if not existing_df.empty else existing_df
        combined = pd.concat([kept_existing, fresh_df], ignore_index=True) if not kept_existing.empty else fresh_df
    else:
        combined = existing_df

    final_df = _normalize_availability_history(combined)
    if final_df.empty:
        return None

    proc_dir.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + f".tmp-{uuid.uuid4().hex}")
    final_df.to_parquet(tmp, index=False)
    os.replace(tmp, dest)
    return dest
