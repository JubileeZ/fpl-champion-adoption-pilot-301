"""Complementary Bundle prototypes combining E1 Layer 1 pure-history minutes levers.

Combines up to 3 ``S-1`` Bundle Pool levers from E1 (``#271``) strictly outside ``models/``:
1. ``hdecay_070``: horizon start-probability decay ``0.70`` instead of ``0.50``.
2. ``xmins_robust_med``: outlier-robust ``xmins_if_start`` excluding ``<45m`` exits.
3. ``m1_gkp_soft_w50``: soft-damped pure-history ``M1`` GKP with 1-miss fallback.

Exports full 3-lever bundle ``e1_bundle_all3`` plus ``S-1``-only leave-one-out subsets:
``e1_bundle_no_gkp``, ``e1_bundle_no_xmins``, and ``e1_bundle_no_hdecay``.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from models.base import resolve_asof_target_gw
from models.def_xg_shrink_challenger import DefXgShrinkChallengerModel
from models.face_value_challenger import FaceValueChallengerModel
from models.learned_start_challenger import (
    blend_states,
    learned_start_probabilities,
    target_start_probabilities,
)
from models.metrics_component_hybrid import _number
from models.participation_state_hybrid import (
    _validate_oracle_state_columns,
    scale_states_to_target,
)

_GKP_POS = 1
_EARLY_EXIT_MINS = 45.0
_MIN_PRIOR_STARTS = 3
_MIN_NORMAL_STARTS = 2
_START_PRIOR_K = 1.0
_DEFAULT_START_MINS = 80.0
_DEFAULT_P60 = 0.90
_RECENT_WINDOW = 6
_SEED_FALLBACK_FIXTURES = 3
_HIST_MIN_COLS = ("player_id", "fixture_id", "gameweek_id", "opponent_club_id", "starts", "minutes")
_REQUIRED_GKP_COLS = frozenset({"player_id", "club_id", "position_id", "fixture_id", "gameweek_id"})


def _clamp01(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


def _causal_history(history_df: pd.DataFrame, cutoff_gw: int) -> pd.DataFrame:
    """Return deduplicated numeric history rows strictly before ``cutoff_gw``."""
    if history_df.empty or not {"player_id", "gameweek_id", "minutes", "starts"}.issubset(history_df.columns):
        return pd.DataFrame()
    cols = [c for c in ("player_id", "fixture_id", "gameweek_id", "opponent_club_id", "minutes", "starts") if c in history_df.columns]
    hist = history_df[cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    hist = hist[hist["player_id"].notna() & hist["gameweek_id"].lt(int(cutoff_gw))].copy()
    if hist.empty:
        return hist
    hist["minutes"] = hist["minutes"].fillna(0.0).clip(lower=0.0)
    hist["starts"] = hist["starts"].fillna(0.0).clip(lower=0.0)
    if "fixture_id" in hist.columns:
        hist = hist.sort_values(["player_id", "gameweek_id", "fixture_id"], kind="stable")
        hist = hist.drop_duplicates(subset=["player_id", "fixture_id"], keep="last")
    else:
        hist = hist.sort_values(["player_id", "gameweek_id"], kind="stable")
    return hist.reset_index(drop=True)


def _apply_xmins_robust_median(features: pd.DataFrame, history_df: pd.DataFrame, cutoff_gw: int) -> pd.DataFrame:
    """Exclude ``<45m`` early start exits from conditional ``xmins_if_start`` when established."""
    if history_df.empty:
        return features
    hist = _causal_history(history_df, cutoff_gw)
    if hist.empty:
        return features

    starts_df = hist[(hist["starts"] > 0.0) & (hist["minutes"] > 0.0)]
    if starts_df.empty:
        return features

    robust_mins: dict[int, float] = {}
    robust_p60: dict[int, float] = {}
    for pid, grp in starts_df.groupby("player_id"):
        if len(grp) < _MIN_PRIOR_STARTS:
            continue
        mins = grp["minutes"].to_numpy(dtype=float)
        normal_mask = mins >= _EARLY_EXIT_MINS
        if int(normal_mask.sum()) < _MIN_NORMAL_STARTS or bool(normal_mask.all()):
            continue
        normal_mins = grp.loc[normal_mask, "minutes"].to_numpy(dtype=float)
        n_norm = float(len(normal_mins))
        est = (n_norm * float(np.median(normal_mins)) + _START_PRIOR_K * _DEFAULT_START_MINS) / (
            n_norm + _START_PRIOR_K
        )
        robust_mins[int(pid)] = min(90.0, max(_EARLY_EXIT_MINS, float(est)))
        p60_hits = float((normal_mins >= 60.0).sum())
        robust_p60[int(pid)] = _clamp01(
            (p60_hits + _START_PRIOR_K * _DEFAULT_P60) / (n_norm + _START_PRIOR_K)
        )

    if not robust_mins:
        return features

    pids = pd.to_numeric(features["player_id"], errors="coerce")
    mapped_mins = pids.map(robust_mins)
    mask = mapped_mins.notna()
    if mask.any():
        features["xmins_if_start"] = pd.to_numeric(features["xmins_if_start"], errors="coerce").astype(float)
        features["p_60_if_start"] = pd.to_numeric(features["p_60_if_start"], errors="coerce").astype(float)
        features.loc[mask, "xmins_if_start"] = mapped_mins.loc[mask].astype(float)
        features.loc[mask, "p_60_if_start"] = pids.loc[mask].map(robust_p60).astype(float)
    return features


def _recover_causal_club_gkp_history(
    history_df: pd.DataFrame,
    target_gw: int,
) -> tuple[
    dict[int, list[int]],
    dict[tuple[int, int], tuple[float, int]],
    dict[int, int],
    dict[int, int],
]:
    """Recover ordered club fixture IDs and prior GKP/player counts strictly before ``target_gw``."""
    if history_df.empty or not set(_HIST_MIN_COLS).issubset(history_df.columns):
        return {}, {}, {}, {}

    hist = history_df[list(_HIST_MIN_COLS)].apply(pd.to_numeric, errors="coerce")
    hist = hist.replace([np.inf, -np.inf], np.nan)
    valid = (
        hist[["player_id", "fixture_id", "gameweek_id", "opponent_club_id"]].fillna(0).gt(0).all(axis=1)
        & hist["gameweek_id"].lt(int(target_gw))
    )
    hist = hist.loc[valid].drop_duplicates().reset_index(drop=True)
    if hist.empty:
        return {}, {}, {}, {}

    hist["minutes"] = hist["minutes"].fillna(0.0).clip(lower=0.0)
    hist["starts"] = hist["starts"].fillna(0.0).clip(lower=0.0)

    appearances = hist.groupby(["player_id", "fixture_id"])["opponent_club_id"]
    conflicting = hist.loc[appearances.transform(lambda s: s.nunique()).gt(1), "fixture_id"]
    unique_rows = hist.loc[~hist["fixture_id"].isin(conflicting)].drop_duplicates(
        subset=["player_id", "fixture_id"], keep="last"
    )

    perf_lookup: dict[tuple[int, int], tuple[float, int]] = {}
    prior_starts_count: dict[int, int] = {}
    current_apps_count: dict[int, int] = {}
    for row in unique_rows.itertuples(index=False):
        pid, fid = int(row.player_id), int(row.fixture_id)
        mins = float(row.minutes)
        st = int(row.starts > 0)
        perf_lookup[(pid, fid)] = (mins, st)
        if st > 0:
            prior_starts_count[pid] = prior_starts_count.get(pid, 0) + st
        if mins > 0.0:
            current_apps_count[pid] = current_apps_count.get(pid, 0) + 1

    fixtures = unique_rows.groupby("fixture_id")
    complete = fixtures["opponent_club_id"].transform(lambda s: s.nunique()).eq(2) & fixtures["gameweek_id"].transform(
        lambda s: s.nunique()
    ).eq(1)
    recovered = unique_rows.loc[complete]
    if recovered.empty:
        return {}, perf_lookup, prior_starts_count, current_apps_count

    lower_club = recovered.groupby("fixture_id")["opponent_club_id"].transform("min")
    own_club = recovered.groupby("fixture_id")["opponent_club_id"].transform("max").where(
        recovered["opponent_club_id"].eq(lower_club), lower_club
    )
    club_fx = (
        recovered.assign(club_id=own_club)[["club_id", "gameweek_id", "fixture_id"]]
        .drop_duplicates()
        .sort_values(["club_id", "gameweek_id", "fixture_id"], kind="stable")
    )
    club_hist_fids: dict[int, list[int]] = {}
    for row in club_fx.itertuples(index=False):
        club_hist_fids.setdefault(int(row.club_id), []).append(int(row.fixture_id))
    return club_hist_fids, perf_lookup, prior_starts_count, current_apps_count


def _rank_club_gkps_soft(
    gkps: list[int],
    hist_fids: list[int],
    perf_lookup: dict[tuple[int, int], tuple[float, int]],
    prior_starts_count: dict[int, int],
    seed_starts_map: dict[int, int],
    cost_map: dict[int, float],
) -> tuple[list[int], bool]:
    """Order club GKPs and flag whether the top-ranked incumbent missed the most recent club fixture."""
    last2_fids = hist_fids[-2:] if len(hist_fids) >= 2 else []
    last6_fids = hist_fids[-_RECENT_WINDOW:]

    def rank_key(pid: int) -> tuple[int, int, int, int, float, int]:
        handover = 1 if (last2_fids and all(perf_lookup.get((pid, f), (0.0, 0))[1] > 0 for f in last2_fids)) else 0
        s6 = sum(1 for f in last6_fids if perf_lookup.get((pid, f), (0.0, 0))[1] > 0)
        last1_missed = (
            1
            if (len(last6_fids) >= 4 and s6 >= 3 and perf_lookup.get((pid, last6_fids[-1]), (0.0, 0))[1] == 0)
            else 0
        )
        tot_s = prior_starts_count.get(pid, 0) + (
            seed_starts_map.get(pid, 0) if len(hist_fids) < _SEED_FALLBACK_FIXTURES else 0
        )
        return (handover, last1_missed, s6, tot_s, cost_map.get(pid, 4.5), -pid)

    ranked = sorted(gkps, key=rank_key, reverse=True)
    top_missed_last1 = bool(
        ranked and hist_fids and perf_lookup.get((ranked[0], hist_fids[-1]), (0.0, 0))[1] == 0
    )
    return ranked, top_missed_last1


def _apply_m1_gkp_soft(
    features: pd.DataFrame,
    history_df: pd.DataFrame,
    cutoff_gw: int,
    p_target_map: dict[tuple[int, int], float],
    blend_weight: float,
) -> tuple[pd.DataFrame, dict[tuple[int, int], tuple[float, float, float]]]:
    """Compute soft-damped pure-history M1 GKP states and conditional durations."""
    gkp_mask = pd.to_numeric(features["position_id"], errors="coerce").eq(_GKP_POS)
    if not _REQUIRED_GKP_COLS.issubset(features.columns) or not bool(gkp_mask.any()):
        return features, {}

    club_hist_fids, perf_lookup, prior_starts_count, current_apps_count = _recover_causal_club_gkp_history(
        history_df, cutoff_gw
    )

    gkps_by_club: dict[int, list[int]] = {}
    seed_starts_map: dict[int, int] = {}
    cost_map: dict[int, float] = {}
    seen_pids: set[int] = set()
    for _, row in features.loc[gkp_mask].iterrows():
        raw_pid, raw_cid = row["player_id"], row["club_id"]
        if pd.isna(raw_pid) or pd.isna(raw_cid):
            continue
        pid, cid = int(raw_pid), int(raw_cid)
        if pid in seen_pids:
            continue
        seen_pids.add(pid)
        gkps_by_club.setdefault(cid, []).append(pid)
        raw_cost = _number(row, "now_cost", 45.0)
        cost_map[pid] = float(raw_cost) / 10.0 if math.isfinite(raw_cost) else 4.5
        n_hist = _number(row, "n_starts_historical", 0.0)
        curr_apps = float(current_apps_count.get(pid, 0))
        seed_starts_map[pid] = max(0, round(max(0.0, n_hist) - curr_apps))

    role_by_pid: dict[int, tuple[int, bool]] = {}
    for cid, pids in gkps_by_club.items():
        ranked, top_missed_last1 = _rank_club_gkps_soft(
            pids, club_hist_fids.get(cid, []), perf_lookup, prior_starts_count, seed_starts_map, cost_map
        )
        for idx, pid in enumerate(ranked):
            role_by_pid[pid] = (idx, top_missed_last1)

    for col, default in (
        ("xmins_if_start", 78.0),
        ("xmins_if_sub_in", 18.0),
        ("p_60_if_start", 1.0),
        ("p_60_if_sub_in", 0.0),
    ):
        if col not in features.columns:
            features[col] = default
        else:
            features[col] = pd.to_numeric(features[col], errors="coerce").astype(float)

    w = float(blend_weight)
    gkp_states: dict[tuple[int, int], tuple[float, float, float]] = {}
    for idx, row in features.iterrows():
        if int(_number(row, "position_id", 0.0)) != _GKP_POS:
            continue
        raw_fid = row.get("fixture_id")
        if raw_fid is None or pd.isna(raw_fid) or int(raw_fid) < 0:
            continue
        fid, pid = int(raw_fid), int(row["player_id"])
        role = role_by_pid.get(pid)
        if role is None:
            continue
        rank_idx, top_missed_last1 = role

        p_dnp, p_start, p_sub = FaceValueChallengerModel._state_probabilities(row)
        p_learn = p_target_map.get((pid, fid))
        if p_learn is not None:
            p_dnp, p_start, p_sub = blend_states(p_dnp, p_start, p_sub, p_learn)

        start_mins = max(0.0, _number(row, "xmins_if_start", 78.0))
        sub_mins = max(0.0, _number(row, "xmins_if_sub_in", 18.0))
        p60_s = _clamp01(_number(row, "p_60_if_start", (start_mins - 45.0) / 30.0))
        p60_sub = _clamp01(_number(row, "p_60_if_sub_in", (sub_mins - 45.0) / 30.0))
        native_mins = p_start * start_mins + p_sub * sub_mins

        if rank_idx >= 2:
            target_mins = 0.0
        elif rank_idx == 0:
            target_mins = native_mins if top_missed_last1 else (w * 89.0 + (1.0 - w) * native_mins)
        else:
            target_mins = w * 1.0 + (1.0 - w) * native_mins

        s_dnp, s_start, s_sub, s_sm, s_subm, s_p60s, s_p60sub = scale_states_to_target(
            p_dnp, p_start, p_sub, start_mins, sub_mins, p60_s, p60_sub, target_mins
        )
        gkp_states[(pid, fid)] = (s_dnp, s_start, s_sub)
        features.at[idx, "xmins_if_start"] = s_sm
        features.at[idx, "xmins_if_sub_in"] = s_subm
        features.at[idx, "p_60_if_start"] = s_p60s
        features.at[idx, "p_60_if_sub_in"] = s_p60sub

    return features, gkp_states


class _MinutesComplementaryBundleModel(DefXgShrinkChallengerModel):
    """Composable pure-history minutes bundle subclassing ``DefXgShrinkChallengerModel``."""

    variant_name: str = ""
    enable_hdecay: bool = False
    horizon_decay: float = 0.70
    enable_xmins_robust: bool = False
    enable_m1_gkp_soft: bool = False
    gkp_blend_weight: float = 0.50

    def __init__(self) -> None:
        super().__init__()
        self._custom_p_target: dict[tuple[int, int], float] = {}
        self._gkp_states: dict[tuple[int, int], tuple[float, float, float]] = {}

    @property
    def name(self) -> str:
        return self.variant_name

    def _state_probabilities(self, row: pd.Series) -> tuple[float, float, float]:
        fixture = row.get("fixture_id")
        if fixture is not None and not pd.isna(fixture):
            key = (int(row["player_id"]), int(fixture))
            if self._gkp_states and int(_number(row, "position_id", 0.0)) == _GKP_POS:
                override = self._gkp_states.get(key)
                if override is not None:
                    return override
            if self._custom_p_target:
                p_target = self._custom_p_target.get(key)
                if p_target is not None:
                    p_dnp, p_start, p_sub_in = FaceValueChallengerModel._state_probabilities(row)
                    return blend_states(p_dnp, p_start, p_sub_in, p_target)
        return super()._state_probabilities(row)

    def predict(self, features_df: pd.DataFrame, horizon: int) -> pd.DataFrame:
        if features_df.empty or _validate_oracle_state_columns(features_df):
            return super().predict(features_df, horizon)

        target_gw = resolve_asof_target_gw(features_df, self._raw_history)
        cutoff_gw = min(int(target_gw), int(pd.to_numeric(features_df["gameweek_id"]).min()))
        features = features_df.copy()

        if self.enable_xmins_robust:
            features = _apply_xmins_robust_median(features, self._raw_history, cutoff_gw)

        p_target_map: dict[tuple[int, int], float] = {}
        if self.enable_hdecay or self.enable_m1_gkp_soft:
            decay = float(self.horizon_decay) if self.enable_hdecay else 0.5
            p_target_map = target_start_probabilities(
                features,
                learned_start_probabilities(self._raw_history, features),
                target_gw=target_gw,
                decay=decay,
            )

        self._custom_p_target = p_target_map if self.enable_hdecay else {}
        self._gkp_states = {}
        if self.enable_m1_gkp_soft:
            features, self._gkp_states = _apply_m1_gkp_soft(
                features,
                self._raw_history,
                cutoff_gw,
                p_target_map,
                self.gkp_blend_weight,
            )

        try:
            return super().predict(features, horizon)
        finally:
            self._custom_p_target = {}
            self._gkp_states = {}


class E1BundleAll3Model(_MinutesComplementaryBundleModel):
    variant_name = "e1_bundle_all3"
    enable_hdecay = True
    enable_xmins_robust = True
    enable_m1_gkp_soft = True


class E1BundleNoGkpModel(_MinutesComplementaryBundleModel):
    variant_name = "e1_bundle_no_gkp"
    enable_hdecay = True
    enable_xmins_robust = True
    enable_m1_gkp_soft = False


class E1BundleNoXminsModel(_MinutesComplementaryBundleModel):
    variant_name = "e1_bundle_no_xmins"
    enable_hdecay = True
    enable_xmins_robust = False
    enable_m1_gkp_soft = True


class E1BundleNoHdecayModel(_MinutesComplementaryBundleModel):
    variant_name = "e1_bundle_no_hdecay"
    enable_hdecay = False
    enable_xmins_robust = True
    enable_m1_gkp_soft = True


PROTOTYPES = {
    "e1_bundle_all3": E1BundleAll3Model,
    "e1_bundle_no_gkp": E1BundleNoGkpModel,
    "e1_bundle_no_xmins": E1BundleNoXminsModel,
    "e1_bundle_no_hdecay": E1BundleNoHdecayModel,
}

_COMMON_HISTORY = (
    "history.player_id",
    "history.fixture_id",
    "history.gameweek_id",
    "history.opponent_club_id",
    "history.starts",
    "history.minutes",
)
_COMMON_FEATURES = (
    "features.player_id",
    "features.club_id",
    "features.position_id",
    "features.fixture_id",
    "features.gameweek_id",
    "features.now_cost",
    "features.n_starts_historical",
    "features.p_dnp",
    "features.p_start",
    "features.p_sub_in",
    "features.xmins_if_start",
    "features.xmins_if_sub_in",
    "features.p_60_if_start",
    "features.p_60_if_sub_in",
)
FEATURES = {name: (*_COMMON_FEATURES, *_COMMON_HISTORY) for name in PROTOTYPES}
COMPONENTS = {name: "xp_minutes" for name in PROTOTYPES}
