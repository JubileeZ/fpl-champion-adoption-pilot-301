# Internal Minutes Baseline & Soft Empirical Shield

**Updated**: 2026-12-04T02:25:00+07:00
**Data stamp**: 2025-26 GW1–38 (`S-1`), 2024-25 GW1–38 (`S-2`), 2026-27 GW6–11 frozen snapshot benchmark (`S`) & GW13 read-only Solio diagnostic (`gw13_2026-11-28T2323.csv` + `gw13_2026-11-30T1837.csv`)
**Season**: `2025-26` (development), `2024-25` (untuned cross-check), `2026-27` (one-shot frozen read-only diagnostic)
**Purpose**: Design and certify Solio-free Layer 2/3 pre-deadline xMins baseline + state-preserving participation override conversion without degrading 6-GW rolling Strategic MILP net points or overfitting live `2026-27` data (`ADR 0069`), plus E1 `ADR 0074` decoupled `[35m, 65m]` re-evaluation (`#271`).
**Companions**: [Track A v2 Verification](track_a_v2_verification.csv) `cumulative_net` · [Track B v2 Verification](track_b_v2_verification.csv) `cumulative_net` · [2026-27 Solio Diagnostic](2026_27_solio_diagnostic.csv) `t0_mae_vs_solio` · [E1 Layer 2 S-1 Stage 1](e1_layer2_s1_stage1.csv) `stage1_gate_passed` · [E1 Layer 2 Verification](e1_layer2_verification.csv) `paired_delta_blend50` · [E1 Layer 2 Verdict](e1_layer2_verification.verdict.json) `overall_layer2_passed` · [E1 2026-27 Solio Diagnostic](e1_2026_27_solio_diagnostic.csv) `t0_mae_vs_solio` · [Track A Runner](track_a_v2_runner.py) · [Track B Runner](track_b_v2_runner.py) · [S-1 Ablation](s1_ablation_summary.csv) · [S-1 Chance Calibration](s1_chance_calibration.csv) · [S-2 Cross-Check](s2_crosscheck_summary.csv) · [Initial Replay](rolling_replay_summary.csv) · [S-1 Replay Ablation](s1_replay_ablation.csv) · [S-2 Replay Verification](s2_replay_verification.csv) · [Frozen 2026-27 Benchmark](frozen_2026_27_benchmark.csv) · [Frozen 2026-27 By Position](frozen_2026_27_position_benchmark.csv) · [Runner](runner.py) · [Ablation Replay Runner](ablation_replay_runner.py) · [Frozen Benchmark Runner](frozen_2026_27_benchmark.py)

---

## Sources

- `S-1` (`2025-26`) & `S-2` (`2024-25`) pre-deadline `fplcache` bootstraps (`data/reports/empirical_mirrors/{2025-26,2024-25}/bootstraps/gw01..38.json.xz`) + Season Archive outcomes (`data/archive/{2025-26,2024-25}/processed/`).
- Live operational Solio CSVs archived read-only in `data/external/solio/2026-27/` + immutable snapshots from `origin/availability-snapshots` (`2026-27` GW6, 7, 8, 9, 11).

## Agent Prompt

Re-run S-1 chance/recovery calibration & 76-GW offline module ablation via `uv run python docs/research/internal-minutes-baseline/runner.py`, certified 6-GW rolling Strategic MILP ablations via `uv run python docs/research/internal-minutes-baseline/ablation_replay_runner.py`, Track A v2 verification via `uv run python docs/research/internal-minutes-baseline/track_a_v2_runner.py --seasons 2025-26,2024-25 --arm track_a_final --use-avail-history --eval-mode rolling --out-csv docs/research/internal-minutes-baseline/track_a_v2_verification.csv`, Track B v2 verification via `uv run python docs/research/internal-minutes-baseline/track_b_v2_runner.py --seasons 2025-26 --arms track_b_restored_default,bucket_a_only,bucket_a_cons_t1,bucket_b_only,bucket_b_cons,bucket_ab,bucket_ab_dlite,dlite_only --use-avail-history --eval-mode rolling --out-csv docs/research/internal-minutes-baseline/track_b_v2_verification.csv` and `uv run python docs/research/internal-minutes-baseline/track_b_v2_runner.py --seasons 2024-25 --arm track_b_restored_default --use-avail-history --eval-mode rolling --out-csv docs/research/internal-minutes-baseline/track_b_v2_verification.csv`, E1 `ADR 0074` (`#271`) Layer 2 re-evaluation via `uv run python docs/research/internal-minutes-baseline/track_b_v2_runner.py --stage1-only --use-avail-history --out-csv docs/research/internal-minutes-baseline/e1_layer2_s1_stage1.csv`, `uv run python docs/research/internal-minutes-baseline/track_b_v2_runner.py --seasons 2025-26 --use-avail-history --eval-mode paired --out-csv docs/research/internal-minutes-baseline/e1_layer2_verification.csv`, `uv run python docs/research/internal-minutes-baseline/track_b_v2_runner.py --seasons 2025-26,2024-25 --arms bucket_a_only,bucket_ab_t1_dlite --use-avail-history --eval-mode paired+k3 --out-csv docs/research/internal-minutes-baseline/e1_layer2_verification.csv`, read-only Solio GW13 diagnostic via `uv run python docs/research/internal-minutes-baseline/track_b_v2_runner.py --solio-diagnostic data/external/solio/2026-27/gw13_2026-11-30T1837.csv --out-csv docs/research/internal-minutes-baseline/e1_2026_27_solio_diagnostic.csv`, and frozen read-only `2026-27` check via `uv run python docs/research/internal-minutes-baseline/frozen_2026_27_benchmark.py`. Verify companion columns (`s1_replay_ablation.csv` `cumulative_net`, `s2_replay_verification.csv` `cumulative_net`, `track_a_v2_verification.csv` `cumulative_net`, `track_b_v2_verification.csv` `cumulative_net`, `e1_layer2_s1_stage1.csv` `stage1_gate_passed`, `e1_layer2_verification.csv` `paired_delta_blend50`, `e1_layer2_verification.verdict.json` `overall_layer2_passed`, `e1_2026_27_solio_diagnostic.csv` `t0_mae_vs_solio` / `horizon_mae_vs_solio`, `frozen_2026_27_benchmark.csv` `mins_mae` / `xp_mae`). Delete scratch dirs `.tmp/agent/` when done.

## Method

1. **Four candidate Layer 2/3 modules tested offline (`runner.py`, `S-1` calibrated):**
   - `M1`: Club GKP role (`89m`/`1m`, 2-start available-rival handover, doubtful/injured minutes shift to backup GKP).
   - `M2`: Unflagged 1–2 GW absence recovery (**dropped**: regressed `S-1` MAE `11.916` vs `11.796`, `-51` Legal XI pts).
   - `M3`: Pre-deadline FPL availability & return ramps (`20m->65m` known injury returns, `S-1` empirical doubtful curve).
   - `M4`: Club outfield capped minutes reconciliation toward `890m` (**dropped for MILP**: flattens `65m` starter-floor risk gap).
2. **State-preserving override conversion (`scale_states_to_target`) & Soft Empirical Shield:**
   - Replaced `target_to_states()` forced saturation (`p_start >= 0.96` above `70m`, `p_sub=0`) with native `(p_dnp, p_start, p_sub_in, xmins_if_start, p_60_if_start)` scaling (`models/participation_state_hybrid.py`).
   - Replaced 6-GW hard-zeroing on unknown-return injuries (`status='i'`) and `status='n'` with `S-1` empirical horizon recovery curves (`SOFT_UNKNOWN_CURVE`, `SOFT_SUSPENDED_N_CURVE`, `SOFT_DOUBTFUL_CURVES`).

### Metric Definitions & Direction

| Metric | Column / Formula | Direction | Ideal Benchmark | Description |
| --- | --- | --- | --- | --- |
| **Rolling Replay Net Score** | `cumulative_net` = gross pts minus hits | Higher $\uparrow$ | Beat `L1_L3b_shield` & `L1_native` | Certified `gap=0.0` `600s` cap 6-GW rolling Strategic MILP trajectory |
| **Next-GW Minutes MAE** | `t0_mins_mae` = $\text{mean}(\|\hat{m}_{t=0} - m\|)$ | Lower $\downarrow$ | Minimize without MILP loss | Immediate deadline minutes accuracy |
| **3-GW Horizon Minutes MAE** | `t02_mins_mae` = $\text{mean}(\|\hat{m}_{t=0..2} - m\|)$ | Lower $\downarrow$ | Minimize without MILP loss | Horizon accuracy across planning steps |
| **False-Start Rate** | `false_start_pct` = $P(m=0 \mid \hat{m} \ge 45)$ | Lower $\downarrow$ | $\le 7\%$ | Share of projected starters playing zero minutes |
| **Constrained Legal XI Regret** | `xi_mean_regret` = oracle £100m XI − model XI | Lower $\downarrow$ | Minimize | Single-GW £100.0m 15-squad + autosub gap |
| **t=0 / t=0..5 Active xMins MAE** | `t0_active_mae`, `t05_active_mae` = $\text{mean}(\|\hat{m} - m\|)$ over `appeared` (`minutes > 0`) | Lower $\downarrow$ | Minimize without MILP loss | Active-pool minutes MAE at `t=0` and `t=0..5` |
| **t=0 / t=0..5 False-Start Rate** | `t0_false_start_pct`, `t05_false_start_pct` = $100 \cdot P(m=0 \mid \hat{m} \ge 45)$ | Lower $\downarrow$ | $\le 16.0\%$ (`t=0`), $\le 27.1\%$ (`t=0..5`) | Percent of projected `>= 45m` starters scoring `0m` |
| **t=0 GKP xMins MAE** | `t0_gkp_mae` = $\text{mean}(\|\hat{m}_{t=0} - m\|)$ on `position_id==1` (`appeared`) | Lower $\downarrow$ | Minimize | Immediate deadline goalkeeper minutes accuracy |
| **t=0 xP MAE** | `t0_xp_mae` = $\text{mean}(\|\hat{y}_{t=0} - y\|)$ on active-club pool | Lower $\downarrow$ | Non-inferior vs `Track A` | Immediate deadline expected-points accuracy |
| **Solio Diagnostic MAE (Read-Only)** | `t0_mae_vs_solio`, `horizon_mae_vs_solio` = $\text{mean}(\|\hat{m} - m_{\text{Solio}}\|)$ | Lower $\downarrow$ | Diagnostic only (no tuning) | Divergence vs external Solio benchmark on `2026-27` |
| **Segment Rolling Net Score** | `gw1_4_net`, `gw5_19_net`, `gw20_38_net` = net FPL pts summed over `GW1–4`, `GW5–19`, `GW20–38` | Higher $\uparrow$ | Non-inferior per-phase | Isolates GW1–4 seed bridge, mid-season, and late-season MILP gains |

## Findings

1. **Full-pool `target_to_states` + `M4` failed rolling MILP (`rolling_replay_summary.csv`):**
   - `Internal_M1_M3_M4` beat `L1_L3b_shield` on `t=0` MAE (`10.320` vs `11.796` on `S-1`; `11.459` vs `13.089` on `S-2`) but lost **`-39` (`2,068` vs `2,107`)** on `S-1` and **`-69` (`2,137` vs `2,206`)** on `S-2`.
2. **Sparse `SP_Soft_Shield_M1` (Soft Empirical Shield + sparse `M1` GKP + `scale_states_to_target`) won across both seasons (`s1_replay_ablation.csv`, `s2_replay_verification.csv`):**
   - `S-1` (`2025-26`): **`2,207` net** (**`+100`** vs `L1_L3b_shield` `2,107`; **`+87`** vs `L1_native` `2,120`); `t0_mins_mae` `11.4008` (vs `11.9607`), `t02_mins_mae` `13.4613` (vs `14.6375`), `t0_xp_mae` `0.9058` (vs `0.9167`).
   - Untuned `S-2` (`2024-25`): **`2,308` net** (**`+102`** vs `L1_L3b_shield` `2,206`; `-28` vs `L1_native` `2,336`); `t0_mins_mae` `12.6709` (vs `13.2645`), `t02_mins_mae` `14.6040` (vs `15.7977`), `t0_xp_mae` `0.9133` (vs `0.9225`).
   - Full-pool `SP_Soft_M1_M3_M4` gave lowest raw MAE (`10.4754` / `11.6234`) but trailed `SP_Soft_Shield_M1` by `-86` (`2,121`) on `S-1` and `-48` (`2,260`) on `S-2`.
3. **One-shot frozen `2026-27 GW6–11` benchmark vs Solio (`frozen_2026_27_benchmark.csv`, `common_solio` pool):**
   - `SP_Soft_Shield_M1` improved over `L1_L3b_shield` (`t=0` MAE `15.1755` vs `15.8143`, `t=0..2` MAE `17.7307` vs `18.3250`, best `false_start_pct` `5.769%`, best `t=0` xP MAE `1.2526`, GKP MAE `2.6073` vs `7.8988`, Legal XI `235.0` vs `233.0`).
   - `SP_Solio_Soft_Shield` (`scale_states_to_target` + Solio CSV) cut `t=0..2` MAE (`15.6272` vs `15.8539`) and raised Legal XI (`249.0` vs `240.0`) over legacy `L1_L2_L3b_cascade`.
4. **Internal Minutes Baseline v2 Track A (`#257`, `track_a_v2_verification.csv`) & Track B (`#258`, `track_b_v2_verification.csv`) under `ADR 0073` Q1 Two-Stage Dual-Win Gate (`600s`, `gap=0.0`, `38/38 OPTIMAL`):**
   - **Track A (`c3_c4` / `track_a_final`):** Shipped `Causal Availability History` cache (`data/processed/availability_history.parquet`) + `S-1`-validated `C3` GKP (`89m` base + `SOFT_GKP_DOUBTFUL_CURVES`) + `C4` (`status='s'` `start_rate >= 0.65` gate), while falsifying outfield `C1` (`-35` MILP pts) and `C2 > 45m` (`-66`/`-34` pts). Beat Stage 1 across all metrics (`S-1`: `t0_active_mae 17.1232->17.1020`, `t0_false_start_pct 16.054%->15.990%`, `t0_gkp_mae 9.0062->8.7340`, `t0_xp_mae 0.9058->0.9053`; untuned `S-2`: `t0_active_mae 18.1794->18.1598`, `t0_false_start_pct 16.383%->16.317%`, `t0_gkp_mae 11.6967->11.4567`, `t0_xp_mae 0.9133->0.9130`) with exact certified MILP parity (`S-1=2,207`, `S-2=2,308`).
   - **Track B (`#258`, Buckets A, B, D-lite):** All Layer 2 healthy-outfield interventions improved Stage 1 `xMins` (`t0_active_mae` down to `16.4970m`) yet **failed or tied Q1 `S-1` certified MILP** vs `track_b_restored_default` (`2,207` `S-1` / `2,308` `S-2`, exact Track A parity):
     - `bucket_a_only` (`t >= 0`, `rate_cap=0.93`): `2,199` (`-8`, `t0_active_mae 16.5344`, `t0_false_start_pct 16.078%`, `t0_xp_mae 0.9109`)
     - `bucket_a_cons_t1` (`t >= 1`, `start_rate >= 0.85`, `rate_cap=0.70`, `decay=0.96`): `2,207` (`0` tie; `t05_active_mae 20.5388->20.5109`, `t05_false_start_pct 27.050%->27.021%`)
     - `bucket_b_only` (`2,157`, `-50`, `t0_active_mae 16.9489`, `t0_false_start_pct 16.269%`, `t0_xp_mae 0.9042`)
     - `bucket_b_cons` (`i`/`s` only, `gw-1` only, `0.55–0.75` curves): `2,118` (`-89`, `t0_active_mae 17.0314`, `t0_false_start_pct 16.095%`, `t0_xp_mae 0.9042`)
     - `bucket_ab` (`2,165`, `-42`, `t0_active_mae 16.4984`, `t0_false_start_pct 16.345%`, `t0_xp_mae 0.9109`)
     - `bucket_ab_dlite` (`2,175`, `-32`, `+10` vs `bucket_ab`, `t0_active_mae 16.4970`, `t0_false_start_pct 16.087%`, `t05_false_start_pct 26.847%`, `t0_xp_mae 0.9091`)
     - `dlite_only` (`2,201`, `-6`, `t0_active_mae 17.0998`, `t0_false_start_pct 15.903%`, `t05_false_start_pct 26.841%`, `t0_xp_mae 0.9045`).
     - Restored `track_b_restored_default` (`InternalMinutesV2Config` all opt-in flags `False`, `exclude_early_exits=False` for Shield/GKP) reproduced exact Track A parity (`S-1`: `2,207`, `t05_active_mae 20.5388`, `t0_false_start_pct 15.990%`, `t0_xp_mae 0.9053`; untuned `S-2`: `2,308`, `227/865/1216`, `t05_active_mae 21.0197`, `t0_false_start_pct 16.317%`, `t0_xp_mae 0.9130`).
     - Read-only `2026-27` Solio diagnostic ([2026_27_solio_diagnostic.csv](2026_27_solio_diagnostic.csv), `gw13_2026-11-28T2323.csv`, `n_t0=568`, `n_all=5680`): `track_b_restored_default` `9.674m` / `9.809m`, `bucket_a_only` `8.952m` / `9.579m`, `bucket_b_only` `9.574m` / `9.700m`, `bucket_ab` `8.872m` / `9.481m`, `dlite_only` `9.668m` / `9.834m` (zero `2026-27` tuning).
5. **E1 `ADR 0074` Decoupled `[35m, 65m]` Layer 2 Re-Evaluation (`#271`, 2026-12-03):**
   - **Stage 1 (`S-1`, 15 arms, [e1_layer2_s1_stage1.csv](e1_layer2_s1_stage1.csv)):** `5/14` candidate arms passed `ADR 0074` Stage 1 (`bucket_a_only`, `bucket_a_cons`, `bucket_ab_dlite`, `bucket_ab_t1_dlite`, `bucket_ab_cons_dlite`).
   - **`S-1` Stage 2 `1-GW` Common-State Paired ([e1_layer2_verification.csv](e1_layer2_verification.csv), baseline `track_b_restored_default` `2179` net across `38` GWs):** All 5 Stage-1 passers cleared `S-1` paired: `bucket_ab_t1_dlite` `+26.935` blend50 (`+36.0` realized, `p=0.0318`), `bucket_ab_cons_dlite` `+13.655` (`+21.0`), `bucket_a_only` `+5.490` (`+28.0`), `bucket_a_cons` `+2.985` (`+4.0`), `bucket_ab_dlite` `+0.795` (`+16.0`).
   - **Gated `S-1` + Untuned `S-2` `paired+k3` (1 winner per advancing family, [e1_layer2_verification.verdict.json](e1_layer2_verification.verdict.json), `S-2` baseline `2233` net across `38` GWs):** Both `bucket_ab_t1_dlite` and `bucket_a_only` passed `K=3` on both seasons (`bucket_ab_t1_dlite`: `S-1` `-14.0` `t=-0.609`, `S-2` `+11.0` `t=+0.265`; `bucket_a_only`: `S-1` `+3.667` `t=+0.084`, `S-2` `+9.667` `t=+0.218`) **but failed `S-2` Stage 2 paired** (`bucket_ab_t1_dlite`: `blend50=-7.415`, `realized=-4.0`, `t0_false_start_pct_bounded=False`; `bucket_a_only`: `blend50=-38.335`, `realized=-36.0`, `t05_false_start_pct_non_degraded=False`). Both `overall_layer2_passed: false`.
   - **Read-only `2026-27` Solio diagnostic ([e1_2026_27_solio_diagnostic.csv](e1_2026_27_solio_diagnostic.csv), `gw13_2026-11-30T1837.csv`, `n_t0=569`, `n_all=5690`):** `track_b_restored_default` `9.276m` / `9.759m`, `bucket_a_only` `8.497m` / `9.528m`, `bucket_b_only` `9.167m` / `9.695m`, `bucket_ab` `8.452m` / `9.486m`, `dlite_only` `9.276m` / `9.795m`, `bucket_ab_dlite` `8.449m` / `9.507m`, `bucket_ab_t1_dlite` `9.167m` / `9.579m` (zero `2026-27` tuning).

## Decision

- Shipped frozen **`SP_Soft_Shield_M1`** + **`Causal Availability History`** + Track A `C3`/`C4` into `models/participation_state_hybrid.py` (`scale_states_to_target`), `features/availability_snapshots.py`, `features/internal_xmins.py`, `features/injury_triage.py`, and `commands/injury_triage.py` (with Track B CLI/Dashboard `synthesize_xmins_override` parity).
- Falsified Layer 2 healthy-outfield Buckets A, B, and D-lite under both `ADR 0073` Q1 Two-Stage Dual-Win Gate and `ADR 0074` (`#271` E1 decoupled `[35m, 65m]` + `1-GW` Common-State Paired): modular opt-in functions (`build_fit_starter_floor`, `build_documented_return_recovery`, `apply_downward_overflow_cap`, `InternalMinutesV2Config`) stay off by default (`enable_bucket_a=False, enable_bucket_b=False, enable_downward_overflow_cap=False`).
- Layer 1 native Champion stays pure Official FPL; E1 Layer 1 screening moved to [e1-layer1-minutes-screen.md](../candidate-ideation/e1-layer1-minutes-screen.md).

## Risks and unknowns

- Scoring-rate gap (`Solio_Pts_full` `276.0` vs Champion `233–249` Legal XI on `2026-27`) stems from event/xG/xA/CS rate projections rather than minutes and belongs to a separate `ideate-candidate` track.
- `SP_Soft_Shield_M1` trailed `L1_native` by `-28` pts (`48` vs `36` hits) on untuned `S-2`; left un-tuned to preserve `ADR 0069` holdout validity.
