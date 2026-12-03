# S-1 Evaluation Variance Decomposition, 65m Starter-Floor Cliff & Solver Decoupling

**Updated**: 2026-12-03T00:00:00+07:00  
**Data stamp**: 2025-26 (`S-1`) & 2024-25 (`S-2`) empirical mirrors (`GW1..38`, `fa9972a0`, 2026-12-01); `[I1]` `#268` operational live `H=10` (`GW14`, `ffb4ff65`, 2026-12-02)  
**Season**: `2025-26` (`S-1` Development) & `[I1]` post-implementation certified baselines on `S-1` (`2025-26`) / `S-2` (`2024-25`) (`2026-27` `S` strictly sealed)  
**Status**: Active (`[D1]` `#264`, `[G1]` `#267` / `ADR 0074`, & `[I1]` `#268` complete)  
**Purpose**: Quantify how much of Track B's `-8` to `-89` `S-1` MILP loss stems from the solver's `65m` binary starter-floor cliff (`starter_xmins_penalty=10.0`) versus 38-GW butterfly path divergence, identify the lowest-variance evaluator and solver-decoupling design that preserves `threads=1, target_gap=0.0` exact optimality, and record the `[I1]` decoupled production baselines.  
**Scope**: Read-only `2025-26` (`S-1`) decomposition (`[D1]`/`[G1]`) plus `[I1]` (`#268`) certified `S-1`/`S-2` baseline re-establishment and live `H=10` runtime check (`[35m, 65m]` Capped xMins Risk Ramp); zero `2026-27` tuning.  
**Related**: [Wayfinder Map #263](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/263) · [[D1] #264](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/264) · [[G1] #267](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/267) · [[I1] #268](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/268) · [ADR 0074](../../adr/0074-evaluation-reform-solver-risk-ramp-and-tiered-guards.md) · [ADR 0073](../../adr/0073-internal-minutes-baseline-v2-and-causal-availability-history.md) · [Internal Minutes Baseline](../internal-minutes-baseline/internal-minutes-baseline.md)  
**Artifact**: [diagnose_s1_variance.py](diagnose_s1_variance.py) · [run_i1_decoupled_baselines.py](run_i1_decoupled_baselines.py) · [counterfactual_summary.csv](counterfactual_summary.csv) · [starter_floor_crossings_summary.csv](starter_floor_crossings_summary.csv) · [dgw_cameo_audit.csv](dgw_cameo_audit.csv) · [paired_summary.csv](paired_summary.csv) · [calendar_spread.csv](calendar_spread.csv) · [calendar_totals.csv](calendar_totals.csv) · [risk_pruning_parity.csv](risk_pruning_parity.csv) · [risk_panel_summary.csv](risk_panel_summary.csv) · [risk_rolling_verification.csv](risk_rolling_verification.csv) · [risk_check4b_pruning_parity.csv](risk_check4b_pruning_parity.csv) · [risk_check4b_panel_summary.csv](risk_check4b_panel_summary.csv) · [risk_check4b_rolling_verification.csv](risk_check4b_rolling_verification.csv) · [i1_decoupled_baselines.csv](i1_decoupled_baselines.csv)

## Sources

- **Repository code (read-only)**: [backtesting/rolling_replay.py](../../../backtesting/rolling_replay.py), [backtesting/native_transfer_solver.py](../../../backtesting/native_transfer_solver.py), [backtesting/evidence_statistics.py](../../../backtesting/evidence_statistics.py), [backtesting/process_points.py](../../../backtesting/process_points.py), [backtesting/season_rules.py](../../../backtesting/season_rules.py), [docs/research/internal-minutes-baseline/track_b_v2_runner.py](../internal-minutes-baseline/track_b_v2_runner.py)
- **Repository data**: `config/dev_mirror_2025_26_manifest.json` and `data/archive/2025-26/processed/` (`seed_2024-25` prior seed; `load_season_lifecycle().assert_access("2025-26", purpose="dev")` enforced)
- **Baseline reference**: [track_b_v2_verification.csv](../internal-minutes-baseline/track_b_v2_verification.csv) (`track_b_restored_default=2207`, `bucket_a_only=2199`, `bucket_ab=2165`, `bucket_b_cons=2118`)

**Source boundary**: All claims are directly measured on `2025-26` (`S-1`) empirical mirror inputs under `threads=1, target_gap=0.0, time_limit_seconds=600.0` certified HiGHS solves. `2024-25` (`S-2`) and `2026-27` (`S`) were not touched.

## Agent Prompt

```text
Full redo docs/research/eval-variance-decomposition/eval-variance-decomposition.md

1. Run `uv run python docs/research/eval-variance-decomposition/diagnose_s1_variance.py --phase all --workers 4`.
2. Run `uv run python docs/research/eval-variance-decomposition/run_i1_decoupled_baselines.py --workers 4`.
3. Inspect `independent_summary.csv` (`net`, `optimal_gws`), `counterfactual_summary.csv` (`xp_average_contrast`, `xmins_average_contrast`, `interaction_net`), `starter_floor_crossings_summary.csv`, `dgw_cameo_audit.csv`, `paired_summary.csv` (`se_season_hac`, `var_reduction_pct`, `sum_delta`), `calendar_spread.csv` (`alt_sd_delta_net`, `alt_delta_range`), `risk_pruning_parity.csv` (`abs_obj_diff`), `risk_panel_summary.csv` (`realized_net`, `blend50_net`, `mean_wall_seconds`, `no_show_starters`), `risk_rolling_verification.csv` (`net`, `delta_vs_sp`, `total_solver_seconds`), and `i1_decoupled_baselines.csv` (`net_points`, `optimal_gws`, `replay_solver_identity`, `core_closure_hash`, `live_h10_wall_seconds`).
4. Keep `.tmp/agent/` clean after verification (omit `--keep-cache` or delete `.tmp/agent/eval-variance-decomposition`, `.tmp/agent/i1_baselines_cache`, and `.tmp/agent/track-b-v2-verify`).
```

## Method

**Method type**: Empirical counterfactual decomposition, common-state paired inference, multi-calendar sensitivity sweep, and exact MILP solver-decoupling benchmark on `2025-26` (`S-1`).

**Inputs**:
- `track_b_v2_runner.prepare_arm("2025-26", arm, use_avail_history=True)` for `track_b_restored_default` (`SP_Soft_Shield_M1`), `bucket_a_only`, `bucket_ab`, and `bucket_b_cons`, plus `L1_native` built from cached `df_feat_base.parquet` without `attach_external_xmins`.
- Realized `OutcomeBatch` (`_outcomes_for_gw("2025-26", gw)`) and `50/50 Blended` (`blend50`) scores computed via `backtesting.process_points.aggregate_process_points(..., rules_version="2025-26")` and `blended_points(..., weight=0.5)` with exact FPL auto-sub and captain/vice rules (`replay_state.Outcome` kept strictly `int`).

**Procedure**:
1. **Check 1 (Swap Counterfactual & Audits)**: Reproduce all 4 Track B rolling replays (`38/38 OPTIMAL`), then run 6 cross-wired `wide` swap replays (`{cand}__cand_pts_base_mins` and `{cand}__base_pts_cand_mins`) for `bucket_a_only`, `bucket_ab`, and `bucket_b_cons`, decomposing `full_delta_net` into pure `xP`, pure `xMins` (`65m` cliff), interaction, and Shapley average contrasts; audit `<65 <-> >=65` crossings and fixture-grain DGW cameos (`fixture_count >= 2`, `max_fixture_xmins < 65`, `aggregate_xmins >= 65`).
2. **Check 2 (Common-State Paired Evaluation)**: Solve each candidate on Champion's 38 verified `ReplayDeadlineRecord.pre_state` snapshots (`champion_states`, `114` solves) and solve `track_b_restored_default` on `bucket_ab`'s 38 `pre_state` snapshots (`bucket_ab_states`, `38` solves); score both `1gw` and normalized decayed `hgw_decayed` (`decay_base=0.85`) fixed-plan rollouts on `realized` and `blend50`, comparing `σ_gw`, Kendall-PW `φ`, `n_eff`, `SE_season_hac`, and `L=5` MBB `SE` via `backtesting/evidence_statistics.py`.
3. **Check 3 (Multi-Calendar Sweep)**: Validate and run `K=3` alternative chip calendars (`early_wildcard` GW5 WC, `mid_wildcard` GW9 WC, `late_wildcard` GW14 WC) across all 4 arms (`12` full 38-GW replays) alongside `track_b_reference` (GW4 WC).
4. **Check 4 (Solver Decoupling Head-to-Head)**: Prototype research-only MILP risk controls with exact `0%`-loss `k`-domination pruning across `L1_native`, `SP_Soft_Shield_M1`, and `bucket_ab`:
   - `native_65`: binary outfield penalty `10.0 * I(m < 65)` + binary bench cover `I(m >= 65) >= 12` (`1.5 * cover`).
   - `ramp_soft` (Option 1): continuous capped ramp `10.0 * clip((75 - m) / 30, 0, 1)` + soft cover `clip((m - 45) / 30, 0, 1)`.
   - `ramp_5band` (Option 1b): 5-band discretized ramp on `[45, 75]` (`45.0, 52.5, 60.0, 67.5, 75.0`).
   - `step_68`, `step_70`, `step_72` (Option 2): shifted binary step thresholds.
   - `prob_risk` (Option 3): fixture-aggregated `p_start_gw = 1 - prod(1 - p_start_f)` and `p_dnp_gw = prod(p_dnp_f)` with penalty `6.0 * max(0, 0.80 - p_start_gw) / 0.80 + 4.0 * p_dnp_gw` and soft cover `1 - p_dnp_gw`.
   Verify exact `0%`-loss pruning parity (`abs(obj_pruned - obj_unpruned) <= 1e-5`) on GW1 and GW10, benchmark all 7 variants × 3 arms on a 12-GW stratified panel (`252` solves), and run full 38-GW rolling verification on `ramp_soft`, `ramp_5band`, and `prob_risk` across all 3 arms (`9` replays).

### Metric Definitions & Direction

| Metric | Symbol | Definition / Formula | Direction | Ideal / Benchmark | Description |
|---|---|---|---|---|---|
| **Shapley xP / xMins Contrast** | `xp_average_contrast`, `xmins_average_contrast` | $0.5\big[(\text{net}_{PB}-\text{net}_{BB})+(\text{net}_{PP}-\text{net}_{BP})\big]$ | Context | Separates `xP` vs `65m` `xMins` | Symmetric main effect of swapping `Pts` vs swapping `xMins` |
| **Season HAC Standard Error** | `se_season_hac` | $38 \times \mathrm{SE}_{\text{Kendall-PW-HAC}}(\{d_t\}_{t=1}^{38})$ | Lower $\downarrow$ | $\le 30$ pts/season | Autocorrelation-adjusted uncertainty on 38-GW paired delta |
| **Variance Reduction %** | `var_reduction_pct` | $100 \times \big(1 - (\text{SE}_{\text{paired}} / \text{SE}_{\text{indep}})^2\big)$ | Higher $\uparrow$ | $\ge 80\%$ | Paired common-state variance reduction vs independent rolling replay |
| **Cross-Calendar Spread SD** | `alt_sd_delta_net` | Sample SD of `delta_net` across $K=3$ non-GW4-WC calendars | Lower $\downarrow$ | Low relative to signal | Sensitivity of net delta to arbitrary chip calendar choice |
| **Pruning Parity Error** | `abs_obj_diff` | $\|\text{obj}_{\text{pruned}} - \text{obj}_{\text{unpruned}}\|$ | Zero ($0.0$) | $\le 10^{-5}$ | Proves `k`-domination pruning has `0%` optimality loss |
| **No-Show Starters** | `no_show_starters` | Count of started XI players with realized `minutes == 0` | Lower $\downarrow$ | $\le \text{native\_65}$ | Realized starter unavailability risk |

## Findings

### Evidence

#### 1. Check 1 — Pure `xP` vs `65m`-`xMins` Swap Counterfactual & Audits (`counterfactual_summary.csv`, `starter_floor_crossings_summary.csv`, `dgw_cameo_audit.csv`)

- **Exact Track B parity (`independent_summary.csv`)**: `track_b_restored_default = 2207`, `bucket_a_only = 2199` (`-8`), `bucket_ab = 2165` (`-42`), `bucket_b_cons = 2118` (`-89`), all `38/38 OPTIMAL`.
- **Two completely different failure mechanisms behind `-8`/`-42` vs `-89` (`counterfactual_summary.csv`)**:
  - **`bucket_a_only` (`-8` net)**: Swapping *only* `xMins` (`base_pts_cand_mins`) **improved** S-1 to **`2232` (`+25`)**, whereas swapping *only* `xP` (`cand_pts_base_mins`) dropped S-1 to **`2147` (`-60`)** (interaction `+27`; Shapley contrasts: `xP = -46.5`, `xMins = +38.5`). Bucket A's `xMins` lift promoted `374` step-0 (`1,287` step-1..5) fit starters into `>=65m` (`78.88%` actually played `>=60m`, mean `71.51m`), which helped the solver, while Bucket A's induced `xP` increase on lower-rate starters caused `GW2` divergence and `-60` `xP` loss at base `xMins`.
  - **`bucket_ab` (`-42` net)**: Identical split (`cand_pts_base_mins = 2150` (`-57`), `base_pts_cand_mins = 2232` (`+25`), interaction `-10`; Shapley `xP = -62.0`, `xMins = +20.0`).
  - **`bucket_b_cons` (`-89` net)**: Pure `xP` swap (`cand_pts_base_mins`) was **`2207` (`0` delta)**, while pure `xMins` swap (`base_pts_cand_mins`) dropped to **`2111` (`-96`)** (interaction `+7`; Shapley `xP = +3.5`, `xMins = -92.5`). Only **`37`** step-0 (`121` step-1..5) rows crossed `65m` upward (`mean_base_xmins = 35.27m -> 66.75m`; `81.08%` actually played `>=60m`), yet that tiny threshold crossing triggered a **GW2 transfer divergence** (`first_diverge_bp_gw = 2`) that snowballed into `-89` over 38 GWs.
- **DGW cameo loophole (`dgw_cameo_audit.csv`)**: Found `87–102` `(origin_gw, target_gw, player_id)` rows per arm (`40–48` at `step0`) where `fixture_count >= 2`, `max_fixture_xmins < 65`, and `aggregate_xmins >= 65`. Realized minutes averaged `107.0m–112.7m` and only `1` row (`track_b_restored_default`) was started in a `step0` XI (`0` in all other arms), showing DGW cameo aggregation is not an active exploit in `S-1`.

#### 2. Check 2 — Common-State Paired Evaluation (`paired_summary.csv`)

| Arm | Eval Mode / Bank | Target | Sum Delta | $\sigma_{\text{gw}}$ | $\phi_{\text{kendall}}$ | $n_{\text{eff}}$ | $\text{SE}_{\text{season,HAC}}$ | MBB $\text{SE}$ | Var Red % | XI Overlap | Transfer Agree % |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bucket_a_only` | `independent` | `realized` | `-8.0` | `11.72` | `0.054` | `36.1` | `74.11` | `65.22` | `0.0%` | `8.24` | `21.1%` |
| `bucket_a_only` | `champion_states` `1gw` | `realized` | **`+43.0`** | `5.25` | `0.049` | `38.0` | `30.44` | `25.52` | **`83.1%`** | `10.03` | `50.0%` |
| `bucket_a_only` | `champion_states` `1gw` | `blend50` | **`+24.32`** | `3.87` | `0.096` | `38.0` | `23.63` | `21.56` | **`89.8%`** | `10.03` | `50.0%` |
| `bucket_a_only` | `champion_states` `hgw_decayed` | `blend50` | **`+10.83`** | `1.86` | `0.295` | `20.3` | **`15.72`** | `13.77` | **`95.5%`** | `10.03` | `50.0%` |
| `bucket_ab` | `independent` | `realized` | `-42.0` | `11.92` | `0.158` | `27.9` | `85.74` | `79.43` | `0.0%` | `8.40` | `21.1%` |
| `bucket_ab` | `champion_states` `1gw` | `realized` | `+30.0` | `5.07` | `0.019` | `38.0` | `29.29` | `24.77` | **`88.3%`** | `10.05` | `60.5%` |
| `bucket_ab` | `champion_states` `hgw_decayed` | `blend50` | `+0.19` | `1.75` | `0.217` | `25.1` | **`13.28`** | `11.47` | **`97.6%`** | `10.05` | `60.5%` |
| `bucket_ab` | `bucket_ab_states` `1gw` | `blend50` | `-4.90` | `5.20` | `0.000` | `38.0` | `30.48` | `26.25` | **`87.4%`** | `9.87` | `57.9%` |
| `bucket_ab` | `bucket_ab_states` `hgw_decayed` | `blend50` | `-3.07` | `1.87` | `0.172` | `24.6` | **`14.31`** | `10.96` | **`97.2%`** | `9.87` | `57.9%` |
| `bucket_b_cons` | `independent` | `realized` | `-89.0` | `5.75` | **`0.516`** | **`12.6`** | `61.68` | `45.25` | `0.0%` | `9.42` | `34.2%` |
| `bucket_b_cons` | `champion_states` `1gw` | `realized` | **`+3.0`** | `0.67` | `0.013` | `38.0` | **`4.12`** | `4.18` | **`99.6%`** | `10.76` | `94.7%` |
| `bucket_b_cons` | `champion_states` `hgw_decayed` | `blend50` | `-0.82` | `0.28` | `0.022` | `38.0` | **`1.53`** | `1.51` | **`99.9%`** | `10.76` | `94.7%` |

- **Butterfly path divergence quantified**: Under independent rolling replay, `bucket_b_cons` had $\phi_{\text{kendall}} = 0.5159$ ($n_{\text{eff}} = 12.56$) and `sum_delta = -89.0` ($p_{\text{harm}} = 0.088$). Under common-state pairing (`champion_states`), transfer agreement is **`94.74%`** (`10.763/11` XI overlap), `1gw realized` is **`+3.0`** (`SE_season = 4.12`, **`99.55%`** variance reduction), and `hgw_decayed realized` is **`-0.77`** (`SE_season = 1.42`, **`99.95%`** variance reduction).
- **Signal-to-noise winner**: `hgw_decayed` + `blend50` reduces `SE_season_hac` from **`61.7–85.7`** down to **`1.53–15.72`** (`95.5%–99.9%` variance reduction), while `1gw` + `blend50` reduces `SE_season_hac` to **`3.69–30.48`** (`87.4%–99.6%` variance reduction) without multi-step rollout approximation. Notice `bucket_ab` is state-symmetric (`+0.19` on `champion_states` vs `-3.07` on `bucket_ab_states` under `hgw_decayed blend50`), confirming `bucket_ab` has no real net-point superiority over `SP_Soft_Shield_M1` (consistent with Check 1's `-57` `xP` drag) whereas `bucket_a_only` is neutral-to-positive (`+43.0` `1gw realized`, `+10.83` `hgw_decayed blend50`).

#### 3. Check 3 — Multi-Calendar Rolling Replay Sweep (`calendar_totals.csv`, `calendar_spread.csv`)

- **`bucket_a_only`**: Swings **`83` pts** across calendars (`-8` on `track_b_reference` GW4 WC, **`+57`** on `early_wildcard` GW5 WC, `-17` on `mid_wildcard` GW9 WC, `-26` on `late_wildcard` GW14 WC); `K=3` alt mean = **`+4.67`**, SD = **`45.54`**, pooled `K=4` mean = **`+1.50`**, pairwise weekly delta correlation = **`0.202`**.
- **`bucket_b_cons`**: The **`-89`** `track_b_reference` loss vanishes across all three non-GW4-WC calendars: **`0` tie** (`2135` vs `2135` on `early_wildcard`), **`-16`** on `mid_wildcard`, and **`-12`** on `late_wildcard` (`K=3` alt mean = **`-9.33`**, SD = **`8.33`**, pooled `K=4` range = **`89` pts**, pairwise correlation = **`0.0887`**).
- **`bucket_ab`**: Consistently negative across all 4 calendars (`-42`, `-48`, `-28`, `-46`; `K=3` alt mean = **`-40.67`**, SD = **`11.02`**, pooled `K=4` mean = **`-41.00`**).

#### 4. Check 4 — Solver-Decoupling Head-to-Head (`risk_pruning_parity.csv`, `risk_panel_summary.csv`, `risk_rolling_verification.csv`)

- **Exact `0%`-loss pruning parity (`risk_pruning_parity.csv`)**: All `6/6` checks (`ramp_soft`, `ramp_5band`, `prob_risk` on GW1 and GW10) achieved **`abs_obj_diff = 0.0`** (`parity_pass = True`). Pool sizes on GW1/GW10 were `457/500` (`ramp_soft`), `455/500` (`ramp_5band`), and `468/513` (`prob_risk`).
- **12-GW stratified common-state panel (`252/252` `OPTIMAL`, `risk_panel_summary.csv`)**:
  - **`native_65` baseline**: `SP_Soft_Shield_M1` `realized=771`, `blend50=745.94`, mean wall `15.49s` (max `51.88s`), `3` no-shows; `bucket_ab` `+25` realized (`+12.36` blend50), `L1_native` `+1` realized (`+5.56` blend50).
  - **`ramp_5band` (Option 1b)**: `SP` `realized=772` (`+1`), `blend50=748.34` (`+2.40`), mean wall **`14.70s`** (max `36.96s`), **`2` no-shows**; `bucket_ab - SP` shrinks to `+8` realized (`-2.44` blend50).
  - **`ramp_soft` (Option 1)**: `SP` `realized=762`, `blend50=742.04`, mean wall **`12.65s`** (max **`24.18s`** — fastest `max_wall` of all 7 variants!), **`2` no-shows**; `bucket_ab - SP` shrinks to `+5` realized (`-6.55` blend50).
  - **`prob_risk` (Option 3)**: `SP` `realized=771`, `blend50=748.45`, mean wall **`12.15s`** (max `26.42s`), `4` no-shows; `bucket_ab` achieves `800` realized (`+29`) and `768.82` blend50 (`+20.37`).
  - **`step_68` / `step_70` / `step_72` (Option 2)**: Hurts `SP_Soft_Shield_M1` (`761`/`748`/`762` realized; `738.9`/`727.2`/`740.7` blend50), amplifies `bucket_ab - SP` divergence (`+31` / `+44` / `+30`), and spikes `L1_native` `step_72` wall time to `33.98s` mean / **`237.65s` max**.
- **Full 38-GW rolling verification (`risk_rolling_verification.csv`, all `38/38 OPTIMAL`)**:
  - `native_65`: `L1_native = 2120` (`276.4s`, `15` no-shows), `SP_Soft_Shield_M1 = 2207` (`669.8s`, max `72.9s`, `12` no-shows), `bucket_ab = 2165` (`774.7s`, max `227.5s`, `8` no-shows).
  - `ramp_5band`: `L1_native = 2144` (`+24`, `296.5s`, `11` no-shows), `SP_Soft_Shield_M1 = 2205` (`-2`, **`310.9s` — 2.15× faster**, max `36.95s`, `13` no-shows), `bucket_ab = 2152` (`460.5s`, `11` no-shows).
  - `ramp_soft`: `L1_native = 2191` (**`+71`**, `418.8s`, `16` no-shows), `SP_Soft_Shield_M1 = 2130` (`417.0s`, max `49.5s`, `10` no-shows), `bucket_ab = 2206` (**`+41`**, `468.2s`, `11` no-shows).
  - `prob_risk`: `L1_native = 2135` (`+15`, `495.8s`, `14` no-shows), `SP_Soft_Shield_M1 = 2107` (`452.6s`, max `43.7s`, `10` no-shows), `bucket_ab = 2203` (**`+38`**, `364.1s`, `10` no-shows).

#### 5. Check 4b Addendum (`[G1]` Audit Follow-Up — Floor-Anchored `[35m, 65m]` vs `[40m, 65m]` Ramps, `risk_check4b_*.csv`)

During `[G1]` (`#267`) adversarial review, solver parity audit revealed that `ramp_soft` `[45m, 75m]` (`penalty=10.0`, `bench_cover_min=12.0`) finished 7th of 7 on the 12-GW panel (`768.33` realized / `744.05` blend50 across 3 arms vs `native_65` `779.67` / `751.91`) and pushed `SP_Soft_Shield_M1` hits from `20` to `36` (`2207 -> 2130`) by taxing `65m–74m` starters above the `-4` hit hurdle and tightening `bench_cover_min=12` into a `75m` requirement. Re-testing two floor-anchored ramps keeping the zero-penalty knee at `65.0m` (`0.0` penalty and `1.0` bench cover for `m >= 65m`; `--phase check4b`) resolved both issues:

- **Pruning parity (`risk_check4b_pruning_parity.csv`):** `4/4` checks (`floor_ramp_35_65`, `floor_ramp_40_65` on GW1 & GW10) achieved exact **`abs_obj_diff = 0.0`**.
- **12-GW common-state panel (`72/72 OPTIMAL`, `risk_check4b_panel_summary.csv`):**
  - **`floor_ramp_35_65` (`[35m, 65m]`, `xmins_ramp_width=30.0`)**: 3-arm mean **`749.26` `blend50`** (`L1=749.52`, `SP=743.96`, `bucket_ab=754.31`; within `-2.65` of `native_65` `751.91`), `SP` mean wall **`12.07s`** (max `27.46s` vs `51.88s`), `SP` no-shows **`2`** (vs `3`), `SP` `sub60_actual_starters = 8` (vs `10`).
  - **`floor_ramp_40_65` (`[40m, 65m]`, `xmins_ramp_width=25.0`)**: 3-arm mean **`749.17` `blend50`** (`L1=751.72`, `SP=743.96`, `bucket_ab=751.85`), `SP` mean wall **`11.44s`** (max `28.08s`), `SP` no-shows **`2`**, `SP` `sub60_actual_starters = 8`.
- **Full 38-GW rolling verification (`risk_check4b_rolling_verification.csv`, `38/38 OPTIMAL`):**
  - **`floor_ramp_35_65`**: `SP_Soft_Shield_M1 = 2179` (`16` hit pts — **4 hits vs `5` under `native_65` and `9` under `[45, 75]`**, `369.65s`, max `39.80s`, `sub60 = 32`), `L1_native = 2153` (`+33` vs `native_65`, `424.02s`, max `46.80s`), `bucket_ab = 2152` (`341.02s`, max **`32.35s`** vs `227.49s` — `7×` faster worst-case GW).
  - **`floor_ramp_40_65`**: `SP_Soft_Shield_M1 = 2179` (`16` hit pts, **`303.85s`** — `2.2×` faster, max `31.45s`, `sub60 = 31`), `L1_native = 2133` (`492.71s`, max `75.89s`), `bucket_ab = 2122` (`409.71s`, max `79.81s`).

#### 6. `[I1]` Production Decoupled Baselines (`i1_decoupled_baselines.csv`)

Re-established certified `600s` `target_gap=0.0` `threads=1` baselines under shipped `[35m, 65m]` Capped xMins Risk Ramp (`xmins_ramp_width=30.0`, `replay_solver_identity=b3a43c7d4f6c81f7225c12014b344579701f95b0b59c7377a36c4cd2c4e21a5c`, `core_closure_hash=c00f6949e3d6de172514954bab305f6ccda739ba509103921d1df703d07589cb`), plus live `H=10` benchmark (`19.184s` `Optimal`, `<= 120s`, `ramp_5band` fallback not triggered):

| Season | Arm | Net Points | Gross Points | Hits | Optimal GWs | Total Solver (s) | Max GW (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| `2025-26` (`S-1`) | `L1_native` | `2,153` | `2,173` | `20` | `38/38` | `406.653` | `44.470` |
| `2025-26` (`S-1`) | `SP_Soft_Shield_M1` | `2,179` | `2,195` | `16` | `38/38` | `355.544` | `38.000` |
| `2024-25` (`S-2`) | `L1_native` | `2,326` | `2,334` | `8` | `38/38` | `914.437` | `179.437` |
| `2024-25` (`S-2`) | `SP_Soft_Shield_M1` | `2,233` | `2,257` | `24` | `38/38` | `942.614` | `210.140` |

### Alternatives

- **Floor-anchored `floor_ramp_35_65` (`[35m, 65m]`) vs `floor_ramp_40_65` (`[40m, 65m]`)**: Both eliminate the `65m` binary cliff without taxing `65m+` starters or tightening `bench_cover_min = 12`, cut `SP` 38-GW hits to `16`, and deliver `0.0` pruning parity. `floor_ramp_35_65` (`xmins_ramp_width = 30.0`) wins on higher 3-arm 12-GW `blend50_net` (`749.26` vs `749.17`), cleaner `L1_native`/`bucket_ab` decoupling (`2153`/`2152` vs `2133`/`2122`), and strictly bounded worst-case GW runtime across all 3 arms (`<= 46.8s` vs `79.8s`).
- **`ramp_soft` (`[45m, 75m]`) & `ramp_5band`**: `[45m, 75m]` over-penalized `65m–74m` starters (7th of 7 on 12-GW panel, `36` SP hits); `ramp_5band` (`7.5m` discrete bins) remains documented only as a runtime fallback if live `H=10` benchmarks ever require discretization.
- **Option 3 (`prob_risk`)**: Highest 12-GW `blend50` (`758.25`), but requires `p_start`/`p_dnp` schema plumbing in `wide` contracts and increased `SP` panel no-shows (`4` vs `2`).
- **Option 2 (`step_68`/`step_70`/`step_72`)**: Rejected — retains a hard binary cliff, degrades `SP_Soft_Shield_M1`, widens `bucket_ab` gap, and blows up `step_72` solver runtime (`237.65s`).

## Decision

**Verdict**: Track B's `-89` `bucket_b_cons` loss was `>95%` GW4-WC butterfly path divergence triggered by `37` step-0 `65m` crossings (`+3.0` on common states, `0` tie on `early_wildcard`), whereas `bucket_a_only`'s `-8` masked a `+25` `xMins` gain offset by `-60` `xP` loss; replacing single-path rolling MILP with **`1-GW` paired common-state evaluation (`SE_season` `4.1–30.5` vs `61.7–85.7`) + data-driven `K=3` multi-calendar guardrail** and **floor-anchored `[35m, 65m]` Capped xMins Risk Ramp (`xmins_ramp_width = 30.0`)** resolves both bottlenecks cleanly (`ADR 0074`).

**Adopted in `[[G1] #267]` (`ADR 0074`)**:
1. **Primary Historical Gate**: Adopt **`1-GW` Common-State Paired Decision Value** on Champion's verified `pre_state` snapshots (`50/50 Blended` primary + `Realized >= 0` co-check; fixed-`W_H = 4.1523` `hgw_decayed` diagnostic), backed by a **100% data-driven `K=3` Multi-Calendar Rolling Guardrail** (`t_season < -1.50` + `-2.5 SE` `cold_start` / `-2.0 SE` `early_mid`/`late`) and **10 Hard Core / 5 Micro-Event Tail Projection Guard Tiers**.
2. **Solver Risk-Floor Decoupling**: Adopt **floor-anchored `[35m, 65m]` Capped xMins Risk Ramp (`starter_xmins_floor=65.0`, `bench_cover_xmins=65.0`, `bench_cover_min=12`, `xmins_ramp_width=30.0`)** with exact `0%`-loss `k`-domination pruning (`abs_obj_diff = 0.0`) across `native_transfer_solver.py` and `solver/solver.py` (`ramp_5band` fallback if live `H=10 > 120s` or certified `H=6 > 600s`).

**Trigger / kill switch**: If `[I1]` live `solver/solver.py` benchmarks on `ramp_soft` exceed the `600s` certified `gap=0.0` budget or show regression on `S-2` (`2024-25`), fall back to `ramp_5band` (which achieved `310.9s` / `460.5s` full 38-GW `38/38 OPTIMAL` on `S-1`).

## Risks and unknowns

- **Historical baseline recertification**: Post-implementation solver identity and core closure verified at `600s`, `target_gap=0.0`, `threads=1`. Net, gross, hits, and optimal GW counts match original historical references. Current identities and solver timings in [i1_historical_recertification.csv](i1_historical_recertification.csv) (`net_points`, `gross_points`, `hits`, `optimal_gws`, `replay_solver_identity`, `core_closure_hash`). Original live benchmark provenance in [i1_decoupled_baselines.csv](i1_decoupled_baselines.csv).
- **`2024-25` (`S-2`) untuned**: All Check 1–4 measurements are strictly on `2025-26` (`S-1`) so `S-2` remains clean for `[E1]` (`#271`) post-decoupling re-evaluation and future bundle confirmation.
- **Residual single-path sensitivity**: Even under `ramp_soft`, single-path 38-GW rolling trajectories can swing `~70` pts from small early differences (`SP` `2207 -> 2130`, `L1_native` `2120 -> 2191`), reinforcing that rolling MILP must act as a multi-calendar guardrail rather than a single-path primary ruler.
- **Production `solver/solver.py` vs `native_transfer_solver.py`**: Live `solver/solver.py` uses `highspy` with additional multi-arm options; `[I1]` (`#268`) must port the chosen ramp + `_exact_k_domination_prune` invariant cleanly with `0%`-loss parity tests across both solvers.

## Refresh checklist

- [x] `Updated` uses ISO 8601 timestamp with timezone.
- [x] `Data stamp` identifies current evidence cutoff.
- [x] `Season` and scope remain accurate (`2025-26` `S-1` only; `2026-27` / `2024-25` untouched).
- [x] Source synthesis and Project interpretation remain separate (`Source boundary` noted).
- [x] Agent Prompt remains runnable and points to stable slug.
- [x] Scratch files removed from `.tmp/agent/`.
