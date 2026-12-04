# #283 Causal Pre-Deadline S-1 Scoring-Rate Diagnostic Screens

**Updated**: 2026-12-04T10:18:00+07:00  
**Data stamp**: 2025-26 GW1–38 (`S-1` Development, seed `2024-25`, strict causal pre-deadline metadata)  
**Season**: `2025-26` (`S-1` Dev); `2024-25` (`S-2`) zero fresh look spent; `2026-27` (`S`) sealed  
**Status**: Active  
**Purpose**: Execute both predeclared [Decision #283](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/283#issuecomment-7376075349) causal pre-deadline diagnostic screens on `def_xg_shrink_challenger` (`S-1` `2025-26` fixtures strictly outside `models/`): (1) distinguish Opta `xA` rate calibration from official FPL fantasy-assist predictability for midfielders (`position_id == 3`), and (2) test whether `>£7.5m` forward upper-tail goal overprediction persists across single-gameweeks (`SGW`) vs double-gameweeks (`DGW`) under Leave-One-Forward-Out (`LOFO`) removal.  
**Scope**: Included: `def_xg_shrink_challenger` `GW1–38` fixture-grain pre-deadline predictions (`horizon=1`, pre-deadline `now_cost` & `club_id`, no Oracle state, no retrospective club override) joined with post-fixture settled outcomes; expanding-window (`GW5–38`) causal official-assist predictors; `>£7.5m` FWD top-10% SGW/DGW and LOFO analysis; Candidate Ledger lock audit. Excluded: `2024-25` (`S-2`), `2026-27` (`S`), `models/` edits, or new candidate prototype creation (neither screen cleared `#283` advancement criteria).  
**Related**: [Decision #283](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/283#issuecomment-7376075349) · [D2 Component Gap](d2-component-gap.md) · [Evaluation Map #263](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/263) · [Candidate Ledger](../candidate-ledger/candidate-ledger.md) · [E1 Minutes Screen](../candidate-ideation/e1-layer1-minutes-screen.md)  
**Artifact**: [MID Assists Calibration](s1_283_mid_assists_calibration.csv) `bias_vs_xa` / `bias_vs_actual` / `actual_minus_xa` · [MID Gap Predictability](s1_283_mid_assists_gap_predictability.csv) `delta_mse_vs_champ` / `pct_gws_mse_improved` / `gw_clustered_p_mse_improved` · [FWD Goals Tail SGW/DGW](s1_283_fwd_goals_tail_sgw_dgw.csv) `forecast_minus_actual` / `gw_clustered_p_overpred` · [FWD Goals LOFO](s1_283_fwd_goals_lofo.csv) `remaining_forecast_minus_actual` / `overprediction_persists` · [Headline Summary](s1_283_summary.json) · [Runner](scoring_rate_screens_283.py) · [Unit Tests](../../../tests/test_scoring_rate_screens_283.py)

## Sources

- **Repository data**: `data/archive/2025-26/processed/` (`S-1` fixture outcomes, `29,747` raw rows, `GW1–38`), `data/archive/2024-25/processed/` (`S-2` causal seed only), accessed 2026-12-04.
- **Specifications**: [Decision #283](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/283#issuecomment-7376075349), [D2 Report](d2-component-gap.md), [Candidate Ledger](../candidate-ledger/candidate-ledger.md), and [Eval Canon](../INDEX.md#eval-canon-session-durable).

**Source boundary**: Zero Oracle Participation State and zero retrospective club reconstruction. All covariates, `now_cost` price tiers, and `club_id` fixture memberships come strictly from pre-deadline `features.builder.build_features` (`31,958` player-fixtures; `11,476 / 11,492 = 99.861%` played rows matched, `16 = 0.139%` unmatched from pre-deadline club transfer lag).

## Agent Prompt

```text
Full redo docs/research/champion-component-gap/scoring-rate-screens-283.md

1. Run unit tests: uv run pytest tests/test_scoring_rate_screens_283.py -q
2. Run causal S-1 screens: uv run python docs/research/champion-component-gap/scoring_rate_screens_283.py
3. Verify s1_283_summary.json, s1_283_mid_assists_calibration.csv (bias_vs_xa, bias_vs_actual, actual_minus_xa), s1_283_mid_assists_gap_predictability.csv (delta_mse_vs_champ, delta_mae_vs_champ, pct_gws_mse_improved, gw_clustered_p_mse_improved), s1_283_fwd_goals_tail_sgw_dgw.csv (forecast_minus_actual, gw_clustered_p_overpred), and s1_283_fwd_goals_lofo.csv (remaining_forecast_minus_actual, overprediction_persists).
4. Delete any session scratch files before finishing.
```

## Method

**Method type**: Causal pre-deadline `2025-26` (`S-1`) fixture-level diagnostic backtest (`GW1–38`).

**Inputs & Procedure**:
1. For each `gw` in `1..38`, build causal pre-deadline `horizon=1` features (`build_features(..., as_of_gw=gw, history_before_gw=gw, target_deadline=deadline, minutes_prior_source="seed_state")`, `native_rules_version="2025-26"`), fit `def_xg_shrink_challenger` on `history_before_target`, generate fixture predictions (`fixture_id >= 0`), and tag each `(player_id, gameweek_id)` as `SGW` (`1` fixture) or `DGW` (`>= 2` fixtures).
2. Left-join settled `player_performances.parquet` on `(player_id, fixture_id, gameweek_id)`, zero-filling unmatched DNP fixtures for `actual_minutes`, `actual_goals`, `actual_assists`, `actual_xg`, `actual_xa`, and `actual_creativity`. Derive `forecast_assists = xp_assists / 3.0` and `forecast_goals = xp_goals / 4.0`.
3. **Screen 1 (MID assists, `position_id == 3`):** Compute `bias_vs_xa` and `bias_vs_actual` across `all_mid_fixtures` and `appeared_mid_fixtures` by pre-deadline `price_tier` and forecast decile. Evaluate strictly causal expanding-window (`t < gw`, evaluated `GW5–38`, `early_mid` `GW5–19`, `late` `GW20–38`) official-assist predictors: ledger-locked benchmarks (`mid_pooled_ratio` / `atk_01`, `player_shrunk_gap_k900` / `off_k900`), diagnostic `mid_pooled_additive`, and two non-locked causal learners (`causal_ridge_gap_proxy` linear ridge on `assists - expected_assists`; `causal_poisson_official_assists` cloning `MultiFeatureAssistChallengerModel`'s exact covariates and `xA` offset trained on official `assists`).
4. **Screen 2 (Premium-FWD goals, `position_id == 4`, pre-deadline `now_cost > 75`):** Rank `forecast_goals` per fixture, compare `top_10pct` (`>= 90th` percentile within pool) and `full_band` across `SGW` vs `DGW`, and run Leave-One-Forward-Out (`LOFO`) removal across every `SGW` `>£7.5m` forward.

### Metric Definitions & Direction

| Metric | Symbol / Column | Definition / Formula | Direction | Ideal / Benchmark | Description |
| --- | --- | --- | --- | --- | --- |
| **Forecast Assist Bias vs xA** | `bias_vs_xa` (`s1_283_mid_assists_calibration.csv`) | $\mathrm{mean}(\hat{a}_{i} - \mathrm{xA}_{i})$ on aligned player-fixtures ($\hat{a}_i = \mathrm{xp\_assists}_i / 3.0$) | Closer to $0$ | $\approx 0.0$ | Tests whether Champion predicts Opta `xA` cleanly |
| **Official vs xA Target Gap** | `actual_minus_xa` (`s1_283_mid_assists_calibration.csv`) | $\mathrm{mean}(a^{\mathrm{FPL}}_{i} - \mathrm{xA}_{i})$ | Descriptive ($0$ if identical) | Explains mismatch | Separates FPL assist credit excess from `xA` rate error |
| **Causal Assist MSE Delta** | `delta_mse_vs_champ` (`s1_283_mid_assists_gap_predictability.csv`) | $\mathrm{mean}\bigl((\hat{a}_{\text{cand},i} - a^{\mathrm{FPL}}_i)^2 - (\hat{a}_{\text{champ},i} - a^{\mathrm{FPL}}_i)^2\bigr)$ | Lower $\downarrow$ (`< 0`) | `< 0` in `early_mid` & `late` | Out-of-sample MSE gain over Champion on official assists |
| **Causal Assist MAE Delta** | `delta_mae_vs_champ` (`s1_283_mid_assists_gap_predictability.csv`) | $\mathrm{mean}\bigl(|\hat{a}_{\text{cand},i} - a^{\mathrm{FPL}}_i| - |\hat{a}_{\text{champ},i} - a^{\mathrm{FPL}}_i|\bigr)$ | Lower $\downarrow$ (`< 0`) | `< 0` | Out-of-sample L1 accuracy check against Champion |
| **Pct GWs MSE Improved** | `pct_gws_mse_improved` (`s1_283_mid_assists_gap_predictability.csv`) | $100 \times \frac{1}{G}\sum_{g=1}^G \mathbb{I}[\overline{\Delta\mathrm{MSE}}_g < 0]$ across evaluated GWs | Higher $\uparrow$ | `> 50%` consistently | Weekly repeatability across development GWs |
| **GW-Clustered Paired p-value** | `gw_clustered_p_mse_improved` (`s1_283_mid_assists_gap_predictability.csv`) | One-sided t-test p-value on weekly mean $\overline{\Delta\mathrm{MSE}}_g < 0$ ($\mathrm{df}=G-1$) | Lower $\downarrow$ | `< 0.05` across segments | Statistical support for causal official-assist MSE gain |
| **FWD Forecast Goal Bias** | `forecast_minus_actual` (`s1_283_fwd_goals_tail_sgw_dgw.csv`) | $\mathrm{mean}(\hat{g}_i - g^{\mathrm{actual}}_i)$ where $\hat{g}_i = \mathrm{xp\_goals}_i / 4.0$ | Closer to $0$ | Positive triggers LOFO | Measures mean signed goal overprediction in slice |
| **GW-Clustered Overpred p-value** | `gw_clustered_p_overpred` (`s1_283_fwd_goals_tail_sgw_dgw.csv`) | One-sided t-test p-value on weekly mean $\overline{\hat{g}_g - g_g} > 0$ ($\mathrm{df}=G-1$) | Diagnostic | `< 0.05` | Significance of clustered positive tail overprediction |
| **LOFO Persistence Flag** | `overprediction_persists` (`s1_283_fwd_goals_lofo.csv`) | $\mathbb{I}\bigl[\mathrm{mean}_{i: p_i \neq k}(\hat{g}_i - g^{\mathrm{actual}}_i) > 0\bigr]$ on remaining `SGW` `>£7.5m` forwards | Boolean (`True` needed to advance) | `True` for all dropped `k` | Verifies tail bias is not driven by a single forward |

## Project interpretation

### Decision rules

- **Screen 1 advancement requires:** Opta `xA` well-predicted **AND** a non-locked causal predictor delivering repeatable improvement in official-assist forecasts across both `early_mid` (`GW5–19`) and `late` (`GW20–38`) `S-1` development gameweeks.
- **Screen 2 advancement requires:** `>£7.5m` `SGW` upper-tail overprediction (`top_10pct` / `full_band`) persisting (`overprediction_persists == True`) with **every** individual forward removed in turn, without failing due to sparse sample size.

### Practical implications

- Opta `xA` prediction accuracy in `def_xg_shrink_challenger` does not need recalibration (`+0.000527` `bias_vs_xa`), while zero-minute/unassisted dilution causes naïve official-assist re-targeting to regress `late` MSE and MAE.
- Premium-FWD goal overprediction in `S-1` is overwhelmingly a single-player `Haaland` tail effect rather than a broad `>£7.5m` positional flaw.

## Decision

**Verdict**: **Do Not Advance** either `#283` hypothesis (`inconclusive` diagnostic records; zero `S-1` candidate prototype created and zero `S-2` looks spent).

**Recommended action**:
- Record `scoring_rate_screen_283_mid_assists` and `scoring_rate_screen_283_fwd_goals` as `inconclusive` (blank `revisit_after`, no dead lock) in `candidate_ledger.csv`.
- Respect existing active `dead` locks: position FPL-assist ratio `atk_01` (`2027-09-29`), assist finishing offsets `off_k900`/`off_k1800`/`off_k3600` (`2027-09-28`), club-coherent assist mass `ATK-02` (`2027-09-30`), adaptive LOO assist finishing `adaptive_assists_challenger` (`2027-10-29`), sharp xG slope / unsharp rate calibration `sharp_*` (`2027-09-28`) & `calibrated_rate_challenger` (`2027-10-01`), flat MID/FWD goal scaling `mid_goal_*`/`fwd_goal_*` (`2027-09-28`), and `static_goals_a` (`2027-11-24`). Note existing `open` rows `static_assists_a` (`-10` certified `S-1` net) and `EXT-40`/`EXT-41`.
- Proceed directly to Map `#263` **Complementary Bundling** using the three eligible E1 Layer 1 minutes levers (`hdecay_070`, `xmins_robust_med`, `m1_gkp_soft_w50`) via `S-1`-only leave-one-out checks.

**Trigger / kill switch**:
- Re-open Screen 1 only if causal event-level FPL assist-credit data becomes available or an untried non-locked predictor beats `champion_xa_glm` on both `early_mid` and `late` pre-deadline `all_mid_fixtures` without MAE regression.
- Re-open Screen 2 only when dense non-Haaland `>£7.5m` `top_10pct` `SGW` data accumulates (`>= 10` fixtures across `>= 4` players) or after `sharp_*` (`2027-09-28`) lock expiry.

## Findings

### Screen 1 — Midfielder Assists (`position_id == 3`, [s1_283_mid_assists_calibration.csv](s1_283_mid_assists_calibration.csv), [s1_283_mid_assists_gap_predictability.csv](s1_283_mid_assists_gap_predictability.csv))

1. **xA is already well calibrated; official assists sit `+32.5%` higher on all MID fixtures:**
   - `all_mid_fixtures` (`n=14,402`): `mean_forecast_assists = 0.031553`, `mean_xa = 0.031026`, `mean_actual_assists = 0.041105` -> **`bias_vs_xa = +0.000527`**, **`bias_vs_actual = -0.009552`**, **`actual_minus_xa = +0.010079`**.
   - `appeared_mid_fixtures` (`n=5,334`): `mean_forecast_assists = 0.066833`, `mean_xa = 0.083772`, `mean_actual_assists = 0.110986` (`bias_vs_xa = -0.016939`, `bias_vs_actual = -0.044153`, `actual_minus_xa = +0.027214`).
   - By pre-deadline price tier (`all_mid_fixtures`): `<=5.0` (`n=8,761`, `actual_minus_xa = +0.005085`), `5.1-7.5` (`n=5,121`, `actual_minus_xa = +0.015845`, `bias_vs_actual = -0.018801`), `>7.5` (`n=520`, `actual_minus_xa = +0.037442`, `bias_vs_actual = -0.046577`).
2. **Causal out-of-sample predictors fail repeatability on pre-deadline `all_mid_fixtures` (`GW5–38`):**
   - `champion_xa_glm` (`n=12,886`): `mse = 0.041702`, `mae = 0.065824`, `bias = -0.009438`.
   - `causal_poisson_official_assists` (`eligible_non_locked`): reduces season bias (`+0.002469`) and improves `early_mid` MSE (`-0.000259`, `p=0.0728`, `53.33%` GWs), **but regresses `late` (`GW20–38`) MSE** (`+0.000088`, `p=0.7110`, `42.11%` GWs), yields non-significant `full` MSE (`-0.000065`, `p=0.2668`), and worsens MAE across all segments (`+0.009664` full, `+0.011022` `early_mid`, `+0.008593` `late`).
   - `causal_ridge_gap_proxy` (`eligible_non_locked`): regresses `all_mid_fixtures` MSE (`+0.001640`, `p=1.0`, `8.82%` GWs) and MAE (`+0.040691`) due to zero-minute DNP selection shift when training on `appeared` rows alone (`appeared_mid_fixtures` `-0.001719` MSE, `p=2.3e-5`, still regresses MAE by `+0.027736`).
   - Even locked `mid_pooled_ratio` (`atk_01`) fails `late` `all_mid_fixtures` (`+0.000104`, `p=0.7009`) and `appeared_mid_fixtures` `late` (`p=0.1764`).

### Screen 2 — Premium-Forward Goals (`position_id == 4`, pre-deadline `now_cost > 75`, [s1_283_fwd_goals_tail_sgw_dgw.csv](s1_283_fwd_goals_tail_sgw_dgw.csv), [s1_283_fwd_goals_lofo.csv](s1_283_fwd_goals_lofo.csv))

1. **SGW vs DGW breakdown (`all_fixtures`, `>£7.5m`, `9` forwards):**
   - `SGW` `full_band` (`n=252`, `9` players): `mean_forecast = 0.380037`, `mean_actual = 0.337302`, `mean_xg = 0.322143`, `forecast_minus_actual = +0.042735` (`sum = +10.7693`), `p = 0.1271`.
   - `DGW` `full_band` (`n=10`, `4` players): `mean_forecast = 0.520396`, `mean_actual = 0.400000`, `forecast_minus_actual = +0.120396` (`sum = +1.2040`), `p = 0.1173`.
   - `SGW` `top_10pct` (`threshold = 0.800213`): **`n=26` fixtures across only `n_players = 2` (Haaland `24`, Ekitiké `2`)**; `mean_forecast = 1.214263`, `mean_actual = 0.807692`, `mean_xg = 0.671923`, `forecast_minus_actual = +0.406570` (`sum = +10.5708`, `p = 0.0168`). In `appeared_fixtures`, `SGW` `top_10pct` (`n=22`) contains **only `1` player (Haaland)**. `DGW` `top_10pct` has **`n=1`** (`bias = -0.124225`).
2. **LOFO Persistence fails `full_band` and is sparse (`<= 2` fixtures) on `top_10pct`:**
   - Dropping **Haaland** (`pid=430`, `34` `SGW` fixtures, `sum_forecast = 36.6233`, `sum_actual = 24.0`, `sum_xg = 22.4`) **flips the remaining 8 forwards negative** on `full_band`: `remaining_forecast_minus_actual = -0.008504` (`sum = -1.854`, `overprediction_persists = False` on `all_fixtures`; `-0.032854`, `sum = -5.9465` on `appeared_fixtures`). Every other forward (`Watkins`, `João Pedro`, `Mateta`, `Isak`, `Wood`, `Bowen`, `Ekitiké`, `Gyökeres`) leaves positive remaining bias solely because Haaland remains in the pool.
   - On `top_10pct`, dropping Haaland leaves only **`2` `Ekitiké` fixtures** (`bias = +0.357738`) in `all_fixtures` and **`0` fixtures** in `appeared_fixtures` (`overprediction_persists = False`), failing `#283`'s sparsity and LOFO criteria.

## Risks and unknowns

- Event-level FPL assist credit details (rebound/foul/own-goal assist attribution) are absent from processed FPL parquets, so formal attribution to a specific credit rule cannot be settled from `S-1` archives alone.
- Transfer-week pre-deadline club lag excluded `16 / 11,492 = 0.139%` of played `S-1` fixtures (far below `D2`'s retrospective concern, with zero material impact on aggregate findings).
- If future non-Haaland premium forwards accumulate denser `top_10pct` SGW samples (`>= 10` fixtures each across `>= 4` players) or post-expiry revisit of `sharp_*` (`2027-09-28`) opens, `_XG_SHARP_SLOPE` dampening can be revisited cleanly under `[G2] #266`.
