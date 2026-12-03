# D2 Champion scoring-rate diagnosis

**Updated** 2026-12-03T12:59:25+07:00

**Data stamp** Historical processed archives, GW1-38 each; source SHA-256 per quality companion.

**Season** 2025-26 development; 2024-25 descriptive historical context; seeds 2024-25 and 2023-24.

**Purpose** Identify current Champion component, position/price and upper-tail errors after exact participation and reconstructed fixture membership.

**Artifacts** [S1 components](d2_2025-26_gw1-38_components.csv) · [S1 calibration](d2_2025-26_gw1-38_calibration.csv) · [S1 quality](d2_2025-26_gw1-38_quality.csv) · [S2 components](d2_2024-25_gw1-38_components.csv) · [S2 calibration](d2_2024-25_gw1-38_calibration.csv) · [S2 quality](d2_2024-25_gw1-38_quality.csv) · [S1 coverage](d2_2025-26_coverage.csv) · [S2 coverage](d2_2024-25_coverage.csv)

**Scope** `def_xg_shrink_challenger`, historical 2025-26 and 2024-25, GW1-38, fixture-grain Oracle Participation State plus user-approved retrospective club/fixture membership. Descriptive attribution. Development priorities derive from 2025-26 alone; 2024-25 supplies historical context and grants no fresh qualification look.

## Method

- Inject actual start/sub-in/DNP state, minutes, and 60-minute threshold per fixture through existing Oracle Participation State path. Native season rules set before projection and actual ledger construction. Prior seasons seed causal features.
- User explicitly approved actual-club/fixture reconstruction on 2026-12-03 after transfer-week coverage failure. Override current-GW club membership from actual fixture records before feature construction, so opponent/home/away/club context consistently matches actual fixture. Historical rates, training rows and prices retain original pre-GW cutoffs. This adds roster/fixture hindsight to Oracle participation and prevents transferring players from becoming false DNPs on former-club fixtures. Coverage audits retain every appeared fixture affected by original lagged club metadata.
- Rank Realized component MSE share on all player-gameweek rows. Report appeared and >=60-minute pools separately, plus position and common fixed price bands <=5.0m, 5.1-7.5m, >7.5m. Prices use existing as-of metadata with first-observation fallback for new players.
- Evaluate player positions 1-4. Assistant Manager elements (position 5) excluded from features and native actual player ledger. Source QC counts cover original raw fixture rows; evaluated populations cover player-gameweek rows including DNPs and blank fixtures.
- Deciles use average percentile rank of each component forecast within season/pool/position. Equal forecasts stay together, empty bins omitted. Decile 10 denotes upper forecast tail when populated. Reported distributions condition on actual participation; interpretation applies to retrospective diagnostics.
- Player-gameweek totals sum double-gameweek fixtures. Upper forecast deciles can reflect fixture volume alongside scoring-rate confidence. Tail differences support descriptive investigation.
- Process goals/assists and Poisson-xGC clean-sheet/conceded twins reuse established helper and demotion thresholds. Twin component error is multiplied by the same Realized total error, preserving denominator. Both evaluated seasons award goalkeeper goals 10 points. Defensive contribution points disabled for 2024-25.
- Archive exploration remains snapshot-unbacked. Terminal player universe, position and some club metadata can influence historical features. Exact Oracle injection intentionally conditions on realized participation. Component attribution includes covariance and describes these historical populations.
- Active 2026-27 outcomes excluded. Historical component errors cannot causally allocate the previously reported Solio five-GW gap. Direct matched-provider attribution would require separate admissible evidence.

### Metric Definitions & Direction

- `mse_share = mean((forecast_component - actual_component) * (forecast_total - actual_total)) / mean((forecast_total - actual_total)^2)`. Rank by absolute magnitude. Signed shares sum to one when both ledgers reconcile. Lower absolute error contribution preferred; negative share indicates offsetting covariance. Undefined at zero total MSE, emitted as blank.
- `mse_share_pool = slice_count * slice_component_mse_contrib / (pool_count * pool_total_mse)`. Signed component contribution to whole pool error; compare disjoint positions or price bands using common denominator. `slice_error_mass_share = slice_count * slice_total_mse / (pool_count * pool_total_mse)`. Fractions sum to one across disjoint slices. Lower error mass preferred at fixed population; magnitude also reflects sample size.
- `signed_bias = mean(forecast - actual)`. Ideal zero; positive means overprediction. `rmse = sqrt(mean((forecast - actual)^2))`, lower preferred, ideal zero. Units points per player-gameweek.
- Companion `mae = mean(abs(forecast - actual))`, lower preferred, ideal zero. `mse_contrib = mean(component_error * total_error)`, lower absolute contribution preferred, ideal zero. `total_mse = mean(total_error^2)`, lower preferred, ideal zero. `total_signed_bias = mean(total_error)`, ideal zero. `bias_share = component_signed_bias / total_signed_bias`, signed descriptive decomposition, no standalone optimum, blank at zero denominator.
- `mean_projected` and `mean_actual` are within-slice arithmetic means; ideal calibration equality. `sample_count` counts player-gameweeks; contextual support, no optimum. `rank_by_mse_share` orders absolute component shares descending. `forecast_min`/`forecast_max` bound each occupied decile; descriptive bounds with no optimum.
- `twin_shrink = 1 - abs(twin_mse_share) / abs(realized_mse_share)`. Higher indicates smaller attribution using diagnostic twin. Shrink >=0.50 plus absolute bias <=0.05 gives `variance`; large-bias clean-sheet/conceded shrink gives `link-bias`; other twin cases `structural`. `no_twin` records absent twin. Labels guide investigation and confer no candidate qualification.
- Demotion labels are heuristics. Absolute-bias threshold makes labels sensitive to DNP dilution between all-player and appeared pools. Reducibility of `no_twin` components remains unestablished. Large bonus error share alone supplies no evidence for a new bonus correction.
- `signed_bias_twin = mean(forecast_component - twin_actual)`, ideal zero. `twin_link_bias = mean(twin_actual - realized_component)`, ideal zero, with large values exposing target/link mismatch. `mse_share_twin` uses twin component error with Realized total error and denominator; lower absolute magnitude indicates less attribution under twin target. Blank twin fields identify components without defined twins.
- Oracle and additive-ledger maximum absolute errors must be <=1e-6. Ideal zero. Elapsed wall time in seconds and peak process resident memory in MiB describe individual serial season processes. Elapsed time includes scheduling delays.

## Findings

### 2025-26

Source rows 29,747; evaluated player-gameweeks 31,958. Required-input nulls 0, duplicate fixture keys 0, out-of-window rows 0. Retained 77 negative-point records. Oracle minute/appearance errors 0/0; projected/actual ledger errors 3.55e-15/0. [Quality companion](d2_2025-26_gw1-38_quality.csv)

- `xp_goals` MSE share 37.1907%, signed bias +0.0058, `variance`.
- `xp_clean_sheet` MSE share 19.5712%, signed bias +0.0011, `variance`.
- `xp_bonus` MSE share 18.6133%, signed bias -0.0042, `no_twin`.
- `xp_assists` MSE share 11.5410%, signed bias -0.0250, `variance`.
- `xp_defcon` MSE share 5.1382%, signed bias +0.0034, `no_twin`.
- `xp_saves` MSE share 0.4461%, signed bias -0.0007, `no_twin`.

[Component companion](d2_2025-26_gw1-38_components.csv), `pool=all_players`, `position=ALL`, `price_tier=all`, sorted by absolute `mse_share`.

- Appeared GKP largest attribution `xp_clean_sheet` within-position share 55.2268%, whole appeared-pool contribution 3.7549%, bias +0.0869.
  Upper forecast decile mean forecast 2.1301, mean actual 1.6316, bias +0.4986 across 76 player-gameweeks.
  Same-decile diagnostic twin mean 1.9484, forecast-minus-twin bias +0.1817.
- Appeared DEF largest attribution `xp_clean_sheet` within-position share 38.7143%, whole appeared-pool contribution 15.0949%, bias -0.0087.
  Upper forecast decile mean forecast 1.9267, mean actual 1.6471, bias +0.2797 across 391 player-gameweeks.
  Same-decile diagnostic twin mean 1.8824, forecast-minus-twin bias +0.0443.
- Appeared MID largest attribution `xp_goals` within-position share 50.8667%, whole appeared-pool contribution 20.3136%, bias +0.0060.
  Upper forecast decile mean forecast 1.5565, mean actual 1.3327, bias +0.2238 across 529 player-gameweeks.
  Same-decile diagnostic twin mean 1.3828, forecast-minus-twin bias +0.1737.
- Appeared FWD largest attribution `xp_goals` within-position share 63.1714%, whole appeared-pool contribution 9.0180%, bias +0.0648.
  Upper forecast decile mean forecast 3.0569, mean actual 2.0282, bias +1.0288 across 142 player-gameweeks.
  Same-decile diagnostic twin mean 1.9975, forecast-minus-twin bias +1.0595.

[Tail calibration companion](d2_2025-26_gw1-38_calibration.csv), `pool=appeared`, named `position`/`component`, `forecast_decile=10`.

Measured serial elapsed wall time 1003.5s; peak process working set 337.9 MiB. [Quality companion](d2_2025-26_gw1-38_quality.csv)

- Appeared price <=5.0m total error mass 44.3639%; largest component `xp_clean_sheet` within-tier share 31.2984%, whole appeared-pool contribution 13.8852%, bias +0.0001, 5682 player-gameweeks.
- Appeared price 5.1-7.5m total error mass 45.3631%; largest component `xp_goals` within-tier share 44.8319%, whole appeared-pool contribution 20.3372%, bias +0.0015, 5112 player-gameweeks.
- Appeared price >7.5m total error mass 10.2730%; largest component `xp_goals` within-tier share 61.3325%, whole appeared-pool contribution 6.3007%, bias +0.1092, 567 player-gameweeks.

[Price-tier companion](d2_2025-26_gw1-38_components.csv), `pool=appeared`, `position=ALL`, named `price_tier`.

Development-selected position/price leads, chosen solely by 2025-26 appeared-pool structural labels and absolute whole-pool contribution. Same slices displayed on 2024-25 as descriptive context.

- MID 5.1-7.5m `xp_assists` whole appeared-pool contribution 4.6021%, bias -0.0886, `structural`, 3057 player-gameweeks.
- FWD >7.5m `xp_goals` whole appeared-pool contribution 2.9347%, bias +0.2745, `structural`, 217 player-gameweeks.
- MID <=5.0m `xp_assists` whole appeared-pool contribution 2.0592%, bias -0.0564, `structural`, 1881 player-gameweeks.
- Assist pool sensitivity `all_players` bias -0.0250, `variance`; fixed absolute-bias threshold 0.05 points.
- Assist pool sensitivity `appeared` bias -0.0703, `structural`; fixed absolute-bias threshold 0.05 points.
- Position-wide MID upper assist forecast decile mean forecast 0.6513, mean actual 0.7769, Process-assist twin 0.6314; forecast-minus-twin bias +0.0198. Difference between official and Process-assist targets warrants investigation.

[Slice and pool sensitivity](d2_2025-26_gw1-38_components.csv), named `pool`/`position`/`price_tier`/`component`. Each lead requires fresh causal investigation and ledger eligibility review before any model attempt.

### 2024-25

Source rows 27,605; evaluated player-gameweeks 29,792. Required-input nulls 0, duplicate fixture keys 0, out-of-window rows 0. Retained 115 negative-point records. Oracle minute/appearance errors 0/0; projected/actual ledger errors 3.55e-15/0. [Quality companion](d2_2024-25_gw1-38_quality.csv)

- `xp_goals` MSE share 40.8026%, signed bias +0.0044, `variance`.
- `xp_bonus` MSE share 19.0086%, signed bias -0.0041, `no_twin`.
- `xp_clean_sheet` MSE share 18.1022%, signed bias +0.0058, `variance`.
- `xp_assists` MSE share 13.4541%, signed bias -0.0236, `variance`.
- `xp_saves` MSE share 0.6548%, signed bias +0.0010, `no_twin`.
- `xp_defcon` MSE share 0.0000%, signed bias +0.0000, `no_twin`.

[Component companion](d2_2024-25_gw1-38_components.csv), `pool=all_players`, `position=ALL`, `price_tier=all`, sorted by absolute `mse_share`.

- Appeared GKP largest attribution `xp_clean_sheet` within-position share 49.4348%, whole appeared-pool contribution 3.6787%, bias +0.0535.
  Upper forecast decile mean forecast 1.8876, mean actual 1.3158, bias +0.5719 across 76 player-gameweeks.
  Same-decile diagnostic twin mean 1.8612, forecast-minus-twin bias +0.0264.
- Appeared DEF largest attribution `xp_clean_sheet` within-position share 43.3352%, whole appeared-pool contribution 13.5880%, bias +0.0386.
  Upper forecast decile mean forecast 1.8551, mean actual 1.5467, bias +0.3085 across 375 player-gameweeks.
  Same-decile diagnostic twin mean 1.9009, forecast-minus-twin bias -0.0457.
- Appeared MID largest attribution `xp_goals` within-position share 56.0929%, whole appeared-pool contribution 25.7789%, bias -0.0001.
  Upper forecast decile mean forecast 1.9200, mean actual 1.5168, bias +0.4033 across 567 player-gameweeks.
  Same-decile diagnostic twin mean 1.5892, forecast-minus-twin bias +0.3308.
- Appeared FWD largest attribution `xp_goals` within-position share 58.2163%, whole appeared-pool contribution 8.8753%, bias +0.0688.
  Upper forecast decile mean forecast 3.0863, mean actual 2.2540, bias +0.8323 across 126 player-gameweeks.
  Same-decile diagnostic twin mean 2.2714, forecast-minus-twin bias +0.8149.

[Tail calibration companion](d2_2024-25_gw1-38_calibration.csv), `pool=appeared`, named `position`/`component`, `forecast_decile=10`.

Measured serial elapsed wall time 6161.3s; peak process working set 296.5 MiB. [Quality companion](d2_2024-25_gw1-38_quality.csv)

- Appeared price <=5.0m total error mass 43.5612%; largest component `xp_clean_sheet` within-tier share 32.4292%, whole appeared-pool contribution 14.1266%, bias +0.0097, 6727 player-gameweeks.
- Appeared price 5.1-7.5m total error mass 44.2677%; largest component `xp_goals` within-tier share 52.0515%, whole appeared-pool contribution 23.0420%, bias -0.0376, 4219 player-gameweeks.
- Appeared price >7.5m total error mass 12.1711%; largest component `xp_goals` within-tier share 56.9830%, whole appeared-pool contribution 6.9354%, bias +0.2603, 485 player-gameweeks.

[Price-tier companion](d2_2024-25_gw1-38_components.csv), `pool=appeared`, `position=ALL`, named `price_tier`.

Development-selected position/price leads, chosen solely by 2025-26 appeared-pool structural labels and absolute whole-pool contribution. Same slices displayed on 2024-25 as descriptive context.

- MID 5.1-7.5m `xp_assists` whole appeared-pool contribution 4.6606%, bias -0.1148, `structural`, 2645 player-gameweeks.
- FWD >7.5m `xp_goals` whole appeared-pool contribution 2.3797%, bias +0.4280, `structural`, 170 player-gameweeks.
- MID <=5.0m `xp_assists` whole appeared-pool contribution 2.5420%, bias -0.0102, `variance`, 2708 player-gameweeks.
- Assist pool sensitivity `all_players` bias -0.0236, `variance`; fixed absolute-bias threshold 0.05 points.
- Assist pool sensitivity `appeared` bias -0.0615, `structural`; fixed absolute-bias threshold 0.05 points.
- Position-wide MID upper assist forecast decile mean forecast 0.7068, mean actual 0.8783, Process-assist twin 0.6629; forecast-minus-twin bias +0.0440. Difference between official and Process-assist targets warrants investigation.

[Slice and pool sensitivity](d2_2024-25_gw1-38_components.csv), named `pool`/`position`/`price_tier`/`component`. Each lead requires fresh causal investigation and ledger eligibility review before any model attempt.

## Source synthesis

Native ledger and whole-player-gameweek Oracle checks establish evaluation consistency. Component shares locate historical error mass. Twin comparisons and pool/tail sensitivity narrow diagnostic questions under stated hindsight conditioning.

## Project interpretation

### Decision

Use development-selected slices as inputs to next scoring-rate investigation. Check Candidate Ledger eligibility and distinct causal mechanisms before designing any correction or complementary bundle. Development and historical qualification gates remain necessary for adoption.

### Risks and unknowns

Snapshot-unbacked archives and retrospective fixture membership limit prospective interpretation. Absolute-bias demotion thresholds depend on population; tail groups mix fixture counts and repeated players. Direct attribution of previously reported Solio gap requires separate admissible matched-provider evidence. Reducibility and transferable benefit of identified discrepancies remain open questions.

## Agent Prompt

Inputs `data/archive/2025-26/processed`, `data/archive/2024-25/processed`, seed `data/archive/2023-24/processed`, named Champion and native season rules. Run source/coverage checks, serial diagnostic per season, then `--report-only`. Refresh findings only from `d2_*_components.csv` `mse_share`/`mse_share_pool`/`demotion_label`, `d2_*_calibration.csv` mean/bias columns and `d2_*_quality.csv` checks/runtime/memory. Keep current-season outcomes sealed. Remove session caches and smoke outputs after validation. Stable note path `docs/research/champion-component-gap/d2-component-gap.md`.

## Reproduction

Run one season per process, sequentially. Runner limits native numerical thread pools to one.

```powershell
.venv/Scripts/python.exe docs/research/champion-component-gap/d2_runner.py --coverage-only --season 2025-26
.venv/Scripts/python.exe docs/research/champion-component-gap/d2_runner.py --coverage-only --season 2024-25
.venv/Scripts/python.exe docs/research/champion-component-gap/d2_runner.py --season 2025-26
.venv/Scripts/python.exe docs/research/champion-component-gap/d2_runner.py --season 2024-25
.venv/Scripts/python.exe docs/research/champion-component-gap/d2_runner.py --report-only
```

## Sources

- [Runner](d2_runner.py), [existing twin and attribution definitions](runner.py), [walkforward and exact Oracle parity](../../../backtesting/walkforward.py), [native rules](../../../backtesting/season_rules.py).
- [ADR 0072](../../adr/0072-dashboard-minutes-cascade-and-split-backtesting.md), [archive boundaries](../../testing/archive-testing.md), [Eval canon](../INDEX.md), [D2 question](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/265).
- Source archive performance SHA-256, season, seed, native rules and quality measures recorded per quality companion. All aggregates deterministic; timing and memory vary by device.
