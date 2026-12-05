# Future-start and goals Historical Filter (`S-2`)

- **Updated**: 2026-12-05T23:20:00+07:00
- **Data stamp**: Development pin from `5d77fb2e` (`#294`); `2024-25` (`S-2`) initial paired run `#296` + **ADR 0076** Path 2 & unseen `K=3` guardrail run `#299` (`2026-12-05`).
- **Season**: `2024-25` Historical Filter (`S-2`, seeded by `2023-24`, `position_id == 5` excluded). `2026-27` Active Validation remains strictly sealed.
- **Purpose**: Complete the single untuned `S-2` Historical Filter look for `#294`'s Development-qualified frozen bundle `bundle_292_minutes_goals` (`hdecay_070` + `ext_38_k08_d16`) against Confirmed Champion `def_xg_shrink_challenger` under [ADR 0074](../../adr/0074-evaluation-reform-solver-risk-ramp-and-tiered-guards.md), [ADR 0075](../../adr/0075-bundle-pool-admission-and-subset-selection.md), and [ADR 0076](../../adr/0076-s2-two-path-non-inferiority-and-forecast-fidelity-gate.md) (Issues [#296](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/296) & [#299](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/299)).

## Sources

- [Development selection pin](evidence/issue-294/development_selection.json) · [Issue #294 follow-up note](minutes-goals-development-followup.md) · [Frozen prototype source](evidence/issue-292/bundle_292_minutes_goals/prototypes.py)
- **Initial paired receipt (`#296`):** [paired_summary.json](evidence/issue-296/paired_summary.json) · [projection_guards.csv](evidence/issue-296/projection_guards.csv)
- **Complete ADR 0076 + `K=3` receipts (`#299`):** [attempt.json](evidence/issue-299/attempt.json) · [protocol.json](evidence/issue-299/protocol.json) · [champion_scores.csv](evidence/issue-299/champion_scores.csv) · [paired_scores.csv](evidence/issue-299/paired_scores.csv) · [prefix_parity.csv](evidence/issue-299/prefix_parity.csv) · [paired_summary.json](evidence/issue-299/paired_summary.json) · [guardrail_summary.json](evidence/issue-299/guardrail_summary.json) · [projection_guards.csv](evidence/issue-299/projection_guards.csv) · [guard_margins.json](evidence/issue-299/guard_margins.json) · `k3_{early,mid,late}_wildcard_{champion,candidate}_scores.csv`
- [Candidate Ledger](../candidate-ledger/candidate_ledger.csv) · [Runners](../candidate-ideation/run_s2_filter.py), [Prefix audit](../candidate-ideation/audit_historical_prefix.py), [Replay comparison](../candidate-ideation/compare_historical_replays.py)

## Agent Prompt

```text
Reproduce docs/research/non-minutes-legacy-retest/minutes-goals-historical-filter.md

From repository root with `PYTHONPATH=.:docs/research/candidate-ideation:docs/research/non-minutes-legacy-retest`:
1. `uv run python docs/research/candidate-ideation/run_s2_filter.py --pin docs/research/non-minutes-legacy-retest/evidence/issue-294/development_selection.json --arm champion --mode rolling`
2. In parallel:
   - `uv run python docs/research/candidate-ideation/run_s2_filter.py --pin docs/research/non-minutes-legacy-retest/evidence/issue-294/development_selection.json --arm champion --mode guardrail-k3`
   - `uv run python docs/research/candidate-ideation/run_s2_filter.py --pin docs/research/non-minutes-legacy-retest/evidence/issue-294/development_selection.json --arm candidate --mode paired --champion-dir <s2_champion_dir>` followed by `--mode guardrail-k3`
3. `uv run python docs/research/candidate-ideation/audit_historical_prefix.py --pin docs/research/non-minutes-legacy-retest/evidence/issue-294/development_selection.json --champion <s2_champion_dir> --candidate <s2_paired_dir> --prototype docs/research/non-minutes-legacy-retest/evidence/issue-292/bundle_292_minutes_goals/prototypes.py --reviewed-sha256 377a1cd096bd3f17b723d4b2c3f175d9d93b38cc644c3c4c409b4a1976747c69 --out docs/research/non-minutes-legacy-retest/evidence/issue-299/prefix_parity.csv`
4. `uv run python docs/research/candidate-ideation/compare_historical_replays.py --season 2024-25 --pin docs/research/non-minutes-legacy-retest/evidence/issue-294/development_selection.json --prefix-parity docs/research/non-minutes-legacy-retest/evidence/issue-299/prefix_parity.csv --champion <s2_champion_dir> --paired-candidate <s2_paired_dir> --guardrail-k3 <k3_calendars.json> --out docs/research/non-minutes-legacy-retest/evidence/issue-299`
5. Inspect `evidence/issue-299/paired_summary.json` (`s2_filter_gate`, `guardrail_passed`, `historical_filter_passed`), `evidence/issue-299/guardrail_summary.json` (`calendar_net_deltas`, `mean_season_delta`, `hac_result`), and `evidence/issue-299/projection_guards.csv` (`points_mse`). Remove `.tmp/agent/explore-candidate/pre-slate/s2_filter/bundle_292_minutes_goals` after verification.
```

## Method

**Method type**: Single-look untuned Historical Filter (`2024-25`) evaluation under **ADR 0074** & **ADR 0076** (`1-GW` Common-State Paired Decision Value, tiered projection guards, GW1 empirical prefix parity audit, and mandatory `K=3` Multi-Calendar Rolling Guardrail) against Confirmed Champion `def_xg_shrink_challenger`.

**Protocol & Pinning**:
- `development_selection.json` binds the frozen `bundle_292_minutes_goals` prototype (`source_sha256 = 377a1cd096bd3f17b723d4b2c3f175d9d93b38cc644c3c4c409b4a1976747c69`), `#292` Development summaries/margins/prefix receipts, and `#294` `K=3` guardrail proof (`decision.json` SHA-256 `56434c42...`).
- Certified HiGHS MILP settings: `threads=1`, `target_gap=0.0`, `time_limit_seconds=600.0`, `[35m, 65m]` Capped xMins Risk Ramp (`xmins_ramp_width=30.0`), `2023-24` filtered prior seed (`position_id != 5`), and `2024-25` admitted GW1 empirical mirror + pre-deadline snapshots (`38/38` origins).
- `#296` first established `S-2` paired & guard outcomes (skipping `K=3` under pre-ADR-0076 rules). After `ADR 0076` defined Path 2 (`non_inferiority_fidelity`), `#299` (`[T2]`) executed the unseen `2024-25` `K=3` `Multi-Calendar Rolling Guardrail` (`228` certified solves across `early_wildcard` GW5/24, `mid_wildcard` GW9/29, `late_wildcard` GW14/33) alongside exact paired + guard re-verification.

### Metric Definitions & Direction

| Metric | Symbol | Definition / Formula | Direction | Ideal / Benchmark | Description |
|---|---|---|---|---|---|
| **Paired Blended / Realized Delta** | `sum_delta_blend50`, `sum_delta_realized` | Summed 1-GW decision deltas on Champion common `pre_state`s | Higher $\uparrow$ | Path 1: `> 0.0` / `>= 0.0`; Path 2: `t >= -1.50` | Decision value & harm check (`ADR 0074`/`0076`) |
| **Paired HAC `t_statistic`** | `t_stat_blend50`, `t_stat_realized` | Kendall prewhitened HAC `t_statistic` on weekly 1-GW deltas | Higher $\uparrow$ | `>= -1.50` (`ADR 0076`) | Scale-free paired non-inferiority floor |
| **`points_mse` 95% Upper CI** | `points_mse.ci_upper` | GW-clustered 95% upper bound of Candidate minus Champion points MSE | Lower $\downarrow$ | `< 0.0` (`ADR 0076` Path 2) | Proves out-of-sample forecast accuracy gain |
| **Projection Guards** | `tiered_projection_guards_ok` | `9` applicable Hard Core (`PASS`) + `5` Micro-Event Tail (no `FAIL`); `defcon_points_mse` inapplicable on `2024-25` | `True` | `14/14 PASS` | Component MSE/MAE non-inferiority |
| **`K=3` Multi-Calendar Guardrail** | `guardrail_passed`, `mean_season_delta` | 3-calendar (`early/mid/late_wildcard`) averaged weekly Realized net deltas | Higher $\uparrow$ | `hac_t >= -1.50`, all 3 segments `PASS` | Protects multi-week rolling trajectories |

## Findings

### Evidence (`2024-25` `S-2`, Untuned, `#296` + `#299`)

- **Champion `S-2` baseline (`champion_scores.csv`):** `def_xg_shrink_challenger` scored **`2,326` net points** (`38/38` `OPTIMAL`), matching `[I1]` exactly.
- **Admitted GW1 prefix parity (`prefix_parity.csv`):** Both models passed `2024-25` GW1 parity (`3,660` rows, `maximum_absolute_component_diff = 0.0`, `solver_forecast_hash_match = True`, `settled_outcome_match = True`).
- **S-2 `1-GW` Common-State Paired Decision Value (`paired_summary.json`, ADR 0076 Path 2 — PASS):**
  - `qualification_path`: **`non_inferiority_fidelity`** (`s2_filter_gate_passed = True`, `harm_breached = False`)
  - `sum_delta_blend50`: **`-9.425`** (`t_stat_blend50 = -0.5054 >= -1.50` — **PASS**)
  - `sum_delta_realized`: **`-10.0`** (`t_stat_realized = -0.4133 >= -1.50` — **PASS**; single `-20` GW12 swing vs `+10` across the other `7` differing weeks)
  - `sum_delta_process`: **`-8.850`** (`12` nonzero blended GWs, `hac_p_sup_blend50 = 0.6919`; supporting `hgw_decayed_blend50 = +0.477`)
  - **Tiered Projection Guards (`projection_guards.csv`):** **`14/14` applicable `PASS`** (`defcon_points_mse` inapplicable). Overall `points_mse` improved **`-0.01717`** (**`95% CI [-0.02168, -0.01266]`**, `ci_upper < 0.0` — **PASS**), alongside `goals_points_mse` (`-0.00253`, `95% CI [-0.00379, -0.00126]`), `minutes_points_mse` (`-0.00309`), `clean_sheet_points_mse` (`-0.00136`), and `bonus_points_mse` (`-0.00124`).
- **Unseen `S-2` `K=3` Multi-Calendar Rolling Guardrail (`guardrail_summary.json` — PASS):**
  - `early_wildcard` (GW5/24): Pair `2,261` vs Champion `2,188` (**`+73.0`**)
  - `mid_wildcard` (GW9/29): Pair `2,342` vs Champion `2,279` (**`+63.0`**)
  - `late_wildcard` (GW14/33): Pair `2,290` vs Champion `2,296` (**`-6.0`**)
  - Three-calendar mean: **`+43.333` net points** (`+1.140` pts/GW, `se_season_hac = 60.286`), full-season HAC **`t = +0.7188`** (above `-1.50` cutoff); segment means `cold_start: 0.0` (threshold `-12.225`), `early_mid: +2.311` (threshold `-5.050`), `late: +0.456` (threshold `-4.487`) — **`guardrail_passed = True`**.

## Decision

- **Final `S-2` Historical Filter Verdict:** **`historical_filter_passed = True`** (`s2_filter_gate_passed = True` via **ADR 0076 Path 2**, `guardrail_passed = True`, `14/14` guards `PASS`, GW1 prefix `PASS`).
- **Scientific Verdict & Candidate Ledger Status:** **`historically_qualified`** (`1` `S-2` look spent, blank `revisit_after`). Standalone `open` pool members `hdecay_070` and `ext_38_k08_d16` remain independent (`Zero S-2 looks`; qualification applies strictly to the exact frozen bundle).
- **Next Step (`[T4]`):** `bundle_292_minutes_goals` is our **first `historically_qualified` finalist** eligible to seal (`M = 1` default) as `Provisional Active` on `2026-27` (`S`) alongside `[T3]` positive adoption pilot verification. `2026-27` Active Validation remains sealed here (`config/model_selection.json` unchanged).

## Risks and unknowns

- **Post-`#296` rule disclosure:** As disclosed in [ADR 0076](../../adr/0076-s2-two-path-non-inferiority-and-forecast-fidelity-gate.md), Path 2 was codified after `#296` observed the `-9.425` `blend50` / `-0.01717` `points_mse` paired result, while the `S-2` `K=3` rolling guardrail (`+43.333` mean) was genuinely unseen prior to `#299`.
- **Single-path vs multi-calendar sensitivity:** `bundle_292_minutes_goals` shows strong multi-calendar rolling gains (`S-1` `+42.0`, `S-2` `+43.333`) and clear `S-2` `points_mse` improvement (`-0.01717`), while remaining sensitive to single-GW transfer flips (`GW12: -20` on `S-2` GW4-WC pre-states); live `2026-27` Weekly Transfer Planner selection protects users automatically on any negative settled delta.
