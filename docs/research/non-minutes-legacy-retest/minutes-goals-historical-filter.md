# Future-start and goals Historical Filter (`S-2`)

- **Updated**: 2026-12-05T20:50:00+07:00
- **Data stamp**: Development pin from `5d77fb2e`; `2024-25` (`S-2`) empirical mirror & archive run `2026-12-05`.
- **Season**: `2024-25` Historical Filter (`S-2`, seeded by `2023-24`, `position_id == 5` excluded). `2026-27` Active Validation remains strictly sealed.
- **Purpose**: Execute the single untuned `S-2` Historical Filter look for `#294`'s Development-qualified frozen bundle `bundle_292_minutes_goals` (`hdecay_070` + `ext_38_k08_d16`) against Confirmed Champion `def_xg_shrink_challenger` under [ADR 0074](../../adr/0074-evaluation-reform-solver-risk-ramp-and-tiered-guards.md) and [ADR 0075](../../adr/0075-bundle-pool-admission-and-subset-selection.md) (Issue [#296](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/296)).

## Sources

- [Development selection pin](evidence/issue-294/development_selection.json) · [Issue #294 follow-up note](minutes-goals-development-followup.md) · [Frozen prototype source](evidence/issue-292/bundle_292_minutes_goals/prototypes.py)
- [S-2 reservation attempt](evidence/issue-296/attempt.json) · [S-2 protocol digest](evidence/issue-296/protocol.json) · [S-2 Champion rolling scores](evidence/issue-296/champion_scores.csv) · [S-2 Candidate paired scores](evidence/issue-296/paired_scores.csv)
- [S-2 GW1 prefix parity](evidence/issue-296/prefix_parity.csv) · [S-2 paired summary](evidence/issue-296/paired_summary.json) · [S-2 projection guards](evidence/issue-296/projection_guards.csv) · [S-2 guard margins](evidence/issue-296/guard_margins.json)
- [Candidate Ledger](../candidate-ledger/candidate_ledger.csv) · [Runners](../candidate-ideation/run_s2_filter.py), [Prefix audit](../candidate-ideation/audit_historical_prefix.py), [Replay comparison](../candidate-ideation/compare_historical_replays.py)

## Agent Prompt

```text
Reproduce docs/research/non-minutes-legacy-retest/minutes-goals-historical-filter.md

From repository root with `PYTHONPATH=.;docs/research/candidate-ideation;docs/research/non-minutes-legacy-retest` (colon-separated on macOS/Linux):
1. `uv run python docs/research/candidate-ideation/run_s2_filter.py --pin docs/research/non-minutes-legacy-retest/evidence/issue-294/development_selection.json --arm champion --mode rolling`
2. `uv run python docs/research/candidate-ideation/run_s2_filter.py --pin docs/research/non-minutes-legacy-retest/evidence/issue-294/development_selection.json --arm candidate --mode paired --champion-dir <s2_champion_dir>`
3. `uv run python docs/research/candidate-ideation/audit_historical_prefix.py --pin docs/research/non-minutes-legacy-retest/evidence/issue-294/development_selection.json --champion <s2_champion_dir> --candidate <s2_paired_dir> --prototype docs/research/non-minutes-legacy-retest/evidence/issue-292/bundle_292_minutes_goals/prototypes.py --reviewed-sha256 377a1cd096bd3f17b723d4b2c3f175d9d93b38cc644c3c4c409b4a1976747c69 --out docs/research/non-minutes-legacy-retest/evidence/issue-296/prefix_parity.csv`
4. `uv run python docs/research/candidate-ideation/compare_historical_replays.py --season 2024-25 --pin docs/research/non-minutes-legacy-retest/evidence/issue-294/development_selection.json --prefix-parity docs/research/non-minutes-legacy-retest/evidence/issue-296/prefix_parity.csv --champion <s2_champion_dir> --paired-candidate <s2_paired_dir> --out docs/research/non-minutes-legacy-retest/evidence/issue-296`
5. Inspect `docs/research/non-minutes-legacy-retest/evidence/issue-296/paired_summary.json` (`sum_delta_blend50`, `sum_delta_realized`, `s2_filter_gate_passed`, `historical_filter_passed`) and `projection_guards.csv` (`status`, `estimate`). Delete `.tmp/agent/explore-candidate/pre-slate/s2_filter/bundle_292_minutes_goals` after verification.
```

## Method

**Method type**: Single-look untuned Historical Filter (`2024-25`) evaluation under ADR 0074 (`1-GW` Common-State Paired Decision Value, tiered projection guards, and GW1 empirical prefix parity audit) against Confirmed Champion `def_xg_shrink_challenger`.

**Protocol & Pinning**:
- `development_selection.json` binds the frozen `bundle_292_minutes_goals` prototype (`source_sha256 = 377a1cd096bd3f17b723d4b2c3f175d9d93b38cc644c3c4c409b4a1976747c69`), `#292` Development summaries/margins/prefix receipts, and `#294` `K=3` guardrail proof (`decision.json` SHA-256 `56434c42...`), using `run_s2_filter.py` cross-OS LF/CRLF closure verification while computing all `2024-25` replays under the current host's `core_closure_hash`.
- Certified HiGHS MILP settings: `threads=1`, `target_gap=0.0`, `time_limit_seconds=600.0`, `[35m, 65m]` Capped xMins Risk Ramp (`xmins_ramp_width=30.0`), `2023-24` filtered prior seed (`position_id != 5`), and `2024-25` admitted GW1 empirical mirror + pre-deadline snapshots (`38/38` origins).
- Because `s2_filter_gate_passed` returned `False`, the conditional `S-2` `K=3` multi-calendar rolling guardrail was skipped per ADR 0074 §3 (`historical_filter_passed` already `False`), matching `#292` precedent.

### Metric Definitions & Direction

| Metric | Symbol | Definition / Formula | Direction | Ideal / Benchmark | Description |
|---|---|---|---|---|---|
| **Paired Blended Delta** | `sum_delta_blend50` | $\sum_{t=1}^{38} 0.5\,(d_t^{\text{realized}} + d_t^{\text{process}})$ on Champion common `pre_state`s | Higher $\uparrow$ | `$> 0.0$` | Primary historical filter decision-value delta (`S-2`) |
| **Paired Realized Delta** | `sum_delta_realized` | $\sum_{t=1}^{38} (R_t^{\text{cand}} - R_t^{\text{champ}})$ net FPL points | Higher $\uparrow$ | `$\ge 0.0$` | Mandatory Realized co-check on identical pre-states |
| **Paired Process Delta** | `sum_delta_process` | $\sum_{t=1}^{38} (P_t^{\text{cand}} - P_t^{\text{champ}})$ process points | Higher $\uparrow$ | Reported | Supporting triple-report process component |
| **Superiority p-value** | `hac_p_sup_blend50` | One-sided `kendall_pw_hac_t` p-value on weekly `blend50` deltas | Lower $\downarrow$ | Context (`S-2` uses `$>0$`) | Quantifies statistical certainty on `S-2` |
| **Projection Guards** | `tiered_projection_guards_ok` | `9` applicable Hard Core guards (`PASS`) + `5` Micro-Event Tail guards (block on `FAIL`); `defcon_points_mse` `inapplicable_season` on `2024-25` | `True` | `14/14 PASS` | Component MSE/MAE non-inferiority (`points_mse` etc.) |

## Findings

### Evidence (`2024-25` `S-2`, Untuned)

- **Champion `S-2` baseline (`champion_scores.csv`):** `def_xg_shrink_challenger` scored **`2,326` net points** (`38/38` `OPTIMAL`), matching the `[I1]` ADR 0074 decoupled baseline exactly.
- **Admitted GW1 prefix parity (`prefix_parity.csv`):** Both `def_xg_shrink_challenger` and `bundle_292_minutes_goals` passed `2024-25` GW1 parity (`3,660` rows, `maximum_absolute_component_diff = 0.0`, `solver_forecast_hash_match = True`, `settled_outcome_match = True`).
- **S-2 `1-GW` Common-State Paired Decision Value (`paired_summary.json`):**
  - `sum_delta_blend50`: **`-9.425`** (threshold `$> 0.0$` — **FAIL**)
  - `sum_delta_realized`: **`-10.0`** (threshold `$\ge 0.0$` — **FAIL**)
  - `sum_delta_process`: **`-8.850`**
  - `nonzero_delta_gws_blend50`: **`12`** (`8` nonzero realized GWs; `hac_p_sup_blend50 = 0.6919`)
  - Supporting `hgw_decayed`: **`+0.477`** `blend50` (`+5.296` process / `-4.341` realized)
- **Per-GW realized delta concentration (`champion_scores.csv` vs `paired_scores.csv`):** Across the `8` GWs where decisions differed on realized points (`GW4: +2`, `GW5: -6`, `GW12: -20`, `GW13: +2`, `GW16: -3`, `GW19: +10`, `GW29: +12`, `GW31: -7`), a single `-20`-pt swing at `GW12` (`27` vs `47`) accounted for more than the entire `-10` season net loss (`+10` across the other `7` GWs).
- **Tiered Projection Guards (`projection_guards.csv`):** **`14/14` applicable guards `PASS`** (`9/9` Hard Core `PASS`, `5/5` Micro-Event Tail `PASS`, `defcon_points_mse` inapplicable on `2024-25`). Overall `points_mse` improved by **`-0.01717`** (`95% CI [-0.02168, -0.01266]`) and `goals_points_mse` improved by **`-0.00253`** (`95% CI [-0.00379, -0.00126]`), alongside improvements in `minutes_points_mse` (`-0.00309`), `clean_sheet_points_mse` (`-0.00136`), and `bonus_points_mse` (`-0.00124`).

## Decision

- **Historical Filter (`S-2`) Verdict:** **`s2_filter_gate_passed = False`**, **`historical_filter_passed = False`**. `K=3` multi-calendar rolling guardrail skipped.
- **Scientific Verdict & Candidate Ledger Status:** **`inconclusive`** (zero projection guard failures; `p_sup = 0.6919` spans zero without breaching a calibrated harm floor). Recorded on the `bundle_292_minutes_goals` ledger row with **`1` `S-2` look spent** and blank `revisit_after` (no Dead lock, no cascade to `open` pool members `hdecay_070` or `ext_38_k08_d16`).
- **Production & Slate Impact:** Confirmed Champion remains `def_xg_shrink_challenger`, qualified finalists remain `0`, and `2026-27` Active Validation stays sealed.

## Risks and unknowns

- **`S-1` vs `S-2` discrepancy:** `bundle_292_minutes_goals` improved `points_mse` (`-0.01717`) and `goals_points_mse` (`-0.00253`) in `2024-25`, yet lost `-10` realized points (`-9.425` blended) largely from a single `-20` swing in `GW12` against `def_xg_shrink_challenger`'s `2,326`-pt `S-2` baseline (promoted under ADR 0054 on `2024-25`/`2025-26` before ADR 0074).
- **Untested `S-2` `K=3` trajectory:** Because the paired gate failed, `K=3` multi-calendar rolling behavior on `2024-25` was not measured.
