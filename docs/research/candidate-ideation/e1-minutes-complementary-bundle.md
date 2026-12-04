# E2 First Complementary Bundle: E1 Layer 1 Pure-History Minutes

**Updated**: 2026-12-04T12:15:00+07:00  
**Data stamp**: 2025-26 GW1–38 (`S-1` Development, seed `2024-25`)  
**Season**: `2025-26` (`S-1` Dev); `2024-25` (`S-2`) zero looks spent; `2026-27` (`S`) sealed  
**Status**: Active  
**Purpose**: Evaluate the first `ADR 0074` / `[G2] #266` Complementary Bundle composing the three eligible `[E1]` Layer 1 pure-history minutes levers (`hdecay_070`, `xmins_robust_med`, `m1_gkp_soft_w50`) strictly outside `models/` via certified `S-1` `1-GW` Common-State Paired Decision Value, `S-1`-only leave-one-out (`LOO`) ablation, and `10/5` Tiered Projection Guards.  
**Scope**: Included: `e1_bundle_all3` and its three `S-1` `LOO` subsets (`e1_bundle_no_gkp`, `e1_bundle_no_xmins`, `e1_bundle_no_hdecay`) evaluated on `2025-26` (`S-1`) against `def_xg_shrink_challenger` under the `[35m, 65m]` Capped xMins Risk Ramp (`600s`, `gap=0.0`, `threads=1`). Excluded: `2024-25` (`S-2`) filter spending (no `S-1` Dev Gate winner), `2026-27` (`S`) active validation, `models/` edits, and `config/model_selection.json` edits.  
**Related**: [E2 Ticket #287](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/287) · [Map #263](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/263) · [E1 Ticket #271](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/271) · [E1 Layer 1 Screen](e1-layer1-minutes-screen.md) · [#283 Scoring-Rate Screens](../champion-component-gap/scoring-rate-screens-283.md) · [ADR 0074](../../adr/0074-evaluation-reform-solver-risk-ramp-and-tiered-guards.md) · [Candidate Ledger](../candidate-ledger/candidate-ledger.md)  
**Artifact**: [Bundle Prototypes](prototypes/e1_minutes_bundle/prototypes.py) · [S-1 Paired Summary](prototypes/e1_minutes_bundle/s1/paired_summary.json) `sum_delta_blend50` / `s1_dev_gate_status` · [S-1 LOO Ablation](prototypes/e1_minutes_bundle/s1/loo_ablation.csv) `marginal_blend50` / `strictly_positive_loo` · [S-1 Projection Guards](prototypes/e1_minutes_bundle/s1/projection_guards.csv) `status` · [S-1 Guard Margins](prototypes/e1_minutes_bundle/s1/guard_margins.json) · [Unit Tests](../../../tests/test_e1_minutes_bundle.py)

## Sources

- **Repository data**: `data/archive/2025-26/processed/` (`S-1` outcomes), `data/archive/2024-25/processed/` (`2024-25` seed), `config/dev_mirror_2025_26_manifest.json` (`GW1–7` admitted empirical mirrors), and `docs/research/candidate-ideation/s1_historical_fixture_sources.csv` — accessed 2026-12-04.
- **Prior development evidence**: [E1 S-1 Paired Summary](prototypes/e1_layer1_minutes/s1/paired_summary.json) (`hdecay_070`, `xmins_robust_med`, `m1_gkp_soft_w50` solo baselines) and [ADR 0074](../../adr/0074-evaluation-reform-solver-risk-ramp-and-tiered-guards.md).

**Source boundary**: All outcomes derive from local deterministic `S-1` (`2025-26`) archive/mirror replay under `ADR 0074`. `2024-25` (`S-2`) was untouched and `2026-27` (`S`) remained strictly sealed.

## Agent Prompt

```text
Full redo docs/research/candidate-ideation/e1-minutes-complementary-bundle.md

1. Audit prototypes: uv run python .agents/skills/explore-candidate/smoke.py docs/research/candidate-ideation/prototypes/e1_minutes_bundle/prototypes.py --audit_only
2. Run unit tests: uv run pytest tests/test_e1_minutes_bundle.py -q
3. Run certified S-1 Champion bank & paired variants sequentially via PYTHONPATH=docs/research/candidate-ideation:. uv run python docs/research/candidate-ideation/run_s1_replay.py (--mode rolling, then --mode paired for e1_bundle_all3, e1_bundle_no_gkp, e1_bundle_no_xmins, e1_bundle_no_hdecay) and compare via compare_historical_replays.py --season 2025-26 --out docs/research/candidate-ideation/prototypes/e1_minutes_bundle/s1
4. Recompute docs/research/candidate-ideation/prototypes/e1_minutes_bundle/s1/loo_ablation.csv and verify s1/paired_summary.json and s1/projection_guards.csv.
5. Delete .tmp/agent/e1-minutes-bundle before finishing.
```

## Method

**Method type**: Empirical `ADR 0074` `1-GW` Common-State Paired Decision Value evaluation and `S-1`-only leave-one-out (`LOO`) ablation.

**Inputs**:
- `Confirmed Champion` (`def_xg_shrink_challenger`, certified decoupled `S-1` rolling baseline `2,153` net pts, `38/38 OPTIMAL`).
- Four composable pure-history bundle variants in [prototypes.py](prototypes/e1_minutes_bundle/prototypes.py) (`AUDIT PASS`, `SHA-256 538981c947ff4030599a2d6d64a4f025c1279aca0b855500216581ce682622ca`, zero reads of `status`, `chance_of_playing*`, or `news`):
  1. **`e1_bundle_all3`**: `hdecay_070` (`decay=0.70`) + `xmins_robust_med` + `m1_gkp_soft_w50` (`weight=0.50`).
  2. **`e1_bundle_no_gkp`**: `hdecay_070` + `xmins_robust_med`.
  3. **`e1_bundle_no_xmins`**: `hdecay_070` + `m1_gkp_soft_w50`.
  4. **`e1_bundle_no_hdecay`**: `xmins_robust_med` + `m1_gkp_soft_w50`.
- Single-lever `S-1` paired baselines from [E1 S-1 Paired Summary](prototypes/e1_layer1_minutes/s1/paired_summary.json): `hdecay_070` (`+7.835` `blend50` / `+4.0` realized), `xmins_robust_med` (`+3.550` / `+7.0`), and `m1_gkp_soft_w50` (`+0.020` / `+1.0`).

**Procedure**:
1. Audit prototype causality/schema (`smoke.py --audit_only`) and verify single-flag equivalence, cross-lever composition, and `Oracle Participation State` parity via `tests/test_e1_minutes_bundle.py`.
2. Execute certified `S-1` (`2025-26`, `600s`, `gap=0.0`, `threads=1`) Champion rolling bank (`2,153` net pts) and sequential `1-GW` paired evaluations for all four variants from Champion's identical causal `pre_state` bank.
3. Score `1-GW` `blend50`/`realized`/`process`, `hgw_decayed` diagnostics, and `10 Hard Core / 5 Micro-Event Tail` Projection Guards via `compare_historical_replays.py`, then compute `S-1`-only `LOO` marginal contributions in [loo_ablation.csv](prototypes/e1_minutes_bundle/s1/loo_ablation.csv).

**Definitions and assumptions**:
- `S-1` Dev gate (`ADR 0074 §3`): `finalist_eligible` requires `sum_delta_blend50 >= +10.0`, `nonzero_delta_gws_blend50 >= 6`, `hac_p_sup_blend50 <= 0.10`, `sum_delta_realized >= 0.0`, and `tiered_projection_guards_ok == True`.
- `S-1` `LOO` rule (`[G2] #266` / `Candidate Ledger`): every retained member in a bundle must show strictly positive marginal `sum_delta_blend50` (`blend50(with) - blend50(without) > 0`).
- Row isolation: bundle failure stays on the bundle's own `candidate_ledger.csv` row and never cascades `dead` locks to its `open` members.

### Metric Definitions & Direction

| Metric | Symbol / Column | Definition / Formula | Direction | Ideal / Benchmark | Description |
| --- | --- | --- | --- | --- | --- |
| **1-GW Paired 50/50 Blended Delta** | `sum_delta_blend50` (`s1/paired_summary.json`) | $\sum_{w=1}^{38} \bigl(0.5\,\Delta\text{Realized}_w + 0.5\,\Delta\text{Process}_w\bigr)$ on identical Champion pre-states | Higher $\uparrow$ | `>= +10.0` (`finalist_eligible`) | Primary historical decision estimand (`ADR 0074`) |
| **1-GW Paired Realized Delta** | `sum_delta_realized` (`s1/paired_summary.json`) | $\sum_{w=1}^{38} \bigl(\text{RealizedNet}_{w,\text{cand}} - \text{RealizedNet}_{w,\text{champ}}\bigr)$ on identical pre-states | Higher $\uparrow$ | `>= 0.0` co-check | Mandatory realized-points non-inferiority co-check |
| **LOO Marginal Contribution** | `marginal_blend50` (`s1/loo_ablation.csv`) | `bundle_blend50 - without_blend50` on `S-1` | Higher $\uparrow$ | `> 0.0` for every member | Confirms non-redundant positive bundle contribution |
| **Fixed-Horizon Decayed Delta** | `sum_delta_hgw_decayed_blend50` (`s1/paired_summary.json`) | $\sum_{w} \sum_{h=0}^{H-1} \gamma^h \Delta\text{Blend50}_{w,h}$ ($W_H = 4.1523$) | Higher $\uparrow$ | Diagnostic (`> 0`) | Multi-week rollout diagnostic (`ADR 0074 §2`) |
| **Superiority p-value** | `hac_p_sup_blend50` (`s1/paired_summary.json`) | One-sided `run_kendall_pw_hac_test` p-value on weekly `1-GW` `blend50` deltas | Lower $\downarrow$ | `<= 0.10` | Weekly consistency test against `<= 0` |
| **Tiered Projection Guards** | `tiered_projection_guards_ok` (`s1/paired_summary.json`) | `10` Hard Core `PASS` and `0` Micro-Event Tail `FAIL` (`ADR 0074 §5`) | Boolean (`True`) | `True` (`15/15` PASS) | Component-level MSE/MAE non-inferiority |

**Validation boundary**: Results establish `S-1` (`2025-26`) development behavior only. Untuned `S-2` (`2024-25`) was not queried because no bundle cleared either the `S-1` Dev Gate or `S-1` `LOO` checks.

## Project interpretation

### Decision rules

- Spend a single frozen `S-2` Historical Filter look **only** if a `LOO`-clean bundle clears `S-1` `finalist_eligible` and passes `S-1` `K=3` rolling guardrail.
- If no combination clears both `S-1` Dev Gate and `LOO`, spend zero `S-2` looks, record the bundle as `inconclusive` (blank `revisit_after`), and leave the three `open` pool members unlocked.

### Practical implications

- Pure-history minutes levers that look additive in isolation (`+7.835 + 3.550 + 0.020 = +11.405` naive sum) exhibit destructive interference under the `1-GW` decoupled solver: adding `xmins_robust_med` flips both `hdecay_070` (`+7.835 -> -7.150`) and `m1_gkp_soft_w50` (`+0.020 -> -2.520`) negative via `GW4` (`-4` / `-10` realized) and late-season transfer shifts (`GW31`/`GW34`/`GW35`).
- Adding `m1_gkp_soft_w50` onto `hdecay_070` (`e1_bundle_no_xmins`) produces zero marginal `1-GW` `blend50` gain (`+7.835` vs `+7.835`, `0.000` marginal), even though `hgw_decayed_blend50` rises from `+17.885` to `+20.095`.
- Because both `#283` scoring-rate screens did not advance and E1's pure-history minutes pool cannot assemble an `S-1` `finalist_eligible` bundle, advancing a `historically_qualified` finalist requires new non-minutes candidate ideation outside already-exhausted forms.

## Findings

### Evidence

1. **Certified `S-1` `1-GW` Common-State Paired & Tiered Guards ([paired_summary.json](prototypes/e1_minutes_bundle/s1/paired_summary.json), [projection_guards.csv](prototypes/e1_minutes_bundle/s1/projection_guards.csv)):**
   - **`e1_bundle_all3` (`reject`):** `sum_delta_blend50 = -5.375`, `sum_delta_realized = -1.0`, `sum_delta_process = -9.750`, `sum_delta_hgw_decayed_blend50 = +17.429` (`realized +21.867`, `process +12.990`), `nonzero_gws = 8`, `p_sup = 0.6480`, `15/15` guards `PASS`.
   - **`e1_bundle_no_gkp` (`reject`):** `sum_delta_blend50 = -7.150`, `sum_delta_realized = -4.0`, `sum_delta_process = -10.300`, `sum_delta_hgw_decayed_blend50 = +17.354` (`realized +21.999`, `process +12.709`), `nonzero_gws = 9`, `p_sup = 0.6805`, `15/15` guards `PASS`.
   - **`e1_bundle_no_xmins` (`bundle_pool_eligible`):** `sum_delta_blend50 = +7.835`, `sum_delta_realized = +4.0`, `sum_delta_process = +11.670`, `sum_delta_hgw_decayed_blend50 = +20.095` (`realized +23.434`, `process +16.755`), `nonzero_gws = 3`, `p_sup = 0.1661`, `15/15` guards `PASS`.
   - **`e1_bundle_no_hdecay` (`reject`):** `sum_delta_blend50 = -2.520`, `sum_delta_realized = +2.0`, `sum_delta_process = -7.040`, `sum_delta_hgw_decayed_blend50 = +8.405` (`realized +9.807`, `process +7.003`), `nonzero_gws = 4`, `p_sup = 0.5723`, `15/15` guards `PASS`.
2. **`S-1` Leave-One-Out Ablation ([loo_ablation.csv](prototypes/e1_minutes_bundle/s1/loo_ablation.csv)):**
   - **`e1_bundle_all3` fails LOO:** dropping `m1_gkp_soft_w50` loses `+1.775` (`-5.375` vs `-7.150`), **but dropping `xmins_robust_med` improves `blend50` by `+13.210` (`-5.375` vs `+7.835`) and dropping `hdecay_070` improves `blend50` by `+2.855` (`-5.375` vs `-2.520`)**.
   - **2-lever subsets fail LOO:** `e1_bundle_no_gkp` (`-7.150`) trails both `hdecay_070` (`+7.835`, marginal `-14.985`) and `xmins_robust_med` (`+3.550`, marginal `-10.700`); `e1_bundle_no_hdecay` (`-2.520`) trails both `xmins_robust_med` (`+3.550`, marginal `-6.070`) and `m1_gkp_soft_w50` (`+0.020`, marginal `-2.540`); `e1_bundle_no_xmins` (`+7.835`) ties `hdecay_070` solo (`+7.835`, marginal `0.000` for `m1_gkp_soft_w50`).

### Alternatives

- Keeping `e1_bundle_no_xmins` (`hdecay_070 + m1_gkp_soft_w50`) as a standalone bundle fails both the `S-1` Dev Gate (`+7.835 < +10.0`, `3 < 6` nonzero GWs, `p_sup = 0.1661 > 0.10`) and strict `LOO` (`0.000` marginal `1-GW` `blend50` over `hdecay_070`), though `hdecay_070` (`+7.835`) remains eligible in the `S-1` Bundle Pool for pairing with a distinct non-minutes scoring lever.

## Decision

**Verdict**: **Do Not Advance** the E1 pure-history minutes Complementary Bundle (`inconclusive` isolated row in `candidate_ledger.csv`, blank `revisit_after`, zero `S-2` looks spent, zero `dead` cascade to the three `open` pool members, `models/` and `config/model_selection.json` untouched).

**Recommended action**:
- Record the bundle row (`e1_bundle_all3, e1_bundle_no_gkp, e1_bundle_no_xmins, e1_bundle_no_hdecay`) as `inconclusive` in `candidate_ledger.csv` while keeping `hdecay_070`, `xmins_robust_med`, and `m1_gkp_soft_w50` `open` individually.
- Close Map `#263` (`[E2] #287` completes the evaluation reform and initial Layer 1/Layer 2/`#283` re-evaluations) and begin fresh non-minutes candidate ideation (targeting `hdecay_070` pairing or standalone scoring/bonus/defence mechanisms outside active `dead` locks).

**Trigger / kill switch**:
- Revisit bundling with `hdecay_070` (`+7.835` `blend50`, `3` GWs) or `xmins_robust_med` (`+3.550`, `3` GWs) only when a distinct non-minutes mechanism clears `S-1` Bundle Pool admission with non-overlapping active GWs and positive `LOO` marginal contribution.

## Risks and unknowns

- All three E1 levers remain `1-GW`-sparse (`1–3` nonzero GWs individually), so `1-GW` paired variance is sensitive to single-GW tie-breaks (`GW4` `-10` / `GW35` `-9`) even when multi-week `hgw_decayed_blend50` is positive (`+17.429` on `all3`, `+20.095` on `no_xmins`).
- `Confirmed Champion` (`def_xg_shrink_challenger`) remains unchanged with `0` `historically_qualified` finalists until a new Candidate clears `ADR 0074` (`S-1` Dev + untuned `S-2` Filter).

## Refresh checklist

- [x] `Updated` uses ISO 8601 timestamp with timezone.
- [x] `Data stamp` identifies current evidence cutoff.
- [x] `Season` and scope remain accurate.
- [x] Source URLs, publication dates, and access dates checked.
- [x] Source synthesis and Project interpretation remain separate.
- [x] Unvalidated claims labeled.
- [x] Agent Prompt remains runnable and points to stable slug.
- [x] Scratch files removed from `.tmp/agent/`.
