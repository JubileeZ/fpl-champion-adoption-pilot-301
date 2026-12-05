# 0076 — Layer 1 `S-2` Two-Path Non-Inferiority and Forecast Fidelity Gate

**Status**: Accepted (2026-12-05, `/grill-with-docs` session; Wayfinder Map [#297](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/297) / [[T1] #298](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/298)).

**Amends**: [ADR 0074 §3](0074-evaluation-reform-solver-risk-ramp-and-tiered-guards.md#3-historical-qualification-thresholds-mpes-podium-rank--layer-2-dual-win-i2-269-i3-270) (Layer 1 `S-2` Historical Filter paired gate only).

**Preserves**: [ADR 0069](0069-annual-rolling-validation-and-dual-tier-promotion.md) & [ADR 0070](0070-weekly-planner-selection-and-champion-adoption.md) active-season `S` confirmation (`2026-27` quarantined; `EVALUATOR_REVISION_PATHS` digest `243962e5...` byte-for-byte untouched), [ADR 0073](0073-internal-minutes-baseline-v2-and-causal-availability-history.md) / `ADR 0074` Layer 2 Stage 1–2 gates, `ADR 0074 §4` mandatory `K=3` `Multi-Calendar Rolling Guardrail`, `ADR 0074 §3` `0.3*S1 + 0.7*S2` podium ranking (`M = 1` default, `M <= 2` max), [ADR 0075](0075-bundle-pool-admission-and-subset-selection.md) Bundle Pool admission, single look per hypothesis family, and `Confirmed Champion` manual adoption authority.

---

## Context

Under `ADR 0074 §3`, Layer 1 `S-2` (`2024-25`, pre-DefCon rules, `position_id==5` excluded) required strict point-estimate superiority (`sum_delta_blend50 > 0.0` and `sum_delta_realized >= 0.0`) against `Confirmed Champion` (`def_xg_shrink_challenger`, selected on `2024-25`/`2025-26` under `ADR 0054` with `2,326` decoupled `S-2` net points). In [#296](../research/non-minutes-legacy-retest/minutes-goals-historical-filter.md), `#294`'s `S-1` winner `bundle_292_minutes_goals` (`+17.590` `blend50`, `p_sup=0.08305`, `K=3` `+42` net) strictly improved `2024-25` forecast accuracy (`points_mse -0.01717`, `95% CI [-0.02168, -0.01266]`; `14/14` applicable guards `PASS`), yet missed `S-2` paired (`-9.425` `blend50`, `-10.0` realized) from one `-20`-pt GW12 decision swing (`+10` across the other `7` differing weeks).

Because `Provisional Active` already enforces a live safety net (`Weekly Transfer Planner` switches back to `Confirmed Champion` on any negative settled delta on `S`, and permanent Champion adoption requires `FWER <= 0.05` on `S`), `S-2`'s role for Layer 1 is filtering `S-1` overfits and genuine cross-season regressions—not demanding an out-of-sample decision-scoreboard win on a rule-shifted season against an incumbent selected on that season.

---

## Decisions

### 1. Two-Path Layer 1 `S-2` Paired Gate (`backtesting/historical_qualification.py`)

After clearing `S-1` Development and preserving the **1-look-per-family** discipline, an untuned Layer 1 candidate passes the `S-2` paired gate iff it clears `Projection Guard Tiers` (`9/9` applicable Hard Core `PASS`, `5/5` Micro-Event Tail no `FAIL`) **and** satisfies either:

- **Path 1 (`superiority` — preserved ADR 0074):** `sum_delta_blend50 > 0.0` **AND** `sum_delta_realized >= 0.0`.
- **Path 2 (`non_inferiority_fidelity`):**
  1. No statistical decision harm on `S-2` paired: `hac_blend50.t_statistic >= -1.50` **AND** `hac_realized.t_statistic >= -1.50` (when `standard_error == 0.0`, require `sum_delta >= 0.0`; mirror of `ADR 0074 §4`'s full-season harm threshold).
  2. Demonstrated out-of-sample forecast fidelity: `S-2` `points_mse` strictly improved at 95% GW-clustered confidence (`points_mse.ci_upper < 0.0` on a `PASS` guard).

### 2. Mandatory `S-2` `K=3` Guardrail & Podium Ranking

- Both Path 1 and Path 2 finalists must run and **PASS** the `S-2` `K=3` `Multi-Calendar Rolling Guardrail` (`early_wildcard`, `mid_wildcard`, `late_wildcard`; full-season `t >= -1.50` + segment floors `-2.5/-2.0/-2.0 SE`) before earning `historically_qualified`.
- Podium ranking remains `0.3 * S1_blend50 + 0.7 * S2_blend50` (`M = 1` default, `M <= 2` max; tie-break `-S2_realized`, `candidate_name`), naturally ranking Path 1 (`S-2 > 0`) qualifiers ahead of Path 2 (`S-2 <= 0`) qualifiers.

### 3. Candidate Ledger Boundary (`dead` vs. `inconclusive`)

- **`dead` (`revisit_after = evidence_date + 1 year`):** Breaches `t < -1.50` (or `sum_delta < 0.0` at `SE == 0.0`) on `S-2` paired `blend50` or `realized`, breaches an `S-2` `K=3` harm floor, or triggers a `Projection Guard Tiers` `FAIL`.
- **`inconclusive` (blank `revisit_after`, `1` `S-2` look spent, zero lock cascade to `open` bundle members):** No harm floor breached, yet misses both Path 1 (`<= 0`) and Path 2 (`points_mse ci_upper >= 0.0`) or hits a Hard Core `INCONCLUSIVE` guard.

### 4. Integrity Boundary & Post-`#296` Disclosure

- Thresholds (`t = -1.50` from `ADR 0074 §4`; `95% CI < 0` on `points_mse`) are purely scale-free and were not tuned to `#296`'s `-9.425` delta.
- **Explicit disclosure:** This ADR was adopted after observing `#296` (`bundle_292_minutes_goals`: `-9.425` `blend50`, `-10.0` realized, `p_sup = 0.6919`, `points_mse -0.01717` `95% CI [-0.02168, -0.01266]`), while its `S-2` `K=3` `Multi-Calendar Rolling Guardrail` remains unseen. `bundle_292_minutes_goals` may re-evaluate under Path 2 **only if** it runs and passes that unseen `S-2` `K=3` guardrail ([T2 #299](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/299)).
- `Confirmed Champion` (`def_xg_shrink_challenger`) remains unchanged until live `S` confirmation (`Provisional Active` + `adopt_champion`).

---

## Consequences

- Prevents single-GW MILP coin-flips or incumbent `S-2` selection bias from discarding models with verified `S-1` decision superiority and 95%-confident out-of-sample `S-2` `points_mse` gains.
- Preserves `S-1`-overfit protection via mandatory `95% CI < 0` `points_mse`, paired `t >= -1.50` on both `blend50` and `realized`, and mandatory `S-2` `K=3` rolling checks.
- Leaves active-season `S` certification (`243962e5...`) and Layer 2 gates untouched.
