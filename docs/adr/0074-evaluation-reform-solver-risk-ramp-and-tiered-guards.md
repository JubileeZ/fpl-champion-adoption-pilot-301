# Evaluation Reform, Capped xMins Risk Ramp & Tiered Projection Guards (ADR 0074)

**Status**: Accepted (2026-12-02, `/grill-with-docs` session under Wayfinder Map [#263](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/263) / [[G1] #267](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/267))

**Amends**: [ADR 0061](0061-strategic-variance-scenario-and-unconstrained-rename.md) & [ADR 0065](0065-strategic-arm-horizon-penalty-scaling-and-ft-schedule.md) (Strategic risk floor `65m` binary cliff → floor-anchored `[35m, 65m]` Capped xMins Risk Ramp + soft bench cover), [ADR 0066](0066-backtesting-and-promotion-foundation.md) §1 & §7 (historical `S-1`/`S-2` qualification estimand & re-baselined risk floor), [ADR 0069](0069-annual-rolling-validation-and-dual-tier-promotion.md) §1 (historical `S-1`/`S-2` qualification only; live `2026-27` `S` validation & `GW15`/`GW30`/`GW38` confirmation untouched), [ADR 0071](0071-certified-solver-budget-and-milp-qualification-calibration.md) §2–3 (historical qualification thresholds & `K=3` guardrail replacing single-path `S-1`/`S-2` Win-Both), and [ADR 0073](0073-internal-minutes-baseline-v2-and-causal-availability-history.md) §2 (Layer 2 Q1 Stage 1 proper scoring & Stage 2 unification).

**Preserves**: `ADR 0069` Annual Rolling Firewall (`2026-27` `S` strictly sealed), [ADR 0070](0070-weekly-planner-selection-and-champion-adoption.md) live confirmation certification (`EVALUATOR_REVISION_PATHS` digest `243962e5...`, `CHAMPION_ADOPTION_LIVE_ENABLED=false`), `replay_state.Outcome` strict `int` contract, and existing `candidate_ledger.csv` locks until `[G2]`/`[I3]`.

---

## Context

[[D1] #264](../research/eval-variance-decomposition/eval-variance-decomposition.md) (`2025-26` `S-1`, `38/38 OPTIMAL`, `threads=1`, `target_gap=0.0`) decomposed Track B's (`ADR 0073`) `-8` to `-89` `S-1` rolling MILP losses and benchmarked solver-decoupling designs:

1. **Single-path rolling MILP variance & GW4 Wildcard collapse:** Independent 38-GW rolling replay carries `SE_season_hac = 61.7–85.7` pts. On `bucket_b_cons`, `37` step-0 upward `65m` crossings (`35.27m -> 66.75m`) flipped GW2 decisions (`first_diverge_bp_gw = 2`), turning a `+3.0` common-state decision delta (`94.74%` transfer agreement, `10.76/11` XI overlap) into `-89` on the GW4-WC anchor while scoring `0` (`2135` vs `2135`), `-16`, and `-12` across 3 alternative chip calendars. `bucket_a_only` swung `83` pts across calendars (`-26` to `+57`) while masking `+25` `xMins` (`2232`) vs `-60` `xP` (`2147`).
2. **Floor-anchored ramp vs `[45m, 75m]` trap (Check 4 vs Check 4b):** Raising the zero-penalty knee to `75m` (`[45m, 75m]`, `penalty=10.0`, `bench_cover_min=12`) taxed `65m–74m` starters above the `-4` hit hurdle (`13.8–17.9` decayed pts at `65m`) and tightened `bench_cover_min=12`, finishing 7th of 7 on the 12-GW panel (`SP` `20 -> 36` hits, `2207 -> 2130`). Anchoring the zero-penalty knee at **`65.0m`** (`[35m, 65m]`, `xmins_ramp_width=30.0`) eliminates the `65m` cliff with `0.0` penalty for `m >= 65m`, cuts `SP` 38-GW hits (`20 -> 16`), slashes worst-case GW solver time (`227.5s -> 32.4s` on `bucket_ab`; `72.9s -> 39.8s` on `SP`), achieves exact `0.0` `k`-domination pruning parity, and stays within `-2.65` of `native_65` 3-arm 12-GW `blend50` (`749.26` vs `751.91`).
3. **`1-GW` vs `hgw_decayed` pairing & guard tiers:** Overlapping 6-GW fixed-plan rollouts introduce `MA(5)` autocorrelation (`14.1%–14.7%` Type I inflation under `PW(3)`) and Wildcard double-counting, whereas **`1-GW` Common-State Paired Decision Value** uses exact `replay_state.transition`, avoids `MA(5)` inflation (`10.98%` at `alpha=0.10`), cuts `SE_season` by **`83.1%–99.6%`** (`4.1–30.4` pts), and rejects `bucket_ab`. Meanwhile, `m1_gkp_solo`'s `saves_points_mse` rejection (`t=+3.67`, `-2.13m` GKP active MAE) proved `saves_points_mse` must stay in Hard Core guards while the 5 ultra-sparse micro-events belong in fail-only tail guards, and `ADR 0073` Stage 1's improper L1 `t0_xp_mae` rule would wrongly veto MSE-improving `bucket_a_only`.

---

## Decisions

### 1. Capped xMins Risk Ramp & Live/Replay Parity (`[I1]` `#268`)

- Replace the binary `65m` outfield starter-floor penalty and binary `65m` bench-cover step across **both** `backtesting/native_transfer_solver.py` and live `solver/solver.py` with the floor-anchored **`[35m, 65m]` Capped xMins Risk Ramp** via a single shared pure helper (`solver/xmins_risk.py`):
  - **Config parameters:** `starter_xmins_floor = 65.0`, `bench_cover_xmins = 65.0`, `bench_cover_min = 12`, `xmins_ramp_width = 30.0` (`0.0` = legacy binary step), `starter_xmins_penalty = 10.0`, `bench_cover_penalty = 1.5`.
  - **Outfield starter penalty (`position != GK`, `0.0` for `GK`):**
    $$r_{\text{start}}(m) = 10.0 \cdot \mathrm{clip}\!\left(\frac{65.0 - m}{30.0},\, 0.0,\, 1.0\right)$$
  - **Soft bench cover (all positions):**
    $$c_{\text{cover}}(m) = \mathrm{clip}\!\left(\frac{m - 35.0}{30.0},\, 0.0,\, 1.0\right), \quad \text{cover}_{w} + \sum_{p} c_{\text{cover}}(m_{p,w})\,\text{active}_{p,w} \ge 12.0$$
- **Exact `0%`-loss `k`-domination pruning (`_exact_k_domination_prune`, `_dominates_unowned`):** Dominate strictly on the **computed objective coefficients** `(outfield_penalty[p, w], bcover_contrib[p, w])` (never hardcoded `[35, 65]` bounds, so caller overrides preserve exact optimality): `market_a <= market_b`, `xp[a,w] >= xp[b,w]`, `outfield_penalty[a,w] <= outfield_penalty[b,w]` (when floor active and outfield), and `bcover_contrib[a,w] >= bcover_contrib[b,w]` (when bench cover active) across all horizon weeks. Add interior-ramp parity tests in `tests/test_solver_tightening.py`.
- **Cache, audit & runtime parity:** Register `xmins_ramp_width` in `DEFAULT_STRATEGIC_OPTIONS`, `_is_strategic_solver_options`, `SUPPORTED_DYNAMIC_OVERRIDES`, and `get_strategic_replay_options()` (automatically invalidating stale `compute_scenarios_digest` and pre-ADR 0074 replay caches). Report actual ramped `penalty` per starter and float `effective_cover` alongside `nailed_count` in `strategic_audit` (`solver/solver.py`, `solver/transfer_plan.py`). Perform a single deliberate `replay_solver_identity` / `core_closure_hash()` rotation in `[I1]` while `podium_sealed=false`.
- **Runtime fallback (`ramp_5band`):** Before `[I1]` sign-off, benchmark live `solver/solver.py` at `H=10` (`threads=1`, `target_gap=0.0`). If live `H=10` exceeds `120s` or certified `H=6` exceeds `600s`, switch to 5-band discretized `ramp_5band` (`[35m, 65m]` at `7.5m` steps).

### 2. Primary Historical Estimand: `1-GW` Common-State Paired Decision Value (`[I2]` `#269`)

- Replace single-path rolling MILP as the primary historical `S-1`/`S-2` development and qualification estimand with **`1-GW` Common-State Paired Decision Value**:
  - Solve Candidate and Confirmed Champion (`H=6`, `threads=1`, `target_gap=0.0`, `600s` cap under Decision 1's decoupled solver) from Champion's verified causal `pre_state` bank (`38` GWs on `S-1` Dev, frozen once under the decoupled solver on `S-2` Filter).
  - Execute exact `replay_state.transition` (`Outcome` strictly `int`). Score primary on **`50/50 Blended` (`blend50`)** (`0.5 * Realized + 0.5 * Process` via `backtesting/process_points.py`, using identical auto-subs/captain/hits) with **`Realized` as mandatory co-check**, triple-reporting `realized | process | blend50`.
  - Co-report fixed-denominator (`W_H = 4.1523`) `hgw_decayed` rollout (using the MILP's exact `k=1..5` lineups from `extract_native_solution`, truncated before any future `wildcard`) strictly as a supporting multi-week diagnostic.
  - Keep active `2026-27` (`S`) confirmation (`ADR 0069`/`0070`) unchanged on independent rolling **Realized** Net FPL Points.

### 3. Historical Qualification Thresholds, MPES, Podium Rank & Layer 2 Dual-Win (`[I2]` `#269`, `[I3]` `#270`)

- **Layer 1 Standalone Finalist (`S-1` + untuned `S-2`):**
  - **`S-1` Dev Gate:** `blend50 sum_delta >= +10.0` pts (Minimum Practical Effect Size, MPES) **AND** `>= 6` non-zero delta GWs **AND** `run_kendall_pw_hac_test` one-sided `p_sup <= 0.10` **AND** `realized sum_delta >= 0.0`.
  - **Single-Look `S-2` Discipline:** At most **1 variant per hypothesis family** (selected on `S-1` prior to `S-2` access) spends the single untuned `S-2` Filter look, passing iff `blend50 sum_delta > 0.0` **AND** `realized sum_delta >= 0.0`.
  - **Bundle Pool (`[G2]`):** Original routing admitted positive levers below MPES (`0.0 < blend50 sum_delta < +10.0`, `realized sum_delta >= 0.0`). [ADR 0075](0075-bundle-pool-admission-and-subset-selection.md) amends admission and subset selection.
  - **Podium Ranking (`M <= 2`, default `M = 1`):** Exact `Decimal` `0.3 * delta_s1_paired_blend50 + 0.7 * delta_s2_paired_blend50` (tie-break `-delta_s2_paired_realized`, `candidate_name`).
- **Layer 2 `Internal Minutes Baseline` Gate (amends `ADR 0073` §2):**
  - **Stage 1 (`xMins` & Proper Scoring):** Require `t=0` and `t=0..5` active `xMins` MAE improvement over `SP_Soft_Shield_M1`, `t0_brier` non-degradation, Hard Core `t0_xp_rmse` (`points_mse`) non-inferiority (`t0_xp_mae` diagnostic-only), and `t0_false_start_pct <= baseline + 0.25 pp` (`t05_false_start_pct <= baseline`).
  - **Stage 2 (Unified Decoupled MILP):** Require `blend50 sum_delta > 0.0` **AND** `realized sum_delta >= 0.0` on both `S-1` and untuned `S-2` under `1-GW` Common-State Paired Decision Value, plus Decision 4's `K=3` guardrail pass.

### 4. Data-Driven `Multi-Calendar Rolling Guardrail` (`[I2]` `#269`)

- Evaluate **finalists, bundles, and Layer 2 promotions** on `K=3` predeclared, rule-versioned non-GW4-WC rolling replays (`threads=1`, `target_gap=0.0`, `600s`) validated via `validate_chip_calendar`:
  - **`two_chip_sets=True` (`2025-26`, `2026-27`, 8 chips):** `early_wildcard` (GW5 WC1), `mid_wildcard` (GW9 WC1), `late_wildcard` (GW14 WC1).
  - **`two_chip_sets=False` (`2024-25`, 5 chips):** `WC1` at GW5 / GW9 / GW14, `WC2` at GW24 / GW29 / GW33, staggered `TC / BB / FH` across distinct valid deadlines.
- On the `K=3`-averaged weekly **Realized** net delta series $\bar{d}_t = \frac{1}{3}\sum_{k=1}^3 d_t^{(k)}$ (`t = 1..38`), compute `hac = run_kendall_pw_hac_test(d_bar)` (trivial pass if `SE_season == 0`), where $\sigma_{\text{eff}} = (38 \cdot \text{hac.standard\_error}) / \sqrt{38}$. Fail iff any of the following trigger on `S-1` or `S-2` (zero hardcoded point numbers):
  1. Full-season harm: `hac.t_statistic < -1.50`.
  2. `cold_start` (`GW1..4`, $n=4$): $\operatorname{mean}(\bar{d}_{1..4}) < -2.5 \cdot \sigma_{\text{eff}} / \sqrt{4}$.
  3. `early_mid` (`GW5..19`, $n=15$): $\operatorname{mean}(\bar{d}_{5..19}) < -2.0 \cdot \sigma_{\text{eff}} / \sqrt{15}$.
  4. `late` (`GW20..38`, $n=19$): $\operatorname{mean}(\bar{d}_{20..38}) < -2.0 \cdot \sigma_{\text{eff}} / \sqrt{19}$.

### 5. `Projection Guard Tiers` & Zero-Edit `EVALUATOR_REVISION_PATHS` Firewall (`[I2]` `#269`)

- **Hard Core Projection Guards (10 when `defensive_contributions=True`, 9 when `False`; must `PASS`, blocks on `FAIL` or `INCONCLUSIVE`):** `points_mse`, `minutes_mae`, `minutes_points_mse`, `goals_points_mse`, `assists_points_mse`, `clean_sheet_points_mse`, `conceded_points_mse`, `saves_points_mse`, `bonus_points_mse`, and `defcon_points_mse` (applicable dynamically iff `get_rules(season).defensive_contributions is True`, else `"inapplicable_season"`, never keyed on `S-2`).
- **Micro-Event Tail Guards (5; blocks ONLY on demonstrated `FAIL`, `INCONCLUSIVE` logged as diagnostic):** `yellow_cards_points_mse`, `red_cards_points_mse`, `penalties_saved_points_mse`, `penalties_missed_points_mse`, `own_goals_points_mse`.
- **Zero-Edit Firewall (`EVALUATOR_REVISION_PATHS`):** All new `[I2]` historical paired, `K=3` guardrail, and tiered-guard logic MUST live in new modules (`backtesting/paired_decision_eval.py`, `backtesting/historical_qualification.py`), leaving the 5 hashed `ADR 0070` files (`evaluation_protocol.py`, `evidence_statistics.py`, `projection_guards.py`, `promotion_evidence.py`, `sparse_certification.py`) **byte-for-byte untouched** so live certification (`243962e5...`) and Preflight Gate 8 stay intact.

---

## Consequences

- Historical `S-1`/`S-2` evaluation variance drops by **`83.1%–99.6%`** (`SE_season` `4.1–30.5` vs `61.7–85.7`) with zero `MA(5)` or GW38-weighting bias, while protecting `M <= 2` live `2026-27` slots from tiny-lever hijacks and repeated `S-2` peeking.
- Solver decoupling (`[35m, 65m]` ramp) eliminates the `65m` binary cliff without taxing `65m+` starters, improves solver runtime, and preserves `0%`-loss pruning parity.
- Unblocks `[I1]` (`#268`) and `[I2]` (`#269`), after which `[E1]` (`#271`) re-evaluates `InternalMinutesV2Config` and Layer 1 pure-history minutes under the reformed ruler.
