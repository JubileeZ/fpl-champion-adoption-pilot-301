# E1 Layer 1 Pure-History Minutes Screen

**Updated**: 2026-12-04T01:00:00+07:00  
**Data stamp**: 2025-26 GW1–38 (`S-1` Development, seed `2024-25`)  
**Season**: `2025-26` (`S-1` Dev); `2024-25` (`S-2`) unspent; `2026-27` (`S`) sealed  
**Status**: Active  
**Purpose**: Evaluate four bounded pure-history Layer 1 minutes lever families (zero FPL availability `status`/`chance`/`news` reads, strictly outside `models/`) under `ADR 0074` (`1-GW` Common-State Paired Decision Value, `10/5` Tiered Projection Guards, and `[35m, 65m]` Capped xMins Risk Ramp).  
**Scope**: Included: `commands.evaluate_minutes --horizon 6` baseline on `S-1`, 8-variant Stage 1 multi-horizon + `Oracle Participation State` parity screen, and 4-family certified `S-1` `1-GW` paired MILP evaluation (`#271` E1 Part 2). Excluded: `2024-25` (`S-2`) filter spending (no standalone `finalist_eligible` winner), `2026-27` (`S`) active validation, and `models/` edits.  
**Related**: [E1 Ticket #271](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/271) · [ADR 0074](../../adr/0074-evaluation-reform-solver-risk-ramp-and-tiered-guards.md) · [ADR 0073](../../adr/0073-internal-minutes-baseline-v2-and-causal-availability-history.md) · [M1 GKP Solo Qualification](m1-gkp-solo-qualification.md) · [Candidate Ledger](../candidate-ledger/candidate-ledger.md)  
**Artifact**: [Stage 1 Summary](prototypes/e1_layer1_minutes/s1_layer1_minutes_stage1.csv) `t0_active_mae` / `t0_tier1_passed` · [Horizon Decay](prototypes/e1_layer1_minutes/s1_layer1_minutes_horizon.csv) `active_mae` / `brier_score` · [Champion Horizon Baseline](prototypes/e1_layer1_minutes/s1_champion_horizon_minutes.json) · [Oracle Parity](prototypes/e1_layer1_minutes/s1_oracle_parity_check.json) `all_exact_equal` · [S-1 Paired Summary](prototypes/e1_layer1_minutes/s1/paired_summary.json) `sum_delta_blend50` / `s1_dev_gate_status` · [S-1 Projection Guards](prototypes/e1_layer1_minutes/s1/projection_guards.csv) `status` · [S-1 Guard Margins](prototypes/e1_layer1_minutes/s1/guard_margins.json) · [Prototypes](prototypes/e1_layer1_minutes/prototypes.py) · [Stage 1 Runner](prototypes/e1_layer1_minutes/run_layer1_minutes_screen.py)

## Sources

- **Repository data**: `data/archive/2025-26/processed/` (`S-1` outcomes), `data/archive/2024-25/processed/` (`2024-25` seed), `config/dev_mirror_2025_26_manifest.json` (`GW1–7` admitted empirical mirrors), and `docs/research/candidate-ideation/s1_historical_fixture_sources.csv` — accessed 2026-12-03.
- **Specifications**: [E1 #271](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/271), [ADR 0074](../../adr/0074-evaluation-reform-solver-risk-ramp-and-tiered-guards.md), [ADR 0073 §2 Q4](../../adr/0073-internal-minutes-baseline-v2-and-causal-availability-history.md), and [Eval canon](../INDEX.md#eval-canon-session-durable).

**Source boundary**: All outcomes derive from local deterministic archive/mirror replay execution under `ADR 0074` on `S-1` (`2025-26`). `2026-27` (`S`) remained strictly sealed.

## Agent Prompt

```text
Full redo docs/research/candidate-ideation/e1-layer1-minutes-screen.md

1. Audit prototypes: uv run python .agents/skills/explore-candidate/smoke.py docs/research/candidate-ideation/prototypes/e1_layer1_minutes/prototypes.py --audit_only
2. Run Champion horizon baseline: uv run python -m commands.evaluate_minutes --model def_xg_shrink_challenger --champion def_xg_shrink_challenger --data-dir data/archive/2025-26/processed --horizon 6 --output-json docs/research/candidate-ideation/prototypes/e1_layer1_minutes/s1_champion_horizon_minutes.json
3. Run Stage 1 screen: uv run python docs/research/candidate-ideation/prototypes/e1_layer1_minutes/run_layer1_minutes_screen.py
4. Run certified S-1 Champion bank & paired variants via PYTHONPATH=. uv run python docs/research/candidate-ideation/run_s1_replay.py (--mode rolling, then --mode paired for xmins_robust_med, tsw_prior_s025, hdecay_070, m1_gkp_soft_w50) and compare via compare_historical_replays.py --season 2025-26 --out docs/research/candidate-ideation/prototypes/e1_layer1_minutes/s1
5. Verify s1_layer1_minutes_stage1.csv t0_active_mae, s1/paired_summary.json sum_delta_blend50 / sum_delta_realized / s1_dev_gate_status, and s1/projection_guards.csv status.
6. Delete .tmp/agent/e1-layer1-minutes scratch directories before finishing.
```

## Method

**Method type**: Empirical backtest and `ADR 0074` `1-GW` Common-State Paired Decision Value evaluation.

**Inputs**:
- `Confirmed Champion` (`def_xg_shrink_challenger`, certified decoupled `S-1` rolling baseline `2,153` net pts, `38/38 OPTIMAL`).
- Eight pure-history Layer 1 prototypes in [prototypes.py](prototypes/e1_layer1_minutes/prototypes.py) (`AUDIT PASS`, `SHA-256 6b3f866dfff51ca963e41865fbd88477629bd9dc1d39ec138e7f2edbc354d400`), strictly outside `models/` with zero reads of `status`, `chance_of_playing*`, or `news`:
  1. **`xmins_outlier_robust` (`xmins_robust_med`, `xmins_robust_mean`)**: For players with `>= 3` prior current-season starts (`< target_gw`) and `>= 2` normal starts (`>= 45m`), exclude `< 45m` early exits from `xmins_if_start` (shrunk with `K=1.0` toward `80.0m`) and update `p_60_if_start` consistently.
  2. **`tsw_prior_dilution` (`tsw_prior_s025`, `tsw_prior_s000`)**: For players with `>= 3` consecutive current-season trailing starts (`< target_gw`), reduce `Trailing Start Window` `state_prior_strength` from `1.0` to `0.25` / `0.00` analytically on `(p_dnp, p_start, p_sub_in)` using `features.p_*_prior`.
  3. **`horizon_decay_audit` (`hdecay_070`, `hdecay_085`)**: Replace `LearnedStartChallengerModel` `_HORIZON_START_DECAY = 0.5` with `0.70` / `0.85` in `target_start_probabilities` (`t=0` unchanged; `h >= 1` retains learned start probabilities longer).
  4. **`m1_gkp_soft_damped` (`m1_gkp_soft_w50`, `m1_gkp_soft_w35`)**: Revisit reclassified `m1_gkp_solo` (`[G2] #266`) by zeroing `#3+` noise keepers, falling back to native Champion minutes on 1-game unflagged `#1` absences, and blending `#1`/`#2` M1 targets (`89m`/`1m`) smoothly with native Champion GKP minutes (`w = 0.50` / `0.35`) via `scale_states_to_target`.

**Procedure**:
1. Baseline `def_xg_shrink_challenger` `S-1` `horizon=6` diagnostics via `commands.evaluate_minutes`.
2. Stage 1 `GW1–38` `horizon=6` minutes evaluation and `GW1–5` `Oracle Participation State` parity check via [run_layer1_minutes_screen.py](prototypes/e1_layer1_minutes/run_layer1_minutes_screen.py).
3. Advance 1 representative per family (`xmins_robust_med`, `tsw_prior_s025`, `hdecay_070`, `m1_gkp_soft_w50`) to certified `600s` `gap=0.0` `threads=1` `S-1` `1-GW` Common-State Paired MILP evaluation + `10 Hard Core / 5 Micro-Event Tail` Projection Guards under `[35m, 65m]` Capped xMins Risk Ramp.

**Definitions and assumptions**:
- `S-1` Dev gate (`ADR 0074 §3`): `finalist_eligible` requires `sum_delta_blend50 >= +10.0`, `nonzero_delta_gws_blend50 >= 6`, `hac_p_sup_blend50 <= 0.10`, `sum_delta_realized >= 0.0`, and `tiered_projection_guards_ok == True`.
- Bundle Pool eligibility (`ADR 0074 §3` / `[G2] #266`): `0.0 < sum_delta_blend50 < +10.0`, `sum_delta_realized >= 0.0`, and `tiered_projection_guards_ok == True` (spends zero `S-2` looks).

### Metric Definitions & Direction

| Metric | Symbol / Column | Definition / Formula | Direction | Ideal / Benchmark |
| --- | --- | --- | --- | --- |
| **1-GW Paired 50/50 Blended Delta** | `sum_delta_blend50` (`s1/paired_summary.json`) | $\sum_{w=1}^{38} \bigl(0.5\,\Delta\text{Realized}_w + 0.5\,\Delta\text{Process}_w\bigr)$ across common Champion pre-states (`1-GW` Paired Decision Value) | Higher $\uparrow$ | `>= +10.0` standalone (`> 0` Bundle Pool) |
| **1-GW Paired Realized Delta** | `sum_delta_realized` (`s1/paired_summary.json`) | $\sum_{w=1}^{38} \bigl(\text{RealizedNet}_{w,\text{cand}} - \text{RealizedNet}_{w,\text{champ}}\bigr)$ on identical common pre-states | Higher $\uparrow$ | `>= 0.0` co-check |
| **Fixed-Horizon Decayed Delta** | `sum_delta_hgw_decayed_blend50` (`s1/paired_summary.json`) | $\sum_{w} \sum_{h=0}^{H-1} \gamma^h \Delta\text{Blend50}_{w,h}$ with discount $W_H = \sum_{h=0}^{5}\gamma^h = 4.1523$ supporting rollout diagnostic | Higher $\uparrow$ | Diagnostic (`> 0`) |
| **Superiority p-value** | `hac_p_sup_blend50` (`s1/paired_summary.json`) | One-sided p-value from `run_kendall_pw_hac_test` ($H_0:\,\mu_{\Delta\text{Blend50}} \le 0$ vs $>0$) on weekly `1-GW` paired deltas | Lower $\downarrow$ | `<= 0.10` standalone |
| **Tiered Projection Guards** | `tiered_projection_guards_ok` (`s1/paired_summary.json`) | `True` iff all `10` Hard Core guards `PASS` (`status != FAIL/INCONCLUSIVE`) and all `5` Micro-Event Tail guards have `0` `FAIL` verdicts (`ADR 0074 §5`) | Boolean (`True`) | `10` Hard Core `PASS`, `0` Tail `FAIL` |
| **t=0 / t=0..5 Active xMins MAE** | `t0_active_mae` / `t05_active_mae` (`s1_layer1_minutes_stage1.csv`) | $\text{mean}(\|\hat{m}_{p,h} - m_{p,h}\|)$ over active rows ($\hat{m}_{p,h} > 0$ or $m_{p,h} > 0$) at horizon $t=0$ or pooled $t\in[0,5]$ | Lower $\downarrow$ | `< 13.5663` / `< 15.9000` |
| **t=0 Participation Brier** | `t0_brier` (`s1_layer1_minutes_stage1.csv`) | Multiclass Brier score $\frac{1}{N}\sum_i \sum_{k\in\{\text{dnp},\text{start},\text{sub}\}} (\hat{p}_{i,k} - \mathbb{I}[y_i=k])^2$ at horizon $t=0$ | Lower $\downarrow$ | `<= 0.24805 + 0.002` |

**Validation boundary**: Results establish `S-1` development behavior only. Untuned `S-2` (`2024-25`) was not queried because no single pure-history lever met standalone MPES (`>= +10.0`).

## Project interpretation

### Decision rules

- Standalone qualification (`S-2` look) opens only when a lever clears `finalist_eligible` (`blend50 >= +10.0`, `>= 6` nonzero GWs, `p_sup <= 0.10`, `realized >= 0.0`, `15/15` guards).
- Positive, guard-passing levers below MPES (`0 < blend50 < +10`, `realized >= 0`) enter the `S-1` Complementary Bundle Pool (`status = open`) without spending an `S-2` look.
- Under `[G2] #266`, non-harmful negative estimates without calibrated harm-floor breach record `inconclusive` (zero `dead` lock).

### Practical implications

- Three distinct mechanisms (`hdecay_070`, `xmins_robust_med`, `m1_gkp_soft_w50`) clear all `15` guards with positive `blend50` and `realized` deltas on `S-1`, providing clean building blocks for the upcoming Complementary Bundle (`<= 4` distinct levers).
- Soft-damping `M1` GKP with 1-miss fallback (`m1_gkp_soft_w50`) completely resolves `m1_gkp_solo`'s `saves_points_mse` `INCONCLUSIVE` failure (`+0.000031`, upper CI `0.000137 <= 0.000618`).

## Findings

### Evidence

1. **Champion baseline (`s1_champion_horizon_minutes.json`, `s1_layer1_minutes_stage1.csv`):** `def_xg_shrink_challenger` recorded `t0_active_mae = 13.5663m` (`RMSE 22.218`, bias `+0.469`, Brier `0.24805`, False-Start `20.161%`, Missed-Starter `20.534%`, `GKP 8.1983m`, `DEF 16.0150m`, `MID 13.4964m`, `FWD 12.3473m`), degrading across horizons (`t+1 15.1805m` .. `t+5 17.2631m`, `t05_active_mae = 15.9000m`, `t0_xp_mae = 0.9555`, `t0_xp_rmse = 1.8926`).
2. **Stage 1 multi-horizon screen & Oracle parity (`s1_layer1_minutes_stage1.csv`, `s1_layer1_minutes_horizon.csv`, `s1_oracle_parity_check.json`):**
   - All 8 variants achieved exact `all_exact_equal: true` parity under `GW1–5` `Oracle Participation State`.
   - `xmins_robust_med` **passed Tier 1 Minutes Gate** (`t0_delta_mae = +0.0100m`, `t0_bootstrap_p = 0.9971`, `t0_active_mae 13.5563m`, `t05_active_mae 15.8976m`, `t0_brier 0.24805`); `xmins_robust_mean` regressed (`-0.0039m`).
   - `tsw_prior_s025` cut `t0_active_mae` (`13.1984m`, `+0.3679m`) and `t05_active_mae` (`15.5385m`) with `t0_brier 0.24836` (`t0_xp_rmse 1.8940`); `tsw_prior_s000` cut MAE further (`13.0810m`) at higher Brier (`0.24914`) and `t0_xp_rmse` (`1.8958`).
   - `hdecay_070` matched Champion at `t=0` (`13.5663m`) and improved `t05_brier` (`0.29789` vs `0.29904`) and `t05_false_start_pct` (`27.741%` vs `28.123%`), beating `hdecay_085` on `t05_active_mae` (`15.9059m` vs `15.9562m`) and `t05_brier` (`0.29789` vs `0.29900`).
   - `m1_gkp_soft_w50` improved `t0_overall_mae` (`12.9979m` vs `13.3451m`), `t0_brier` (`0.24799`), and `t0_xp_mae` (`0.9499`), beating `m1_gkp_soft_w35` on active GKP MAE (`12.2534m` vs `13.0286m`).
3. **Certified `S-1` `1-GW` Common-State Paired & Tiered Guards (`s1/paired_summary.json`, `s1/projection_guards.csv`):**
   - **`hdecay_070` (`bundle_pool_eligible`):** `sum_delta_blend50 = +7.835`, `sum_delta_realized = +4.0`, `sum_delta_process = +11.670`, `sum_delta_hgw_decayed_blend50 = +17.885` (`realized +21.161`, `process +14.610`), `nonzero_gws = 3`, `p_sup = 0.1661`, `15/15` guards `PASS`.
   - **`xmins_robust_med` (`bundle_pool_eligible`):** `sum_delta_blend50 = +3.550`, `sum_delta_realized = +7.0`, `sum_delta_process = +0.100`, `sum_delta_hgw_decayed_blend50 = +3.917` (`realized +6.374`), `nonzero_gws = 3`, `p_sup = 0.3539`, `15/15` guards `PASS`.
   - **`m1_gkp_soft_w50` (`bundle_pool_eligible`):** `sum_delta_blend50 = +0.020`, `sum_delta_realized = +1.0`, `sum_delta_process = -0.960`, `sum_delta_hgw_decayed_blend50 = +4.753` (`realized +4.095`), `nonzero_gws = 1`, `p_sup = 0.1542`, `15/15` guards `PASS` (`saves_points_mse` `PASS`, estimate `+0.000031`, 95% upper `0.000137 <= 0.000618`).
   - **`tsw_prior_s025` (`reject`):** `sum_delta_blend50 = -4.755`, `sum_delta_realized = -10.0`, `sum_delta_process = +0.490`, `sum_delta_hgw_decayed_blend50 = +12.829` (`realized +10.235`), `nonzero_gws = 9`, `p_sup = 0.7248`, `15/15` guards `PASS`.

### Alternatives

- Re-tuning `hdecay_070` or `m1_gkp_soft_w50` on `S-1` without combining distinct mechanisms is unlikely to cross `+10.0` standalone MPES cleanly; bundling them with scoring-rate candidates respects `ADR 0074`'s `<= 4` distinct-lever rule.

## Decision

**Verdict**: Admit `hdecay_070`, `xmins_robust_med`, and `m1_gkp_soft_w50` to the `S-1` Complementary Bundle Pool (`status = open` in `candidate_ledger.csv`), classify `tsw_prior_s025` as `inconclusive`, spend zero `S-2` looks, and leave `models/` and `config/model_selection.json` untouched.

**Recommended action**:
- Test `hdecay_070`, `xmins_robust_med`, and `m1_gkp_soft_w50` together (or paired with qualifying scoring-rate levers from `#283`) in the upcoming `S-1` Complementary Bundle step with `S-1`-only LOO ablation before freezing a single `S-2` look.

**Trigger / kill switch**:
- Drop any member from the Complementary Bundle if `S-1`-only leave-one-out ablation shows zero or negative marginal `blend50` contribution (`ADR 0074 §3` / `[G2] #266`).

## Risks and unknowns

- `hdecay_070` and `m1_gkp_soft_w50` showed `3` and `1` nonzero `1-GW` delta GWs respectively on `S-1`; their marginal stability inside a multi-lever bundle requires `S-1`-only LOO verification.
- `tsw_prior_s025` improved `hgw_decayed_blend50` (`+12.829`) while losing `-4.755` on `1-GW` `blend50` (`-10.0` realized), reflecting mild over-confidence in `p_start` (`t0_false_start_pct 20.842%` vs `20.161%`) that the decoupled solver priced cleanly at `1-GW`.

## Refresh checklist

- [x] `Updated` uses ISO 8601 timestamp with timezone.
- [x] `Data stamp` identifies current evidence cutoff.
- [x] `Season` and scope remain accurate.
- [x] Source URLs, publication dates, and access dates checked.
- [x] Source synthesis and Project interpretation remain separate.
- [x] Unvalidated claims labeled.
- [x] Agent Prompt remains runnable and points to stable slug.
- [x] Scratch files removed from `.tmp/agent/`.
