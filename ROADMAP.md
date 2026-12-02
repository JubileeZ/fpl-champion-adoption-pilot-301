# FPL-Jubilee-Ascent - Project Roadmap

This roadmap tracks the development progress, target architecture, and phases for **FPL-Jubilee-Ascent**.

> **Agents:** read [`docs/agents/current-state.md`](docs/agents/current-state.md) first for what is built today vs this plan.

---

## Personas

| Persona | Goal | Primary surface |
|---------|------|-----------------|
| **User** | Run data refresh, backtest models, run solver to get optimal transfer plans | CLI |
| **Developer** | Plug in new score projection models | Python classes / CLI |

---

## Current Project Status: **Top Priority: [[Wayfinder Map] Evaluation Reform, Solver Risk-Floor Decoupling & Candidate Governance](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/263)**

- **Top Priority Map ([#263](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/263), `Full Implementation`, `2026-27` sealed, `ADR 0070` out of scope):** Completed: `[D1]` [#264](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/264) (`S-1` variance decomposition & Check 4b `[35m, 65m]` floor-ramp ablation, [note](docs/research/eval-variance-decomposition/eval-variance-decomposition.md)); `[G1]` [#267](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/267) ([ADR 0074](docs/adr/0074-evaluation-reform-solver-risk-ramp-and-tiered-guards.md) Accepted: `[35m, 65m]` Capped xMins Risk Ramp + `1-GW` `50/50 Blended` Common-State Paired Decision Value + data-driven `K=3` Multi-Calendar Rolling Guardrail + 10/5 Projection Guard Tiers + `EVALUATOR_REVISION_PATHS` firewall + `ADR 0073` Layer 2 amendment, `CONTEXT.md`/`INDEX.md` synced); `[G2]` [#266](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/266) (decision closed on GitHub: `Candidate Ledger` 4-way verdicts vs 6 statuses, lock dispositions, `K <= 4` S-1 LOO bundling; ledger/skill edits pending `[I3]` `#270`); `[I1]` [#268](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/268) (local on `feat/i1-solver-risk-ramp-parity`: `solver/xmins_risk.py` `[35m, 65m]` ramp, live/replay/CLI/dashboard parity, `0%`-loss pruning, live `H=10` `19.184s` `Optimal`, rotated `replay_solver_identity` `b3a43c7d...` & `core_closure_hash()` `c00f6949...`, certified `600s` `gap=0.0` `38/38 OPTIMAL` baselines: `S-1` `L1_native=2,153` / `SP_Soft_Shield_M1=2,179`, `S-2` `L1_native=2,326` / `SP_Soft_Shield_M1=2,233`; [baselines CSV](docs/research/eval-variance-decomposition/i1_decoupled_baselines.csv)). Unblocked frontier: `[D2]` [#265](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/265) (`def_xg_shrink_challenger` Oracle-Minutes component gap), `[I3]` [#270](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/270) (ledger & skill sync), `[I2]` [#269](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/269) (`paired_decision_eval.py` & gates, unblocked by `#268` once merged). Blocked downstream: `[I1]`/`[I2]`/`[I3]` -> `[E1]` [#271](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/271) (Layer 2 `InternalMinutesV2Config` + Layer 1 pure-history minutes re-eval). Prior open issues `#256`, `#259`, `#205`, `#190`, `#198`, `#199` closed cleanly; merged `main` code preserved as ground truth (`podium_sealed=false`, `provisional_active=null`, `CHAMPION_ADOPTION_LIVE_ENABLED=false`).
- **Champion adoption (`ADR 0070`, Map [#190](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/190) closed/paused):** Merged to `main` ([PR #202](https://github.com/JubileeZ/fpl-jubilee-ascent/pull/202), `d07d642d`); [#201](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/201) & [#200](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/200) CLOSED; [#211](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/211) CLOSED (ADR 0070 2026-11-22 amendment: scale-free `advisory` `gw1_4_material_loss_limit=35.6`, fresh-seed `21101/02/03` cert digest `243962e5...`, decoupled fixed-pts/yr power diagnostics, Gate 8/9/10 & runtime digest hardening); [#198](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/198) portable `validation-evidence` producer/verifier + dynamic Gate 9 delivered (`has_admissible_historical_gw15_passing_fixture=False`); [#199](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/199) 6-run live pilot passed ($0 public parity, throwaway pilot repo deleted, `8/8` acceptance harness pass). Production `JubileeZ/fpl-jubilee-ascent` preflight **`8/10` PASS** (`2/10` blocked: `admissible_historical_passing_fixture`, `sealed_slate_and_operator_signoff`); `CHAMPION_ADOPTION_LIVE_ENABLED=false`; [pilot & preflight report](docs/testing/champion-adoption-pilot-report.md). `#190`/`#198`/`#199` closed cleanly until historical qualification succeeds under Map `#263`.
  **Deferred post-reform:** (1) Fresh `/ideate-candidate` ideation + complementary bundle qualification under `ADR 0074` (`#205` closed, `#206` batch yielded `0` Win-Both qualifiers, `provisional_active=null`, `podium_sealed=false`); (2) optional scheduled `validation-collector.yml` `collect -> replay -> champion-adoption-request.yml` auto-chaining PR + pre-`2027-28` GW38 multi-season carryover policy; (3) `#198`/`#199` authentic `>=15`-GW fixture or prospective `2027-28 GW1–15` capture + live `Adoption Review Issue` & `StaleCheckoutError` verification; (4) `10/10` preflight + explicit operator sign-off before enabling live rollout.
- **Minutes Cascade & Split Backtesting ([Map #249](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/249) CLOSED, [ADR 0072](docs/adr/0072-dashboard-minutes-cascade-and-split-backtesting.md)):** [PR #248](https://github.com/JubileeZ/fpl-jubilee-ascent/pull/248) merged (`SP_Soft_Shield_M1`); **Track A ([#250](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/250), [PR #253](https://github.com/JubileeZ/fpl-jubilee-ascent/pull/253) `e1c21bd7`) complete** (`SOFT_CURVE_MAX_STEP=5`, `attach_external_xmins`, Dashboard/CSV/CLI default `SP_Soft_Shield_M1` parity, `CONTEXT.md` + `ADR 0072`); **Track B ([#251](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/251), [PR #254](https://github.com/JubileeZ/fpl-jubilee-ascent/pull/254) `076854d9`) complete** (`Oracle Participation State` + `assert_no_oracle_inputs`, dual-pool `all_players`/`appeared` event reporting, state-stratified & `--horizon` `t+0..t+5` `evaluate_minutes.py`); **Track C ([#252](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/252)) complete** (`m1_gkp_solo` outside `models/` hit `+71` certified S-1 net `2,191` vs `2,120`, `3/3` segs, `14/14` GW1–7 parity, but failed `saves_points_mse` non-inferiority `14/15` + Track B GKP active MAE `10.33m` vs `8.20m`, no S-2 look, dead-locked to `2027-11-28`; `M1` GKP stays in Layer 2 `SP_Soft_Shield_M1`).
- **Internal Minutes Baseline v2 ([Map #256](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/256) closed/superseded by [#263](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/263), [ADR 0073](docs/adr/0073-internal-minutes-baseline-v2-and-causal-availability-history.md) Accepted):** Path 1 sequence under Q1 Two-Stage Dual-Win Gate (`S-1` + untuned `S-2`): **Track A ([#257](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/257), [PR #261](https://github.com/JubileeZ/fpl-jubilee-ascent/pull/261), complete)** shipped `Causal Availability History` cache + `S-1`-validated `C3` GKP (`89m` base + `SOFT_GKP_DOUBTFUL_CURVES`) + `C4` (`status='s'` `start_rate >= 0.65` gate), winning Stage 1 with exact `S-1=2,207` / untuned `S-2=2,308` parity ([Track A CSV](docs/research/internal-minutes-baseline/track_a_v2_verification.csv)); **Track B ([#258](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/258), [PR #262](https://github.com/JubileeZ/fpl-jubilee-ascent/pull/262), complete)** implemented modular `InternalMinutesV2Config` + Buckets A/B/D-lite + CLI/Dashboard `synthesize_xmins_override` parity, falsified Layer 2 healthy-outfield interventions under Q1 `S-1` certified `600s` MILP (`bucket_a_only -8`, `bucket_a_cons_t1 0` tie, `bucket_b_only -50`, `bucket_b_cons -89`, `bucket_ab -42`, `bucket_ab_dlite -32`, `dlite_only -6`), kept opt-in defaults `False` restoring exact `S-1=2,207` / `S-2=2,308` parity (`38/38 OPTIMAL`, [Track B CSV](docs/research/internal-minutes-baseline/track_b_v2_verification.csv)), logged read-only `2026-27` Solio diagnostic ([2026_27_solio_diagnostic.csv](docs/research/internal-minutes-baseline/2026_27_solio_diagnostic.csv)), and marked `ADR 0073` `Accepted`; Track C ([#259](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/259)) closed/absorbed into `[E1]` ([#271](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/271)) post-decoupling.
- **Performance optimization ([Map #235](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/235) CLOSED):** [`#236`](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/236)–[`#240`](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/240) closed; all 3 exact-optimality tracks merged to `main` (`col_value` + `solver/parallelism.py`, `pytest-xdist` + `filelock` + `ContextVar` verification cache + `export_dashboard`/`matchup_share` hot-path fixes, live `solver/solver.py` `V3+` tightening + adaptive `ProcessPoolExecutor`/`ThreadPoolExecutor` threading). Closed/throwaway branches pruned.

### Map [#184](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/184) Decision & Implementation Schedule (ADR 0069)

- **#205 scoped candidate (2026-11-23):** Learned score from component forecasts passed certified S-1 (`+70` net points) and failed frozen S-2 (`−139`, GW5–19 segment below floor). Zero qualifiers from this experiment. [Evidence and reproduction](docs/research/candidate-ideation/component-score-head.md).

- **Pre-slate Candidate Search (2026-11-21/22, [Map #205](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/205)):** `EXT-01_1` (`S-1 +82`, `S-2 -67` `2,232` vs `2,299`, `#208` PR `#209` `cf24ac30`) and the `#206` ADR 0071 `600s` batch (`EXT-02_1` `S-1 -64`; `EXT-03_1` `S-1 +2`, `S-2 0` tie; `EXT-04_1` `S-1 a080 +5`, `S-2 -21`; conditional `EXT-05_1` `S-1 0` tie) yielded `0` Win-Both qualifiers; all five lanes dead-locked until `2027-11-22`, leaving `def_xg_shrink_challenger` uncontested (`podium_sealed=false`). [ADR 0071](docs/adr/0071-certified-solver-budget-and-milp-qualification-calibration.md) (PR `#210` `373bde1c`, review hardening PR `#212` `be0905a4`) governs `600s` certified replays (`#207` closed), `z = -1.50 SE` MILP segment floors (`-8.9 / -4.7 / -4.2` pts/GW), exact `Decimal` `0.3*S1 + 0.7*S2` ranking, and `M=1` default slate freeze. [S-1/S-2 report and queue dispositions](docs/research/candidate-ideation/pre-slate-search-2026-11-21.md).

Governs **Annual Rolling Validation (`S`=`2026-27` quarantined via `Randdalf/fplcache` `<= 24h`, `S-1`=`2025-26` Dev, `S-2`=`2024-25` Filter)** and **Dual-Tier (`Provisional Active` + `Confirmed Champion`)** readiness, preserving `#175`–`#179` engineering designs from superseded Map [#174](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/174).

| Ticket | State | Scope & Decision |
|---|---|---|
| [**#185**](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/185) `SeasonLifecycle`, `2026-27` rules & `fplcache` ingestion | **CLOSED (2026-11-15)** | `config/season_lifecycle.json` (`active_validation`=`2026-27`, `development`=`2025-26`, `historical_filter`=`2024-25`, `prior_seed_only`=`2023-24`), `native-2026-27-v1` `SeasonRules` & `< gw` fit isolation, `Randdalf/fplcache` `GW1–38` ingestion (`GW1–10` admitted `0.63h–12.37h`, `GW1–9` settled reconciled, `config/fplcache_2026_27_manifest.json`). |
| [**#186**](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/186) Calibrated `FWER <= 5%`, Early-Harm Fallback & `M<=2` podium rules | **CLOSED (2026-11-16, HITL)** | Consistent one-sided Kendall-PW + Bartlett HAC Student-$t$ superiority, OBF spend (`0.0005`/`0.010`/`0.0395`, halved for `M=2`), pure statistical Early-Harm (`min_gw=6`, `p_harm <= 0.025` or guard `FAIL`), data-derived `S-1` guards (`max(0.05 * S-1 mean, 1 * S-1 GW_SE)`), `0.5*(S1+S2)` ranking, sealed `M<=2` slate, symmetric `alpha/M` tracking + `#1->#2` rotation. |
| [**#189**](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/189) Unified `mode="empirical"`, Strategic parity & Stage A->B replay | **CLOSED (2026-11-17)** | Pinned `2025-26` dev (`GW1..7`, `vaastav` `1..38` blocked `GW8` `Partial Prefix`, `29747` rows, zero-diff), `2024-25` filter (`GW1..1`, blocked `GW2`, `27283` rows) & `2024-25` seed (`784` retained, `20` pos-5 excluded) manifests; unified `mode="empirical"` + 8 negative tests (`#178`); `ADR 0065` Strategic parity + `QualityPolicy(target_gap=0.0)` + Stage A (`0/8` censored, `226.29s`, `929.66 MB` RSS) & Stage B B1–B4 pass (`1111` tests). |
| [**#187**](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/187) Dual-Tier serving, `GW15`/`GW30`/`GW38` evaluator & verification | **CLOSED (2026-11-17)** | Dual-Tier serving (`Provisional Active` Transfer Plan default, `Confirmed Champion` Explorer default & one switch away, manual `adopt_champion`), Kendall-PW + Bartlett HAC (`<= 5%` FWER OBF `GW15`/`GW30`/`GW38`), `min_gw=6` Early-Harm, `S-1` guard calibration + GW-clustered checks, `M<=2` podium/rotation, `S->S-1->S-2` summer rollover, dry-run & two-axis review. |
| [**#188**](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/188) Freeze initial finalists & authorize `GW1–15` + search | **CLOSED (2026-11-18)** | `0` qualifiers on `S-1`/`S-2` (`adaptive_causal`, `club_def_prior` failed vs Champion); `provisional_active=null`, `podium_sealed=false`; `2026-27 GW1–10` Champion baseline `604`; `explore-candidate`/`ideate-candidate` resumed. |

- **Map [#184](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/184) Completion (`2026-11-18`, ADR 0069):** Operationalized annual rolling firewall (`S=2026-27` quarantined via `Randdalf/fplcache`, `S-1=2025-26` Dev, `S-2=2024-25` Filter), calibrated `GW15`/`GW30`/`GW38` `<= 5%` FWER + `min_gw=6` Early-Harm evaluator (`Dual-Tier` serving), Stage A->B `mode="empirical"` parity, post-`GW1` IRL `>3` club-overage hold legality (`replay_state.py`, `rolling_replay.py`, `native_transfer_solver.py`), two-part `S-1`/`S-2` vs `S` boundary (`CONTEXT.md`, `ADR 0069`), `2026-27 GW1–10` Champion baseline `604`, and `0` existing qualifiers (`provisional_active=null`, `podium_sealed=false`, `96` active `candidate_ledger.csv` dead locks intact); Candidate Search (`explore-candidate`/`ideate-candidate`) resumed.
- **Preserved Prior Map [#174](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/174) Foundations (`#175`–`#179`, CLOSED 2026-11-12):** [Input freshness #175](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/175) · [Coverage/lineage #176](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/176) · [Inference review #177](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/177) · [Empirical admission #178](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/178) · [Replay budget #179](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/179) (superseded `#180`–`#183`).
- **Pre-completion Session Log Archive:** Oct–Nov 2026 detailed chronological checkpoints archived in [docs/archive/2026-11-18-session-history.md](docs/archive/2026-11-18-session-history.md).

### Backtesting/promotion foundation — delivered (ADR 0066)

Phases 0–14 complete (`a96af707` -> full delivery validation, `869` tests pass): causal admission, native financial/chip transitions, issue-by-target forecasts, GW1 ownership anchor, independent rolling replay, projection guards, transfer replay profiler, FWER bootstrap protocol, immutable confirmation registry, prospective capture/rollback, manual adoption boundary, legacy ledger audit, and workflow migration. Durable canon: [ADR 0066](docs/adr/0066-backtesting-and-promotion-foundation.md), [Operator Workflow](docs/testing/operator-workflow.md), [Delivery Record](docs/testing/foundation-delivery.md), [Foundation Topic](docs/research/backtesting-promotion-foundation/). `Confirmed Champion` `def_xg_shrink_challenger` unchanged (`2026-27 GW6+` static seal superseded by `ADR 0069` rolling firewall).

Wayfinder Map: [Promotion Gate & Evaluation Rigor Overhaul (ADR 0064) #166](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/166) completed. Resolved 4 structural distortions identified in quantitative audit: unseeded confirmation regime mismatch, short-panel Nickell bias, unconstrained LegalXI churn blindness, circular bootstrap boundary bugs, and endogenous playable pool masking across 7 closed decision tickets (#167–#173).

```mermaid
flowchart TD
    P1["Phase 1: Foundations & Auth ✅"] --> P2["Phase 2: Ingestion & Processing ✅"]
    P2 --> P3["Phase 3: Modeling & Backtesting ✅"]
    P3 --> P4["Phase 4: Solver Vendoring & Execution ✅"]
    P4 --> P5["Phase 5: New-Season Readiness ✅"]
    P5 --> P6["Phase 6: Gate & Evaluation Rigor ✅"]
    style P1 fill:#1c7a30,stroke:#155724,stroke-width:2px,color:#fff
    style P2 fill:#1c7a30,stroke:#155724,stroke-width:2px,color:#fff
    style P3 fill:#1c7a30,stroke:#155724,stroke-width:2px,color:#fff
    style P4 fill:#1c7a30,stroke:#155724,stroke-width:2px,color:#fff
    style P5 fill:#1c7a30,stroke:#155724,stroke-width:2px,color:#fff
    style P6 fill:#1c7a30,stroke:#155724,stroke-width:2px,color:#fff
```

---

## Implementation Phases

### ✅ Phase 1: Repo Infrastructure, Foundations & Auth (Completed)
All repository scaffolding, tiered authentication (Playwright, direct HTTP, environment tokens), and developer checks (ruff, pytest) are fully implemented.

---

### ✅ Phase 2: Ingestion, Processing & Archiving (Completed)
Raw data refresh pipeline, historical season snapshot scripts, and raw-to-parquet processors are fully implemented.

---

### ✅ Phase 3: Pluggable Modeling & Backtesting (Completed)
Baseline models, feature and projection exporters, and historical backtesting evaluations are fully implemented.

---

### ✅ Phase 4: Solver Vendoring & Execution (Completed)
Vendored MILP solver, multi-period transfer optimization wrapper, and top-picks console/CSV rank reports are fully implemented.

---

### ✅ Phase 5: New-Season Readiness (Completed)

Prior-season seed component model, Cold-Start, long-format Feature Contract, Modified FDR, CLI reports, Champion/solver tuning. Issues #75–#87 closed. Design: `docs/adr/0003`. Vocabulary: `CONTEXT.md`.

---

### ✅ Phase 6: Promotion Gate & Evaluation Rigor Overhaul (Completed Map #166)

Re-architected Historical Promotion Gate (`backtesting/promotion.py`, `backtesting/metrics.py`, `backtesting/walkforward.py`, `models/ml_panel_features.py`) under ADR 0064:
- Ingest and wire 2023-24 warm confirmation seed archive ([#167](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/167)) ✅.
- Short-panel Empirical Bayes priors & continuous $N_{\text{eff}}$ ML shrinkage ([#168](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/168)) ✅.
- Constrained Legal Formation XI (£83.5m budget cap, 3-per-club max, deterministic tie-breaking) and squad churn guardrail ([#169](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/169)) ✅.
- Exogenous Playable Pool mask & Active-Window Guardrails ([#170](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/170)) ✅.
- Non-wrapping Moving Block Bootstrap ($L=5$, Active GWs) & Pooled Stratified Gate ([#171](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/171)) ✅.
- $\sqrt{n_s}$-scaled segment floors ([#172](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/172)) ✅.
- Verification suite, candidate re-evaluations, and ADR 0064 ([#173](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/173)) ✅.

---

> [!NOTE]
> **Pre-commit gate:** run all test and lint commands successfully before proposing commits.
