# Architecture Decision Records (ADRs)

Architecture decisions by subsystem, in numeric order within each group. Original records hold decision rationale, scope, and trade-offs.

For evaluation, start with [Evaluation, Statistical Rigor & Promotion Gates](#5-evaluation-statistical-rigor--promotion-gates). ADR 0074 governs historical qualification (`S-1`/`S-2`). ADRs 0069–0070 govern active-season `S` confirmation and adoption. See the [evaluation guide](../research/INDEX.md#eval-canon-session-durable) for the current workflow.

## Lifecycle Statuses

- **Accepted**: Decision accepted for the scope recorded in its ADR.
- **Amended**: Baseline modified or scoped by a subsequent decision while preserving core tenets.
- **Superseded**: Historical decision replaced or retired.
- **Proposed**: Under evaluation or awaiting formal adoption gate.

---

## Decisions by Subsystem

### 1. Modeling & Score Projections

| ADR | Title | Status | Summary |
|-----|-------|--------|---------|
| [0001](0001-add-scipy-dependency.md) | Add SciPy Dependency for Projection Models | Accepted | Introduces SciPy for statistical distribution and regression math. |
| [0003](0003-reconstruct-points-from-event-components.md) | Reconstruct projections from event components via FPL scoring matrix | Accepted | Projections built bottom-up from decoupled event components mapped through the official scoring matrix. |
| [0005](0005-hybrid-metrics-component-projection-model.md) | Hybrid Metrics Component Projection Model | Accepted | Calibrated components combining underlying metrics (xG, xA, xGC) with official rates. |
| [0006](0006-fixture-first-projection-contract.md) | Fixture-first projection contract | Accepted | Standardizes projection outputs indexed by `(player_id, gameweek_id, fixture_id)`. |
| [0007](0007-event-level-empirical-bayes-projection-engine.md) | Event-Level Empirical Bayes Projection Engine | Accepted | Replaces heuristic shrinkage with Empirical Bayes estimates across event components. |
| [0009](0009-market-projection-ingestion-and-solio-minutes-blend.md) | Market Projection Ingestion & Solio Minutes (DEPRECATED) | Superseded | Deprecated experimental external market blend. |
| [0010](0010-participation-state-snapshots-and-evaluation.md) | Participation State, Snapshots, and Evaluation | Accepted | Explicit modeling of starter vs substitute vs DNP probabilities. |
| [0013](0013-bottom-up-calibrated-component-metrics-and-rqi.md) | Bottom-Up Calibrated Components, Dual-Vector Strength, and RQI | Accepted | Calibrates component metrics and team strength vectors. |
| [0014](0014-preseason-career-rate-and-destination-concede.md) | Preseason newcomer rates | Accepted | Cold-start rates combining historical career priors with destination team rates. |
| [0015](0015-defensive-composite-score.md) | Defensive Composite Score replaces RQI | Accepted | Replaces RQI with defensive composite metric for rotation and clean sheet projections. |
| [0016](0016-expected-role-prior-cold-start-minutes.md) | Expected Role Prior Cold-Start Minutes | Superseded | Club Fixture minutes in [ADR 0022](0022-club-fixture-minutes-and-rate-shrinkage.md) and retirement in [ADR 0025](0025-retire-expected-role.md). |
| [0022](0022-club-fixture-minutes-and-rate-shrinkage.md) | Minutes & Rates from Club Fixture Shrinkage | Accepted | Feature Contract minutes and event rates derived from club fixture shrinkage. |
| [0024](0024-this-season-evidence-shrinkage.md) | This-Season Evidence ends Cold-Start | Accepted | In-season rates transition exclusively to current-season evidence once observed. |
| [0025](0025-retire-expected-role.md) | Expected Role is Retired | Accepted | Full retirement of Expected Role; xMins reported directly from Club Fixtures. |
| [0026](0026-completed-club-fixtures-state-shrink.md) | Completed Club Fixtures & State Shrinkage | Accepted | Clarifies Completed Club Fixtures definition; prior-season seed decoupled from live pin. |
| [0035](0035-trailing-start-window.md) | Trailing Start Window for Participation State xMins | Accepted | Rolling match window for estimating active starter persistence. |
| [0037](0037-fdr-fallback-multiplier-neutral.md) | Matchup Share Primary & Neutral Fallback | Amended | Club Strength then neutral ×1.0 fallback. [ADR 0040](0040-calibrated-matchup-share-shrinkage.md) replaces uncalibrated Matchup Share. |
| [0039](0039-champion-participation-penalty-hybrid.md) | Champion rename: participation_penalty_hybrid | Accepted | Aligns model nomenclature. |
| [0040](0040-calibrated-matchup-share-shrinkage.md) | Calibrated Matchup Share | Accepted | Shrunk delta, positional priors, and decoupled peripherals for fixture difficulty. |
| [0041](0041-champion-calibrated-matchup-hybrid.md) | Champion rename: calibrated_matchup_hybrid | Accepted | Champion designation for calibrated matchup model. |
| [0045](0045-champion-face-value-challenger.md) | Champion face_value_challenger | Accepted | Face-value xG/xA attack, pooled finishing offset (1800 min), start shrinkage. |
| [0048](0048-champion-multi-feature-assist-challenger.md) | Champion multi_feature_assist_challenger | Accepted | Ridge Poisson GLM assist rate; confirmation-season bootstrap bar 0.60. |
| [0050](0050-champion-learned-start-challenger.md) | Champion learned_start_challenger | Accepted | Ridge-logistic learned starter probability with P(60)-weighted bonus pool. |
| [0051](0051-champion-club-def-prior-challenger.md) | Champion club_def_prior_challenger | Accepted | Shrinks DEF xG/90 toward club × DEF pooled rate prior. |
| [0055](0055-champion-def-xg-shrink-challenger.md) | Champion def_xg_shrink_challenger | Accepted | Position-specific DEF xG rate shrinkage with $K=2400$ pseudo-minutes. Active Champion. |
| [0056](0056-operational-zero-availability-hard-dnp.md) | Operational Zero-Availability Hard DNP | Amended | Operational hard DNP rule. [ADR 0072](0072-dashboard-minutes-cascade-and-split-backtesting.md) scopes its availability horizon and Oracle Participation State bypass. |
| [0063](0063-champion-adaptive-causal-challenger.md) | Champion adaptive_causal_challenger | Accepted | Causal panel ML components with GW1–19 stability and GW20+ late-season activation. |

---

### 2. Optimization, Transfer Planning & Solver

| ADR | Title | Status | Summary |
|-----|-------|--------|---------|
| [0020](0020-transfer-plan-walk-forward-first-half.md) | Transfer Plan Walk-Forward First-Half Strategy | Accepted | Simulates multi-period transfer decisions under expanding-horizon evidence. |
| [0029](0029-planning-horizon-cap-10.md) | Planning Horizon Cap is 10 | Superseded | Replaced by [ADR 0067](0067-planning-horizon-architecture.md). |
| [0030](0030-vendor-open-fpl-solver-highspy.md) | Vendor open-fpl-solver with HiGHS | Accepted | Vendors the open-fpl-solver MILP core using highspy; keeps custom planning logic in our layer. |
| [0031](0031-transfer-plan-start-open-deadline.md) | Transfer Plan Start Binds to Open Deadline | Accepted | Solver planning always roots from the next unexpired deadline. |
| [0033](0033-transfer-plan-hits-until-champion-bias.md) | Transfer Plan Hits Until Champion Bias Measured | Accepted | Retains paid transfers in plan until empirical Champion signed bias is verified. |
| [0042](0042-must-arms-optimal-vs-no-hit.md) | Must Scenarios: Optimal vs No Hit | Amended | Establishes hit-policy comparison and ranking. [ADR 0061](0061-strategic-variance-scenario-and-unconstrained-rename.md) adds Strategic constraints and renames Optimal to Unconstrained. |
| [0043](0043-transfer-plan-solver-gap.md) | Solver Gap 1% Stopping Limit | Superseded | Zero-gap default in [ADR 0057](0057-zero-gap-digest-caching-3-arm-transfer-plan.md). |
| [0053](0053-conservative-scenario-and-horizon-recovery.md) | Conservative Transfer Plan Scenario & Horizon Recovery | Amended | Strategic arm replaces Conservative scenario heuristics in [ADR 0061](0061-strategic-variance-scenario-and-unconstrained-rename.md). |
| [0057](0057-zero-gap-digest-caching-3-arm-transfer-plan.md) | Zero-Gap Default and Deterministic Digest Caching | Accepted | Enforces exact 0.0% MILP optimality gap with SHA-256 digest solve caching. Supersedes [ADR 0043](0043-transfer-plan-solver-gap.md). |
| [0061](0061-strategic-variance-scenario-and-unconstrained-rename.md) | Strategic Variance Scenario Arm & Unconstrained Rename | Amended | Strategic and Unconstrained arms. [ADR 0074](0074-evaluation-reform-solver-risk-ramp-and-tiered-guards.md) updates starter risk and bench cover. |
| [0065](0065-strategic-arm-horizon-penalty-scaling-and-ft-schedule.md) | Strategic Horizon Penalty Scaling & FT Schedule | Amended | Horizon penalty scaling and free transfer schedule. [ADR 0074](0074-evaluation-reform-solver-risk-ramp-and-tiered-guards.md) updates risk-floor and bench-cover treatment. |
| [0067](0067-planning-horizon-architecture.md) | Planning Horizon Architecture: 10-GW Default, 12-GW Recommended Boundary, and 19-GW Half-Season Hard Cap | Accepted | Establishes 10-GW solver default, 12-GW recommended limit, and 19-GW half-season hard cap. Supersedes [ADR 0029](0029-planning-horizon-cap-10.md). |

---

### 3. Dashboard, UI & Product Experience

| ADR | Title | Status | Summary |
|-----|-------|--------|---------|
| [0008](0008-interactive-dashboard-and-squad-builder.md) | Interactive Dashboard and Squad Builder | Superseded | Replaced by [ADR 0018](0018-two-tab-transfer-plan-explorer.md). |
| [0011](0011-multi-model-dashboard-comparison.md) | Multi-Model Dashboard Comparison and Selection | Amended | Historical comparison overlay. [ADR 0069](0069-annual-rolling-validation-and-dual-tier-promotion.md) sets Explorer defaults, and [ADR 0070](0070-weekly-planner-selection-and-champion-adoption.md) governs weekly planner selection. |
| [0017](0017-transfer-plan-dashboard.md) | Transfer Plan Dashboard View | Superseded | Replaced by [ADR 0018](0018-two-tab-transfer-plan-explorer.md). |
| [0018](0018-two-tab-transfer-plan-explorer.md) | Two-Tab Dashboard: Transfer Plan & Ownership Explorer | Amended | Two-tab product origin. [ADR 0060](0060-one-streamlit-dashboard.md) governs the current Streamlit architecture. |
| [0021](0021-ownership-explorer-dashboard-planning-horizon.md) | Ownership Explorer Live Dashboard | Accepted | Standardizes Start–End planning horizons on the Explorer surface. |
| [0027](0027-squad-board-on-ownership-explorer.md) | Squad Board on Ownership Explorer | Accepted | Adds interactive 15-player squad board overlay to Explorer. |
| [0028](0028-dream-team-explorer-overlay.md) | Dream Team Explorer Overlay | Accepted | Integrates top projected XI Dream Team overlay directly into Explorer. |
| [0034](0034-transfer-plan-surface-peer-tab.md) | Transfer Plan Surface Peer Tab | Accepted | Promotes Transfer Plan from CLI-only to interactive dashboard peer tab. |
| [0052](0052-projection-parity-cli-dashboard.md) | Projection Parity Invariant (CLI & Dashboard) | Amended | CLI and Dashboard projection parity extended to the default Minutes Cascade in [ADR 0072](0072-dashboard-minutes-cascade-and-split-backtesting.md). |
| [0058](0058-straight-line-horizon-decision-tree.md) | Horizon-Locked Decision Tree Planner | Superseded | Replaced by [ADR 0059](0059-streamlit-transfer-planner.md) and [ADR 0060](0060-one-streamlit-dashboard.md). |
| [0059](0059-streamlit-transfer-planner.md) | Single Editable Transfer Plan in Streamlit | Superseded | Planner retained within unified app in [ADR 0060](0060-one-streamlit-dashboard.md). |
| [0060](0060-one-streamlit-dashboard.md) | One Native Streamlit Dashboard | Accepted | Unifies Explorer, Transfer Plan Surface, Performance, and Methodology into a single Streamlit app. |

---

### 4. Data Ingestion & Operational Pipeline

| ADR | Title | Status | Summary |
|-----|-------|--------|---------|
| [0002](0002-custom-env-parser.md) | Custom .env Parser | Accepted | Zero-dependency `.env` parsing supporting variable expansion and comments. |
| [0004](0004-cross-season-player-code-mapping.md) | Cross-Season Player Identity via Permanent Code | Accepted | Maps player histories across seasons using immutable FPL `code` rather than transient season `id`. |
| [0012](0012-updated-playwright-fpl-oauth-flow.md) | Playwright FPL OAuth Flow & OneTrust Handling | Accepted | Robust automated authentication handling cookie consent banners and CSRF tokens. |
| [0019](0019-modified-fdr-production.md) | Production Scoring Uses Modified FDR | Amended | Modified FDR retained as a difficulty measure. [ADR 0037](0037-fdr-fallback-multiplier-neutral.md) governs the projection multiplier fallback. |
| [0023](0023-official-fpl-operational-dataset.md) | Official FPL Operational Dataset Boundary | Accepted | Strict isolation between official runtime data and historical research archives. |
| [0032](0032-live-season-pin-official-only.md) | Live Season Pin Official-Only | Accepted | Pins live season API snapshot with hash verification; never auto-committed to git. |
| [0036](0036-operational-pin-heal.md) | Operational Tables Heal from Live Season Pin | Accepted | Auto-recovers missing or corrupted operational tables from the verified Live Season Pin. |

---

### 5. Evaluation, Statistical Rigor & Promotion Gates

| ADR | Title | Status | Summary |
|-----|-------|--------|---------|
| [0038](0038-process-points-eval-target.md) | Process Points Evaluation Target | Accepted | Evaluates underlying expected points removing match-level variance noise. |
| [0044](0044-blended-eval-target-promotion-primary.md) | Blended Eval Target as Promotion Primary | Superseded | Original promotion use replaced by [ADR 0066](0066-backtesting-and-promotion-foundation.md). [ADR 0074](0074-evaluation-reform-solver-risk-ramp-and-tiered-guards.md) assigns the blend its current historical qualification role. |
| [0046](0046-point-in-time-backtest-and-statistical-gate.md) | Point-in-Time Backtest & Statistical Gate | Amended | Zero-leakage features retained; amended by [ADR 0066](0066-backtesting-and-promotion-foundation.md) & [ADR 0069](0069-annual-rolling-validation-and-dual-tier-promotion.md) (annual rolling validation firewall replaces static `2026-27 GW6+` lock). |
| [0047](0047-two-season-promotion-gate.md) | Two-Season Promotion Gate | Amended | `S-1` + `S-2` cross-check retained; amended by [ADR 0066](0066-backtesting-and-promotion-foundation.md) & [ADR 0069](0069-annual-rolling-validation-and-dual-tier-promotion.md) (Dual-Tier `Provisional Active` + `S` validation & manual adoption). |
| [0049](0049-gate-bootstrap-060-no-min-effect.md) | Bootstrap Bar 0.60 Without Arbitrary Minimum Effect | Superseded | Search-wide error control in [ADR 0066](0066-backtesting-and-promotion-foundation.md). |
| [0054](0054-formation-constrained-xi-regret-and-playable-pool-guardrails.md) | Constrained Legal XI Regret & Playable Pool Guardrails | Amended | Constrained XI regret and squad churn retained as fast screens; amended by [ADR 0066](0066-backtesting-and-promotion-foundation.md) rolling net-score primary. |
| [0062](0062-non-catastrophic-segment-loss-promotion-guardrail.md) | Non-Catastrophic Segment Loss Guardrail | Amended | Continuous segment loss floors integrated into [ADR 0066](0066-backtesting-and-promotion-foundation.md) multi-season protocol and substantive guards. |
| [0064](0064-promotion-gate-and-evaluation-rigor-overhaul.md) | Promotion Gate & Evaluation Rigor Overhaul | Amended | Warm-seeded confirmation and non-wrapping MBB (L=5) retained; amended by [ADR 0066](0066-backtesting-and-promotion-foundation.md) & [ADR 0069](0069-annual-rolling-validation-and-dual-tier-promotion.md) (`S-1`/`S-2` filter -> Dual-Tier `S` validation). |
| [0066](0066-backtesting-and-promotion-foundation.md) | Backtesting and Promotion Foundation | Amended | Replay and evidence foundation. [ADR 0069](0069-annual-rolling-validation-and-dual-tier-promotion.md) replaces §8 and static holdout. [ADR 0074](0074-evaluation-reform-solver-risk-ramp-and-tiered-guards.md) amends §1 and §7 for historical qualification and solver risk. |
| [0068](0068-two-axis-pre-execution-candidate-review.md) | Two-Axis Pre-Execution Candidate Review Protocol | Accepted | Mandatory 3-subagent team per candidate (Implementer, Reviewer A Spec/Math, Reviewer B Standards/Arch) with bounded 3-round repair loop and atomic checkpoints. |
| [0069](0069-annual-rolling-validation-and-dual-tier-promotion.md) | Annual Rolling Validation & Dual-Tier Promotion Governance | Amended | Annual firewall, frozen finalist slate, and active-season checkpoints. [ADR 0070](0070-weekly-planner-selection-and-champion-adoption.md) updates weekly selection and adoption. [ADR 0074](0074-evaluation-reform-solver-risk-ramp-and-tiered-guards.md) updates historical qualification only. |
| [0070](0070-weekly-planner-selection-and-champion-adoption.md) | Weekly Transfer Planner Selection and Champion Adoption | Amended | Weekly points-based model selection, sparse GW15/GW30/GW38 certification, GitHub-native Adoption Review Issue + Environment approval, App reserved merge, and $0 public parity (live rollout disabled). Pilot Gate 9 readiness amended by [ADR 0077](0077-champion-adoption-gate9-pilot-attestation.md). |
| [0071](0071-certified-solver-budget-and-milp-qualification-calibration.md) | Certified Solver Budget & Rolling-MILP Qualification Calibration | Amended | Certified 600s solver ceiling and batch-before-freeze slate discipline. [ADR 0074](0074-evaluation-reform-solver-risk-ramp-and-tiered-guards.md) updates historical qualification, rolling guardrails, and ranking. |
| [0072](0072-dashboard-minutes-cascade-and-split-backtesting.md) | Dashboard Minutes Cascade Parity & Split Backtesting | Amended | Dashboard/CSV/CLI minutes parity and diagnostic Oracle Participation State. [ADR 0073](0073-internal-minutes-baseline-v2-and-causal-availability-history.md) adds Causal Availability History and Layer 2 fixes. |
| [0073](0073-internal-minutes-baseline-v2-and-causal-availability-history.md) | Internal Minutes Baseline v2, Causal Availability History & Layer 1 Pure-History Screen | Amended | Causal Availability History and Layer 2 baseline fixes. [ADR 0074](0074-evaluation-reform-solver-risk-ramp-and-tiered-guards.md) updates the Layer 2 qualification gate. |
| [0074](0074-evaluation-reform-solver-risk-ramp-and-tiered-guards.md) | Evaluation Reform, Capped xMins Risk Ramp & Tiered Projection Guards | Amended | Bundle Pool routing amended by [ADR 0075](0075-bundle-pool-admission-and-subset-selection.md); Layer 1 `S-2` filter amended by [ADR 0076](0076-s2-two-path-non-inferiority-and-forecast-fidelity-gate.md). Historical paired decision value, multi-calendar guardrail, projection guard tiers, and capped xMins risk ramp. Active-season confirmation remains under [ADR 0069](0069-annual-rolling-validation-and-dual-tier-promotion.md) and [ADR 0070](0070-weekly-planner-selection-and-champion-adoption.md). |
| [0075](0075-bundle-pool-admission-and-subset-selection.md) | Bundle Pool admission and subset selection | Accepted | Positive Development levers, predeclared subsets, and freeze before Historical Filter. |
| [0076](0076-s2-two-path-non-inferiority-and-forecast-fidelity-gate.md) | Layer 1 `S-2` Two-Path Non-Inferiority and Forecast Fidelity Gate | Accepted | Layer 1 `S-2` passes via superiority (`> 0`) or non-inferiority (`t >= -1.50`) + `points_mse` 95% improvement (`ci_upper < 0`) with mandatory `K=3`. |
| [0077](0077-champion-adoption-gate9-pilot-attestation.md) | Champion Adoption Gate 9 Pilot Attestation Policy | Accepted | Gate 9 passes via >=15-GW empirical prefix or hydrated non-live prefixes + verified positive throwaway pilot attestation (`champion-adoption-pilot-attestation.json`), keeping production `empirical_admission` strict. |

## Chronological Index (0001–0077)

See [Decisions by Subsystem](#decisions-by-subsystem) for the complete catalog, ordered by ADR number within each group.
