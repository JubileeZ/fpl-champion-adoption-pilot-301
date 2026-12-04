# FPL-Jubilee-Ascent - Project Roadmap

Active work and pending decisions. Shipped behavior and rollout gaps → [Current implementation state](docs/agents/current-state.md).

## Active work

Top priority — [Evaluation Reform, Solver Risk-Floor Decoupling & Candidate Governance (#263)](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/263). Historical qualification follows [ADR 0074](docs/adr/0074-evaluation-reform-solver-risk-ramp-and-tiered-guards.md). 2026-27 remains sealed for active validation. Live adoption outside this map.

- [x] **Re-evaluate Layer 2 and Layer 1 minutes.** Layer 2 Buckets A/B/D-lite failed gated `S-2` paired despite passing `S-1`; defaults kept `False`. Layer 1 bounded screen admitted `hdecay_070`, `xmins_robust_med`, `m1_gkp_soft_w50` to `S-1` Bundle Pool (`tsw_prior_s025` `inconclusive`). [E1 #271](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/271) · [Layer 2](docs/research/internal-minutes-baseline/internal-minutes-baseline.md) · [Layer 1](docs/research/candidate-ideation/e1-layer1-minutes-screen.md)
- [x] **Screen agreed scoring-rate hypotheses on Development Season.** Causal `S-1` screens found MID Opta `xA` calibrated (`+0.000527` vs `+0.010079` official excess) with no repeatable official-assist gain (`late` MSE `+0.000088`), and `>£7.5m` FWD `SGW` overprediction non-persistent (`-0.008504` on Haaland LOFO drop) / sparse (`2` players top-10%); neither advances (`inconclusive`, `0` `S-2` looks). [Decision #283](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/283#issuecomment-7376075349) · [D2 evidence](docs/research/champion-component-gap/d2-component-gap.md) · [#283 screens](docs/research/champion-component-gap/scoring-rate-screens-283.md)
- [ ] **Decide first Complementary Bundle.** `#283` scoring-rate screens did not advance; test the 3 eligible `#271` minutes levers (`hdecay_070`, `xmins_robust_med`, `m1_gkp_soft_w50`) via `S-1` leave-one-out checks and one frozen `S-2` Historical Filter look if `S-1` MPES passes. [Map #263](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/263) · [Candidate Ledger](docs/research/candidate-ledger/candidate-ledger.md)

## Deferred work

- **Champion adoption rollout.** Resume after historical qualification yields finalists. Obtain authentic non-live passing fixture or defer to prospective 2027-28 GW1–15 capture. Complete positive live pilot verification, slate freeze, 10/10 preflight, and operator sign-off. [Rollout gaps](docs/agents/current-state.md#open-gaps) · [Pilot report](docs/testing/champion-adoption-pilot-report.md)
- **Checkpoint automation and rollover.** Decide optional collector → replay → adoption-request chaining. Resolve GW38 finalist carryover before next rollover and register 2027-28 native rules and protocol hash when official rules land. [ADR 0069](docs/adr/0069-annual-rolling-validation-and-dual-tier-promotion.md) · [Operator workflow](docs/testing/operator-workflow.md)

## Completed milestones and evidence

- **Evaluation reform foundation.** D1 risk-floor diagnosis, G1/G2 decisions, I1–I3 implementation, D2 exact-participation diagnosis, and scoring-rate hypothesis selection. [Map #263](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/263) · [Solver and baseline evidence](docs/research/eval-variance-decomposition/eval-variance-decomposition.md) · [D2 results](docs/research/champion-component-gap/d2-component-gap.md)
- **Minutes Cascade and Internal Minutes Baseline v2.** Dashboard/CLI parity, Oracle Participation State diagnostics, and Causal Availability History shipped; E1 (`#271`) confirmed Layer 2 Buckets A/B/D-lite stay opt-in `False` after failing gated `S-2` paired. [Map #249](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/249) · [Map #256](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/256) · [Verification and ablations](docs/research/internal-minutes-baseline/internal-minutes-baseline.md) · [Track C results](docs/research/candidate-ideation/m1-gkp-solo-qualification.md) · [Layer 1 screen](docs/research/candidate-ideation/e1-layer1-minutes-screen.md)
- **Solver and test performance.** Exact-optimality replay improvements, shared test setup, and responsive live solving. [Map #235 closeout](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/240#issuecomment-7137883224) · [Replay benchmarks](docs/adr/0071-certified-solver-budget-and-milp-qualification-calibration.md)
- **Champion adoption infrastructure.** Protected request and approval, portable evidence, sparse certification, and isolated pilot checks. [Map #190](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/190) · [Implementation spec](docs/product/champion-adoption-implementation.md) · [Pilot and preflight evidence](docs/testing/champion-adoption-pilot-report.md)
- **Annual Rolling Validation and Dual-Tier serving.** Season lifecycle, point-in-time lineage, empirical replay, checkpoint evaluator, and initial candidate search. [Map #184](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/184) · [Map #174 engineering foundations](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/174) · [Pre-slate search](docs/research/candidate-ideation/pre-slate-search-2026-11-21.md)
- **Backtesting and promotion foundation.** Causal admissions, native replay, ownership anchor, projection safeguards, registry, and manual adoption boundary. [ADR 0066](docs/adr/0066-backtesting-and-promotion-foundation.md) · [Delivery and verification record](docs/testing/foundation-delivery.md)

## Implementation Phases

- **Phase 1 — Infrastructure and authentication.** Repository scaffold, FPL authentication, and developer checks. [Commands and setup](README.md) · [Playwright OAuth decision](docs/adr/0012-updated-playwright-fpl-oauth-flow.md)
- **Phase 2 — Ingestion and archiving.** Live refresh, season snapshots, Official FPL dataset boundary. [Data dictionary](docs/data_dictionary.md) · [Live Season Pin decision](docs/adr/0032-live-season-pin-official-only.md)
- **Phase 3 — Pluggable modeling and backtesting.** Feature Contract, fixture-first projections, model catalog, and evaluation. [Model catalog](docs/model_name.md) · [Projection contract decision](docs/adr/0006-fixture-first-projection-contract.md)
- **Phase 4 — Solver.** Vendored HiGHS MILP, multi-period transfer optimization, exports. [Solver decision](docs/adr/0030-vendor-open-fpl-solver-highspy.md)
- **Phase 5 — New-season readiness.** Prior-Season Seed, Cold-Start, component projections, and Modified FDR. [Component projection decision](docs/adr/0003-reconstruct-points-from-event-components.md) · [Cold-Start boundary](docs/adr/0024-this-season-evidence-shrinkage.md)
- **Phase 6 — Evaluation rigor.** Warm confirmation, legal XI, playable-pool masks, and statistical guardrails. [Map #166](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/166) · [ADR 0064](docs/adr/0064-promotion-gate-and-evaluation-rigor-overhaul.md)

[Historical session logs](docs/archive/2026-11-18-session-history.md) · [Documentation map](docs/README.md) · [Verification gate](docs/testing/README.md)
