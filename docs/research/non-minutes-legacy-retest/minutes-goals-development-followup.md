# Future-start and goals Development follow-up

[Registered follow-up #294](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/294) · [Original comparison #292](development-bundle-comparison.md) · [ADR 0075](../../adr/0075-bundle-pool-admission-and-subset-selection.md)

## Registration and paired evidence

Sole selectable configuration `bundle_292_minutes_goals` combines `hdecay_070` and `ext_38_k08_d16`. Both exact singleton removals registered. #292 classified this pair as an ablation. #294 prospectively registered the pair for rolling qualification after observing the #292 paired result. Parameters fixed at #292 values.

Verified #292 receipt hashes, exact source and model versions, current `def_xg_shrink_challenger` baseline, protocol hash, and shared 2025–26 GW1–38 Champion pre-states. Reused paired evidence for all three arms. Pair scored +18 Realized, +17.180 Process, and +17.590 Blended. Paired superiority `p=0.08305` across ten nonzero Gameweeks. Passed 14/14 prefix checks and 15/15 projection guards. [Paired score and verdict](evidence/issue-292/bundle_292_minutes_goals/paired_summary.json) · [Original receipt manifest](evidence/issue-292/decision.json)

- Remove future-start. Goals alone scored +13.250 Blended. Pair margin +4.340, PASS.
- Remove goals. Future-start alone scored +7.835 Blended. Pair margin +9.755, PASS.

Blended points equal mean of Realized and Process deltas against Champion. Higher is better. Each leave-one-out margin equals pair Blended delta minus the corresponding singleton Blended delta, with strictly positive margin required. [Selection rule](../../adr/0075-bundle-pool-admission-and-subset-selection.md)

## Three-calendar rolling guardrail

**PASS.** All 228 weekly solves certified optimal at one thread, zero target gap, 600-second cap, and 35–65 minute risk ramp. [Decision and receipt hashes](evidence/issue-294/decision.json)

- Early wildcard (GW5). Pair 2,149 vs Champion 2,153 net points, delta −4. [Early receipts](evidence/issue-294/early_wildcard.json)
- Mid wildcard (GW9). Pair 2,232 vs Champion 2,115, delta +117. [Mid receipts](evidence/issue-294/mid_wildcard.json)
- Late wildcard (GW14). Pair 2,189 vs Champion 2,176, delta +13. [Late receipts](evidence/issue-294/late_wildcard.json)

Rolling Realized net points equal settled FPL points less hit costs. Calendar delta equals pair net points minus Champion net points. Higher is better. Three-calendar mean +42 net points. Full-season HAC `t=1.1923`, above harm cutoff −1.50. Mean weekly deltas for cold start, early/mid, and late segments were +1.833, +0.956, and +1.070, all above respective harm thresholds −7.143, −2.951, and −2.622. [Guardrail protocol](../../adr/0074-evaluation-reform-solver-risk-ramp-and-tiered-guards.md#4-data-driven-multi-calendar-rolling-guardrail-i2-269)

Exact composition frozen after Development pass. Historical Filter family registration and look remain pending. Zero Historical Filter looks spent. Active Validation sealed. [Development freeze](evidence/issue-294/development_freeze.json) · [Leave-one-out receipts](evidence/issue-294/leave_one_out.json)

## Reproduction

From repository root with 2025–26 pinned mirror inputs and 2024–25 prior seed available, use the existing [Development input instructions](non-minutes-legacy-retest.md#reproduction). Reuse requires the raw source and protocol identities recorded by the Windows #292 checkout, including checkout line endings. Work directory retains reusable checkpoints while run is in progress. Add `--verify-only` to verify and export registration and paired comparisons without running the solver.

```powershell
$env:PYTHONPATH = '.;docs/research/candidate-ideation;docs/research/non-minutes-legacy-retest'
uv run python docs/research/non-minutes-legacy-retest/run_minutes_goals_followup.py --work .tmp/agent/issue-294/s1 --out .tmp/agent/issue-294/evidence
```
