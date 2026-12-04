# Development Candidate bundle comparison

[Registered comparison](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/292) · [ADR 0075](../../adr/0075-bundle-pool-admission-and-subset-selection.md) · [ADR 0074](../../adr/0074-evaluation-reform-solver-risk-ramp-and-tiered-guards.md)

**2026-12-05 · No selection.** Both selectable configurations missed Development qualification. No `K=3` rolling guardrail triggered. Zero Historical Filter looks. Active Validation stayed sealed. [Decision and evidence hashes](evidence/issue-292/decision.json)

## Registered batch

- Selectable full bundle: `ext_23_a24_k6` + `hdecay_070` + `ext_38_k08_d16`.
- Selectable pair: `ext_23_a24_k6` + `hdecay_070`.
- Additional full-bundle ablations: `ext_23_a24_k6` + `ext_38_k08_d16`, and `hdecay_070` + `ext_38_k08_d16`.
- Pair ablations: `ext_23_a24_k6` and `hdecay_070` alone. Replay all three standalones on the rebuilt Champion bank to verify admission and identify any additional selectable subset before the batch.

Scope: 2025–26 Development, GW1–38, identical Champion pre-states (`def_xg_shrink_challenger`). ADR 0074 one-GW Common-State Paired Decision Value, 35–65-minute risk ramp, one solver thread, zero target gap, 600-second cap. 2024–25 supplies prior seed only.

Rebuilt Champion bank: 38/38 OPTIMAL, 2,153 net points. Every Gameweek matched retained pre-state, forecast hash, evaluation identity and net points. Checkpoint IDs may differ because records bind solver certificates, including runtime. [Retained Champion scores](evidence/score_receipts/champion.csv) · [Retained common states](evidence/ext_38_k08_d16/paired/common_state_weekly_scores.csv)

## Metrics and selection

- **Realized delta**: summed Candidate minus Champion settled FPL points after hits. Higher is better. Development floor ≥0.
- **Process delta**: summed Candidate minus Champion score on process outcomes under identical pre-states. Higher is better. Reported alongside Realized and Blended.
- **Blended delta (`blend50`)**: arithmetic mean of Realized and Process deltas. Higher is better. Development floor +10 points.
- **Nonzero Gameweeks**: count of Gameweeks with a nonzero Blended delta. Higher indicates broader support. Development minimum 6.
- **Superiority p-value**: one-sided Kendall prewhitened HAC test on weekly Blended deltas. Lower supports superiority. Development maximum 0.10.
- **Leave-one-out margin**: selected configuration's Blended delta minus the Blended delta of the configuration with one member removed. Higher is better. Each margin must be strictly positive within the score comparison's `1e-12` numerical tolerance.
- **Projection guards**: ten Hard Core guards require PASS. Any FAIL among the five Micro-Event Tail guards blocks qualification. Ideal 15/15 PASS. Admitted-prefix parity must pass on GW1–7.
- **Rolling guardrail**: ADR 0074 `K=3` test on calendar-averaged weekly Realized net deltas, required for eligible configurations. Ideal PASS on full-season and all segment checks.

Choose the highest Blended delta among eligible configurations. A numerical tie favors fewer members. Bundle Pool admission uses positive Blended delta, nonnegative Realized delta and tiered projection guards under ADR 0075.

## Development results

Fresh standalone replays reproduced retained results for all three exact levers. Each passed 14/14 admitted-prefix checks and 15/15 projection guards. All three qualified for the Bundle Pool under ADR 0075. No standalone passed the Development gate, so registration added no selectable subset. [Registration](evidence/issue-292/registered_batch.json)

- `ext_23_a24_k6`: +11 Realized, +5.350 Process, +8.175 Blended. Seven nonzero Gameweeks, superiority `p=0.24937`. [Current replay](evidence/issue-292/ext_23_a24_k6/paired_summary.json) · [Prior retest](../defence-hazard-retest/s1_results.csv)
- `hdecay_070`: +4 Realized, +11.670 Process, +7.835 Blended. Three nonzero Gameweeks, superiority `p=0.16611`. [Current replay](evidence/issue-292/hdecay_070/paired_summary.json) · [Prior screen](../candidate-ideation/e1-layer1-minutes-screen.md)
- `ext_38_k08_d16`: +16 Realized, +10.500 Process, +13.250 Blended. Nine nonzero Gameweeks, superiority `p=0.18509`. All 38 fixture-projection digests matched the retained frozen standalone replay. ADR 0075 now admits this score to the pool. [Current replay](evidence/issue-292/ext_38_k08_d16/paired_summary.json) · [Prior shortlist](evidence/ext_38_k08_d16/paired/paired_summary.json) · [Earlier diagnostic](../candidate-ideation/ext38-deadline-backtest.md)

### Selectable configurations

- **Full bundle (`bundle_292_all3`)** gained +21 Realized, +14.410 Process and +17.705 Blended across 14 nonzero Gameweeks. Passed 14/14 prefix checks and 15/15 projection guards. Missed the superiority gate (`p=0.19885`). Each leave-one-out margin was positive: +0.115 for EXT-23, +12.380 for `hdecay_070`, +9.940 for EXT-38. [Paired summary](evidence/issue-292/bundle_292_all3/paired_summary.json) · [Leave-one-out evidence](evidence/issue-292/leave_one_out.json)
- **Defence plus future-start (`bundle_292_defence_minutes`)** gained +7 Realized, +8.530 Process and +7.765 Blended across eight nonzero Gameweeks. Passed 14/14 prefix checks and 15/15 projection guards. Missed the +10-point Blended floor and superiority gate (`p=0.27671`). Blended leave-one-out margins were −0.410 when adding `hdecay_070` to EXT-23 and −0.070 when adding EXT-23 to `hdecay_070`. [Paired summary](evidence/issue-292/bundle_292_defence_minutes/paired_summary.json)

### Additional ablations

- **Defence plus goals (`bundle_292_defence_goals`)** gained +8 Realized, +2.650 Process and +5.325 Blended across 11 nonzero Gameweeks, with superiority `p=0.38465`. Full bundle led by +12.380 Blended when retaining `hdecay_070`. [Paired summary](evidence/issue-292/bundle_292_defence_goals/paired_summary.json)
- **Future-start plus goals (`bundle_292_minutes_goals`)** gained +18 Realized, +17.180 Process and +17.590 Blended across ten nonzero Gameweeks, with superiority `p=0.08305`. Passed the paired Development gate and remained an ablation under the predeclared batch. Full bundle led by +0.115 Blended when retaining EXT-23. [Paired summary](evidence/issue-292/bundle_292_minutes_goals/paired_summary.json)

Both additional ablations passed 14/14 prefix checks and 15/15 projection guards. Removing EXT-23 changed clean sheets and conceded points, plus derived bonus and total points. Removing EXT-38 changed goals, plus derived bonus and total points. Removing `hdecay_070` changed 120,565 future start probabilities and 120,547 future projected minutes in each audited bundle, with zero current-Gameweek changes. [Full-bundle interactions](evidence/issue-292/bundle_292_all3/projection_interactions.json) · [Pair interactions](evidence/issue-292/bundle_292_defence_minutes/projection_interactions.json)

Scientific verdict `inconclusive` for both selectable configurations and defence plus goals. Future-start plus goals recorded a paired pass as an ablation, with its own leave-one-out and rolling evidence unevaluated. No new Dead Lever locks.

## Reproduction

Use the pinned Development mirror, seed and fixture inputs described in the [legacy shortlist reproduction](non-minutes-legacy-retest.md#reproduction). From the repository root on Windows PowerShell:

```powershell
$env:PYTHONPATH = '.;docs/research/candidate-ideation;docs/research/non-minutes-legacy-retest'
$work = '.tmp/agent/issue-292/s1'
uv run python docs/research/candidate-ideation/run_s1_replay.py --work $work --mode rolling
# Set $champion to the replay directory printed by the rolling command.
uv run python docs/research/non-minutes-legacy-retest/run_development_bundle.py --work $work --champion $champion --out .tmp/agent/issue-292/evidence
```

`registered_batch.json` binds the exact Candidate Ledger rows and admission decisions. Per-arm receipts bind the forecasts, model and protocol. `leave_one_out.json` and per-arm interaction audits document the component checks. `decision.json` binds completed evidence, including the exact generated sources. An interrupted batch can resume with the same replay inputs and output directory.
