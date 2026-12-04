# Development Candidate bundle comparison

[Registered comparison](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/292) · [ADR 0075](../../adr/0075-bundle-pool-admission-and-subset-selection.md) · [ADR 0074](../../adr/0074-evaluation-reform-solver-risk-ramp-and-tiered-guards.md)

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
