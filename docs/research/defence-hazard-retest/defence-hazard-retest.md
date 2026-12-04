# EXT-23 and EXT-33 Development retest

**Date:** 2026-12-04

**Disposition:** 0 standalone finalists, 2 alternative EXT-23 Bundle Pool configurations, 0 Historical Filter looks.

All 12 frozen variants replayed against `def_xg_shrink_challenger` on 2025–26 GW1–38 under ADR 0074. Champion rolling bank: 2,153 net points. One-GW comparisons use the Champion's causal pre-deadline squad states. All arms passed admitted prefix parity, 14/14 per comparison. Each arm's receipts bind the reviewed source, model version, protocol, guard results and score summaries. [Ranked results](s1_results.csv)

- **EXT-23:** `ext_23_a24_k6` led with +8.175 blended, +11 realized, superiority p=0.2494. `ext_23_a18_k6` followed with +6.180 blended, +8 realized, p=0.2788. Both qualify for the Bundle Pool as alternative parameterizations of the same mechanism. `ext_23_a20_k4` reproduced its prior −1.290 blended and 0 realized. [Best arm](evidence/ext_23_a24_k6/paired_summary.json) · [Prior shortlist](../non-minutes-legacy-retest/non-minutes-legacy-retest.md)
- **EXT-33:** `ext_33_a22_r25_k8` and `ext_33_a26_r20_k10` tied at −0.165 blended, +1 realized, p=0.5078. All six missed the Development gate. [Best tied arm](evidence/ext_33_a22_r25_k8/paired_summary.json)

## Review

Independent spec/math and architecture reviews. Both sources passed static feature and leakage audits. EXT-23 replay uses the historical weighting `(1−w)z_fdr + z_opp`, which differs from the dossier's FDR-only formula. EXT-33 matches its fixed grid and prescribed convex blend. For that grid, early weight can reach one third and the easy-fixture slope can reach 0.0726. Both implementations remove the inherited hard-fixture penalty and scale a concession input that can already include the builder's opponent adjustment. Results apply to those frozen implementations. [EXT-23 source](../candidate-ideation/prototypes/ext_23/prototypes.py) · [EXT-33 source](../candidate-ideation/prototypes/ext_33/prototypes.py)

## Metrics and gate

- **Realized / process delta:** Candidate minus Champion summed weekly realized or process points on common states. Higher is better. Realized benchmark ≥0 points.
- **Blended delta:** Arithmetic mean of realized and process deltas. Higher is better. Standalone benchmark ≥+10 points.
- **Nonzero Gameweeks:** Weeks with nonzero blended delta. Higher supplies more observed decision support. Standalone minimum 6.
- **Superiority p:** One-sided HAC test on the weekly blended deltas. Lower supports superiority. Standalone maximum 0.10.
- **Projection guards:** Ten Hard Core guards require PASS. Five Micro-Event Tail guards block on FAIL. Ideal 15/15 PASS. [ADR 0074](../../adr/0074-evaluation-reform-solver-risk-ramp-and-tiered-guards.md)

No eligible standalone arm triggered K=3, S-2, active validation or adoption preparation.
