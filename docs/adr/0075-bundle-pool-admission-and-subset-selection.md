# 0075 — Bundle Pool admission and subset selection

**Status** — Accepted, 2026-12-04. Amends Bundle Pool routing in [ADR 0074 §3](0074-evaluation-reform-solver-risk-ramp-and-tiered-guards.md#3-historical-qualification-thresholds-mpes-podium-rank--layer-2-dual-win-i2-269-i3-270).

The +10-point cutoff excluded levers with larger Development gains when weekly support or superiority evidence fell short. Broaden admission and predeclare subset comparisons so complementary gains can qualify under the existing bundle gate without repeated Historical Filter access.

## Development admission

- Bundle Pool admission requires valid `S-1` Common-State Paired evidence against the Confirmed Champion, `blend50 > 0`, `realized >= 0`, and passing tiered projection guards. No upper `blend50` limit, minimum nonzero Gameweeks, or superiority cutoff for pool admission.
- Standalone Development passers retain their standalone route and may participate in the same Development bundle batch. Admission and Development comparisons spend zero `S-2` looks.
- Reuse prior Development evidence when Champion, protocol, and composition scope match. Check Candidate Ledger locks and spent Historical Filter looks before reuse.

## Bundle batch and selection

1. Predeclare up to four distinct mechanisms, the full combination, the standalone-passers subset when present, and any additional subsets eligible for selection. Register each selectable configuration's leave-one-out comparisons before the batch, including comparisons for selectable reduced bundles.
2. Evaluate registered configurations against the same Champion states on `S-1`. For every multi-member configuration, require strictly higher `blend50` than each of its one-member removals. A single remaining lever uses the standalone route.
3. Among registered configurations that clear the full Development gate and applicable guardrails, select the highest `blend50`, breaking ties in favor of fewer members. This includes the standalone-passers subset. A failing full combination leaves its predeclared subsets eligible for selection.
4. Freeze the selected configuration before one untuned `S-2` look, subject to existing family and spent-look rules. Historical qualification requires the existing paired and three-calendar rolling gates. Record a bundle on its own Candidate Ledger row. Qualification applies to the exact frozen combination. Independent component use requires its own standalone qualification.

Evaluator implementation pending. Existing `bundle_pool_eligible` output reflects ADR 0074 until updated.
