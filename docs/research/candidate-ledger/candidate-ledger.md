# Candidate Ledger

Use before proposing, revisiting, or bundling a Candidate lever and after every evaluation. The [CSV](candidate_ledger.csv) is the live record of mechanisms, baselines, results, evidence, and revisit dates.

## Screen a lever

1. Search the CSV by mechanism, model or variant ID, and related terms. For example, run `rg -in 'hdecay|starter.tenure' docs/research/candidate-ledger/candidate_ledger.csv`. A new name, wider clamp, retuned grid, or different stack order can still be the same mechanism. Record the closest row and how the proposal differs.
2. **Honor the Dead Lever lock.** When `status=dead` and `revisit_after` is in the future or `never`, exclude that mechanism from rebuilding, sweeps, smoke tests, gates, and bundles unless the user explicitly overrides the lock. A new Champion, season, harness, or feature repair does not unlock a lever. On or after a dated lock expires, cite the old row and explain what changed before retesting.
3. Read the matching row's `result` and `evidence_path` for the tested configuration, baseline, protocol, and any spent `S-2` look. A previous delta applies to its recorded baseline. Lock expiry, lock removal, and a status without a lock leave spent looks spent. Treat `shipped` mechanisms as already used in their recorded production scope. Screen every bundle member individually.

## Record an attempt

1. Record the scientific verdict in the linked evidence (`pass`, `fail`, `inconclusive`, or `invalid`). Assign the ledger status using the definitions below.
2. Add or update one CSV row per lever or exact bundle in the same checkpoint as its evidence. Fill `lever`, `tried_as`, `baseline`, `result`, `evidence_date`, and repo-relative `evidence_path`. Preserve earlier outcomes, dates, and evidence links in the linked research record when updating a row. Record bundle outcomes on their own row so locks and qualification apply only to the evaluated unit.
3. Set `revisit_after` to the evidence date plus one year for a demonstrated regression or calibrated material-harm breach, or `never` for structural prediction-time leakage. Leave it blank for every other status. Run `uv run pytest tests/test_candidate_ledger.py`. Update the Research Index timestamp when a row moves to `shipped`.

## Ledger statuses

- **`open`** — Untested, deferred, or in development, including Development-only passes and Bundle Pool entries. Check the linked evidence and queue for next-step eligibility.
- **`historically_qualified`** — Exact Candidate or frozen bundle passed its complete historical gate, including applicable guards, or Layer 2 unit passed its applicable two-stage gate. Finalist selection and live confirmation have separate records. Reclassify older passes individually as encountered with complete evidence for their original protocol. Preserve spent looks and check current eligibility separately.
- **`shipped`** — Adopted as Champion or used in production.
- **`dead`** — Valid evidence demonstrates regression or a breach of an applicable, calibrated, predeclared material-harm floor, or the mechanism inherently requires information unavailable at prediction time.
- **`inconclusive`** — Unresolved result without demonstrated harm, such as a negative estimate with uncertainty spanning zero, a non-inert tie, a missed superiority threshold, or an inconclusive Hard Core guard. A Hard Core `INCONCLUSIVE` blocks qualification.
- **`invalid`** — Fixable contract breach, execution defect, or inert implementation. A corrected attempt can be screened again.

## Evidence by task

- **Design or evaluate a Candidate** — [Eval canon](../INDEX.md#eval-canon-session-durable) and [ADR 0074](../../adr/0074-evaluation-reform-solver-risk-ramp-and-tiered-guards.md#decisions) for historical gates, Layer 2, and guardrails. For Complementary Bundling, follow the [exploration workflow](../../../.agents/skills/explore-candidate/SKILL.md#5-iterate-to-development-screen-win-skip-in-fixed-grid-adr-0071-pre-slate-queues).
- **Confirm or adopt a finalist** — [Operator workflow](../../testing/operator-workflow.md) for the sealed Active Validation season and manual adoption.
- **Interpret a legacy lock or result** — [Legacy verdict audit](../backtesting-promotion-foundation/legacy_verdicts_audit.md) and [historical tables through 2026-12-04](../../archive/2026-12-04-candidate-ledger-tables.md). Evidence through 2026-09-28 used pre-ADR-0046 features. Check the live CSV for current disposition.
