# 0077 — Champion Adoption Gate 9 Pilot Attestation Policy

**Status**: Accepted (2026-12-05, `/grill-with-docs` session; Wayfinder Map [#297](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/297) / [[G1] #300](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/300)).

**Amends**: [ADR 0070](0070-weekly-planner-selection-and-champion-adoption.md) Gate 9 (`admissible_historical_passing_fixture` pilot readiness criterion in `commands.inventory_pilot_fixture` / `commands.manage_champion_adoption`).

**Preserves**: 100% of active-season `S` (`2026-27`) confirmation (`validation_fplcache`, `empirical_admission=True`, `GW15`/`GW30`/`GW38`, `FWER <= 0.05`, all 15 mandatory projection guards, `EVALUATOR_REVISION_PATHS` digest `243962e5...`, manual Environment approval, and fail-closed rejection of synthetic bundles in production).

---

## Context

In [pilot-fixture-inventory.md](../testing/pilot-fixture-inventory.md), non-live historical empirical prefixes stop before `GW15` (`2025-26` at `GW1..7`, `2024-25` at `GW1..1`, `2023-24` at `0`) due to missing upstream pre-deadline `vaastav` commits. Retroactive receipts are unrecoverable without fabricating provenance (prohibited by [ADR 0069](0069-annual-rolling-validation-and-dual-tier-promotion.md)), and `2026-27` (`S`) is quarantined from test-fixture construction. Consequently, Gate 9 (`has_admissible_historical_gw15_passing_fixture`) stayed permanently `blocked` even though the statistical verifier (`20,000` trials, `243962e5...`) and local acceptance harness (`tests/test_pilot_acceptance_harness.py`) are already verified, leaving only live GitHub workflow plumbing (`Adoption Review Issue` lifecycle, App `5858656` reserved merge, and `StaleCheckoutError`) to prove in `[T3]`.

---

## Decisions

### 1. Two-Path Gate 9 Readiness (`commands/inventory_pilot_fixture.py`, `commands/manage_champion_adoption.py`)

Gate 9 (`admissible_historical_passing_fixture`) in `production-preflight` passes iff either **Path A** (original `>=15`-GW non-live empirical prefix + sealed slate + certified protocol, available post-`2026-27` rollover) **OR Path B (Pilot Attestation)** is satisfied:

1. **Hydrated non-live empirical prefixes verified:** Every non-seed season with a `dev_mirror_*_manifest.json` (`2025-26 GW1..7`, `2024-25 GW1`) has `local_blobs_hydrated == True`, `settled_outcomes_zero_diff == True`, and `ledger_mismatch_rows == 0`.
2. **Certified sparse confirmation intact:** `certification_artifacts_verified == True` (exact `243962e5...` digest and zero `EVALUATOR_REVISION_PATHS` drift).
3. **Committed machine-readable pilot attestation valid (`docs/testing/champion-adoption-pilot-attestation.json`):**
   - `schema_version == 1`
   - `pilot_scope == "isolated_throwaway_parity_repo"`
   - `production_empirical_admission_untouched is True`
   - Boolean verifications all `True`: `adoption_review_issue_lifecycle_verified`, `reserved_atomic_merge_verified`, `stale_checkout_guard_verified`, `pilot_repo_retired`
   - Provenance fields valid: non-empty `pilot_repo` (distinct from production `JubileeZ/fpl-jubilee-ascent`), `source_commit_sha`, `adoption_pr_run_id`, `merge_commit_sha`, 64-hex `receipt_sha256`, and integer `review_issue_number > 0`.

### 2. Production `empirical_admission` Unchanged

Production confirmation (`commands.evaluate_model_promotion`, `commands.produce_validation_evidence`, `backtesting/promotion_evidence.py`) remains strictly unchanged: synthetic bundles (`empirical_admission=False`) remain hard-rejected for production adoption, and `CHAMPION_ADOPTION_LIVE_ENABLED` stays `false` until `10/10` preflight and explicit operator sign-off (`[T4]`).

---

## Consequences

- Unblocks `[T3]` positive throwaway GitHub pilot verification and `10/10` `production-preflight` readiness during `2026-27` without weakening any production statistical or empirical-admission safeguard.
- Fails closed whenever the attestation JSON is missing, malformed, unretired, or uses production repo/unverified provenance.
