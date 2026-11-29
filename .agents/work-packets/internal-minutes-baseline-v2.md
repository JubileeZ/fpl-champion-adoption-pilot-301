# Active Task: Internal Minutes Baseline v2 & Layer 1 Pure-History Minutes Diagnostics

- **Status:** In Progress
- **Objective:** Execute Wayfinder Map #256 sequentially (Track A #257 -> Track B #258 -> Track C #259) under ADR 0073.
- **Acceptance:** Tracks #257 and #258 pass Q1 Two-Stage Dual-Win Gate on S-1 + untuned S-2 and merge to main with CLI/Dashboard parity; Track #259 completes Track B S-1 screen + bounded pure-history Layer 1 screening logged in candidate_ledger.csv.
- **Issue/Ticket:** Wayfinder Map #256 (Tracks #257, #258, #259; ADR 0073)

## Work Packet (SFDBN)

- **Status:** Track A (#257, PR #261) + Track B (#258, local commit on `feat/internal-minutes-baseline-v2`) complete; ready for Track C (#259).
- **Files:** `features/availability_snapshots.py`, `commands/refresh_data.py`, `features/internal_xmins.py`, `features/injury_triage.py`, `commands/injury_triage.py`, `tests/test_availability_snapshots.py`, `tests/test_internal_xmins.py`, `tests/test_injury_triage.py`, `tests/test_refresh_data.py`, `docs/research/internal-minutes-baseline/track_a_v2_runner.py`, `docs/research/internal-minutes-baseline/track_a_v2_verification.csv`, `docs/research/internal-minutes-baseline/track_b_v2_runner.py`, `docs/research/internal-minutes-baseline/track_b_v2_verification.csv`, `docs/research/internal-minutes-baseline/2026_27_solio_diagnostic.csv`, `docs/research/internal-minutes-baseline/internal-minutes-baseline.md`, `docs/research/INDEX.md`, `docs/adr/0073-internal-minutes-baseline-v2-and-causal-availability-history.md`, `CONTEXT.md`, `docs/agents/current-state.md`, `ROADMAP.md`
- **Decisions:** Path 1 (Layer 2 `v2` first -> Layer 1 pure-history screen). Q1 Two-Stage Dual-Win Gate (`t=0..5` state-stratified xMins + `false_start_pct` AND certified `S-1`/`S-2` rolling MILP, preserving ADR 0072; `2026-27` Solio diagnostic read-only). Track A shipped `Causal Availability History` + `C3`/`C4` (`S-1=2,207`, `S-2=2,308`). Track B implemented modular `InternalMinutesV2Config` + Buckets A/B/D-lite + CLI/Dashboard `synthesize_xmins_override` parity, falsified all Layer 2 healthy-outfield lifts on `S-1` Q1 MILP (`bucket_a_only 2,199`, `bucket_a_cons_t1 2,207` tie, `bucket_b_only 2,157`, `bucket_b_cons 2,118`, `bucket_ab 2,165`, `bucket_ab_dlite 2,175`, `dlite_only 2,201`), kept opt-in defaults `False` restoring exact `S-1=2,207` / `S-2=2,308` parity, and marked ADR 0073 `Accepted`. Q4 Track C screens up to 3 pure-history Layer 1 levers (`xmins_if_start`, `Trailing Start Window`, `0.5^h` decay) via Track B `S-1` before `ADR 0071`.
- **Blocked:** None
- **Next:** Merge Track B PR (`#258`), then start Track C (#259): run `commands.evaluate_minutes --horizon` on `S-1` and screen up to 3 isolated pure-history Layer 1 levers strictly outside `models/` before `ADR 0071` Win-Both + `candidate_ledger.csv`.

## Todo

- [x] Track A (#257, PR #261): Causal Availability History cache (`data/processed/availability_history.parquet`) + `S-1`-validated Bucket C `SP_Soft_Shield` fixes (`C3` + `C4`, outfield `C1`/`C2>45m` falsified)
- [x] Track B (#258): Injury-aware outfield starter floor (A), documented-injury return recovery (B), downward overflow cap (D-lite) tested & falsified under Q1 MILP (opt-in `False` default preserving `S-1=2,207` / `S-2=2,308`), CLI/Dashboard parity wired, ADR 0073 `Accepted`
- [ ] Track C (#259): Phase 2 Layer 1 Track B `S-1` screen + up to 3 pure-history levers (`ADR 0071`, `candidate_ledger.csv`)

## Blockers / Notes

- Local Solio diagnostic `data/external/solio/2026-27/gw13_2026-11-28T2323.csv` is gitignored and local-only (not synced via git); `S-1`/`S-2` empirical mirrors and `origin/availability-snapshots` are authoritative sources across devices.
- Pre-existing local `data/archive/2026-27/` working-tree updates on source device were intentionally left unstaged/uncommitted.
