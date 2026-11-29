# Active Task: Internal Minutes Baseline v2 & Layer 1 Pure-History Minutes Diagnostics

- **Status:** In Progress
- **Objective:** Execute Wayfinder Map #256 sequentially (Track A #257 -> Track B #258 -> Track C #259) under ADR 0073.
- **Acceptance:** Tracks #257 and #258 pass Q1 Two-Stage Dual-Win Gate on S-1 + untuned S-2 and merge to main with CLI/Dashboard parity; Track #259 completes Track B S-1 screen + bounded pure-history Layer 1 screening logged in candidate_ledger.csv.
- **Issue/Ticket:** Wayfinder Map #256 (Tracks #257, #258, #259; ADR 0073)

## Work Packet (SFDBN)

- **Status:** Track A (#257, PR #261) merged to main (Causal Availability History + C3/C4, Stage 1 win + S-1=2,207 / untuned S-2=2,308 parity); ready to start Track B (#258).
- **Files:** `features/availability_snapshots.py`, `commands/refresh_data.py`, `features/internal_xmins.py`, `features/injury_triage.py`, `tests/test_availability_snapshots.py`, `tests/test_internal_xmins.py`, `tests/test_refresh_data.py`, `docs/research/internal-minutes-baseline/track_a_v2_runner.py`, `docs/research/internal-minutes-baseline/track_a_v2_verification.csv`, `docs/adr/0073-internal-minutes-baseline-v2-and-causal-availability-history.md`, `CONTEXT.md`, `docs/agents/current-state.md`, `ROADMAP.md`
- **Decisions:** Path 1 (Layer 2 `v2` first -> Layer 1 pure-history screen). Q1 Two-Stage Dual-Win Gate (`t=0..5` state-stratified xMins + `false_start_pct` AND certified `S-1`/`S-2` rolling MILP, preserving ADR 0072; `2026-27` Solio diagnostic read-only). Track A `S-1` ablation falsified outfield `C1` (`-35` pts, `+1.545pp` false starts) and `C2 > 45m` (`-66`/`-34` pts, restored `45m`), shipping `Causal Availability History` + GKP `C3` (`89m` + `SOFT_GKP_DOUBTFUL_CURVES`) + `C4` (`status='s'` `start_rate >= 0.65` gate). Q2/Q2-rev Buckets A+B (`Track B #258`) + isolated downward-only `>900m` overflow cap toggle (D-lite). Q4 Track C screens up to 3 pure-history Layer 1 levers (`xmins_if_start`, `Trailing Start Window`, `0.5^h` decay) via Track B `S-1` before `ADR 0071`.
- **Blocked:** None
- **Next:** Pull updated main, branch `feat/internal-minutes-baseline-v2` (`git checkout main && git pull --ff-only origin main && git checkout -b feat/internal-minutes-baseline-v2`), implement Track B (#258: Bucket A healthy-only start rate + median fit_mins + selective healthy outfield starter floor, Bucket B documented-injury return recovery gated on Causal Availability History, isolated Bucket D-lite downward >900m overflow cap toggle), certify under Q1 Dual-Win Gate (`> 2,207` S-1 / `> 2,308` untuned S-2), mark ADR 0073 Accepted.

## Todo

- [x] Track A (#257, PR #261): Causal Availability History cache (`data/processed/availability_history.parquet`) + `S-1`-validated Bucket C `SP_Soft_Shield` fixes (`C3` + `C4`, outfield `C1`/`C2>45m` falsified)
- [ ] Track B (#258): Injury-aware outfield starter floor (A), documented-injury return recovery (B), optional downward overflow cap (D-lite), Q1 Dual-Win certification
- [ ] Track C (#259): Phase 2 Layer 1 Track B `S-1` screen + up to 3 pure-history levers (`ADR 0071`, `candidate_ledger.csv`)

## Blockers / Notes

- Local Solio diagnostic `data/external/solio/2026-27/gw13_2026-11-28T2323.csv` is gitignored and local-only (not synced via git); `S-1`/`S-2` empirical mirrors and `origin/availability-snapshots` are authoritative sources across devices.
- Pre-existing local `data/archive/2026-27/` working-tree updates on source device were intentionally left unstaged/uncommitted.
