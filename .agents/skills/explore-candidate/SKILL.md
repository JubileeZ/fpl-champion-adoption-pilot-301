---
name: explore-candidate
description: FPL modeler orchestrator that hunts a Model Candidate to replace the Champion via backtest gate wins. Runs AFK as a /goal; spawns ≤5 subagents to smoke-test leakage-audited prototypes, stacks verified winners, builds Candidate, gates it on dev + confirmation seasons, queues adoption for human. Use when user says explore candidate, beat/replace Champion, hands a model idea to prototype, or points at an idea queue CSV.
disable-model-invocation: true
---

# Explore Candidate

Goal: qualify Candidate finalist(s) beating Model Champion (`config/model_selection.json` `champion`) under [ADR 0069](../../../docs/adr/0069-annual-rolling-validation-and-dual-tier-promotion.md), [ADR 0070](../../../docs/adr/0070-weekly-planner-selection-and-champion-adoption.md), [ADR 0071](../../../docs/adr/0071-certified-solver-budget-and-milp-qualification-calibration.md), and [ADR 0074](../../../docs/adr/0074-evaluation-reform-solver-risk-ramp-and-tiered-guards.md) (`S-1` Dev `1-GW` Paired Decision Value `blend50 >= +10.0`, `>= 6` nonzero GWs, `p_sup <= 0.10`, `realized >= 0.0`, `K=3` Multi-Calendar Rolling Guardrail, `10/5` Guard Tiers under `[35m, 65m]` Capped xMins Risk Ramp -> single untuned `S-2` Filter look -> `M = 1` default sealed slate -> `GW15`/`GW30`/`GW38` `<= 5%` FWER confirmation on quarantined `S`).

**ADR 0069 / ADR 0071 / ADR 0074 Historical Qualification Contract (`#268`–`#270`):**
- Use `smoke.py --audit_only` for static zero-leakage / `FEATURES` manifest audits only. Legacy `smoke.py` (`EVAL_TARGET = "blended_points"`, `-0.25/-0.15/-0.13` regret floors) is historical diagnostic only.
- Execute pre-slate qualification **sequentially** (one HiGHS arm at a time, `600s` `target_gap=0.0` `threads=1` under `[35m, 65m]` Capped xMins Risk Ramp `xmins_ramp_width=30.0`): compute **`1-GW` Common-State Paired Decision Value** (`blend50` primary + `Realized >= 0.0` co-check; `S-1` MPES `>= +10.0` pts, `>= 6` nonzero-delta GWs, `p_sup <= 0.10`; 10 Hard Core guards `PASS` [INCONCLUSIVE blocks without `dead` lock], 5 Micro-Event Tail guards `FAIL`-only) -> `audit_historical_prefix.py` -> single frozen `S-2` Filter look (`<= 1` variant per family, `blend50 > 0.0` & `realized >= 0.0`) -> `K=3` `Multi-Calendar Rolling Guardrail` (`t_season < -1.50` / `-2.5 SE` `cold_start` / `-2.0 SE` `early_mid`/`late`) on both `S-1` and `S-2`.
- Obey **batch-before-freeze** and **Complementary Bundling (`[G2] #266`)**: fixed dossier grids (no `±10%` sweeps or unapproved stacking); keep all prototypes in `docs/research/<topic slug>/prototypes/<lane>/prototypes.py` (never touch `models/` mid-batch — rotates `core_closure_hash()`); rank all qualified finalists (`<= 2`, `M=1` default) via `0.3*S1_paired_blend50 + 0.7*S2_paired_blend50` (tie-break `-delta_s2_paired_realized, candidate_name`).
- Separate **4 scientific verdicts** (`pass`, `fail`, `inconclusive`, `invalid`) from **6 ledger statuses** (`open`, `historically_qualified`, `shipped`, `dead`, `inconclusive`, `invalid`): only demonstrated regression/calibrated material-harm floor breach earns 1-year `dead` lock (or `revisit_after=never` leakage). Negative point estimate, missed superiority bar, tie, or `INCONCLUSIVE` guard alone never earns `dead` (Hard Core `INCONCLUSIVE` still blocks qualification). Lifting a lock confers neither historical qualification nor another `S-2` look.

**Authority boundary:** Legacy smoke `pass`/`FAIL`, oracle gates and blended-XI comparisons = development diagnostics. They cannot establish scientific Pass, final confirmation, adoption readiness or a new Dead Lever lock. Final verdict uses verified rolling replay evidence, declared projection guards, approved statistical protocol and immutable confirmation registration through the shared evaluator. Follow [operator workflow](../../../docs/testing/operator-workflow.md). Synthetic evidence cannot authorize production adoption; missing empirical admission → wait. Existing Dead Lever locks remain unchanged.

## Run contract (AFK by default)

Runs unattended (Ralph-style loop). Human enters only at Human Gates and Exit.

LLM references in prompts, reports, filenames, and documentation: specialist role, date, source artifact; omit fixed provider, product, model, and version names. Preserve exact FPL projection-model identifiers.

- **Arm goal.** First invocation in conversation, no goal active: call `CreateGoal` once (per `/goal` contract) with objective:
  `explore-candidate <scope or "dual-lane">: frozen Candidate with verified ADR 0066 evidence and registered confirmation, adoption queued in Human Queue — or scope exhausted with every attempt recorded. Smoke diagnostics alone cannot satisfy gate. State: .agents/work-packets/explore-candidate-<slug>.md`
  Goal already active → skip. `CreateGoal` unavailable → continue without goal; packet = state. Then start step 0 same turn.
- **Disk = memory.** Chat is not state. Work Packet `.agents/work-packets/explore-candidate-<slug>.md` (from `.agents/work-packet.md.tmpl`) holds: mode, scope, current step, round, per-lane mechanism / grid / best smoke row, ledger verdicts, `## Human Queue`. Update packet after every step; iteration ends with `Next` = exact next action.
  - **Slug:** Queue = queue CSV's parent folder name (default `candidate-ideation` for `docs/research/candidate-ideation/idea_queue.csv`, or e.g. `component-model-ideas`); Scoped / Dual-lane = topic slug fixed at step 0. Same invocation args → same packet path.
  - **Bind:** invoking this skill = user naming Packet ID `explore-candidate-<slug>` (AGENTS.md Bind satisfied). Packet exists → Bind + resume at `Next` (never re-create from template); else create.
  - **Scratch** `.tmp/agent/explore-candidate/` persists across iterations and interruptions; exempt from end-of-turn scratch cleanup. Deleted only at Exit (a)/(b).
- **Resume after interruption** (quota, chat death, kill). Every invocation, step 0 first:
  1. `pgrep -fl smoke.py` → running run for this packet = wait for it (poll output file); never launch duplicate.
  2. Lane `smoke.csv` holds every grid variant for current Champion (`champion` column) → lane done; go step 4 for it. Partial or missing → re-dispatch lane with same `prototypes.py` + same `--out`: smoke.py skips variants already in `--out` (same season / Champion / GW range) and appends each row as it finishes.
  3. Queue rows `status` = `in-progress-b<N>` = resume batch N first, before new rows.
  4. Champion (`config/model_selection.json`) differs from packet's recorded Champion → prior smoke rows = hints only; re-smoke on new Champion.
- **Never block mid-run.** No `AskQuestion` before Exit. Decision needing human → append to `## Human Queue` (question · options · default taken · evidence path) → take default → continue. Harness/gate crash (traceback, not verdict) ≠ FAIL: queue traceback + command, no ledger verdict; blocks that step only.
- **Human Gates & Checkpoints** (AFK never executes without explicit user prompt): `config/model_selection.json` edit · `commands.evaluate_model_promotion --adopt` · Dead-row override · `git push` · Champion-change ADR acceptance (draft allowed, status Proposed). Note: Local atomic Git commit checkpoints per candidate lane (`chore(candidate): ...`) are explicitly authorized after `bash tests/verify.sh` passes (ADR 0068).
- **Progress guard.** Lane closes after 2 consecutive rounds with no new best `combined_delta`. Mechanism already in lane CSVs or ledger never re-smoked. All lanes closed → Exit.
- **Exit.**
  - (a) Bounded batch complete + dual-season qualifier(s) verified (`S-1` MPES `>= +10.0` paired `blend50` [`>= 6` nonzero GWs, `p_sup <= 0.10`], untuned `S-2 > 0`, `realized >= 0` both seasons, `K=3` Multi-Calendar guardrail on both seasons, `10/5` guard tiers, admitted prefix parity) -> record `historically_qualified` in `candidate_ledger.csv`, rank via `0.3*S1_paired_blend50 + 0.7*S2_paired_blend50` (`M = 1` default), queue slate-freeze approval in Human Queue → halt loop for operator slate freeze / adoption authorization.
  - (b) Scope exhausted, every attempt in ledger → goal complete (verdict: no win).
  - (c) Only Human Queue items remain (e.g. every scoped mechanism Dead) → BLOCKED; goal stays active.
  - At Exit: write report (template below) into packet + topic note; write packet id to `.agents/handoff-pointer`; run goal completion audit, `UpdateGoal complete` for (a)/(b); final turn presents Human Queue via `AskQuestion`.
  - Packet keeps ≥1 open `- [ ]` Human Queue item until user resolves it (commit-gate treats all-checked packet as finished → deletion loses resume state).

## Mode

Mode resolves in priority order:
1. **Scoped** (user gave idea): idea = exploration scope. Skip queue and dual-lane search. Every lane, prototype, and variant traces to idea mechanism.
2. **Queue** (user points at idea queue CSV, or default queue fallback):
   - If user explicitly points at an idea queue CSV (e.g. `docs/research/component-model-ideas/idea_queue.csv`), use that queue.
   - If no idea or queue is given, check default queue `docs/research/candidate-ideation/idea_queue.csv`. If it exists and contains eligible rows (`status == 'untested'`), automatically run Queue mode on this file first.
   - Queue = scope; one lane per idea row; batches until queue exhausted. See Queue mode below.
3. **Dual-lane** (no idea, default queue missing or exhausted): two parallel lanes.
   - Lane A **iterate stack**: subclass Champion; levers from Ledger Open rows + component-gap crown (`docs/research/champion-component-gap/component_gap_summary.csv` `mse_share`).
   - Lane B **alternative architecture**: new `BaseModel` not inheriting Champion lineage (new form: e.g. learned model over Feature Contract, true scoreline Poisson).

## Queue mode

Queue CSV = work list + state (alongside packet). Columns used: `order`, `idea_id`, `tier`, `mechanism`, `inputs`, `replaces`, `nearest_ledger_row`, `confirm_informative` (re-check vs resolved confirm season), `grid`, `conflicts_with`, `status`, `spec_path`, `ledger_result`. Topic slug = queue's folder; notes/companions go there.

- **Eligible row:** `status` = `untested` or `in-progress-b<N>` (resume first). Skip `needs ruling` (Human Queue "rule on <id>?", default skip), `holdout-first`, `blocked*`, anything already verdicted.
- **Batch:** next ≤5 eligible rows by `order`, pairwise compatible: `conflicts_with` lists ids that never share a batch or stack; `after:<id>` = run only once `<id>` has verdict. Base for `after:` row = current Champion; `<id>` `confirm-pass` unpromoted → row waits. Grid entry naming another row (`+ <id>`) = implicit `after:<id>`; grid token `best` = second smoke round same lane, counts toward ≤6. Deferred rows wait for next batch.
- **Lane id** = `idea_id` lowercased, non-alphanumeric → `_` (e.g. `DEF-05+06` → `def_05_06`); prototype names prefix `<lane id>_`.
- **Batch start:** set batch rows `status` = `in-progress-b<N>`; packet lists batch N rows + recorded Champion.
- **Per batch (ADR 0068 + ADR 0071 + ADR 0074):** Lanes execute **serially** (one candidate at a time) using the **3-subagent team** (`Implementer` + `Reviewer A Spec/Math` + `Reviewer B Standards/Arch`). Keep prototypes in `docs/research/<topic slug>/prototypes/<lane>/prototypes.py` (never edit `models/` mid-batch). Evaluate fixed `grid` verbatim via `smoke.py --audit_only` + sequential `1-GW` paired decision evaluation under `[35m, 65m]` Capped xMins Risk Ramp (`blend50` primary + `Realized >= 0` co-check; `S-1` MPES `>= +10.0`, `>= 6` nonzero GWs, `p_sup <= 0.10`), admitted prefix parity, single untuned `S-2` Filter look (`<= 1` variant per family, `blend50 > 0` & `realized >= 0`), `K=3` Multi-Calendar Rolling Guardrail on both seasons, and `10/5` guard tiers; complete the entire bounded batch before proposing slate freeze (`0.3*S1_paired_blend50 + 0.7*S2_paired_blend50`, `M = 1` default). Review-repair loop is capped at max 3 iterations. Preserve legacy rows; resume only verified matching identities. Post-retest: atomic local Git commit checkpoint (`chore(candidate): ...`) upon `bash tests/verify.sh` pass.
- **Row verdict = one atomic edit:** Record scientific verdict (`pass`, `fail`, `inconclusive`, `invalid`) and distinct ledger status (`open`, `historically_qualified`, `shipped`, `dead`, `inconclusive`, `invalid`). Positive levers below MPES (`0 < S-1 blend50 < +10`, `realized >= 0`) stay `open` in the `S-1` Bundle Pool without spending `S-2`. Only demonstrated regression or calibrated harm-floor breach earns 1-year `dead` lock (`revisit_after=never` for prediction-time leakage). Negative point estimate, missed superiority bar, tie, or `INCONCLUSIVE` guard alone maps to `inconclusive` (though Hard Core `INCONCLUSIVE` still blocks qualification); inert/contract defects map to `invalid`. Persist evidence → ledger record → queue status; never mark `historically_qualified` / `confirm-pass` without complete applicable historical evaluation.
- **Loop:** batch with no dev winner → next batch same run. Complete bounded batch before presenting qualified finalists (`M = 1` default) at Human Gate (Exit (a)).
- **Step 0 Queue guard:** packet Human Queue holds unresolved adoption and Champion unchanged → Exit (c) "promote or reject Candidate first" (no screening on stale Champion). Champion changed → shipped ids = `confirm-pass` rows whose Candidate is now Champion; rows whose `conflicts_with` names a shipped id → `blocked (conflict shipped)`. Queue has no eligible rows → Exit (b)/(c).

## Seasons (never hard-code)

Primary authority: `config/season_lifecycle.json` (`SeasonLifecycle`, ADR 0069). Legacy fallback inventory check: `uv run python .agents/skills/explore-candidate/smoke.py --show_seasons`. Complete = every fixture finished; seed = prior archive season if present.
- **`S-1` / dev (`development`):** Latest complete season (`2025-26`, seed `2024-25` excluding `position_id==5`). Selection + tuning here only.
- **`S-2` / confirm (`historical_filter`):** Second-latest complete season (`2024-25`, seed `2023-24`, `position_id==5` excluded). Single frozen look per `S-1`-passing candidate, never tuned on.
- **`S` / holdout (`active_validation`):** Active/incomplete season (`2026-27`). Strictly quarantined (`Randdalf/fplcache` `<= 24h` validation only; no ideation, tuning, smoke, or ablation).

Record resolved names in packet at step 0. Season completion alone cannot assign fresh confirmation or unseal holdout; use approved protocol windows and registered inspection history. Commands, prototypes, and briefs name roles and exact frozen season identities.

## Hard constraints

- **Zero leakage.** Inputs only from `fit(history_df)` / `predict(features_df)` handed in by walk-forward (as-of `gw`, history before target deadline). No direct file reads. No `players.parquet` season columns (`TERMINAL_PLAYER_COLUMNS`, `features/builder.py`). Prototype source holds no season literal (audit refuses). Holdout sealed.
- **Strict feature audit.** Each prototype declares `FEATURES` manifest; every column literal in source must be declared; `smoke.py` refuses undeclared or terminal columns and fails any run where fit history reaches target GW.
- **Ledger law.** Dead row (`status == "dead"`) with `revisit_after` > today or `revisit_after == "never"` = untouchable (rebuild, re-sweep, re-smoke, stack). Only user's explicit words override. Match by mechanism, not name. Retuned grid / wider clamp / new stack order of Dead form = same lever. `inconclusive`, `invalid`, `open`, and `historically_qualified` carry no `revisit_after` lock; lifting a lock restores future testing eligibility only (confers neither historical qualification nor a fresh look at an already-used `S-2` filter).
- Diagnostic code = `backtesting.model_evaluation.compare_to_reference` / `compare_two_season_gate`; historical blended-XI thresholds retain diagnostic meaning only. Final authority = shared ADR 0066 evaluator over native rolling net-score traces, complete guards and registered confirmation. Never loosen protocol, drop guardrails or shorten registered schedule to manufacture a win.

## Workflow

```
- [ ] 0. Ground (arm goal, packet)
- [ ] 1. Ledger screen
- [ ] 2. Lane plan
- [ ] 3. Dispatch subagents
- [ ] 4. Audit + verify results
- [ ] 5. Iterate to Development Screen win
- [ ] 6. Build Candidate
- [ ] 7. Adopt gate
- [ ] 8. Record + Exit
```

### 0. Ground

Arm goal + create/resume packet (Run contract). Run `smoke.py --show_seasons`; record roles in packet. Read: `docs/research/INDEX.md` Eval canon · `docs/research/candidate-ledger/candidate-ledger.md` + `candidate_ledger.csv` · `docs/testing/archive-testing.md` · `docs/model_name.md` · ADR 0046 + 0047 · Champion module in `models/`. Done when Champion name + its lineage levers (Ledger Shipped) in packet.

### 1. Ledger screen

Map idea (Scoped) or each candidate lever (Dual-lane) to ledger rows by mechanism.
- Dead + (`revisit_after > today` or `never`) → Human Queue "override Dead row <lever>?" (default: no). Drop mechanism; continue with remaining in-scope mechanisms. None left → Exit (c).
- Shipped → drop (already in Champion).
- Historically Qualified → cite completed historical qualification; do not re-spend `S-2` look without new mechanism.
- Open / Inconclusive / Invalid → cite row, blocker, and whether `S-2` filter look was already spent (lifting a lock grants no extra `S-2` look).
- No row → new mechanism; new row at step 8.

Done when every lever has row verdict or "new" in packet.

### 2. Lane plan

Lanes represent distinct candidate hypotheses.
- **Queue mode (ADR 0068 default):** Lanes execute **serially** (one candidate row at a time) to prevent API 429 quota exhaustion and preserve clean per-candidate Git checkpoints.
- **Scoped mode:** Split idea across pipeline steps it touches (inputs, minutes, event rates, fixture scaling, scoring).
- **Dual-lane mode:** ~3 Lane A (stack/lineage) + ~2 Lane B (alternative architecture).

Each lane brief pre-declares: mechanism, pipeline step, fixed grid (≤6 variants), expected sign, and specification dossier path (`docs/research/<topic slug>/<spec_path>`).

---

### 3. The 3-Subagent Review & Execution Engine (ADR 0068)

For each candidate lane, the orchestrator deploys a dedicated **3-Subagent Team** before running `smoke.py`:

```mermaid
flowchart TD
    Dossier["Candidate Dossier<br/>(docs/research/.../ideas/<id>.md)"] --> Imp["1. Implementer Subagent<br/>(Constructs/Patches Prototype)"]
    Imp --> RevA["2a. Reviewer A (Spec & Math)<br/>- Formula alignment<br/>- Sign integrity<br/>- Penalty isolation<br/>- Empirical shrinkage"]
    Imp --> RevB["2b. Reviewer B (Standards & Arch)<br/>- Parent inheritance<br/>- Assist GLM preservation<br/>- Zero lookahead / leakage<br/>- Manifest completeness"]
    RevA & RevB --> Gate{"Both Sign Off<br/>VERDICT: PASS?"}
    Gate -- "No (Fail / Findings)" --> Fix["Implementer Applies Fixes<br/>(Max 3 iterations)"]
    Fix --> RevA & RevB
    Gate -- "Yes (Clean PASS)" --> Identity["Preserve history; bind source/data/protocol identity"]
    Identity --> Exec["Run smoke.py on Dev Season; retain v2 stages"]
    Exec --> Ledger["Update idea_queue.csv & candidate_ledger.csv"]
    Ledger --> Checkpoint["Atomic Git Commit Checkpoint<br/>(bash tests/verify.sh)"]
```

#### Step 3a: Implementer Subagent (`self`)
Spawn an Implementer subagent to construct or patch `docs/research/<topic slug>/prototypes/<lane>/prototypes.py` (or `.tmp/agent/explore-candidate/<lane>/prototypes.py`).
- Inputs strictly via `fit(history_df)` / `predict(features_df)`.
- Respects point-in-time constraints (as-of `gw`, history strictly before target deadline).
- Bounded parameter sweep grid (all declared variants in `_GRID`).

#### Step 3b: Dual-Axis Review Gate (Parallel Subagents)
Spawn two independent reviewer subagents in parallel:

1. **Reviewer A (Spec & Math Integrity, `research`)**:
   - Compares prototype line-by-line against `docs/research/<topic slug>/<spec_path>`.
   - **Checklist**:
     - [ ] Mathematical alignment with dossier formulas (no uncalibrated proxy substitutions like FDR difficulty for xGC).
     - [ ] Sign integrity: adjustments scale in the hypothesized direction (easy vs hard, home vs away) without inverted divisors.
     - [ ] Penalty threat isolation: open-play rates isolate $0.15\text{ xG/90}$ for primary penalty takers.
     - [ ] Small-sample / cold-start priors: proper Empirical Bayes shrinkage and prior weights ($n_{\text{ref}}$, $K$, pseudo-minutes).
     - [ ] Bounded output: sensible clipping on multiplier ratios and probability bounds; non-negative event rates.
     - [ ] Grid completeness: all variants in `_GRID` are present, distinct, and correctly parameterized.
   - Concludes with `VERDICT: PASS` or `VERDICT: FAIL` with line-referenced remediation requirements.

2. **Reviewer B (Standards & Pipeline Architecture, `research`)**:
   - Audits repository inheritance, class contracts, and pipeline collisions.
   - **Checklist**:
     - [ ] Clean inheritance from `DefXgShrinkChallengerModel` or specified `BaseModel` subclass.
     - [ ] Parent pipeline preservation: `predict()` delegates cleanly to `super().predict()`; defender xG rate shrinkage ($K=2400$) is preserved and not double-applied.
     - [ ] Assist GLM interaction: `self._history` and assist features interact cleanly with `MultiFeatureAssistChallengerModel` without being wiped out in GW4–38.
     - [ ] Threshold isolation: rate scaling does not inadvertently cross `HoldChase` minutes thresholds (`_XG_TRIM_BELOW`).
     - [ ] Zero lookahead / leakage: fit window strictly before target deadline; zero terminal columns (`TERMINAL_PLAYER_COLUMNS`).
     - [ ] Code hygiene & manifest: type annotations, ruff clean, input immutability (`features_df.copy()`), and `_MANIFEST` / `FEATURES` declare all accessed columns.
   - Concludes with `VERDICT: PASS` or `VERDICT: FAIL` with line-referenced remediation requirements.

#### Step 3c: Bounded Repair Loop (Max 3 Rounds)
If either reviewer returns `VERDICT: FAIL`, the orchestrator instructs the Implementer to apply the requested remediations and re-invokes the failing reviewer(s).
- **Cap**: Maximum **3 review-repair iterations**.
- **Exit if unresolvable**: If both reviewers do not sign off `VERDICT: PASS` within 3 cycles, flag row as `blocked (review convergence)` in `idea_queue.csv`, log findings to `## Human Queue`, and advance to the next candidate.

---

### 4. Retained Evidence, Smoke Execution & Checkpoint

Once both Reviewers sign off with `VERDICT: PASS`:
1. **Preserve History**: Keep legacy CSVs and prior stage artifacts. Changed source, data, seed, parameters or protocol creates a new run identity; resume only complete evidence with verified artifact hashes. Missing/tampered evidence stops reuse; never erase rows to force a rerun. Confirmation single-look limits remain independent of identity.
2. **Execute Static Audit & ADR 0074 Historical Qualification (`1-GW` Paired + `K=3` + Tiered Guards):**
   - **Historical qualification route (ADR 0069 / 0071 / 0074):** Run static zero-leakage/manifest check via `uv run python .agents/skills/explore-candidate/smoke.py docs/research/<topic slug>/prototypes/<lane>/prototypes.py --audit_only`. Then execute **sequentially (one HiGHS arm at a time)** under the `[35m, 65m]` Capped xMins Risk Ramp (`xmins_ramp_width=30.0`, `600s` `target_gap=0.0` `threads=1`): evaluate `1-GW` Common-State Paired Decision Value (`blend50` primary + `Realized >= 0.0` co-check; `S-1` MPES `>= +10.0`, `>= 6` nonzero GWs, `p_sup <= 0.10`), admitted prefix parity, `10` Hard Core (`PASS` required; `INCONCLUSIVE` blocks without `dead` lock) + `5` Micro-Event Tail (`FAIL`-only block) Projection Guards, and `K=3` Multi-Calendar Rolling Guardrail (`t_season < -1.50` / `-2.5 SE` `cold_start` / `-2.0 SE` `early_mid`/`late`). Positive `S-1` levers below MPES (`0 < blend50 < +10` and `realized >= 0`) route to the **Complementary Bundling** pool without spending `S-2`. Pin best `S-1` passer per family before taking the single untuned `S-2` Filter look (`blend50 > 0.0` & `realized >= 0.0` + `K=3` guardrail on `S-2` + `14/14` applicable guards + admitted prefix parity).
   - **Legacy diagnostic `smoke.py` route (historical reference only):** `uv run python .agents/skills/explore-candidate/smoke.py ... --lane <lane> --out ...` retains `.evidence/` sidecars as development diagnostics with zero promotion/Dead-lock authority.
3. **Record Results**: Update `docs/research/<topic slug>/idea_queue.csv`, `docs/research/candidate-ledger/candidate_ledger.csv` + `candidate-ledger.md`, and topic summary (`uv run pytest tests/test_candidate_ledger.py`).
4. **Atomic Git Checkpoint**: Run `bash tests/verify.sh` and commit local checkpoint (`chore(candidate): ...`). Keep prototypes outside `models/` throughout bounded batch so `core_closure_hash()` stays invariant.
5. **Batch Completion & Slate-Freeze Halting Protocol (ADR 0071 / ADR 0074)**:
   - Do **not** stop early on the first qualifier in a bounded batch. Complete all scheduled bounded-batch lanes first, then rank all qualified finalists (`<= 2`, `0.3*S1_paired_blend50 + 0.7*S2_paired_blend50`, tie-break `-delta_s2_paired_realized, candidate_name`, `max_finalists=1` default):
     1. Freeze selected finalist(s) into `models/<name>.py` only after operator batch review / slate-freeze sign-off (`M = 1` default, `M = 2` max).
     2. Draft Champion-change ADR Proposed (`docs/adr/XXXX-champion-<name>.md`).
     3. Populate slate-freeze / adoption proposal in `## Human Queue`.
     4. Halt loop to await human operator authorization before freezing slates or modifying production configuration.

---

### 5. Iterate to Development Screen win *(skip in fixed-grid ADR 0071 pre-slate queues)*

Development Screen win = verified smoke row `pass=True` (development diagnostic; no final gate authority). For ADR 0069/0071 fixed-grid queues (`#206`), keep dossier `grid` verbatim without `±10%` perturbations or stacking.
- **Isolated winner check (`grid_positives == 1` on a multi-variant tunable grid):** `smoke.py` never blocks `pass=True` on coarse grid neighbours and reports `grid_positives=<pos>/<total>`. When running open-ended Dual-lane search on a tunable parameter (`grid_positives == 1`), run a 2-variant local perturbation check (`±10%` around the winner, strictly respecting dossier parameter types: `int` stays `int`, non-negative, probability bounds, ordering invariants) before Step 6. If both local perturbations collapse ($\Delta < 0$), treat as a brittle spike rather than freezing Step 6.
- No win: read `reasons` + segment deltas; next round = new mechanism inside scope (Scoped) or inside lane (Dual-lane), fresh pre-declared grid. Record diagnostic failure without inventing demonstrated scientific harm or a new Dead Lever lock. Apply progress guard.
- All lanes closed → step 8, Exit (b).

**Complementary Bundling Protocol (`ADR 0074` & `[G2] #266`):**
1. **Pool admission (`S-1` only):** Individual levers scoring `0.0 < S-1 paired blend50 < +10.0` with `realized >= 0.0` enter the `S-1` Bundle Pool without spending any `S-2` look. Combine at most `K <= 4` orthogonal levers with distinct mechanisms.
2. **LOO ablation on `2025-26` (`S-1`) only:** Remove each member in turn; every retained member must make a strictly positive marginal blended contribution (`S-1` only). If removing any member ties or improves the blended score, that combination stays in development (never advance to `S-2`).
3. **Standalone bundle gate & freeze:** Assembled bundle must clear the standalone `S-1` dev gate (`>= +10.0` paired `blend50`, `>= 6` nonzero-delta GWs, one-sided `p_sup <= 0.10`, `realized >= 0.0`, applicable projection guards) plus the `K=3` Multi-Calendar Rolling Guardrail on both `S-1` and `S-2`. Freeze the surviving configuration before spending its single untuned `2024-25` (`S-2`) look (`blend50 > 0.0` and `realized >= 0.0` per `ADR 0074`).
4. **Bundle row isolation:** Record the bundle outcome on its own `candidate_ledger.csv` row (`historically_qualified`, `dead`, `inconclusive`, or `invalid`). A bundle failure never cascades `dead` locks onto constituent levers, and a bundle pass never qualifies constituent levers individually. Only standalone/bundle winners under `ADR 0074` combine; never cascade failure to components.

### 6. Build Candidate

From winning prototype:
1. `models/<name>.py`: `BaseModel`, unique `name`, explicit type annotations, same logic.
2. Catalog row in `docs/model_name.md` (Role: Model Candidate).
3. `tests/test_<name>.py`: contract + lever behavior (pattern: `tests/test_face_value_challenger.py`).
4. Freeze check: `uv run python .agents/skills/explore-candidate/smoke.py --model <name> --out docs/research/<slug>/candidate_gate.csv` reproduces prototype `combined_delta` (±0.01) = dev gate row. Candidate now frozen; no more tuning.

### 7. Adopt gate

1. Step 6 row establishes development-screen eligibility only. Freeze candidate source/parameters, complete evidence identities, approved windows, guards, statistical budget and shared chip calendar before final evaluation.
2. Register one finalist before confirmation. Preserve prior inspected-data/family history; evaluate complete registered schedule through causal admission, native rolling replay and shared evidence evaluator. Legacy `smoke.py --season confirm` is diagnostic and cannot establish fresh confirmation.
   - Required admission, guards, live readiness or numerical approval missing → record `inconclusive`/`invalid` with exact reason; Human Queue, Exit (c). No new Dead lock.
   - Historical native scoring difference → native normalization or disclosed limitation under approved protocol; never substitute sealed holdout automatically.
3. Verified scientific Pass with complete execution → Human Queue exact candidate-bound evidence bundle/hash, approval reference and expected current Champion. Commands and request schema: [operator workflow](../../../docs/testing/operator-workflow.md). No config mutation during research. Draft Champion-change ADR Proposed. Holdout access and adoption/rollback remain separate explicit human decisions; season completion never unseals data.

### 8. Record + Exit

- Topic folder `docs/research/<slug>/` from `docs/research/template/research-note.md`: note + `smoke_results.v2.csv` with retained sidecars + `candidate_gate.v2.csv` diagnostics. Preserve legacy CSVs. Metric section per INDEX conventions. New final promotion evidence follows shared ADR 0066 evaluator.
- Every attempt → `candidate_ledger.csv` evidence record (`status` in `open`, `historically_qualified`, `shipped`, `dead`, `inconclusive`, `invalid`; `revisit_after` only on `dead`) + ledger table view. New `dead` lock only for demonstrated regression/calibrated material-harm breach (`evidence_date + 1 year`) or `never` prediction-time leakage; `inconclusive` (including Hard Core `INCONCLUSIVE`), `invalid`, and ties never trigger `dead`. Existing active locks preserved. `uv run pytest tests/test_candidate_ledger.py`.
- Code touched → `uv run ruff check .`, `uv run pytest`, `bash tests/verify.sh`. Failures fixed before Exit.
- Delete `.tmp/agent/explore-candidate/` only at Exit (a)/(b); keep for (c).
- Exit per Run contract.

## Report

```markdown
**Verdict:** Candidate <name> PASS dev + confirm, adoption awaiting you | no win | BLOCKED on Human Queue
**Lanes:** <lane> · mechanism · best variant · combined_delta · segs · boot P
**Audit:** all prototypes AUDIT PASS, no LEAKAGE FAIL (or list)
**Ledger:** rows added/updated
**Human Queue:** numbered items with default taken + exact command
```
