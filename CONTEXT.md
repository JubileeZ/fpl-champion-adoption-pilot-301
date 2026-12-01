# FPL-Jubilee-Ascent

FPL analytics and optimization engine for a single user. Ingests live FPL API data, engineers predictive features, generates per-player per-gameweek expected points (xP) projections, and solves for the optimal squad and transfer plan.

## Language

**User Squad**:
The user's specific 15-player Fantasy Premier League squad. Keyed by `entry_id`. Not a Season Archive or Live Season Pin object.
_Avoid_: Manager team, FPL team, team, manager_id, committing picks or `me.json` to git

**Transfer Plan Draft**:
Editable proposed transfer sequence across Gameweeks; may contain pending sales and replacement vacancies. Distinct from live User Squad and solver-generated Transfer Plan recommendation; incomplete draft is not an executable 15-player squad.
_Avoid_: User Squad (for incomplete proposal), solver recommendation (for manual or unsolved draft)

**Club**:
A real-world Premier League club (e.g. Arsenal, Liverpool). Keyed by `team_id` or `club_id`. Maps to `team` in the FPL API.
_Avoid_: Team (in domain model context)

**Position**:
A player's general pitch role (Goalkeeper, Defender, Midfielder, Forward). Maps to `element_type` in the FPL API.
_Avoid_: position (used as lineup index)

**Lineup Index**:
The squad slot/lineup position within the User Squad (integer 1 to 15, e.g. starting GK is 1, bench GK is 12). Maps to `position` in the FPL `/my-team/` endpoint picks.
_Avoid_: position_id, player position

**Starting Shape**:
DEF–MID–FWD counts in one Gameweek's starting XI (always 1 GKP). Legal bounds: 3–5 DEF, 2–5 MID, 1–3 FWD. A per-Gameweek lineup property. Distinct from the 15, which is always 2 GKP / 5 DEF / 5 MID / 3 FWD.
_Avoid_: formation (season-long), squad structure, 15 shape

**Locked Starting Shape**:
Research constraint: every Gameweek in a Season Window must use one Starting Shape. Ablation against unconstrained legal XI in Transfer Plan Walk-Forward.
_Avoid_: formation, squad shape

**Player**:
A Premier League footballer available for selection. Maps to `element` in the FPL API.
_Avoid_: Element, asset

**Price**:
A Player's current FPL purchase value in £m.
_Avoid_: cost, now_cost, value, Selling Price, ITB

**Selling Price**:
FPL sell-back value of an owned Player. Distinct from Price.
_Avoid_: Price, cost, now_cost, value, purchase price

**Raw Cache**:
Raw JSON responses from the FPL API stored in `data/raw/`. Live working copy; not git-tracked.
_Avoid_: Cache, historical data, Season Archive

**Season Archive**:
Git-tracked Official FPL capture for one season-year under `data/archive/<YYYY-YY>/` (raw JSON plus core processed parquet: clubs, players, fixtures, gameweeks, player_performances, price_history). Completed seasons frozen. Live season is the Live Season Pin. Official FPL tables only.
_Avoid_: gitignoring archive, committing live Raw Cache, User Squad / `me.json` / `my_team_*` / `user_*` in archive, parquet-only pin, treating vaastav live pull as the archive method

**Live Season Pin**:
The live season-year Season Archive folder. Mutating Official FPL capture, including unfinished Gameweeks. Disk pin on every refresh. Git commit only when canonical Official FPL content hash moves. Refresh does not git commit.
_Avoid_: deadline-only git cadence, auto-commit from ingest, per-Gameweek duplicate raw trees, Git LFS/DVC for this corpus, machine-sync of User Squad via git

**Operational Dataset**:
Production Player, Club, Fixture, and performance tables. Official FPL API responses plus Season Archives of those responses only. Live Official tables under `data/processed` must match Live Season Pin Official tables after resolve; User Squad excluded from that match.
_Avoid_: Dual-Source websites, FBref, Understat, live vaastav pull, editorial XI as Feature Contract input, leftover `data/processed` Official tables that disagree with the Live Season Pin

**Research-Only Evidence**:
Third-party or editorial numbers allowed in a Research Note. May justify a frozen constant. Must not feed Feature Contract, Raw Cache, Season Archive ingest, or Model Champion inputs.
_Avoid_: FBref client in production, Understat parquet as Event Rates, Dual-Source scrape as xMins

**Projection**:
A per-player per-gameweek expected points (xP) and expected minutes (xMins) estimate produced by a model. Solver projections aggregate all Fixture Projections in the gameweek.
_Avoid_: xP output, prediction, score

**Fixture Projection**:
A per-player per-fixture expected points and minutes estimate. Canonical model output grain; retains fixture identity for double gameweeks.
_Avoid_: fixture score

**Club Fixture**:
Full-time Fixture (`finished=true` or `finished_provisional=true`) while Player registered with participating Club. Training denominator for Participation State and Event Rates; accumulation scope for Underlying Actuals. Excludes fixtures before transfer-in or after transfer-out. Missing history, unstarted fixtures, and in-play fixtures: Incomplete History Rows, not Club Fixtures, not Did Not Play.
_Avoid_: Eligible game, season fixture, padded DNP, this-season fixture at a previous Club, live or future 0-minute history as DNP

**Gameweek Projection**:
A per-player per-gameweek aggregation of one or more Fixture Projections used by the solver and headline evaluation.
_Avoid_: weekly fixture

**Feature Contract**:
The strictly defined schema of engineered inputs passed to any projection model.
_Avoid_: Raw features, model inputs

**Model Adapter**:
A standardized interface that wraps any projection model, accepting a Feature Contract and outputting projections.
_Avoid_: Core model, custom model logic

**Planning Horizon**:
Inclusive Gameweek window [Horizon Start, Horizon End] for Explorer ranking, Squad Board, and Component Profile. Length 1–19 (default 10 when enough unfinished weeks remain: End = min(Start+9, 38); recommended ≤ 12 for solver precision; hard cap 19 corresponding to full half-season Set 1/Set 2 chip window; ADR 0067). Horizon Start is any unfinished Gameweek (`finished=false`) from the earliest unfinished through GW38; live deadline-passed week allowed; finished weeks cannot be Start. Default Start = earliest unfinished. A live unfinished Gameweek uses the full Gameweek Projection (no in-play trim). Clipped at GW38. Not First-Half Horizon, Full-Season Window, or Score Mode. CLI `commands.solve --target_gw` is Transfer Plan Start (defaults to upcoming open deadline `is_next`); `--horizon` is length; clamp 1–19. Start/End in the dashboard re-slices the Full-Season export; it does not re-project.
_Avoid_: Optimization length, 1–5 from is_next as product Explorer start, default 5 or 6, excluding the live unfinished GW after deadline from Explorer, Season Window ranking, Realized Points / All Projection in product Explorer, in-play remaining-fixtures grain

**Horizon Start**:
First Gameweek of the Planning Horizon. Any unfinished Gameweek from the earliest unfinished through 38. Finished weeks are not selectable. Default = earliest unfinished. Distinct from Transfer Plan Start.
_Avoid_: is_next as the product start, target_gw as the UI name, picking a finished GW, locking Start to only the earliest unfinished, Horizon Begins as a second clock

**Horizon End**:
Last Gameweek of the Planning Horizon, inclusive. Must satisfy Start ≤ End ≤ min(Start+18, 38). Default = min(Start+9, 38).
_Avoid_: length-only dropdown as the product control, End=38 as Full-Season, End=19 as First-Half, Horizon To as a second clock

**First-Half Horizon**:
Research window GW1–19 covering Set 1 chips. Not a Planning Horizon. Not the product Explorer ranking band.
_Avoid_: Planning Horizon, full-season, GW1–6 Canonical window

**Second-Half Horizon**:
Research window GW20–38 covering Set 2 chips. Not a Planning Horizon. Not the product Explorer ranking band.
_Avoid_: Planning Horizon, rest of season, second half (unbounded)

**Full-Season Window**:
Research window GW1–38. First-Half Horizon plus Second-Half Horizon. Not a Planning Horizon. Not the product Explorer ranking band.
_Avoid_: Planning Horizon, season horizon

**Season Window**:
Research ranking band: First-Half Horizon, Second-Half Horizon, or Full-Season Window. Not the product Explorer ranking band.
_Avoid_: Planning Horizon, Horizon (ambiguous)

**Score Mode**:
Research slice: All Projection, Realized Points, or Remaining Projection. Not a product Explorer control.
_Avoid_: xP mode, results toggle, horizon mode, product Explorer toggle

**All Projection**:
Score Mode summing Gameweek Projection xP for every gameweek in the Season Window, including finished weeks. Not the product Explorer total.
_Avoid_: Remaining Projection, Realized Points, hybrid total, Planning Horizon total

**Realized Points**:
Score Mode summing official FPL total_points over finished gameweeks in the Season Window. Not xP. Not a product Explorer mode.
_Avoid_: Projection, Remaining Projection, xP, Process Points

**Process Points**:
Player-gameweek evaluation target: Official scoring matrix with goals/assists from that fixture’s `expected_goals` / `expected_assists`; other components stay Realized (minutes, clean sheets, bonus, cards, Defcon, …). Removes finish luck on goals/assists. Not Gameweek Projection. Not Realized Points. Not FPL `ep_*`.
_Avoid_: Realized Points, Projection, underlying xG alone, Solio xP, Poisson-xGC Twin, Extended Process Points

**Poisson-xGC Twin**:
Diagnostic clean-sheet / goals-conceded actuals from Official per-player on-pitch `expected_goals_conceded` pushed through a Poisson scoring link (`e^{-λ}` CS; `−E[⌊GC/2⌋]` conceded for GK/D). Not an Official outcome. Not a primary eval target. Not Extended Process Points.
_Avoid_: Official xCS field, Process Points, ranking `mse_share` on the twin, Extended Process Points

**Oracle Participation State**:
Diagnostic fixture-grain conditioning injecting exact realized `(Start, Sub-in, DNP)` (`starts == 1`, else `minutes >= 60`), exact `actual_minutes`, and `p_60` (`minutes >= 60`) for split Event Component backtesting, bypassing `scale_states_to_target` and ADR 0056 overrides so `xp_minutes` error is `0.0`. Strictly diagnostic; prohibited from promotion authority or evidence forecasts (ADR 0066, ADR 0072).
_Avoid_: Scalar `external_xmins` oracle leakage through `scale_states_to_target`, promotion justification from oracle minutes, evidence forecasts with oracle states

**Extended Process Points**:
Deferred joint-process evaluation replacing Realized defense/bonus/etc. with $E[\text{scoring}\mid\text{underlying}]$. Not implemented. Not Process Points. Not Poisson-xGC Twin.
_Avoid_: Process Points, Poisson-xGC Twin as full Extended Process, Blended Eval Target

**Remaining Projection**:
Score Mode summing Gameweek Projection xP over unfinished gameweeks in the Season Window. Not the product Planning Horizon slice.
_Avoid_: All Projection, rest-of-season (unbounded), Realized Points

**Projected Rate**:
Planning Horizon xP divided by (Σ expected minutes / 90). Cameo minutes do not reduce this number. Equals xP per Gameweek when every horizon Gameweek is 90 minutes (Assume 90; no Double Gameweek, no blank). Explorer Y-axis option and table **/90** column.
_Avoid_: xP per game, Event Rate, Per-90 average, Season Window rate

**xP per Gameweek**:
Planning Horizon xP divided by gameweek count in that horizon. Equals Projected Rate when minutes are 90 every Gameweek. Explorer Y-axis option (default) and table **/GW** column.
_Avoid_: xP per game, per-match xP, average points, Season Window average

**Event Component**:
A decomposed scoring input (minutes, goals, assists, clean sheets, goals_conceded, saves, bonus, cards, penalty events) used by a component model to reconstruct a Projection via the FPL scoring matrix, rather than predicting total points directly.
_Avoid_: Feature, sub-stat

**Event Rate**:
A per-90-minutes estimate of how often a Player produces a given Event Component. Feature Contract uses Recency-Weighted Prior Shrinkage on current-club Club Fixtures. After This-Season Evidence, observations and Position-Price shrink target are this season only.
_Avoid_: Per-90 average, rate (ambiguous), Appearance Blend, in-season Prior-Season Seed rates

**Underlying Actuals**:
Realized football production and Opta metrics (Goals, Assists, GI, xG, xA, xGI, Clean Sheets, Goals Conceded, xGC, Defcon Hits, Saves) accumulated season-to-date over completed Club Fixtures as counts, per-90 rates, and per-appearance rates. Distinct from forward-looking xP fantasy projections.
_Avoid_: Projected points, xP actuals, fantasy point actuals, horizon actuals

**Goal Involvement (GI)**:
Raw football event sum of actual goals scored plus actual assists ($\text{Goals} + \text{Assists}$) for Player. Distinct from fantasy points (`xP GI`).
_Avoid_: xP GI, Goal involvement points, fantasy GI

**Expected Goal Involvement (xGI)**:
Raw statistical sum of Opta Expected Goals plus Expected Assists ($xG + xA$). Distinct from fantasy points (`xP GI`).
_Avoid_: xP GI, Expected GI points

**Defcon Hit Rate**:
Percentage of Player appearances ($\text{minutes} > 0$) reaching position-specific defensive contribution threshold ($\ge 10$ actions for DEF, $\ge 12$ for MID/FWD).
_Avoid_: Defcon points, Defcon score, Defcon average

**Clean Sheet Rate (CS Rate)**:
Percentage of Player appearances ($\text{minutes} > 0$) earning official FPL clean sheet.
_Avoid_: Clean sheet points, CS odds

**Appearance Probability**:
$1 - p_{\text{dnp}}$ from the Participation State posterior. Distinct from official `chance_of_playing` (next-GW 0% hard DNP only).
_Avoid_: Injury chance, playing chance, API chance as horizon appearance

**Participation State**:
One mutually exclusive finished Club Fixture outcome for a Player: Did Not Play, Start, or Sub-in. Estimated from actual Club Fixture playing time. State probabilities sum to one and determine conditional minutes and Event Component projections. Product reports xMins from this posterior, not an Expected Role label. May apply Trailing Start Window when streak qualifies.
_Avoid_: Appearance Probability (only whether a Player features), lineup status, Expected Role, Role column as minutes, Incomplete History Row as a state

**Trailing Start Window**:
When the last \(K=3\) current-club Club Fixtures are Starts (any non-Start resets), Feature Contract blends that window's Participation State posterior with the full-tenure posterior at weight \(w=0.90\) toward the window. Data-only; not Expected Role.
_Avoid_: Nailed Starter, Role prior, global prior-strength retune as this rule, Sub-in as still-nailed
**Incomplete History Row**:
`element_summary` history row for Fixture not at full-time (pre-kickoff or in-play). Not Club Fixture. Not Did Not Play.
_Avoid_: Recorded DNP, Sunday not-yet-played as DNP, future 0-minute pad

**Recorded DNP**:
A finished Club Fixture with zero minutes. Did Not Play in Participation State.
_Avoid_: Incomplete History Row, missing history, padded DNP

**This-Season Evidence**:
>=1 this-season completed `player_performances` row in Operational Dataset (`element_summary` on completed Fixture: minutes, starts, or Recorded DNP). Global: single completed row ends Cold-Start for all Players.
_Avoid_: GW1 deadline as the clock, per-player first appearance, fixture listed with no history row, Incomplete History Row as evidence, Expected Role, bootstrap season totals alone

**Expected Role**:
Retired product label. Not shown. Not a Feature Contract input. Dual-Source scrapes are gone. Surfaces report xMins from Participation State.
_Avoid_: Nailed Starter as xMins, Role column, Draft-eligible from Role, `--rebuild-roles` as required ingest

**Nailed Starter**:
Retired Expected Role value.
_Avoid_: live xMins, Feature Contract prior

**Regular Starter**:
Retired Expected Role value.
_Avoid_: live xMins, Feature Contract prior

**Rotation**:
Retired Expected Role value.
_Avoid_: live xMins, Feature Contract prior

**Cameo**:
Retired Expected Role value.
_Avoid_: live xMins, Feature Contract prior

**Out of Contention**:
Retired Expected Role value.
_Avoid_: live xMins, Feature Contract prior

**Expected Role Prior**:
Retired. Not Feature Contract minutes or Event Rates.
_Avoid_: Cold-Start minutes seed, xMins prior

**XI Contention Set**:
Retired with Expected Role. Not a product list.
_Avoid_: Draft shortlist as live minutes

**Draft Shortlist**:
Retired with Expected Role. Preseason 15 is MILP on Feature Contract xMins.
_Avoid_: Role-gated draft, Nailed-only pool

**Draft Availability**:
Retired Expected Role Table field. Feature Contract never applied Watch/Exclude.
_Avoid_: Watch as live $p_{\text{start}}$ cut, Exclude as live DNP

**Role Evidence**:
Retired with Expected Role.
_Avoid_: Explorer Role audit column

**Dual-Source Lineup Signals**:
Retired production ingest. Editorial XI may appear only as Research-Only Evidence. No FFS/Meerkat adapter on refresh.
_Avoid_: FFS scrape, Meerkat URL, `--rebuild-roles`

**Expected Role Table**:
Retired registry. Not required for Project. Not an Explorer column.
_Avoid_: table-gated Project, minutes prior from this table

**Expected Role Rebuild**:
Retired engine. `refresh_data` does not scrape lineups.
_Avoid_: `--rebuild-roles` as required ingest, Meerkat scrape on Refresh

**Minutes if Appearance**:
Expected minutes conditional on an appearance, distinct from Appearance Probability. From the Participation State posterior (Start vs Sub-in). Cold-Start empty tenure: Prior-Season Seed else last-season Position-Price. After This-Season Evidence: this-season Position-Price.
_Avoid_: Average minutes, Expected Role Prior minutes, in-season last-year player minutes

**Availability Override**:
An explicit, source-attributed and time-limited `xmins_cap` when the FPL API has not yet reflected confirmed club information. Production Feature Contract does not apply these caps.
_Avoid_: Expert guess, manual prediction, live `xmins_cap` as default data-only path

**Minutes Cascade**:
Ground-up three-tier minutes resolution precedence: Layer 3 (Injury Guard on top: Targeted Availability Override & Soft Empirical Broad Pool Shield) $\to$ Layer 2 (Optional External Projections CSV, else Internal Minutes Baseline sparse GKP + soft curves) $\to$ Layer 1 (Native In-House Champion fallback). Default across Dashboard export and CLI solve via `SP_Soft_Shield_M1`; omitted/blank cells inherit lower-tier projections; unlisted healthy outfielders retain Native Champion expectation and state uncertainty via `scale_states_to_target`. `ADR 0069` validation captures stay strictly pure Layer 1 (ADR 0072).
_Avoid_: Zeroing unlisted players, single-tier overrides, uncomposable projection sources, saturating `target_to_states` on healthy outfielders

**External Projection Archive**:
Gitignored local directory `data/external/<provider>/<season>/` (default `data/external/solio/<season>/`) storing timestamped copies of user-supplied Layer 2 external projection CSVs for offline diagnostics. Strictly outside `Season Archive` (`data/archive/`) and `Operational Dataset`; never committed to git.
_Avoid_: Storing third-party CSVs in `data/archive/`, committing external provider files, discarding external CSVs after one solve

**Internal Minutes Baseline**:
Pre-deadline Layer 2 fallback (`SP_Soft_Shield_M1` + `ADR 0073` Track A `Causal Availability History`/`C3`/`C4`, `features/internal_xmins.py`) used when `--base-csv` / `--xmins_override` omitted. Emits sparse `M1` club GKP allocation (`89m`/`1m`, 2-start available-rival handover, `SOFT_GKP_DOUBTFUL_CURVES`) + `status='s'` `start_rate >= 0.65` gate while leaving healthy outfielders on Layer 1; `ADR 0074` amends `ADR 0073` Two-Stage Dual-Win Gate to proper-scoring `t0_xp_rmse` (`t0_false_start_pct <= +0.25 pp`) in Stage 1 and Common-State Paired Decision Value + Multi-Calendar Rolling Guardrail under Capped xMins Risk Ramp in Stage 2. Track B (`#258`) falsified healthy-outfield Buckets A/B/D-lite under pre-reform `ADR 0073` Q1, keeping `InternalMinutesV2Config` opt-in flags `False` pending post-reform re-evaluation.
_Avoid_: Full-pool `M4` club outfield inflation (`890m` reconciliation), blind `M2` unflagged absence recovery, enabling falsified Layer 2 healthy-outfield lifts without passing amended Stage 1 + Stage 2 gates

**Causal Availability History**:
Point-in-time pre-deadline FPL availability timeline (`status`, `chance_of_playing_next_round`, `news` strictly `< target_gw`) built from empirical mirrors or local snapshot cache (`data/processed/availability_history.parquet`), separating documented injury/suspension absences from tactical benchings (`ADR 0073`).
_Avoid_: Future/terminal `status` leakage, conflating unflagged benchings with injury recovery

**Downward Overflow Cap**:
Isolated opt-in `InternalMinutesV2Config` toggle (`enable_downward_overflow_cap=False` default after failing `S-1` Q1 MILP `-6` pts standalone `dlite_only` and `-32` pts on `bucket_ab_dlite` vs `2,207`) that never inflates clubs `<= 900m` outfield minutes/fixture, trimming only physically impossible `> 900m` club outfield surplus downward off lower-tenure same-position stand-ins (`ADR 0073`).
_Avoid_: Upward `M4` `890m` club inflation, hard 11-start conservation (`pos_cap_*`), enabling without Q1 Dual-Win proof

**Targeted Availability Override**:
Sparse player-gameweek minute trajectory for injury recovery ramps or tactical rotation. Top cascade precedence; scales native participation states ($p_{\text{start}}, p_{\text{sub}}, p_{\text{dnp}}, \text{xmins\_if\_start}, p_{60}$) via `scale_states_to_target` (fallback `target_to_states` when native minutes $< 5.0$).
_Avoid_: Manual points editing, flat 90-minute return assumptions, modifying core model scoring rates

**Broad Pool Shield**:
Automated fixture-date & `S-1`-calibrated Soft Empirical Shield over official FPL API `news`, `status`, and `chance_of_playing_next_round`. Suspensions (`status='s'`) enforce `0.0` before `return_gw`; known injuries (`status='i'`) enforce `0.0` before `return_gw` + `20m → 65m` ramp; `status='u'` zeroes horizon; `status='n'` parent-club zeroes `t=0`; unknown-return `i`/`n` and `d` (`75/50/25`) `soft_curve` multipliers are bounded strictly to calibrated `step = 0..5` and revert to native Layer 1 for `step >= 6` (ADR 0072).
_Avoid_: Point-in-time backtest leakage, searching internet for all 100+ pool injuries, 6-GW hard-zeroing unknown-return knocks or loan flags, overwriting positive Layer 2 steady-state minutes post-return, clamping uncalibrated `soft_curve` multipliers past `step = 5`

**Squad Minutes Audit**:
Mandatory Layer 3 inspection of all 15 User Squad Players (flagged and unflagged) before solve and post-solve. Flags unflagged rotation/drop risks via recent `< 60m` or non-start appearances, material gaps between recent minutes and Layer 2 External CSV `xMins`, or multi-week Layer 2 cliffs for web-intel check and Targeted Availability Override.
_Avoid_: Restricting squad checks to FPL API status flags only, trusting stale Layer 2 minutes for dropped starters

**Injury Return Curve**:
Non-linear post-injury participation progression ($0 \to \text{cameo } (15\text{--}30\text{m}) \to \text{managed start } (60\text{--}70\text{m}) \to \text{healthy baseline } (75\text{--}90\text{m})$) calibrated from press conference intel and injury severity. Populates full horizon recovery to overcome multi-week DNP baseline depression.
_Avoid_: Linear ramp, instant 90-minute recovery, leaving post-recovery cells blank for injury-depressed starters

**Horizon Mean-Reversion**:
Exponential decay of multi-week learned start probabilities toward baseline Champion state over planning horizon steps ($h \ge 1$, decay $\gamma = 0.5$). Single-step target gameweek predictions ($h=0$) bit-for-bit identical to Model Champion. Preserves exact total starting mass across all gameweeks. ADR 0053.
_Avoid_: Frozen multi-week DNP, unconstrained horizon broadcast, altering single-step backtests

**Club Starting Mass Conservation**:
Exact physical constraint requiring sum of starting probabilities across all active players in a Club for a given Fixture to equal 11.0 ($\sum_{i \in \text{Club}} p_{\text{start}, i} = 11.0$). Prevents squad-wide start inflation and ensures zero-sum minutes accounting.
_Avoid_: Unconstrained club starts, league-wide only mass scaling, per-player independent thresholds

**Vacancy Redistribution**:
Mechanism reallocating start probability deficit ($\Delta p_{\text{start}}$) of an absent regular starter to eligible club squad-mates subject to individual capacity caps ($p_{\text{start}} \le 0.95$) and tactical formation constraints (1 GKP, 3–5 DEF, 2–5 MID, 1–3 FWD). Backup skill rates shrunk toward club-position mean to prevent cameo rate explosion.
_Avoid_: Naive equal-split redistribution, unconstrained bench inflation, pairwise incumbent displacement (min_04)

**Horizon Start Recovery**:
Multi-week restoration of a sidelined regular starter's $p_{\text{start}}$ back toward their historical baseline over horizon steps $h \ge 1$ via geometric decay ($\lambda = 0.5$), symmetrically unwinding vacancy redistribution on stand-ins.
_Avoid_: Step-function instant return, frozen indefinite absence, uncoordinated teammate minutes



**Availability Snapshot**:
A time-stamped record of Player availability captured before a Gameweek deadline. Used to evaluate Availability and xMins without future-information leakage. Deadline replay after Live Season Pin git work; not the mutating pin.
_Avoid_: Current status, injury history, Live Season Pin as the deadline snapshot

**Cold-Start**:
This-Season Evidence absent. Feature Contract uses Prior-Season Seed else last-season Position-Price. Ends globally when This-Season Evidence appears.
_Avoid_: Preseason as a second clock, Expected Role Prior as minutes seed, hardcoded Position defaults while a Season Archive seed exists, per-player first appearance as the switch

**Appearance Blend**:
Retired production mix. Was a linear appearance-count mix (weight 0 through 1 appearance, 100% current-season at 5) of Cold-Start prior and current-season observation.
_Avoid_: GW5 flip, live Feature Contract mix, dashboard-only minutes, blend_start 3 / blend_full 8

**Prior-Season Seed**:
Per-Player Event Rates and Participation State from the latest completed Season Archive. Used only during Cold-Start. Not the in-season shrink target. Never the live season pin. Summer club change does not discard a usable Cold-Start seed.
_Avoid_: Carryover, in-season last-year player minutes, three-season FPL blend, Expected Role Prior, live Season Archive as seed

**Career Individual Rate**:
Per-90 xG, xA, Defcon, and GK saves from a Player's last completed senior league season. Used only when no usable Prior-Season Seed exists (foreign arrivals, promoted-Club Players, rookies).
_Avoid_: Position-Price Prior, three-season foreign blend, treating any summer transfer as a newcomer

**Destination Team Concede Rate**:
Destination Club's prior-season Premier League goals conceded per game. Supplies the Team Defensive Event λ for Players with no Prior-Season Seed. Clubs with no PL archive use that season's PL league-average concede rate.
_Avoid_: Player-level GC for newcomers, Championship GC as PL λ, opponent xG as the seed

**Position-Price Prior**:
Position × FPL price-band aggregate of Event Rates and Participation State. Cold-Start: from the seed Season Archive. After This-Season Evidence: from this-season Club Fixtures. Shrink target for thin this-season samples.
_Avoid_: Default rate, Career Individual Rate, Expected Role Prior, per-player last season in-season

**Player Code Mapping**:
The cross-season identity resolution technique that links transient annual FPL element `id` values across seasons using the immutable FPL `code` field (with name/position fallback).
_Avoid_: ID matching, element_id join

**Usable Season**:
A FPL season-year whose minutes meet the 450 floor (same as Prior-Season Seed). Research Stage 2 Cold-Start uses only the latest archive season; older FPL years are not blended. Thin or missing latest years are not a seed.
_Avoid_: Dual-floor 50/50 blend, any-minutes season, treating injury season as automatic latest prior

**Research Position Baseline**:
Position-only aggregate Event Rates used by preseason Stage 2 when a Player has no usable Prior-Season Seed and no Career Individual Rate package. Distinct from production Position-Price Prior (position × price band).
_Avoid_: Position-Price Prior, Prior-Season Seed, Career Individual Rate

**Position-Price Fallback Prior**:
Same object as Position-Price Prior when a Player has no usable Prior-Season Seed during Cold-Start.
_Avoid_: Distinct second prior, Research Position Baseline, Career Individual Rate

**Defensive Contribution (Defcon)**:
The FPL metric tracking defensive actions (clearances, blocks, interceptions, tackles, recoveries) used to evaluate position-specific defensive contribution thresholds for bonus/points. CBIT (clearances + blocks + interceptions + tackles) for DEF threshold 10; CBITR (+ recoveries) for MID/FWD threshold 12.
_Avoid_: Tackles, defensive stat, work rate, raw foreign defensive actions

**BPS Bonus Model**:
A statistical or regression model mapping projected Bonus Points System (BPS) totals from event components into expected bonus points (0, 1, 2, or 3).
_Avoid_: Bonus guess, bonus score

**Baseline Non-Scoring BPS**:
Player structural Bonus Points System accumulation per 90 minutes excluding discrete scoring events ($\text{bps} - (24G + 12A + 12\text{CS} + 2\text{Saves})$), capturing pass completion, recoveries, dribbles, key passes, and Opta `influence`. Shrunk toward position mean and added to projected scoring-event BPS (`xbps`) prior to Plackett-Luce bonus allocation.
_Avoid_: Raw total BPS as baseline, double-counting goal/assist/CS BPS, unshrunk cameo BPS/90

**Causal Panel Feature Engine**:
Single expanding-window feature builder computing historical training rows ($g < \text{target\_gw}$) and target prediction rows ($g \ge \text{target\_gw}$) strictly from pre-fixture performance rows (`gameweek_id < g` and `kickoff_time < deadline_g`) in memory without external file reads or terminal player metadata. Guarantees zero train/test skew and zero lookahead leakage.
_Avoid_: Separate training vs. inference feature formulas, reading row $g$ market/transfer columns at $g$, pooling test rows into standardization statistics

**Offset Residual Multiplier**:
Component ML formulation where the Feature Contract's Empirical Bayes shrunk rate serves as the base log-offset prior ($\log \mu_{\text{base}}$) and the ML model predicts a bounded, pool-centered multiplier $\exp(f(X)) \in [c_{\min}, c_{\max}]$ (mean $1.00$ across the active Gameweek pool) on top of that prior.
_Avoid_: Direct unshrunk rate regression, uncentered multipliers that drift global signed bias, relaxing defender xG shrinkage below $K=2400$

**Two-Stage Empirical Bayes GLM**:
An event-level regression fitting a league-wide baseline GLM with a log-minutes offset in Stage 1, and applying Empirical Bayes shrinkage to player-level residuals based on fixture sample size in Stage 2.
_Avoid_: Per-player regression, unregularized OLS

**Defcon Pearson Dispersion**:
A runtime diagnostic measuring the Pearson chi-square statistic on defensive action residuals to dynamically select between Poisson, Negative Binomial, and quasi-Poisson distributions.
_Avoid_: Fixed distribution, arbitrary variance scaling

**Team Defensive Event**:
A model abstraction treating goals conceded and clean sheets as team-level properties of the opponent's expected attack, scaled to individual players via minutes exposure. Cold-Start Players with no Prior-Season Seed take Destination Team Concede Rate as the club λ.
_Avoid_: Per-player goal conceded rate, individual clean sheet rate

**Dashboard Data Contract**:
Exported player metadata, historical rates, per-gameweek Event Component projections, fixtures (opponent / H|A / Modified FDR), availability (status / chance / news), active `minutes_cascade` mode metadata, and Champion Trust for Explorer + Transfer Plan Surface chrome. Includes User Squad identity, ITB, Selling Price, Free Transfer Bank, and Transfer Plan Available Chips. Export grain covers unfinished Gameweeks through Season End (`resolve_horizon_start` to `SEASON_END_GW = 38`); Explorer ranking band is the Planning Horizon slice. Applies automated `SP_Soft_Shield_M1` by default across every exported model (`step = 0..5` `soft_curve` tail guard; explicit `--xmins_override` / `--no-minutes-cascade` flags; never silently reads `data/planner/xmins_override.csv`). Projection Parity Invariant (ADR 0052, ADR 0072): for every unfinished Gameweek, projected points and minutes in `dashboard_data.json` and `data/{model}.csv` are strictly identical. `ADR 0069` validation captures stay pure Layer 1. Not Transfer Plan JSON (`data/transfer_plan_scenarios.json` is separate). Not Dream Team IDs.
_Avoid_: UI state, solver export, Full-Season Window as the product slice, Transfer Plan embed, prefilled_squad_ids, Dream Team persist, projection drift between CLI and dashboard, auto-loading `data/planner/xmins_override.csv` on refresh

**Dashboard Refresh**:
In-page FPL ingest plus Primary Projection Model rewrite of the Dashboard Data Contract (Champion if none selected). Charts reload without restarting the server. Exclusive with Dream Team Solve and Transfer Plan Solve. `commands.dashboard` does not ingest on process start. When processed tables are newer than dashboard JSON (or JSON is missing), Open projects Primary from disk then serves. Else paints last JSON. `--models` still exports Comparison Slate. Does not scrape lineups. Does not require `commands.run_model` or a prior `refresh_data` before opening the dashboard. Does not Solve a Dream Team or Transfer Plan Scenarios.
_Avoid_: Re-solve, `--rebuild-roles`, blocking process start on ingest, table-gated Project, auto-MILP on open, Dream Team Solve as Refresh, projecting Comparison Slate on Refresh

**Interactive Squad Builder**:
Retired product surface. Not a dashboard tab. A sandbox 15 is not a product object. Squad Board is the User Squad plus Squad What-If, not this. Dream Team is an Explorer overlay, not this.
_Avoid_: Roster picker, drag list, live tab name, treating Explorer as a draft sandbox, Squad Board, Squad What-If, Dream Team as a pitch 15

**Squad Board**:
Explorer panel that draws the User Squad as pitch plus number strip. Header shows ITB, Free Transfer Bank, and Hit warning. Number strip shows per-Gameweek Squad xP as what-if (Δ vs User Squad). Shirt C/VC are Auto Captain and Auto Vice-Captain. When Official Captain differs from Auto Captain, a hint names the Official Captain. No User Squad: empty board and a Refresh CTA; Explorer table still works. Same Planning Horizon and Primary Projection Model as Explorer. Not a Transfer Plan. Not Interactive Squad Builder. Not Dream Team.
_Avoid_: Squad Builder, sandbox 15, pitch planner as a second product, inventing a 15 when User Squad is missing, Load MILP Squad, Dream Team on the pitch, treating Squad Board as Transfer Plan Surface

**Squad What-If**:
Browser-only overlay on the Squad Board. One 15 and one Starting Shape for the whole Planning Horizon. Pool-onto-slot is a same-Position transfer; a wrong-Position drop does not land. Drag on the pitch is an XI↔bench sub. Reload and Reset restore the User Squad. Does not Force Keep, Force Ban, Re-solve, or change FPL. A Hit is a warning, not applied. May carry a Rule Breach. Does not load a Dream Team. Does not load a Transfer Plan or Transfer Plan Scenario.
_Avoid_: Interactive Squad Builder, sandbox 15, Re-solve, applying Hits, persisting a second 15, per-Gameweek transfers, Transfer Plan as What-If, Dream Team as What-If, populating What-If from Transfer Plan Surface

**Dream Team**:
Projected legal 15 for this Planning Horizon under current budget (ITB + Selling Prices of the User Squad; £100.0m if no User Squad). Explorer overlay only (badge Dream); frozen 15, no later transfers; Primary Projection Model; session-only. Exclusive with Dashboard Refresh and Transfer Plan Solve. Serial HiGHS (parallel off, one thread). Not a played chip. Not a Transfer Plan.
_Avoid_: FPL in_dreamteam, dreamteam_count, realized GW XI, Wildcard 15, WC badge, Transfer Plan as Dream Team, sandbox 15, Guide 15, Best 15, Load MILP Squad, Available Chip gate, --preseason £100.0m when a User Squad exists, Assume 90 in the MILP, xmin_lb 100, embedding IDs in the Dashboard Data Contract, concurrent Refresh

**Rule Breach**:
Squad What-If state that violates club cap, ITB ≥ 0, or Starting Shape. Banner is noticeable; Squad xP and ITB still compute. Wrong-Position drop is refused, not a Rule Breach.
_Avoid_: illegal (unqualified), hard validation, treating a Rule Breach as a refused drop, 2–5–5–3 as a flag

**Auto Captain**:
XI Player with the highest xMins-weighted Gameweek Projection in that Gameweek. Shirt shows Horizon Start’s Auto Captain. Not Official Captain. Not manual. Not Assume 90. Not a bench Player.
_Avoid_: official C, Official Captain, manual C, Assume 90 C, horizon-total C, captaining the bench

**Official Captain**:
Captain set on the User Squad in FPL. Distinct from Auto Captain. Squad Board hint when it differs from Auto Captain. Not used in Squad xP or Δ.
_Avoid_: Auto Captain, shirt C as the FPL pick

**Auto Vice-Captain**:
Second-highest xMins-weighted Gameweek Projection in the XI that Gameweek. Mark only. No appearance chain into the extra 1×.
_Avoid_: VC expected points, C/VC minutes chain, official VC

**Squad xP**:
One Gameweek: sum of Gameweek Projection xP over the Squad Board 15, plus one extra 1× Auto Captain. Bench is included; no auto-sub. Δ vs User Squad uses Auto Captain on both sides. Component Profile is the same 15 without the extra 1×.
_Avoid_: official FPL GW score, scoring 15, Expected GW Score, Transfer Plan week score, Component Profile as captained

**Expected GW Score**:
One Gameweek Transfer Plan metric: expectation of Official-style GW points for that plan week. Scoring XI after probabilistic autosubs from Appearance Probability / Participation State (legal formation preserved); plan captain multiplier (2×; 3× if Triple Captain booked that week); C→VC chain onto plan vice when captain does not appear; Bench Boost weeks include bench under Official BB rules; subtract Hits × hit_cost. Distinct from Squad xP and Solver Objective. Direction Higher ↑. Ideal = Official FPL GW points for that plan week.
_Avoid_: Squad xP, Solver Objective, Auto Captain as the plan double, ignoring Hits, deterministic-only autosubs as the Must definition, treating Auto Vice-Captain mark-only as this chain

**Transfer Plan Scenario**:
One ranked Must solve on Transfer Plan surface. Arms: **Strategic** (live `weekly_hit_limit=1`, enforces 5 quantitative MILP variance constraints: Hit Friction Buffer $\lambda_{\text{hit}}=1.8\text{ pts}$ / $5.8\text{ xP}$ hurdle, Capped xMins Risk Ramp on outfield starters from $65.0\text{ mins}$ down to $35.0\text{ mins}$ with $0.0\text{–}10.0\text{ pt}$ linear penalty, First-Bench Cover $\ge 12.0$ soft cover sum over $[35.0, 65.0]$ mins with $-1.5\text{ pt}$ slack penalty, Defensive Stack Cap $\le 2$ DEF/GKP starters per Club with $-1.2\text{ pt}$ slack penalty, and GK Transfer Friction $-1.5\text{ pt}$ penalty waived on Wildcard/Free Hit; ADR 0074), **Unconstrained** (formerly Optimal; live `weekly_hit_limit=1`, `hit_cost=4.0`, zero variance penalties), **No Hit** (`weekly_hit_limit=0` for whole Transfer Plan Horizon; Free Transfers only). CLI solver defaults to Strategic, reflects No Hit via `--no-hit` / `--arm no_hit` and Unconstrained via `--arm unconstrained`. Arms solve concurrently (each HiGHS serial). Surface shows each arm as it finishes, then final-ranks by Σ Expected GW Score. Chip variants are Should, not Must. Always show every feasible arm (no domination drop). Rank key = sum of Expected GW Score over Transfer Plan Horizon (undiscounted). Solver Objective may display as secondary; does not rank. Live arm may stop within 1% of best Solver Objective and then shows “Within 1% of the best Solver Objective.” 20-minute clock stop with wider gap shows “Stopped at 20 min, {gap}% from the best Solver Objective.” Proven arm shows nothing. ADR 0042. ADR 0043. ADR 0053. ADR 0061. ADR 0074.
_Avoid_: Roll / 1 FT as Must arms, Start transfer-count pins as Must, Conservative heuristics (flagged bans and single-match locks retired in favor of native MILP constraints), forced single-Hit arm, chip×transfer grid in Must, ranking by Solver Objective, Start-week Expected GW Score alone as the sort, hiding a losing arm, sequential wall-clock as the product rule, reading the 1% line as Expected GW Score, hiding an unproven arm, applying this stop to Dream Team or Transfer Plan Walk-Forward, binary 65m cliff distortion

**Capped xMins Risk Ramp**:
Zero-schema piecewise-linear outfield starter risk penalty ($10.0 \cdot \mathrm{clip}((65 - xMins)/30, 0, 1)$, zero above $65\text{ mins}$) and continuous soft bench cover ($\mathrm{clip}((xMins - 35)/30, 0, 1)$ against $\ge 12.0$ target) replacing the binary $65\text{m}$ starter-floor cliff across live and historical Strategic solvers while preserving exact $0\%$-loss $k$-domination pruning on computed risk coefficients (ADR 0074).
_Avoid_: Binary $65\text{m}$ cliff, penalizing healthy $65\text{m}+$ starters, hardcoded pruning bounds ignoring caller overrides

**Stale Transfer Plan Scenarios**:
Last `transfer_plan_scenarios.json` kept after Dashboard Refresh but marked `meta.stale`. Still shown on Transfer Plan Surface with a re-solve banner. Cleared when Solve scenarios completes again. Not wiped on Refresh.
_Avoid_: deleting scenarios on Refresh, treating stale as current projections

**Transfer Plan Surface**:
Peer dashboard view beside Explorer (product tabs). Shows ranked Transfer Plan Scenarios (progressive while Solve runs). Expected GW Score week strip is a navigator: select a Gameweek to show that week's buys/sells, Hits, and read-only plan XI (plan captain marked). Default selected Gameweek = Transfer Plan Start. Rank key = horizon sum of Expected GW Score; Solver Objective is secondary only. Chip calendar = UI over Booked Chip and Enabled Chip (Surface only; default none enabled). Auto Captain + Auto Vice-Captain + next-best 1–2 XI by xMins-weighted xP for Transfer Plan Start only (no ownership/EO). Champion Trust echoed on the tab. Reloads last scenarios from disk; resumes an in-flight Solve. Does not load into Squad What-If. Squad What-If and Dream Team stay on Explorer only. ADR 0034.
_Avoid_: loading Transfer Plan into Squad What-If, Dream Team as the plan, plan-dock-only as Must layout, scenario-stack without peer tab, treating read-only plan XI as What-If, chip×transfer ranked arms as Must, inventing chips by default, manual C/VC, EO on next-best, requiring re-solve after every browser reload of a finished Solve, display-only week strip without GW selection

**Champion Trust**:
On-product Model Champion identity for a single User Squad: Champion name and provisional flag when `promotion_status` is provisional. Shown in Explorer header and echoed on Transfer Plan Surface. Signed Bias, Decision Regret, and Transfer Plan Walk-Forward ranking stay in research companions / CLI — not Trust chrome. Does not calibrate live xP from bias (ADR 0033).
_Avoid_: research-CSV-only trust, separate Trust tab, Signed Bias / Decision Regret / Walk-forward in the Trust line, showing validated or other promotion statuses in Trust, calibrating projections from Signed Bias, treating walk-forward as a live Transfer Plan

**Transfer Plan**:
MILP 15-player result over a Transfer Plan Horizon: per-gameweek User Squad, lineup, transfers in and out, free transfers, hits, Force Keep, Force Ban, Booked Chips, and Enabled Chips. Weekly planner model selection resolves remote freshness, serves `verified_scorecard_leader` on a sealed validation slate else Confirmed Champion, and supports one-plan overrides (ADR 0070). Fixture xP scale = Matchup Share → Club Strength → neutral (ADR 0037). Modified FDR is difficulty only. Starting 15 is the live User Squad when it exists, otherwise a preseason draft. Starts from Transfer Plan Start (`is_next` / earliest open deadline, not locked in-play week). Weekly product path: dashboard Solve scenarios → `data/transfer_plan_scenarios.json` (top arm also written to `data/solution.json`). CLI: `commands.solve` → `data/solution.json`. Default solver optimality gap = `0.0` (ADR 0057). Shown on the Transfer Plan Surface as ranked Transfer Plan Scenarios. Distinct from Transfer Plan Surface (object vs view). Not Explorer, not Canonical Preseason Chip Path, not a sandbox 15, not Squad What-If, not Dream Team.
_Avoid_: team plan, Re-solve as the only product UI, Load MILP Squad, research chip path, Dual-Vector xP, Squad Builder, Official Fixture Difficulty as Transfer Plan score, sole live product surface, Squad Board as the plan, Dream Team as the plan, solving transfers for a deadline-passed gameweek, collapsing into Squad What-If, treating CLI emit as the Surface, claiming live default 1% gap (ADR 0043)

**Transfer Plan Start**:
First Gameweek of the Transfer Plan Horizon. Must be a Gameweek whose transfer deadline has not passed (defaults to `is_next`, or earliest unfinished if `is_next` unset; preseason fallback GW1). Transfers cannot be made for an active or locked Gameweek. Distinct from Explorer Horizon Start.
_Avoid_: solving for a live in-play gameweek, setting Transfer Plan Start to a passed deadline, confusing with Explorer Horizon Start

**Transfer Plan Horizon**:
The Gameweek window [Transfer Plan Start, Transfer Plan Start + horizon - 1] over which the MILP solver optimizes squad transfers.
_Avoid_: including passed deadline weeks, optimizing transfers during in-play gameweek

**Force Keep**:
User override. A Player who must be in that gameweek’s scoring 15 (Free Hit 15, Wildcard 15, or the owned 15). Specified per gameweek in the Planning Horizon. Owned or unowned (unowned is a forced buy). Hits are allowed; an infeasible Keep fails the solve. Not FPL deadline freeze of a passed gameweek. Not the rolled 15 under a Free Hit.
_Avoid_: lock, locked, deadline lock, preference pin, requiring Keep in the FH backing 15

**Force Ban**:
User override. A Player who must not be in that gameweek’s scoring 15. Owned: must leave that gameweek and may return later. Unowned: do not buy that gameweek. Hits are allowed; an infeasible Ban fails the solve.
_Avoid_: lock, exclude, availability flag as a projection edit

**Chip Set**:
One of two identical chip inventories per season. Set 1 is GW1–19 and expires unused at the GW19 deadline. Set 2 is GW20–38 and is a fresh inventory; spending a Set 1 chip does not consume the Set 2 copy.
_Avoid_: season chips, one BB per season, carrying unused Set 1 chips into GW20

**Available Chip**:
A chip still unspent in one Chip Set. Booked Chip and Enabled Chip are offered per Chip Set, not once per season. On a Planning Horizon that includes both GW19 and GW20, Set 1 and Set 2 copies of the same chip are two Available Chips if unspent. Preseason / no User Squad: all Set 1 chips are available.
_Avoid_: enabling a spent chip, treating Set 1 spend as blocking Set 2, one BB toggle across a GW19/GW20 straddle

**Booked Chip**:
A chip forced on one specific gameweek in the Planning Horizon, chosen from Available Chips. That gameweek must belong to the Chip Set of that Available Chip. At most one chip per gameweek. Distinct from Enabled Chip.
_Avoid_: Enabled Chip, Canonical chip path, playing two chips in one gameweek

**Enabled Chip**:
A chip the user intends to play once in this Planning Horizon without pinning the week, chosen from Available Chips. The solver must place it on a gameweek in that Chip Set that has no Booked Chip. Default is none enabled; the solver does not invent chips. Enabling Set 1 BB and Set 2 BB is two Enabled Chips.
_Avoid_: Booked Chip, optional chip, enabling all four by default, Canonical chip path, one BB for a straddle horizon

**Solver Objective**:
The decayed quantity the MILP maximises over the Planning Horizon. Distinct from undiscounted Gameweek Projection xP in the solver report.
_Avoid_: xP, score, total_xp, research total_6gw_xp, Explorer Total column

**Hit**:
A paid transfer beyond the Free Transfer Bank. Official cost is 4 points per paid transfer (solver `hit_cost` default). Live Transfer Plan allows Hits (`weekly_hit_limit` 1). Distinct from spending banked Free Transfers.
_Avoid_: minus, treating any transfer as a Hit, forbidding live Hits as the default, treating a Hit recommendation as xP overprediction without Champion Signed Bias vs Realized Points

**Decision Tree Planner**:
Visual branching scenario graph (React Flow canvas) with strict horizontal straight-line matrix layout (columns = Gameweeks, rows = branch lanes) replacing legacy linear strategy solvers. Canvas depth strictly locked to Planning Horizon. Allows creating multi-gameweek transfer decision paths from a pre-deadline Current User Squad origin, manually adjusting lineups on tactical pitch drawer, and optimizing forward branches via Highs MILP. Distinct from linear Transfer Plan Surface. ADR 0058.
_Avoid_: Solio clone, legacy Strategy Solver, linear-only transfer plan, free-form dragging, staggered-Y diagonal branches

**Plan Node**:
Discrete scenario state in Decision Tree Planner locked on straight-line grid representing specific Gameweek lineup (15 players, captain, vice-captain), transfers in/out, remaining bank, available free transfers, and evaluation metrics. Tracks dual state: `solverRecommendation` (cached MILP solution) and `lineup` (manual edits), with instant reset to solver. Child nodes inherit parent node squad and bank state. ADR 0058.
_Avoid_: leaf-only planning, resetting squad on each branch, floating canvas coordinates

**Branch Solve**:
On-demand Highs MILP optimization starting from specific parent Plan Node squad, bank, and free transfer state over remaining horizon (Horizon End - Target GW + 1), generating or updating child Plan Nodes along that straight-line branch lane without mutating sibling branches. Scored by Model Champion under chosen Risk Preset. ADR 0058.
_Avoid_: re-solving from live squad on mid-tree nodes, linear baseline solve, overwriting sibling branches

**Risk Preset**:
A named configuration of MILP optimization hyperparameters balancing immediate floor vs multi-gameweek upside: Safe (`decay_base: 0.75, bench_weight: 0.20, hit_cost: 4.5, weekly_hit_limit: 0`), Default (`decay_base: 0.85, bench_weight: 0.10, hit_cost: 4.0, weekly_hit_limit: 1`), Optimistic (`decay_base: 1.00, bench_weight: 0.03, hit_cost: 4.0, weekly_hit_limit: 1`), and High Risk (`decay_base: 0.92, bench_weight: 0.05, hit_cost: 3.5, weekly_hit_limit: 2`). Formerly DDP Preset.
_Avoid_: DDP, unconstrained hit limit in Safe mode

**Champion Signed Bias**:
Mean of `projected_points − actual_points` vs Realized Points for the Model Champion. Gate companion: `docs/research/champion-signed-bias-2025-26/champion_bias_summary.csv` `signed_bias`. Positive = overprediction. Not FPL `ep_*`. Process Points is a separate research eval target (`--eval_target process`), not this gate.
_Avoid_: calibrating live xP from this cell, FPL `ep_next`, third-party xP as the gate, Process Points as the ADR 0033 gate

**Blended Eval Target**:
Mean of Realized Points and Process Points per player-gameweek (50/50, all positions). Primary scoring target for historical Common-State Paired Decision Value on `S-1`/`S-2` alongside mandatory Realized Points co-checks (ADR 0074), and supporting diagnostic screen for active `S` and single-gameweek backtests (ADR 0044, ADR 0066). Companions triple-report `realized|process|blend`.
_Avoid_: position-weighted blend, Process-only primary, Blended without Realized guardrails, replacing Realized Points in active-season `S` confirmation, calibrating live xP from this cell, component-gap ranking primary

**Component MSE Share**:
Additive attribution of Official Realized Points squared error to one Event Component: $\mathrm{mean}(e_c\cdot e)/\mathrm{mean}(e^2)$. Primary ranking object for which Event Component to improve next. Not Historical Promotion Gate primary. Companion: `docs/research/champion-component-gap/component_gap_summary.csv` `mse_share`. Canon: `docs/research/INDEX.md` Eval canon.
_Avoid_: component MAE as the gap rank, Blended/Process component ledgers as primary, Extended Process Points

**Oracle Minutes Screen**:
Exploratory offline evaluation conditioning projection models on actual match minutes played (`external_xmins = actual_minutes`) to isolate component projection fidelity from minutes prediction noise. Pre-screening sieve before the Historical Promotion Gate; not an operational scoring mode or promotion primary.
_Avoid_: live oracle minutes, operational xMins replacement, treating oracle MAE as the promotion gate primary

**Unseeded Starter Adaptation**:
Dynamic relaxation of prior pseudo-minute shrinkage weights ($K$) for players lacking a prior-season archive seed once starting pitch tenure is established in the current season.
_Avoid_: manual player overrides, bypassing position priors before tenure evidence, unconstrained rate extrapolation


**Cross-Gameweek Dispersion**:
Mean over a player pool of per-player sample Gameweek-to-Gameweek SD within a window, reported with median as skew check. Companion: `docs/archive/xp-cross-gw-dispersion/dispersion_summary.csv` `mean_SD`. Expectation should swing less than actuals, not equal them.
_Avoid_: score movement, pooled SD across player levels, SD of weekly means, ranking 6-GW live against 38-GW archive

**Fixture Swing**:
Live-horizon per-player SD of one xP component with minutes frozen, isolating fixture-driven move. Companion: `docs/archive/xp-cross-gw-dispersion/fixture_component_swing.csv` `mean_SD`.
_Avoid_: score movement, week-to-week revision after re-projection, treating horizon-frozen minutes as form change

**Attack Swing Ratio**:
Diagnostic (directional, no fixed bar): walk-forward 60+ MID/FWD xp-attack SD ÷ Process SD on the same slice. Guards the fixture-swing experiment against accuracy bought with flatness.
_Avoid_: optimization target, fixed halfway bar, pooled all-position swing

**Free Transfer Bank**:
Unused Free Transfers held, cap 5. One new Free Transfer accrues each Gameweek. Spending the bank is not a Hit. Wildcard and Free Hit preserve carried bank unchanged (`ft_used = 0`, `ft_after = ft`; no `+1` accrual; pre-chip open-GW transfers refunded on activation; raw `WC` swaps stay in `transfer_count`).
_Avoid_: Hit, unlimited transfers, requiring the weekly Free Transfer to be spent, ITB, deducting FTs or adding `+1` on WC/FH, wiping active WC/FH bank when `limit=null`

**Free Transfer Value**:
Solver Objective credit per Free Transfer held in post-transfer carried Free Transfer Bank (`fts[w + 1]`). Marginal value differs by bank size in Strategic arm (first spare Free Transfer kept as precautionary injury cover worth more than fifth, plus weekly holding buffer credit waived on live Wildcard/Free Hit weeks and `ft_use_penalty = 0.5`; ADR 0065). Serialized `solution.json` exposes `ft`, `ft_used`, and `ft_after`. Not part of Expected GW Score.
_Avoid_: FT bank, rollover bonus, pre-transfer terminal double-count, treating Free Transfer Value as xP, crediting spare-FT hold bonus on live WC/FH weeks

**ITB**:
Unused cash of the User Squad in £m (official "in the bank"). Squad What-If ITB = current ITB + Selling Prices of Players out − Prices of Players in. Distinct from Free Transfer Bank.
_Avoid_: Free Transfer Bank, Price sum, remaining budget, bank (ambiguous)

**Transfer Target Policy**:
Research constraint on which Positions a Free Transfer may change in Transfer Plan Walk-Forward. Distinct from Starting Shape and from Expected Role Rotation.
_Avoid_: rotation, fix DEF (ambiguous), lock

**Attack-Targeted FTs**:
Transfer Target Policy: Free Transfers may not change DEF or GKP unless the owned Player meets the Did-Not-Play Exception for that deadline Gameweek.
_Avoid_: rotate MID/FWD, fix defence

**Defence-Targeted FTs**:
Transfer Target Policy: Free Transfers may not change MID or FWD unless the owned Player meets the Did-Not-Play Exception for that deadline Gameweek.
_Avoid_: rotate DEF, spend transfers on DEF

**Did-Not-Play Exception**:
Transfer Target Policy override: an owned Player may be transferred even if that Position is targeted-fixed when Model Champion `p_dnp ≥ 0.5` on the deadline Gameweek only. Not a later week in the Planning Horizon. Not terminal `chance_of_playing`.
_Avoid_: horizon-wide injury flag, archive chance_of_playing, requiring p_dnp = 1

**Defcon-Floor Tilt**:
Research solver score for DEF and MID: Gameweek Projection xP plus `xp_defcon` (Defcon counted twice). GKP and FWD stay on vanilla xP. Frozen before Realized Points are inspected.
_Avoid_: Defcon-only ranking, consistency, hard pool filter

**Attack-Ceiling Tilt**:
Research solver score for DEF and MID: Gameweek Projection xP minus `xp_defcon` (Defcon stripped). Goals, assists, and clean sheets unchanged. GKP and FWD stay on vanilla xP. Frozen before Realized Points are inspected.
_Avoid_: high ceiling, ignoring clean sheets, FWD Defcon strip

**Mix**:
Unordered set of 1–5 Players scored as one bundle: sum Price, each Gameweek Projection in the Planning Horizon, and horizon total. Mix vs Mix requires the same size (1 vs 1, 2 vs 2, 3 vs 3). Same position is not required. A Player occupies at most one Mix. View-only: a Mix does not Force Keep or Force Ban. Not a Transfer Plan, not a legal 15. Not drawn in Explorer (ADR 0027).
_Avoid_: combo, package, alternative 15, Differentials Ranking (retired), solver squad, Plan this Mix, same Player in both Mixes, Mix order, Re-solve from Mix, live Mix panel, Component Profile as Mix

**Effective Ownership**:
Retired from product. Was Top-10k Overall captain-adjusted ownership via Official standings + entry picks crawl on Refresh. Crawl unreliable; Differentials Ranking removed with it. Research notes on Official path remain under `docs/archive/wayfinder-transfer-plan-spec/`. Not overall `selected_by_percent`.
_Avoid_: selected_by_percent as EO, shipping Top-10k EO product, pinning 10k picks

**Differentials Ranking**:
Retired from Explorer. Was EO-backed table of unowned Players. Do not fake from overall Own%.
_Avoid_: differential (bare), Mix, EO/top-10k panel, overall Own% stand-in

**Mix Member**:
A Player occupying Mix A or Mix B, never both. Distinct from highlighting a Player in Explorer and from a Dream Team badge.
_Avoid_: selected player, overlapping Mix occupancy, Dream Team

**Assume 90**:
Retired from Explorer product UI. Was a view-only full-90 rescale; charts/table now use xMins-weighted projections only. Switch Y-axis between xP per Gameweek (default) and Projected Rate instead.
_Avoid_: explorer Assume 90 toggle, Component Profile dual xMins|Assume 90 column

**Component Profile**:
Squad Board table of the What-If 15: clock xMins row plus Event Component xP per Gameweek and horizon total (xMins-weighted). Appearance xP is minutes points, not clock minutes. Not Mix. Not the selected-player card.
_Avoid_: Mix, treating Appearance xP as xMins, player-row as this table, Assume 90 dual column

**Player components**:
Explorer card for the selected pool Player. Planning Horizon clock xMins and Event Component xP as horizon total and average per Gameweek. Not Component Profile. Not Mix.
_Avoid_: Squad Board 15 totals, treating Appearance xP as xMins

**Explorer**:
Live product dashboard tab (peer to Transfer Plan Surface). Ranks Feature Contract Players on the Planning Horizon. Layout: Squad Board + Component Profile, toolbar, rank table (Total · /GW · per-GW · /90 · xMins), ownership and price charts, Player components. Y-axis default xP per Gameweek; switchable to Projected Rate. Same Feature Contract, Primary Projection Model (default Model Champion), and Modified FDR. Dream Team is a pool overlay (chart + table), not a filter. No Role column. Mix vs Mix is not drawn. Differentials Ranking / Top-10k EO retired. Not the Transfer Plan. Champion Trust in the header. Not a Season Window ranking. Standard lead columns: `Player` → `Position` → `Club` → `Price` → `xP` → `xP / GW`, with native pinned identity columns.
_Avoid_: Ownership Explorer (legacy tab name), Ownership Value Explorer (research HTML), 3D scatter, First-Half Horizon as the product band, Dual-Vector explorer xP, Official Fixture Difficulty as Explorer score, Expected Role as a rank field, Explorer-only as hiding the User Squad, live Mix vs Mix, Dream Team as the table filter, collapsing Transfer Plan Surface into Explorer, README-only legends, shipping Differentials Ranking on overall Own%, Assume 90 Explorer toggle, Top-10k EO crawl product

**Reality Check Triad**:
Three-layer performance comparison pairing observed season Actuals (`Goals`, `Assists`, `GI`, `Actual Mins`, `Starts`, `CS`), Opta Underlying Expected process (`xG`, `xA`, `xGI`, `xGC`), and Forward Model Projections (`xP Goals`, `xP Assists`, `xP GI`, `xMins / GW`, `xP CS`) in adjacent sortable numeric columns in Explorer and Watchlist tables. Not collapsed string cells. Not backward-only actuals.
_Avoid_: Form vs Fixture toggle, Actual / Expected string cell

**Player Watchlist**:
Session-persisted scouting panel on Explorer tracking up to 15 transfer targets. Supports multi-view comparison presets (`Schedule (Heatmap)`, `Overview`, `Reality Check`, `Attacking`, `Defensive`) with 4-tier emerald score heatmap highlighting. Selecting a row activates Top Action Bar inspection. Distinct from Explorer Squad What-If and Dream Team.
_Avoid_: Wishlist, Transfer Targets sandbox, treating Watchlist as an optimization constraint

**Decision Regret**:
Actual-point gap between a decision made from Projections and the best legal hindsight alternative under identical constraints. Initial scope: one-Gameweek starting XI, bench order, captain, and vice-captain. Research / CLI evidence; not Champion Trust chrome.
_Avoid_: Squad Gap (ambiguous), optimizer gap, Decision Regret in the Trust header

**Transfer Plan Walk-Forward**:
Research evaluation of a Transfer Plan policy. At each historical Gameweek deadline in a Season Window, solve from Projections built only on history before that deadline, then score that Gameweek's scoring 15 on Realized Points. Same This-Season Evidence clock as production (ADR 0024). Distinct from model MAE backtest and from one-Gameweek Decision Regret. Exploratory on archive data without Availability Snapshots. Not a product Transfer Plan; ranking stays in research companions, not Champion Trust chrome.
_Avoid_: backtest (ambiguous with model MAE), hindsight oracle, treating walk-forward as the live Transfer Plan Surface, in-season Prior-Season Seed after This-Season Evidence, Walk-forward ranking in the Trust header

**Ideation Proposal / Idea**:
Unverified candidate projection mechanism, mathematical formulation, parameter grid, and Python implementation skeleton (auto-scaffolded if omitted) registered in `idea_queue.csv` and documented in dedicated markdown dossier under `docs/research/candidate-ideation/ideas/<idea_id>-<slug>.md`. Transitions from `untested` to `in-progress` when selected by `explore-candidate`.
_Avoid_: Candidate (for unverified queue rows), Prototype (for markdown specifications)

**Prototype**:
Ephemeral code artifact and variant class instantiated within smoke-test lane (`smoke.py`) during candidate exploration. Evaluates empirical parameter grids and ablates component mechanisms against Model Champion on development season.
_Avoid_: Idea, Model Candidate, frozen Candidate, Inert Prototype

**Inert Prototype**:
Prototype whose implementation defect, filter guard, or downstream hook overwrite produces zero active Gameweeks or negligible projection shift on Exogenous Playable Pool with zero combined regret delta against Model Champion. Halted pre-gate as execution defect; never recorded as Dead Lever in Candidate Ledger.
_Avoid_: Dead Lever, evaluated failure, valid negative result

**Model Champion**:
Currently selected operational Projection Model, retained as primary comparator for historical and live evaluation. CLI commands (`run_model`, `report`, `decision_regret`, `solve`) default to Model Champion when model name omitted or passed as `--champion` / `"champion"`.
_Avoid_: Default model, production model

**Model Candidate**:
Frozen, complete Projection Model class registered in `models/` (subclassing `BaseModel` or `CompositeProjectionModel`) passing prototype smoke testing, evaluated against Model Champion under ADR 0064 two-season promotion gate. At most two Candidates tracked concurrently (three-model comparison including Champion).
_Avoid_: Experimental model, challenger, unverified proposal

**Candidate Ledger**:
Authoritative git-tracked audit registry (`docs/research/candidate-ledger/candidate_ledger.csv` and `docs/research/candidate-ledger/candidate-ledger.md`) logging every evaluated candidate lever, baseline, evidence date, delta, and revisit eligibility.
_Avoid_: Experiment log, model history, benchmark spreadsheet

**Dead Lever**:
Evaluated candidate projection mechanism or parameter variant failing Historical Promotion Gate or guardrails, placed under mandatory 1-year moratorium (`revisit_after = evidence_date + 1 year`) during which rebuilding, re-sweeping, re-smoking, or proposing is prohibited.
_Avoid_: Failed model, discarded feature, soft rejection, Inert Prototype

**Revisit Period**:
Mandatory 1-year lock following failed candidate gate evaluation before identical or retuned mechanism re-evaluated. Only explicitly overridden by user directive.
_Avoid_: Cooldown, probation, retest delay

**Ledger Screen**:
Automated pre-exploration and ingest screening step comparing proposed ideation mechanisms against active dead levers in Candidate Ledger, tagging matches with `dead-match` status to prevent wasted compute.
_Avoid_: Duplicate check, novelty filter, linting

**Primary Projection Model**:
The active model selected in the dashboard to drive Explorer ranking, Squad Board, Component Profile, and Dream Team. Defaults to the Model Champion. Does not select the Transfer Plan datasource; that is always the Model Champion.
_Avoid_: Active UI model, pitch model, MILP model, Dream Team as Champion-only when Primary differs

**Secondary Comparison Model**:
Retired with Interactive Squad Builder. Overlay xP/Diff columns are not a product control. Explorer uses the Primary Projection Model only. Transfer Plan is always the Model Champion.
_Avoid_: Compare model, overlay model, Compare Models checkbox

**Decision-First Evaluation**:
Model comparison hierarchy that prioritizes Decision Regret, falls back to xP MAE when Decision Regret is unavailable, and treats xMins MAE, bias, and rank correlation as guardrails.
_Avoid_: Prediction-only evaluation, aggregate score

**Development Screen**:
Stage 1 diagnostic filter on Development season (2025-26, seed 2024-25) evaluating parameter grids before Candidate freeze and Confirmation registration (ADR 0064, ADR 0066). Tier 1 checks minutes metrics; Tier 2 checks Oracle Minutes event gate ($P \ge 0.65$); Tier 3 evaluates £100m 15-player squad + bench auto-subs walk-forward ($P \ge 0.75$, $\text{min\_effect} = 0.0$, neutral `0.5` tie credit on exact zero-delta bootstrap draws, segment loss floors, guardrails, and `grid_positives` diagnostic). Holds zero final promotion or Dead Lever authority.
_Avoid_: Dev gate, paper win, smoke gate

**Historical Promotion Gate**:
Multi-season historical qualification protocol for `S-1` Development and untuned `S-2` Historical Filter (ADR 0047, ADR 0064, ADR 0066, ADR 0074). Evaluates Candidate vs Model Champion via primary `1-GW` Common-State Paired Decision Value (Blended Eval Target primary with Realized Points non-harm co-check, MPES, and single-look `S-2` family discipline), data-driven `K=3` Multi-Calendar Rolling Guardrail, and Projection Guard Tiers (`Hard Core Projection Guards` + `Micro-Event Tail Guards`). Separate from active-season `S` independent Rolling Replay Net Score confirmation (`ADR 0069`, `ADR 0070`).
_Avoid_: Single-path rolling MILP as primary `S-1`/`S-2` gate, automatic promotion without human approval, unseeded confirmation evaluation, unconstrained lineup evaluation, peeking `S-2` across multiple family variants

**Common-State Paired Decision Value**:
Primary historical `S-1`/`S-2` evaluation estimand comparing Candidate and Confirmed Champion multi-period Strategic MILP immediate decisions from Champion's verified causal weekly `pre_state` snapshots (`1-GW` exact `transition` scored on Blended Eval Target with Realized Points co-check; decayed `H-GW` fixed-plan rollout co-reported as diagnostic), eliminating butterfly path divergence (`ADR 0074`).
_Avoid_: Independent single-path rolling MILP as historical Dev primary, unverified multi-step Wildcard double-counting, omitting Realized Points co-checks

**Multi-Calendar Rolling Guardrail**:
Non-catastrophic end-to-end state-compounding safeguard evaluating `K=3` predeclared rule-versioned non-GW4-Wildcard chip calendars on `S-1` and `S-2` Realized Points using self-scaled Kendall-PW HAC full-season (`t < -1.50`) and segment (`cold_start < -2.5 SE`, `early_mid`/`late < -2.0 SE`) bounds (`ADR 0074`).
_Avoid_: Hardcoded single-calendar GW4-Wildcard anchor collapse, strict `> 0` Win-Both rolling filter on `S-1`/`S-2`, fixed magic point thresholds

**Projection Guard Tiers**:
Two-tier historical non-inferiority guard enforcement distinguishing **Hard Core Projection Guards** (10 core components including `points_mse`, `minutes_mae`, `goals/assists/CS/GC/saves/bonus/defcon` when seasonally applicable — must `PASS`, blocking on `FAIL` or `INCONCLUSIVE`) from **Micro-Event Tail Guards** (5 ultra-sparse disciplinary/penalty/OG events — blocking only on demonstrated `FAIL`) while leaving active-season `S` `ADR 0070` 15-guard certification unchanged (`ADR 0074`).
_Avoid_: Demoting `saves_points_mse` to fail-only tail guards, blocking historical candidates on `INCONCLUSIVE` ultra-sparse card/penalty micro-guards, mutating active-season `ADR 0070` evaluator hashes

**Rolling Replay Net Score**:
Actual native-season cumulative FPL points minus official hit deductions achieved by executing immediate actions from independent rolling 6-Gameweek Strategic transfer plans starting from a neutral GW1 ownership anchor (`ADR 0066`). Primary confirmation estimand for active season `S` (`ADR 0069`, `ADR 0070`), and basis of the historical Multi-Calendar Rolling Guardrail (`ADR 0074`).
_Avoid_: Single-path rolling replay as historical `S-1`/`S-2` primary Dev gate, static squad regret

**Neutral GW1 Ownership Anchor**:
Deterministic starting squad for rolling replay: the unique feasible full £100m fifteen maximizing summed reported ownership under official position and club constraints, with exact lexicographic tie-breaking. Squad is locked at GW1 deadline; transfers begin at GW2 deadline (ADR 0066).
_Avoid_: Arbitrary template, hindsight optimal squad, user squad in historical archive

**Four-Way Scientific Verdicts**:
Standardized model evaluation outcomes (`pass`, `fail`, `inconclusive`, `invalid`) tracked independently from execution status. Inconclusive verdicts (e.g. uncertainty spanning zero or unconfirmed dev evidence) route to fresh registered confirmation and do not trigger the 1-year Dead Lever moratorium (ADR 0066).
_Avoid_: Binary pass/fail, treating inconclusive as dead lever, conflating crash with model failure

**Immutable Attempt Registry**:
Append-only JSONL registry with SHA-256 tamper-evident integrity chaining, recording confirmation candidate finalist attempts, source hashes, parameters, protocol hashes, and prior family history before evaluation (ADR 0066).
_Avoid_: Overwriting past attempts, unregistered confirmation runs, adaptive parameter tuning on confirmation

**Incremental Promotion**:
Explicitly approved replacement of Confirmed Champion by frozen finalist with verified active-season confirmation pass (ADR 0069). Historical qualification grants finalist eligibility. Former Champion remains in comparison slate for rollback.
_Avoid_: Margin threshold, discard previous model, automatic adoption

**Provisional Active (`Dual-Tier`, ADR 0069/0070/0071/0074)**:
Operational second prediction tier earned by frozen `#1` finalist (top of `M <= 2` slate ranked by exact `0.3 * delta_S1_paired_blend50 + 0.7 * delta_S2_paired_blend50` under `ADR 0074` historical qualification — MPES, Common-State Paired Decision Value, Multi-Calendar Rolling Guardrail, and Projection Guard Tiers — with batch-before-freeze and `M=1` default discipline). Exports weekly projections alongside `Confirmed Champion`; weekly Transfer Planner selects cumulative realized points leader (`ADR 0070`); hard exclusion restricted strictly to demonstrated mandatory guard `FAIL` (both statistical Early-Harm and GW1–4 material-loss floor `35.6` pts certified advisory-only under `ADR 0070` 2026-11-22 amendment); awaits `GW15`/`GW30`/`GW38` `<= 5%` FWER confirmation + guards prior to manual `adopt_champion`. Supersedes deprecated `#180` ban (`Provisional Historical Promotion`).
_Avoid_: Permanent `Confirmed Champion` overwrite before `S` confirmation, unseeded archive-only promotion, more than 1 simultaneous `Provisional Active` model, mid-season finalist additions to frozen `S` slate

**Live Validation Window**:
Active-season shadow/side-by-side comparison horizon across current season `S` (`GW1–38`, ADR 0069) comparing `Provisional Active` and `Confirmed Champion` on identical [`Randdalf/fplcache`](https://github.com/Randdalf/fplcache) `<= 24h` pre-deadline bootstrap snapshots and settled outcomes (`captured_at >= max(kickoff)+24h`). Evaluated at pre-declared `GW15`, `GW30`, and `GW38` confirmation checkpoints (`max 2` pre-frozen finalists).
_Avoid_: Tuning on `S`, retweaking parameters after peeking `S GW1..X`, unattended automatic Champion overwrite

**Live Reassessment**:
Early-Harm Fallback & checkpoint safeguard (`ADR 0069`, `ADR 0070`): under certified `v2.0` `advisory` mode (`seed=21103`, `manifest_version=2`), hard finalist exclusion triggers only on demonstrated mandatory guard `FAIL` (`alpha = 0.05`, `INCONCLUSIVE` ignored); statistical Early-Harm (`min_gw=6`, `p_harm <= 0.025` via Kendall-PW + Bartlett HAC) and `GW1–4` material-loss floor (`35.6` pts, `ADR 0071` `cold_start`) emit non-excluding advisory signals; weekly Transfer Planner switches on cumulative settled net points (`ADR 0070`). Exclusion drops failing `Provisional Active` back to `Confirmed Champion` or eligible backup; fallback leaves season slate sealed.
_Avoid_: Arbitrary hardcoded cumulative net-point panic triggers, triggering on `< 6` GWs or `INCONCLUSIVE` guards, treating `advisory` statistical harm or `advisory` GW1–4 loss as auto-exclusion, retuning after `GW15` miss, ad-hoc weekly hopping across un-frozen variants

**Meaningful Live Lead**:
*(Superseded threshold note)* Deprecated pre-ADR-0066 `>= 5%` 4-GW live lead rule. Final Champion replacement on active `S` requires consistent one-sided `S` superiority (`one_sided_lower > 0` iff `p_val <= alpha_spent`) via Kendall-bias-corrected AR(1)-prewhitened + Bartlett HAC Student-$t$, O'Brien-Fleming sequential spending across `GW15`/`GW30`/`GW38` (`M=1`: `3.369e-05` / `0.0016845` / `0.0266151`; `M=2`: `6.0e-06` / `0.00060025` / `0.00948395` per certified `v2.0`, `seed=21103`, `manifest_version=2`), symmetric tracking across `M <= 2` frozen finalists, data-derived `S-1` Champion projection guards (`max(0.05 * Champion S-1 mean, 1.0 * Champion S-1 GW_SE)` at `alpha = 0.05`), and zero mandatory guard exclusions (`ADR 0070`; `GW1–4` material-loss floor advisory-only in `advisory` mode); separately, historical `S-1`/`S-2` finalist qualification uses `ADR 0074` Common-State Paired Decision Value, Multi-Calendar Rolling Guardrail (`t < -1.50` / self-scaled segment bounds), and Projection Guard Tiers.
_Avoid_: Single-week win, 5% live promotion threshold, uncentered MBB `OR` gate, hardcoded point/guard tables, automatic promotion threshold

**Candidate Admission**:
When the three-model comparison slate is full, a new Model Candidate enters only by passing the Historical Promotion Gate against an existing Candidate, which it replaces. The Model Champion is retained.
_Avoid_: Unbounded experiment list, Champion replacement by admission

**Manual Adoption Authority**:
Requirement that production Model Champion updates in `config/model_selection.json` occur only via explicit user-approved adoption actions (`commands.evaluate_model_promotion --adopt <bundle_path> --approval_ref <ref>`). Evaluation CLI commands and CI promotion workflows are strictly read-only and produce evidence records without mutating selection state (ADR 0066).
_Avoid_: Automatic promotion, silent configuration writes from CI or CLI `--apply`

**Adoption Review Issue**:
Deduplicated GitHub Issue opened for one verified Model Champion adoption pass, assigning operator and summarizing checkpoint evidence and approval link. Read-only notification and review surface; closing or commenting never approves or rejects adoption.
_Avoid_: External mail webhook as sole review surface, issue comment as approval authority, weekly scorecard issue

**Candidate Registration**:
An explicit committed addition of a Model Candidate to the comparison slate or confirmation attempt registry. Registration enables evaluation but does not itself change the Model Champion.
_Avoid_: Model auto-discovery, implicit admission

**Comparison Slate**:
The Model Champion plus zero to two registered Model Candidates. Current names live only in `config/model_selection.json` and the projection-model catalog.
_Avoid_: All models, model pool, pinning Champion/Candidate identifiers in this glossary

**Promotion Evidence Record**:
Versioned JSON and Markdown artifacts that identify evaluated models and commits, evaluation windows and snapshot coverage, primary and guardrail metrics, promotion outcome, and resulting Comparison Slate.
_Avoid_: Backtest log, undocumented promotion

**Research Note**:
Durable human-readable analysis under `docs/research/<topic-slug>/` (note + companion CSV/HTML in that folder). Archive by moving the whole folder to `docs/archive/<topic-slug>/`.
_Avoid_: Scratch investigation, dated filename

**Updated**:
Last revision timestamp for a Research Note, formatted as ISO 8601 with timezone.
_Avoid_: Data stamp, duplicate Last update field

**Data Stamp**:
Freshness cutoff for source or dataset evidence used by a Research Note.
_Avoid_: Updated timestamp, publication date when evidence cutoff differs

**Source Synthesis**:
Direct summary of external source claims without upgrading them to independently validated facts.
_Avoid_: Project interpretation, verified finding

**Project Interpretation**:
Project-specific translation of findings into conditional decision rules, kept separate from Source Synthesis.
_Avoid_: Source claim, independent validation

**Research Source Directory**:
Research Note mapping related source pages to child notes, freshness, scope, and source gaps; not substitute for child evidence.
_Avoid_: Merged research report, complete source transcription

**Calibrated Component Architecture**:
Bottom-up expected points ($xP$) modeling derived from explicit underlying per-90 player skill rates (`per90_xg`, `per90_xa`, `per90_defcon`, `per90_saves`) and projected minutes. Fixture context: **Matchup Share** when this-season Official club xG history exists (rate add-ons; multipliers ×1.0); else Club Strength Vector ratios as `attack_multiplier` / `defence_multiplier`; else neutral ×1.0 (ADR 0037). Modified FDR remains difficulty only.
_Avoid_: Top-down power rating, single composite score xP prediction, raw Modified FDR as attack_multiplier when Matchup Share and Club Strength unavailable

**Official Fixture Difficulty**:
Per-club-fixture integer 1–5 on `team_h_difficulty` / `team_a_difficulty`. Focal-team difficulty. 2026/27: home FDR = opponent `strength_overall_home`; away FDR = opponent `strength_overall_away`. Those `_home`/`_away` fields are your venue, not the opponent's own ground. Not attack/defence blend. Not production xP input.
_Avoid_: Dual-Vector Strength, Club Strength Vector, treating API strength as finer FDR, ARS `strength_overall_away` as Arsenal stronger on the road, Modified FDR

**Modified FDR**:
Official Fixture Difficulty − 0.25 if focal home, + 0.25 if focal away. Feature Contract `difficulty` for Explorer, FDR report, and backtests. Not the production xP scale when Matchup Share or Club Strength apply (ADR 0037).
_Avoid_: Official Fixture Difficulty, Dual-Vector Strength, `attack_multiplier` / `defence_multiplier`, DCS effective FDR (`defence_multiplier × 3`)

**Matchup Share**:
This-season Official club xG/xA/xGC history as Feature Contract rate bumps: player share of club xG/xA with Bayesian positional priors × shrunk delta (s=0.40) × (opponent xGC − league) for attack; shrunk team delta (s=0.40) × (opponent xG − league) for goals-conceded λ; saves and defcon decoupled (neutral ×1.0); multipliers forced to ×1.0 (ADR 0040). Applied only when finished this-season club xG rows exist; otherwise Club Strength then neutral (ADR 0037).
_Avoid_: Dual-Vector Strength, Club Strength Vector ratios as the live in-season path, raw Modified FDR multiplier, Team Poisson λ overlay, unregularized player shares, uncalibrated raw add-ons


**Club Strength Vector**:
Official API club fields `strength`, `strength_overall_home/away`, `strength_attack_home/away`, `strength_defence_home/away`. Cold-start / no Matchup Share path: attack/defence ratios as multipliers. Live 2026/27 often `strength` null and attack/defence 0 → neutral when Matchup Share also unavailable.
_Avoid_: Dual-Vector Strength, FDR, Elo-style 1000-scale ratings (prior-season archive only), opponent's own home/away form

**Dual-Vector Strength**:
Match-level team attack and opponent defense strength multipliers derived from 10-match rolling non-penalty xG (Team Attack) and xGA (Team Defense) scaled against league averages, falling back to Official Fixture Difficulty only when data is sparse. Research-only; not implemented in production Python; not API Club Strength Vector; not the live Model Champion.
_Avoid_: Static FDR multiplier, single team rating, API `strength_*`, Prior-Season Dual-Vector Seed, `dual_vector_state_hybrid` (retired name), `participation_penalty_hybrid` (retired name)


**Prior-Season Dual-Vector Seed**:
Cold-Start Dual-Vector Strength from the latest archive season: club attack = sum of player `expected_goals` per club-fixture; club defence = that fixture’s `expected_goals_conceded` (one team value, not summed across players); home/away split; scaled to league average. Promoted Clubs use league average. FPL-xG proxy, not npxG. Live research xP for Canonical Preseason Chip Path (Stage 3) and First-Half Chip Path. Also research DCS effective FDR (`defence_multiplier × 3`).
_Avoid_: Dual-Vector Strength (live rolling npxG), Club Strength Vector, Official Fixture Difficulty, FDR-xP Canonical

**Recency-Weighted Prior Shrinkage**:
Feature Contract estimator for Participation State and Event Rates. Recency-weighted current-club Club Fixture observations. Cold-Start: shrink toward Prior-Season Seed else last-season Position-Price. After This-Season Evidence: this-season observations only, shrink toward this-season Position-Price; empty tenure is that pool, not last year's player. Participation State may then apply Trailing Start Window. Per-90 Event Rates use minutes played; Recorded DNP updates state probabilities only. Data-only: finished FPL history, Season Archive seed during Cold-Start, next-GW 0% chance.
_Avoid_: Simple unweighted current-season average, static role rates, Expected Role Prior, Appearance Blend, in-season per-player last season, Watch/Exclude as minutes, padded DNP, Incomplete History Row as DNP

**Defensive Composite Score (DCS)**:
A 0–100 ranking of a Defensive Rotation Set: 60% opportunity-cost-adjusted rotated expected points plus 40% fixture-risk (zero-difficult weeks, rotated FDR, schedule correlation). Live research ranking uses Prior-Season Dual-Vector Seed effective FDR (`defence_multiplier × 3`).
_Avoid_: RQI, OC-RQI, Rotation Quality Index

**Defensive Rotation Set**:
A goalkeeper pair, five-defender set, or seven-asset backline ranked by DCS. Distinct from the Canonical Preseason Chip Path 15-man squad (including its keepers).
_Avoid_: GKP pick (ambiguous vs squad keepers), the defensive squad, RQI pair

**Club Occupancy**:
Five Club slots filling a five-defender Defensive Rotation Set. A multiset: one Club may occupy 1–3 slots, so distinct Club count is 2–5. Fixture difficulty of the occupancy is a Club-fixture property; swapping Players of the same Club does not change it.
_Avoid_: team combination, team combo, club set (distinct Clubs only), player 5-tuple

**Opportunity-Cost Adjusted Score (OC-Score)**:
Weekly rotated expected points minus the outfield shadow price $\gamma$ times spend above the position floor (GKP £8.5m, DEF £20.0m, backline £28.5m). Points factor inside DCS, not a separate ranking metric.
_Avoid_: OC-RQI, net value, RQI points term

**Canonical Preseason Chip Path**:
Live GW1–6 research plan: Bench Boost GW1, locked transfers GW1–3, Wildcard GW4, roll GW5 free transfer, enter GW6 with four banked Free Transfers. Scored on Prior-Season Dual-Vector Seed. Stage 3 publishes this path only. 15-man keepers are a MILP squad pick, not a DCS pair. Path identity is `gw1-6_wc4_summary.csv` `total_6gw_xp`, not a numeric snapshot.
_Avoid_: S13, 16-scenario matrix, Chip Exploration Matrix, BB2 + TC3 + WC4 as current optimum, First-Half Chip Path, Operational First-Half Plan, FDR-xP Canonical, treating xP literals as path identity

**First-Half Chip Path**:
Sibling GW1–19 research plan under `docs/archive/gw1-19-first-half-chip-path/`. Bench Boost GW1; two published Wildcard calendars (GW3 and GW4); Free Hit and Triple Captain forced in any week except GW1 and the Wildcard week; pre-WC and Wildcard 15s skip the Free Hit week in their objective; post-WC greedy Free Transfers, zero hits; greenfield Draft 15. Same Prior-Season Dual-Vector Seed as Canonical. Headline metric = undiscounted Total xP. Does not replace Canonical chip calendar (no FH/TC in Stage 3; horizon stays GW1–6).
_Avoid_: Canonical Preseason Chip Path, Operational First-Half Plan, S13, spending Set 2 chips before GW20, writing Dual-Vector Strength into production builder

**Operational First-Half Plan**:
Locked user GW1–19 playbook under `docs/archive/gw1-19-operational-plan/`. Same pre-WC 15 as Canonical and First-Half WC4; First-Half Wildcard rebuild 15; chips BB1, WC4, FH12, TC17; bank-state Free Transfer hurdles; frozen XI (no greedy FT CSV). FH12 15 rebuild at deadline. Path identity is `operational_summary.csv` `frozen_19gw_xi_xp`, not First-Half `total_19gw_xp` or Canonical `total_6gw_xp`.
_Avoid_: Canonical Preseason Chip Path, First-Half Chip Path, treating `first_half_transfers.csv` as this playbook, DCS keepers as the owned pair

**Set-Piece Hierarchy**:
Ordered ranking of designated set-piece takers (corners left/right, direct free-kicks, indirect free-kicks, penalties) per Club.
_Avoid_: Set-piece list, dead-ball taker (ambiguous)

**Inswinging Corner Preference**:
Tactical distribution of left-footed vs right-footed corner delivery from respective flanks (2025/26 Premier League meta: 83% inswingers).
_Avoid_: Corner curve, foot preference

**Set-Play Target xG**:
Non-penalty expected goals generated from set-piece deliveries for box aerial targets and first contacts.
_Avoid_: Set-piece goal threat, header xG

**Set-Piece Net Swing**:
Club-level goal differential between non-penalty dead-ball goals scored and conceded, driven by specialized set-piece coaching staff.
_Avoid_: Set-piece differential, dead-ball swing

**Performance Surface**:
Peer dashboard workspace (`Performance`, default first page) tracking an entry's realized Gameweek rank, points trajectory, chip timing, and benchmark deltas across finished Gameweeks. Default landing view; prompts for Entry ID when unset.
_Avoid_: Manager page, History tab, User Tracker, Team view

**Entry History**:
Realized per-Gameweek performance (points, total_points, overall_rank, rank, event_transfers_cost, points_on_bench, value, bank) and played chips fetched lazily from public `/entry/{entry_id}/history/`.
_Avoid_: Manager history, user archive, season picks

**Classic Mini-League**:
Joined custom classic league (`league_type == "x"`) from `/entry/{entry_id}/`. Supplies current standings metrics and the searchable Top-50 manager list via a single `/leagues-classic/{league_id}/standings/` request without bulk-crawling member histories.
_Avoid_: Mini-league, league, private league, H2H league

**Comparison Managers**:
Up to 5 rival entries selected on-demand from a Classic Mini-League Top-50 list or by manual Entry ID, whose Entry Histories are fetched one-by-one as selected.
_Avoid_: Rival squad, competitors, benchmark managers

**Global Gameweek Benchmark**:
Official FPL per-Gameweek `average_entry_score`, `highest_score`, `ranked_count`, and `chip_plays` from `bootstrap-static` `events`, retained in `gameweeks.parquet` and `dashboard_data.json`.
_Avoid_: Global mean, API benchmark, game average

**Net Gameweek Points**:
Realized Gameweek points minus `event_transfers_cost` (Hits). Used for benchmark deltas and chip timing differentials.
_Avoid_: Raw points, gross score, match points

**Operational Data Space**:
The strictly bounded input data universe available to candidate projection models. Defined as the union of pre-match target Gameweek features $\mathcal{F}_g$ (`features.<col>`) emitted by `build_features()` and pre-deadline fixture performance history $\mathcal{H}_{<g}$ (`history.<col>`) emitted by `completed_performance_rows()` from `player_performances.parquet`. Candidate hypotheses must derive strictly from this space.
_Avoid_: External data feeds, untracked covariates, live streaming telemetry

**Forbidden Telemetry**:
Data fields and event streams explicitly unobserved in the Operational Data Space and forbidden in candidate proposals: player tracking/spatial XY coordinates, sprint speeds, pass completion maps, aerial duel rates, team possession %, PPDA, betting market odds/spreads, weather conditions, referee statistics, and minute-level live event feeds. Proposals requiring forbidden telemetry are blocked at ingestion.
_Avoid_: Hallucinated inputs, bookmaker spreads, tempo telemetry

**Causal Historical Derivation**:
Mathematical transformation (e.g. exponential moving average, Empirical Bayes shrinkage, Leave-One-Out club sums) computed strictly over pre-deadline performance history $\mathcal{H}_{<g}$ without external or future leakage. Permitted in candidate proposals when base primitives belong to `history.<col>`.
_Avoid_: Leaked future statistics, post-deadline actuals, ungrounded external rates

**Empirical Admission**:
Non-synthetic causal origin and independent settlement admission (`mode="empirical"`) gated across two distinct tracks — `Development Mirror` and `Prospective Receipt` — replacing `synthetic`-only gating while keeping `mode="synthetic"` strictly as regression/negative controls (`#178`).
_Avoid_: Admitting offline diagnostics as empirical capability, relaxing `synthetic`-only checks by hash match alone

**Development Mirror**:
Historical reconstruction (`Randdalf/fplcache` `<= 24h` pre-deadline `.json.xz` `8h` target / `24h` cap + `vaastav/Fantasy-Premier-League` for `2025-26`/`2024-25`, or `Randdalf/fplcache` + official settled FPL outcomes for active `S`) carrying explicit `disclosed_limitations` (late <24h news lag; `Randdalf/fplcache` credited per ADR 0069). Two-part boundary (`#188`, `ADR 0069`): `S-1`/`S-2` finalist qualification (`GW1–38` Season Archive, `< gw` `model.fit()`, `position_id != 5`) + admitted `2025-26 GW1..7` / `2024-25 GW1..1` mirror `Partial Prefix` parity (`#189`); active `S` mandates strict `Randdalf/fplcache` `<= 24h` across `GW1–38`.
_Avoid_: Terminal post-season bootstrap as point-in-time, undocumented mirror staleness, omitting `Randdalf/fplcache` credit, treating `Partial Prefix` mirror as standalone full-season promotion authority

**Prospective Receipt**:
Optional manual local pre-deadline Official capture (`2h` target / `6h` cap) paired with `+24h` `data_checked=True` settlement. Not required for `GW1–38` validation under ADR 0069 (`Randdalf/fplcache` `<= 24h` is canonical base).
_Avoid_: Requiring unattended `-30m` cron automation to score confirmation checkpoints

**Purchase Eligible**:
Per-player boolean eligibility (`can_select=True` and `not removed`, fallback `status != "u"`) gating new buys (`native_strategic_solve` / `transfer_squad`) independently from season universe registration (`eligible_since`) and owned-squad hold/sell validity (`ReplayState` allows holding or selling owned `purchase_eligible=False` players).
_Avoid_: Blocking universe admission when `can_select=False`, forcing owned `status="u"` players out without valid transfer accounting

**Partial Prefix**:
Contiguous empirical development slice (`1..k` starting from locked GW1) used only for bounded vertical verification before full `1..38` acquisition completes; explicitly disallowed for full-season readiness or finalist promotion claims.
_Avoid_: Skipping missing/stale intermediate GWs, claiming full-season Dev parity from a prefix

**Certified Quality Policy**:
Authoritative `QualityPolicy` (`mode="certified"`, `target_gap=0.0`, `0 < time_limit_seconds <= 600.0`, default `600.0s` in `freeze` and `S-1`/`S-2` historical replays, backwards-compatible `(0.0, 600.0]` verification, `require_proven_optimal=True`, `raise_on_failure=True`, deterministic HiGHS `threads=1, seed=42`) governing replay promotion runs (ADR 0071); contrasts with diagnostic `"time_capped"`, forbids heuristic fallback, and disallows non-zero gap relaxation without paired Stage A decision-sensitivity proof and explicit human approval (`#179`).
_Avoid_: Treating `"time_capped"` solves as promotion authority, equating MIP objective gap percentage to realized FPL points delta, falling back to `heuristic_zero_transfer_solve`

**Shared Chip Calendar**:
Predeclared model-independent `chip_calendar` per season fixed deterministically from causal `season_rules.py` windows, locked GW1 ownership anchor, and pre-deadline published fixtures before inspecting any Candidate forecast or replay trace; eliminates per-model chip-timing confounding (`#178`, `#179`). Active-season `S` confirmation uses one predeclared Shared Chip Calendar; historical `S-1`/`S-2` qualification uses `K=3` predeclared non-GW4-Wildcard calendars in the Multi-Calendar Rolling Guardrail (`ADR 0074`).
_Avoid_: Optimizing chips dynamically per model in primary replay, choosing chip weeks from realized outcomes or post-deadline postponements, relying solely on a GW4-Wildcard historical anchor

**Current-Season Validation Window (`ADR 0069`)**:
Frozen-candidate evaluation across active quarantined season `S` (`2026-27 GW1–38`) starting from neutral GW1 ownership anchor (`£100.0m`, `0` saved FT GW1, transfers GW2+, `1–5 FT`), using `Randdalf/fplcache` `<= 24h` pre-deadline snapshots (`#175` `8h`/`24h` bounds) + settled official outcomes (`+24h`, `finished=True`, `data_checked=True`), evaluated at pre-declared `GW15`, `GW30`, and `GW38` checkpoints under strict non-retuning firewall. Supersedes `#180` `Prospective Confirmation Window` (`2027-28`-deferred).
_Avoid_: Tuning/ideation on `S`, retweaking finalist after peeking `S GW1..X`, hardcoded `2026-27 GW6+` static freeze

**Season Lifecycle**:
Versioned season-role contract (`config/season_lifecycle.json`, implemented under `#185`) assigning `YYYY-YY` roles under ADR 0069 Annual Rolling Firewall: `prior_seed_only` (`2023-24`), `historical_filter` (`S-2`=`2024-25`), `development` (`S-1`=`2025-26`), `active_validation` (`S`=`2026-27`). Rotates each summer post-`GW38` (`S -> S-1 -> S-2`), replacing hardcoded year tuples across backtesting, features, models, CLIs, and skills.
_Avoid_: Hardcoded `2023-24`/`2024-25`/`2025-26`/`2026-27` tuples, implicit year rollover, training/tuning on active `S`

**Prior-Season Seed**:
Completed prior season (`S-1 -> S`, e.g., `2025-26` seeding `2026-27`, `2024-25` seeding `2025-26`, `2023-24` seeding `2024-25`) unlocked strictly post-conclusion exclusively to initialize GW1 Cold-Start priors (`features/builder.py`), with `model.fit()` accessing only `< gw` current-season rows + seed.
_Avoid_: Training on current-season post-target rows, unverified native rule mismatches


