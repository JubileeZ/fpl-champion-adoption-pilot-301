# FPL-Jubilee-Ascent
---

## Project Identity

FPL score projection and optimization engine. Ingests FPL API data, evaluates models using backtesting, and generates transfer plans via MILP. Weekly product = local dashboard (Explorer + Transfer Plan Surface). CLI for ingest, models, research, and advanced solve flags.

**Stack:** Python 3.14 · uv · pandas · pyarrow · highspy · pytest · playwright

**Monorepo:** no

---

## Repo Structure

```
clients/       # FPL API and auth clients
models/        # Custom scoring models (convention-based auto-discovery)
features/      # FeatureContract builder + Season Archive helpers
projections/   # ProjectionContract exporter + Explorer slice + Expected GW Score
solver/        # Vendored open-fpl-solver + planning/scenarios
backtesting/   # Backtest evaluation engine and metrics
commands/      # CLI + dashboard/scenarios entry points
dashboard/     # Explorer + Transfer Plan Surface (commands.dashboard)
config/        # Model Champion selection
tests/         # pytest suite
data/          # Raw API cache, season snapshots, solver reports
data/archive/  # Season ingest only (`YYYY-YY`)
docs/research/ # Live research: INDEX, template, topic folders (notes + companions)
docs/archive/  # Archived research topics (notes + companions colocated)
docs/          # Durable project documentation and decision records
.agents/       # Session handoff and agent skills
```

---

## Key Commands

| Command | What it does |
|---------|-------------|
| `uv run ruff check .` | Lint codebase |
| `uv run python -m commands.streamlit_planner` | Alternate launcher for complete Streamlit dashboard @ `http://127.0.0.1:8501`; same app as `commands.dashboard`. Deployment preparation: `docs/product/streamlit-planner-deployment.md`; single manager/process; no deployment performed |
| `uv run pytest` | Run test suite |
| `bash tests/verify.sh` | Run commit checks |
| `uv run python -m commands.refresh_data` | Ingest live FPL; pin Official-only Live Season Pin; print hash changed/unchanged; never git commit |
| `uv run python -m commands.dashboard` | Streamlit dashboard @ `http://127.0.0.1:8000`: Explorer (Watchlist & Dream Team), Research, Model Methodology. Public deployment ready without credentials. Shared heavy-job queue. Apple utility design (ADR 0060). |
| `uv run python -m commands.solve` | CLI Transfer Plan MILP → `data/solution.json`. Default single-arm no-hit (weekly_hit_limit=0) gap 0.0 with deterministic digest caching; `--scenarios` for 3 arms; `--allow-hits` to permit hits; `--force` to re-solve |
| `uv run python -m commands.snapshot_season --season <2023-24\|2024-25> --from-vaastav-dir <csv-dir>` | Frozen reconstruct of 2023-24 or 2024-25 Season Archive only |
| `uv run python -m commands.snapshot_season --season 2024-25 --from-raw-dir <raw>` | Process local FPL raw JSON into `data/archive/<season>/processed` |
| `uv run python -m commands.transfer_plan_walkforward` | First-Half Transfer Plan Walk-Forward; blocked summary without 2024-25 seed; MILP ranking when seed exists |
| `uv run python -m commands.measure_champion_bias` | Champion signed bias vs Realized Points; writes `docs/research/champion-signed-bias-2025-26/champion_bias_summary.csv` |
| `uv run python -m commands.certify_sparse_confirmation` | Calibrate & certify ADR 0070 sparse confirmation + Early-Harm protocol on non-live paths |
| `uv run python -m commands.inventory_pilot_fixture` | Audit non-live seasons & retained GW15 fixture for admissible passing pilot evidence |
| `uv run python -m commands.produce_validation_evidence` | Collect live/batch `validation-evidence`, freeze v2 slate, replay checkpoints, bootstrap S-1 transition baseline |
| `uv run python -m commands.manage_champion_adoption` | Enqueue adoption passes, deduplicate notices, verify/merge adoption PRs under shared reservation, run read-only production preflight |

**Commit readiness:** run `bash tests/verify.sh` before proposing commits. Run focused pytest tests for changed behavior. GitHub runs the full suite on PRs to `main`. [Testing policy](docs/testing/README.md)

---

## Safety Rules

- Never commit, print, or paste secret values (from `.env`, credentials, tokens, or chat). App code may read env vars; do not exfiltrate their values.
- Database migrations — flag, never auto-apply or auto-run.
- Production configuration files — do not edit without explicit authorization.
- Test commands must never make real external HTTP requests; use HTTPX mocks/fixtures.
- Playwright auth flow invoked only when direct HTTP login and token paste fail. Submits sign-in form via `#password` Enter key to bypass `account.premierleague.com` tab/cookie overlay selector ambiguity.

---

## Docs & Research

- CLI projection model names: [docs/model_name.md](docs/model_name.md). Champion = `config/model_selection.json`.
- **MUST** read [docs/testing/archive-testing.md](docs/testing/archive-testing.md) before performing backtesting or historical data exploration.
- **MUST** read [docs/research/INDEX.md](docs/research/INDEX.md) for active research index, **Eval canon**, and layout conventions.
- **Candidate Ledger:** Before proposing, revisiting, or bundling a lever, read the [ledger workflow](docs/research/candidate-ledger/candidate-ledger.md) and check the matching CSV rows. Honor Dead Lever locks and record every evaluation.
- Candidate / Champion search: `explore-candidate` skill (`.agents/skills/explore-candidate/`; AFK `/goal`, Human Queue, harness `smoke.py`, ADR 0068 two-axis 3-subagent review engine) · Candidate ideation & frontier briefs: `ideate-candidate` skill (`.agents/skills/ideate-candidate/`).
- Live research topic = `docs/research/<topic-slug>/` (note, runners, and companion CSV/HTML in that folder).
- Archive a topic by moving the whole folder to `docs/archive/<topic-slug>/`. Companions travel with it.
- `data/archive/` = season ingest (`YYYY-YY`) only. `data/external/<provider>/<season>/` = gitignored local archive of user-supplied external projection CSVs (default `data/external/solio/<season>/`; copy on use for future diagnostics; never commit or place in `data/archive/`). `data/reports/` = solver/tool outputs. Session scratch = `.tmp/agent/` (delete before finish; exception: `.tmp/agent/explore-candidate/` = resume state, kept until explore-candidate Exit (a)/(b)).
- Research boundary: Research topics (`docs/research/`) strictly bounded to scoring models, projection math, statistical evaluation, and optimization/strategy. UI, UX, and frontend dashboard architecture are product/engineering specs, never research topics in `docs/research/`.
- Metric documentation: every custom or domain metric in the note with Definition/Formula, Direction (Higher $\uparrow$ / Lower $\downarrow$), Ideal Benchmark.
- Research figures are caches of named companion CSV cells. Topic runner writes the companion in the topic folder, then regenerates note caches. Agent Prompts name artifact path + column (e.g. `gw1-6_wc4_summary.csv` `total_6gw_xp`), not a numeric snapshot.

---

## Code Conventions

- All CLI commands runnable as modules (e.g., `uv run python -m commands.refresh_data`).
- Models adhere to `BaseModel` abstract class contract.
- Use explicit type annotations for all new Python code.
- Doc edits telegraphic: no articles, no filler, concise fragments.
- ponytail: Python 3.14 and uv pre-approved stack requirements.
- ponytail: Prefer single line expressions when possible; avoid unnecessary abstractions.
- User Squad ingestion: Read `.env` credentials (`FPL_EMAIL` and `FPL_PASSWORD`) via `uv run python -m commands.refresh_data` to execute Playwright login via password Enter key, cache `data/session_token.json`, and populate `data/processed/user_picks.parquet`. If `.env` credentials are missing or auth fails, never silently guess Entry ID from git/tests; ask user to confirm saved Entry ID, provide Entry ID (`--entry-id`), or provide User Squad details directly. User Squad is not written to Season Archive / Live Season Pin.

---

<!-- AZG:MANAGED:START -->
<!-- azg-harness-version: 4.1.0 -->
## Placeholder fill

`<!-- AGENT: ... -->` in agent/tracking docs (e.g. `AGENTS.md`, `ROADMAP.md`, `docs/agents/*`):
1. Ask fill or skip; skip → leave comment exact.
2. One section at a time; ≤3 options, recommended first.
3. Done → drop resolved comments + inapplicable sections; telegraphic prose.

---

## Session start

Once per session (not every turn). Continuity from listed files (chat ≠ continuity):

1. `docs/agents/current-state.md` (reality).
2. `ROADMAP.md` active phase / first unchecked only.
3. `git status` + `git log -5 --oneline` before edit.
4. If continuing a handoff (`.agents/handoff-pointer` or user-named Packet ID), Bind and read `.agents/work-packets/<slug>.md`.
5. Other docs JIT via pointers (`CONTEXT.md`, `docs/agents/progress.md`, `docs/agents/issue-tracker.md`, ADRs).

---

## Harness Safety

- Safety-hook deny: explain block; give exact manual command/content; leave hook unchanged (do not execute blocked action). Never emit multi-line heredocs (`cat << 'EOF'`); use single-line commands or write payload to temporary scratch files.
- Work Packets only in `.agents/`: `.agents/work-packets/` contains only `*.md` Work Packets; code files, scripts, or executables in `work-packets/` strictly forbidden. Project skills under `.agents/skills/` may contain skill assets and scripts.

---

## Domain Vocabulary

- Ambiguous domain terms: follow `docs/agents/domain.md` (read `CONTEXT.md` / `CONTEXT-MAP.md` + relevant ADRs; use glossary/ADR terms only).
- Glossary/ADR writes: `/grill-with-docs` (uses `/domain-modeling`) after a term is resolved — domain concepts only; glossary-only; lazy create/update per that skill.

---

## Work State & Checkpoints

- Tracker: `docs/agents/issue-tracker.md`. Updates/compaction/archive/cleanup: `docs/agents/progress.md`.
- Autonomous progress & push: user prompt asking to update progress and commit/push authorizes full cycle: update docs, run `bash tests/verify.sh`, commit, and `git push`.
- Checkpoints: `commit-gate` enforces `bash tests/verify.sh` on `git commit`. Work Packets under `.agents/work-packets/<slug>.md` are opt-in for multi-session or cross-device handoffs; delete finished packets on commit (do not leave empty stubs).
- Handoff / device switch / leave-for-other-agent: write Packet ID to `.agents/handoff-pointer` and commit `.agents/work-packets/<slug>.md`. Other device: pull, then Bind that Packet ID.
- Cleanup when task complete: delete `implementation_plan.md` / `walkthrough.md` and any finished Work Packet file. Durable state stays in `ROADMAP.md` / `docs/agents/current-state.md` / git.
<!-- AZG:MANAGED:END -->
