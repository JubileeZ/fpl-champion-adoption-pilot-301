---
name: ideate-candidate
description: Generates point-in-time candidate ideation prompts for frontier language models and ingests candidate hypotheses into idea_queue.csv for explore-candidate. Use when seeking new FPL model ideas, building focused ideation briefs, or parsing external proposals into the work queue.
---

# Ideate Candidate

Orchestrates external frontier model ideation for FPL projection candidates. Dynamically constructs point-in-time prompt briefs reflecting current Champion state, ADR 0066 & ADR 0074 historical qualification standards (including the `[35m, 65m]` Capped xMins Risk Ramp, `1-GW` Common-State Paired Decision Value, `K=3` Multi-Calendar Rolling Guardrail, `10/5` Projection Guard Tiers, and Complementary Bundling), and the 6-status Candidate Ledger (`open`, `historically_qualified`, `shipped`, `dead`, `inconclusive`, `invalid`). Ingests structured proposals directly into the primary work queue for [`explore-candidate`](../explore-candidate/SKILL.md).

## Quickstart

```bash
# Generate general ideation prompt (with optional UI artifact dual-write)
uv run python .agents/skills/ideate-candidate/generate_prompt.py
uv run python .agents/skills/ideate-candidate/generate_prompt.py --artifact-out path/to/artifact_prompt.md

# Generate targeted subsystem prompt (e.g. minutes, assists, budget-enablers, fixtures)
uv run python .agents/skills/ideate-candidate/generate_prompt.py --focus minutes
uv run python .agents/skills/ideate-candidate/generate_prompt.py --focus budget-enablers
uv run python .agents/skills/ideate-candidate/generate_prompt.py --focus fixtures

# Web-browsing model 1-line dispatch (paste directly into external frontier model):
# "Read and execute the complete FPL candidate model ideation brief at https://raw.githubusercontent.com/JubileeZ/fpl-jubilee-ascent/main/docs/research/candidate-ideation/candidate_model_ideation_prompt.md. Output 5 to 7 structured candidate models adhering strictly to its 9-section format and dead-lever constraints."

# CLI ingest for external model response file (optional; direct chat paste preferred)
uv run python .agents/skills/ideate-candidate/ingest_ideas.py path/to/external_response.md
```

---

## Workflow

### 1. Generate Point-in-Time Prompt Brief

Run `generate_prompt.py` to assemble fresh prompt reflecting active repo reality:
- Active Champion from `config/model_selection.json`
- Active dead levers dynamically filtered strictly by `status == "dead"` from `docs/research/candidate-ledger/candidate_ledger.csv` by subsystem focus area (`revisit_after > today` or `never`), enforcing the 1-year retest moratorium (`inconclusive` and `invalid` carry no Dead Lever lock)
- Historical Qualification & Promotion Gate standards from `ADR 0066`, `ADR 0074`, `backtesting/rolling_replay.py`, and `backtesting/evidence_statistics.py`: `1-GW` Common-State Paired Decision Value under the `[35m, 65m]` Capped xMins Risk Ramp (`50/50 Blended` primary + `Realized >= 0` co-check; `S-1` MPES `>= +10.0`, `>= 6` nonzero GWs, `p_sup <= 0.10`; single untuned `S-2` look; `K=3` Multi-Calendar Rolling Guardrail; `10` Hard Core `PASS` / `5` Micro-Event Tail `FAIL`-only guard tiers; Complementary Bundling `K <= 4`; active `S` confirmation on independent rolling **Realized** net points with paired non-wrapping MBB $L=5$ & $\text{FWER} \le 0.05$)

Supported `--focus` modes:
- `general`: Comprehensive architectural sweep across minutes and event rates, with cross-cutting structural dead levers and active dead summary counts.
- `minutes`: Focuses on participation hazards, early substitution exits, and starter duration with minutes-subsystem dead levers.
- `events`: Focuses on rate decomposition conditioned on minutes ($xG/90$, $xA/90$, $xCS$) with match event dead levers.
- `assists`: Focuses on recipient finishing skill and key pass conversion with assist dead levers.
- `goalkeepers`: Focuses on shot threat distance vs. save volume and clean-sheet variance with goalkeeper/defensive dead levers.
- `budget-enablers`: Focuses on £4.5m–£5.5m asset valuation under the 15-player £100.0m squad rolling replay (ADR 0066) to fund premium talismans without squad churn.
- `fixtures`: Focuses on fixture difficulty context, venue gradients, and opponent strength elasticity ($M_{\text{events}} / M_{\text{mins}}$) to ensure fixtures impact player projections without over-inflating green matches (ARCH-05).

Generated output written to [`docs/research/candidate-ideation/candidate_model_ideation_prompt.md`](docs/research/candidate-ideation/candidate_model_ideation_prompt.md) (and optional `--artifact-out` path / native UI Artifact in interactive sessions).

### 2. Dispatch to External Model

Dispatch prompt via either:
- **1-Line URL Dispatch (Recommended for browsing models)**: Paste:
  `Read and execute the complete FPL candidate model ideation brief at https://raw.githubusercontent.com/JubileeZ/fpl-jubilee-ascent/main/docs/research/candidate-ideation/candidate_model_ideation_prompt.md. Output 5 to 7 structured candidate models adhering strictly to its 9-section format and dead-lever constraints.`
- **1-Click Artifact Copy**: Copy full text directly from Antigravity UI Artifact panel (single unified document, no nested code fences).

Prompt characteristics:
- **Critical Operational Directive**: Opens with strict directive commanding external model to execute immediately in one turn without conversational preambles or clarifying questions.
- **Public Repository Ground Truth**: Codebase public at `https://github.com/JubileeZ/fpl-jubilee-ascent`. Includes direct GitHub permalinks to active Champion, Feature Contract, Candidate Ledger, and ADRs for web-browsing models. 100% self-contained for offline models.
- **Quarantined Validation Boundary**: Explicitly bars browsing models from reading or mining active validation `data/archive/<active_season>/`, protecting `ADR 0069` `active_validation` quarantine.
- **Model Neutrality**: Reusable prompts, report titles, filenames, and documentation stay model-neutral (no provider/version names; identify by specialist role, date, source artifact; exact FPL projection identifiers unchanged).

### 3. Ingest Proposals into `idea_queue.csv` and `ideas/` Dossiers

#### Path A: Direct Chat Pasting (Zero Terminal / Primary Path)
Paste raw model response directly into conversation chat. Handling:
1. Parse 9 candidate sections and hyperparameter grids.
2. Validate input covariates against the Operational Data Catalog (`features.<col>` and `history.<col>`), flagging unobserved telemetry as `status: blocked`.
3. Check against `candidate_ledger.csv` active `dead` levers only (`status == "dead"` with `revisit_after > today` or `never`, tagging `dead-match` when matching locked archetypes; `inconclusive` and `invalid` rows are not locked).
4. Auto-scaffold Python code skeletons if Section 9 omitted.
5. Atomically dual-write markdown dossiers to [`docs/research/candidate-ideation/ideas/<idea_id>-<slug>.md`](docs/research/candidate-ideation/ideas/).
6. Append rows (`status: untested`, `status: dead-match`, or `status: blocked`) to [`docs/research/candidate-ideation/idea_queue.csv`](docs/research/candidate-ideation/idea_queue.csv).

#### Path B: Headless CLI Ingest (Scripted)
Save raw response to file and run:
```bash
uv run python .agents/skills/ideate-candidate/ingest_ideas.py path/to/external_response.md
```

### 4. Automated Execution via `explore-candidate`

Once `idea_queue.csv` holds untested rows, invoking [`/explore-candidate`](../explore-candidate/SKILL.md) automatically consumes this queue by default, smoke-testing variants and evaluating winners against the ADR 0066 Historical Promotion Gate.
