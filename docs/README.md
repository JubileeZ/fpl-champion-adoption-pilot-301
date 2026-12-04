# Documentation Map

Authoritative navigation hub for durable documentation in **FPL-Jubilee-Ascent**.

---

## 1. System Architecture, Data Schema & Rules

Core data structures, official rules, and model registries.

- **[Domain Vocabulary & Concepts](../CONTEXT.md)**: Authoritative glossary covering Realized Points, Process Points, Blended Eval Target, Model Champion, and Solver Scenarios.
- **[Projection Model Catalog](model_name.md)**: Catalog of active Champion, Candidates, and historical baseline projection models.
- **[Data Dictionary](data_dictionary.md)**: Field mappings from raw Official FPL API payloads to clean Parquet schemas (`players`, `clubs`, `fixtures`).
- **[FPL Official Rules Registry](rules/README.md)**: Season-by-season official Premier League scoring rules and matrix definitions ([2025/26 Rules](rules/scoring-rules-2025-26.md), [2026/27 Rules](rules/scoring-rules-2026-27.md)).

---

## 2. Architecture Decision Records (ADRs)

[ADR index](adr/README.md) groups decision records by subsystem and links amendments and superseding decisions. See the [evaluation guide](research/INDEX.md#eval-canon-session-durable) for current historical qualification and active-season confirmation rules.

---

## 3. Product & Dashboard Specifications

User guides, operator manuals, and layout architecture for the unified Streamlit application.

- **[Product Specifications Hub](product/README.md)**: Overview of all product documentation mapped by persona.
- **[Manager User Manual](product/dashboard-usage.md)**: End-user guide to launching the dashboard, inspecting players, evaluating fixtures, and managing drafts.
- **[Transfer Planner Guide](product/streamlit-transfer-planner.md)**: Specification for interactive transfer planning, chip triggering, and strategic variance controls.
- **[Production Deployment Guide](product/streamlit-planner-deployment.md)**: Safe operator deployment, memory bounds, and credential isolation.
- **[Single-Product Integration Spec](product/dashboard-planner-integration.md)**: Architecture integrating the Transfer Planner and Explorer in a unified process.
- **[Responsive Layout Standards](product/dashboard-responsive-layout.md)**: Standards for pinned columns and 390px mobile viewport compliance.
- **[Champion Adoption Implementation Spec](product/champion-adoption-implementation.md)**: Weekly Transfer Planner model selection, portable checkpoint evidence, and protected GitHub adoption lifecycle.

---

## 4. Research & Evaluation Rigor

Empirical investigations, statistical promotion gates, and model exploration ledgers.

- **[Research Index & Eval Canon](research/INDEX.md)**: Mandatory rules for promotion metrics (Blended Eval Target, Moving Block Bootstrap $L=5$, segment floors) and active research directory.
- **Candidate Ledger** — [Screen and record levers](research/candidate-ledger/candidate-ledger.md) · [Live registry and revisit dates](research/candidate-ledger/candidate_ledger.csv)
- **[Candidate Ideation Queue](research/candidate-ideation/)**: Queue of candidate models evaluated against the active Champion.
- **[Promotion Gate & Rigor Overhaul](research/backtest-gate-reform/)**: Protected empirical evidence and benchmark re-evaluations under ADR 0064.
- **[Research Archive](archive/)**: Colocated historical research notes, experiment runners, and companion CSVs.

---

## 5. Testing & Agent Infrastructure

Verification commands, backtest protocol, and autonomous agent workflows.

- **[Testing Architecture Hub](testing/README.md)**: Test layer overview: unit tests, delivery gate `verify.sh`, and HTTP mock policies.
- **[Pilot & Preflight Reports](testing/champion-adoption-pilot-report.md)**: Isolated GitHub adoption pilot verification, [historical fixture inventory](testing/pilot-fixture-inventory.md), and production parity preflight.
- **[Archive Testing Protocol](testing/archive-testing.md)**: Mandatory protocol for running leak-free historical season evaluations.
- **[Agent Instructions & Key Commands](../AGENTS.md)**: Core developer and agent instructions, invariants, and commands.
- **[Current Implementation State](agents/current-state.md)**: Ground-truth record of currently built and verified capabilities.
- **[Roadmap](../ROADMAP.md)**: Project phases and active Wayfinder milestones.
- **[Agent Workflow Guides](agents/)**: [Progress tracking](agents/progress.md), [Domain boundaries](agents/domain.md), and [Issue tracking](agents/issue-tracker.md).
