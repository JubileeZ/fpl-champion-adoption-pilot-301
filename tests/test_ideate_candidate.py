"""Tests for ideate-candidate skill scripts (generate_prompt.py and ingest_ideas.py)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import ModuleType

import pandas as pd
import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
SKILL_DIR = REPO_ROOT / ".agents" / "skills" / "ideate-candidate"


def _load_skill_module(name: str, filename: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, SKILL_DIR / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_clean_markdown_field_preserves_underscores() -> None:
    ingest = _load_skill_module("ingest_ideas", "ingest_ideas.py")
    raw = "**Point-in-Time**: `history.minutes`; `features.position_id`; `p_start`"
    cleaned = ingest.clean_markdown_field(raw)
    assert "features.position_id" in cleaned
    assert "p_start" in cleaned
    assert "`" not in cleaned
    assert "**" not in cleaned


def test_parse_markdown_response_extracts_structured_fields() -> None:
    ingest = _load_skill_module("ingest_ideas", "ingest_ideas.py")
    sample_md = """
### Candidate 1: Asymmetric Substitution Hazard Model
1. **Concept & Football Hypothesis**: Wingers sub out early at 65' while center-backs play 90'.
2. **Mathematical Formulation**: Weibull hazard $h(t)$ conditioned on `position_id`.
3. **Decoupled Architecture Placement**: Operates in $M_{\\text{mins}}$ (`xp_minutes`).
4. **Replaces / Integration Hook**: `LearnedStartChallengerModel._state_probabilities` duration offset.
5. **Parameter Sweep Grid**: `K=600; K=1200; K=1800`
6. **Small-Sample & Cold-Start Strategy**: Blends via $N_{\\text{eff}}$.
7. **Budget-Constrained Optimizer Interaction**: Improves £4.5m defender xMins accuracy.
8. **Point-in-Time Feature Requirements**: `history.minutes`; `features.position_id`; `history.starts`
9. **Python Code Skeleton**: `class AsymmetricSubModel(BaseModel): pass`

## 2. Club Starting Mass Conservation
1. **Concept & Football Hypothesis**: Enforce club starting probability sum to 11.0 using mass conservation.
3. **Decoupled Architecture Placement**: $M_{\\text{mins}}$
8. **Point-in-Time Feature Requirements**: `features.club_id`; `p_start`
"""
    parsed = ingest.parse_markdown_response(sample_md)
    assert len(parsed) == 2

    first = parsed[0]
    assert first["idea_id"] == "EXT-01"
    assert first["name"] == "Asymmetric Substitution Hazard Model"
    assert first["component"] == "xp_minutes"
    assert "Wingers sub out early" in first["mechanism"]
    assert "Weibull hazard" in first["mechanism"]
    assert first["replaces"] == "LearnedStartChallengerModel._state_probabilities duration offset."
    assert first["grid"] == "K=600; K=1200; K=1800"
    assert first["inputs"] == "history.minutes; features.position_id; history.starts"

    second = parsed[1]
    assert second["idea_id"] == "EXT-02"
    assert second["name"] == "Club Starting Mass Conservation"
    assert "features.club_id" in second["inputs"]
    assert "p_start" in second["inputs"]


def test_ingest_file_flags_dead_levers_and_writes_queue(tmp_path: Path) -> None:
    ingest = _load_skill_module("ingest_ideas", "ingest_ideas.py")
    response_file = tmp_path / "response.md"
    queue_file = tmp_path / "idea_queue.csv"

    response_file.write_text(
        """
### Candidate MIN-09: Asymmetric Substitution Hazard
1. **Concept & Football Hypothesis**: Position-conditioned substitution hazard for wingers vs CBs.
3. **Decoupled Architecture Placement**: `xp_minutes`
4. **Replaces / Integration Hook**: `MLComponentChallengerModel._predict_minutes`
5. **Parameter Sweep Grid**: `alpha=0.1; alpha=0.2`
8. **Point-in-Time Feature Requirements**: `history.minutes`; `features.position_id`

### Candidate 2: Club 11-Man Starting Mass Conservation
1. **Concept & Football Hypothesis**: Force sum of club p_start to 11.0 via mass conservation.
3. **Decoupled Architecture Placement**: `xp_minutes`
""",
        encoding="utf-8",
    )

    rc = ingest.ingest_file(response_file, queue_path=queue_file)
    assert rc == 0
    assert queue_file.exists()

    df = pd.read_csv(queue_file)
    assert list(df.columns) == ingest.QUEUE_COLUMNS
    assert len(df) == 2

    assert df.loc[0, "order"] == 1
    assert df.loc[0, "idea_id"] == "MIN-09"
    assert df.loc[0, "status"] == "untested"
    assert df.loc[0, "grid"] == "alpha=0.1; alpha=0.2"
    assert df.loc[0, "inputs"] == "history.minutes; features.position_id"

    assert df.loc[1, "order"] == 2
    assert df.loc[1, "status"] == "dead-match"
    assert "ARCH-01" in str(df.loc[1, "nearest_ledger_row"])


def test_ingest_file_dual_writes_dossier_with_yaml_and_full_body(tmp_path: Path) -> None:
    ingest = _load_skill_module("ingest_ideas", "ingest_ideas.py")
    response_file = tmp_path / "response.md"
    queue_file = tmp_path / "idea_queue.csv"
    ideas_dir = tmp_path / "ideas"

    response_file.write_text(
        r"""
### Candidate 1: Asymmetric Substitution Hazard Model
1. **Concept & Football Hypothesis**: Wingers sub out early at 65' while center-backs play 90'.
2. **Mathematical Formulation**:
   $$P(60+ \mid \text{Start}) = \beta \cdot \theta$$
3. **Decoupled Architecture Placement**: Operates in $M_{\text{mins}}$ (`xp_minutes`).
4. **Replaces / Integration Hook**: `ParticipationStateHybridModel._compute_participation_states`.
5. **Parameter Sweep Grid**: `K=600; K=1200`
6. **Small-Sample & Cold-Start Strategy**: Regularized via $N_{\text{eff}}$.
7. **Budget-Constrained Optimizer Interaction**: Elevates £4.5m center-backs.
8. **Point-in-Time Feature Requirements**: `features.position`; `history.minutes`
9. **Python Code Skeleton**:
```python
class AsymmetricSubModel(BaseModel):
    def evaluate(self):
        return True
```

### Candidate 2: Club 11-Man Starting Mass Conservation
1. **Concept & Football Hypothesis**: Force sum of club p_start to 11.0 via mass conservation.
3. **Decoupled Architecture Placement**: `xp_minutes`
""",
        encoding="utf-8",
    )

    rc = ingest.ingest_file(response_file, queue_path=queue_file, ideas_dir=ideas_dir)
    assert rc == 0
    assert queue_file.exists()
    assert ideas_dir.exists()

    df = pd.read_csv(queue_file)
    assert "spec_path" in df.columns
    assert len(df) == 2

    # Verify first dossier
    spec_path_1 = df.loc[0, "spec_path"]
    assert spec_path_1.endswith("EXT-01-asymmetric-substitution-hazard-model.md")
    dossier_1 = ideas_dir / Path(spec_path_1).name
    assert dossier_1.exists()

    content_1 = dossier_1.read_text(encoding="utf-8")
    assert content_1.startswith("---\n")
    assert "idea_id: EXT-01\n" in content_1
    assert "name: Asymmetric Substitution Hazard Model\n" in content_1
    assert "component: xp_minutes\n" in content_1
    assert "status: untested\n" in content_1
    assert "spec_path: ideas/" in content_1
    assert "## 1. Concept & Football Hypothesis" in content_1
    assert "## 2. Mathematical Formulation" in content_1
    assert "$$P(60+ \\mid \\text{Start}) = \\beta \\cdot \\theta$$" in content_1
    assert "class AsymmetricSubModel(BaseModel):" in content_1

    # Verify second dossier with dead-lever audit section
    spec_path_2 = df.loc[1, "spec_path"]
    dossier_2 = ideas_dir / Path(spec_path_2).name
    assert dossier_2.exists()
    content_2 = dossier_2.read_text(encoding="utf-8")
    assert "status: dead-match\n" in content_2
    assert "ARCH-01" in content_2
    assert "## Ledger Audit & Revisit Justification" in content_2
    assert "ARCH-01: Club 11-man mass conservation" in content_2


def test_generate_prompt_incorporates_focus_and_gate_constants() -> None:
    gen = _load_skill_module("generate_prompt", "generate_prompt.py")
    champ_name, _ = gen.load_champion_info()
    for focus in ("general", "minutes", "budget-enablers", "fixtures"):
        md = gen.build_prompt_markdown(focus)
        assert "# FPL Candidate Model Ideation Prompt Brief" in md
        assert "Critical Operational Directive" in md
        assert "Execute this task immediately in a single comprehensive response" in md
        assert gen.FOCUS_PROMPTS[focus] in md
        assert "BOOTSTRAP_BLOCK_GWS = 5" in md
        assert "POOLED_BOOTSTRAP_MIN_P = 0.85" in md
        assert "### Candidate <N>: <Concise Name>" in md
        assert "https://github.com/JubileeZ/fpl-jubilee-ascent" in md
        assert f"{champ_name}.py" in md
        assert "candidate_ledger.csv" in md
        assert "CRITICAL FOR WEB-BROWSING MODELS" in md
        assert "data/archive/2026-27/" in md


def test_generate_prompt_includes_one_shot_exemplar_and_optional_code_guidance() -> None:
    gen = _load_skill_module("generate_prompt", "generate_prompt.py")
    md = gen.build_prompt_markdown("general")
    assert "### 1-Shot Concrete Exemplar" in md
    assert "Python Code Skeleton (Optional" in md
    assert "### Candidate 1: Expected Goal Involvement (xGI) Market Asymmetry for Budget Starters" in md
    assert "Continuous Game-Pace & Match-State Elasticity" not in md
    assert "Asymmetric Substitution Hazard & Beta-Binomial Survival" not in md
    assert "def_xg_shrink_challenger" in md
    assert "DefXgShrinkChallengerModel" in md
    assert "from models.def_xg_shrink_challenger import DefXgShrinkChallengerModel" in md


def test_load_active_dead_levers_filters_unlocked_and_active() -> None:
    gen = _load_skill_module("generate_prompt", "generate_prompt.py")
    levers = gen.load_active_dead_levers(today="2026-10-26")
    assert len(levers) >= 80
    for item in levers:
        assert item["status"] == "dead"
        assert item["revisit_after"] > "2026-10-26" or item["revisit_after"] == "never"
        assert item["subsystem"] in {
            "minutes",
            "goals",
            "assists",
            "saves_gkp",
            "defense_cs",
            "bonus",
            "budget",
            "structural",
        }


def test_classify_dead_lever_maps_subsystems() -> None:
    gen = _load_skill_module("generate_prompt", "generate_prompt.py")
    assert gen.classify_dead_lever("Beta-Binomial P(60|state)", "p_60_surv") == "minutes"
    assert gen.classify_dead_lever("Assist finishing offsets (goals+assists pooled)", "off_k900") == "assists"
    assert gen.classify_dead_lever("Club SoT volume x pooled save rate", "saves_k50") == "saves_gkp"
    assert gen.classify_dead_lever("Defcon venue and opposition pressure scaling", "defcon_ratio") == "defense_cs"
    assert gen.classify_dead_lever("Plackett-Luce bonus pool saturation", "bonus_bmax") == "bonus"
    assert gen.classify_dead_lever("Static schedule congestion shifts", "congestion_logit") == "structural"


def test_generate_prompt_dynamically_injects_subsystem_dead_levers() -> None:
    gen = _load_skill_module("generate_prompt", "generate_prompt.py")

    # Minutes focus prompt must include minutes dead levers
    md_mins = gen.build_prompt_markdown("minutes")
    assert "Active Dead Levers (Participation & Minutes Subsystem" in md_mins
    assert "Beta-binomial" in md_mins

    # Assists focus prompt must include assist dead levers
    md_ast = gen.build_prompt_markdown("assists")
    assert "Active Dead Levers (Key Passes & Assists Subsystem" in md_ast
    assert "Assist finishing offsets" in md_ast

    # General focus prompt includes structural dead levers
    md_gen = gen.build_prompt_markdown("general")
    assert "Strict Negative Constraints (Cross-Cutting Structural Dead Levers" in md_gen


def test_generate_prompt_keeps_new_structural_locks_in_every_focus(monkeypatch: pytest.MonkeyPatch) -> None:
    gen = _load_skill_module("generate_prompt", "generate_prompt.py")
    locked_lever: dict[str, str] = {
        "lever": "Synthetic newly locked structural mechanism",
        "tried_as": "synthetic_variant",
        "result": "dev failed",
        "revisit_after": "2099-10-28",
        "subsystem": "structural",
    }
    monkeypatch.setattr(gen, "load_active_dead_levers", lambda: [locked_lever])

    for focus in gen.FOCUS_PROMPTS:
        md = gen.build_prompt_markdown(focus)
        assert locked_lever["lever"] in md
        assert "locked until 2099-10-28" in md
        assert "Early ML must use continuous" not in md


def test_generate_prompt_tracks_solver_options_and_sealed_holdout(monkeypatch: pytest.MonkeyPatch) -> None:
    gen = _load_skill_module("generate_prompt", "generate_prompt.py")
    monkeypatch.setattr(gen, "DEFAULT_STRATEGIC_OPTIONS", {"hit_friction": 2.1, "gk_transfer_friction": 1.7})
    monkeypatch.setattr(gen, "DEFAULT_STRATEGIC_FT_SCHEDULE", {"2": 3.4})
    monkeypatch.setattr(gen, "BASE_STRATEGIC_HORIZON", 6)
    md = gen.build_prompt_markdown("general")

    assert "ADR 0065" in md
    assert r"2.1 \cdot s(H)" in md
    assert r"-1.7 \cdot s(H)" in md
    assert 'ft_value_list = {"2": 3.4}' in md
    assert "$H_0=6$" in md
    assert "Freeze each Candidate before its single 2024-25 confirmation run" in md
    assert "2026-27` is assigned to `active_validation`" in md or "active_validation" in md
    assert "2026-27 GW6+ is sealed" not in md


def test_context_md_defines_candidate_ledger_and_dead_lever_terms() -> None:
    context_text = (REPO_ROOT / "CONTEXT.md").read_text(encoding="utf-8")
    assert "**Candidate Ledger**:" in context_text
    assert "**Dead Lever**:" in context_text
    assert "**Revisit Period**:" in context_text
    assert "**Ledger Screen**:" in context_text



def test_ingest_file_auto_scaffolds_python_skeleton_when_code_missing(tmp_path: Path) -> None:
    ingest = _load_skill_module("ingest_ideas", "ingest_ideas.py")
    response_file = tmp_path / "response_no_code.md"
    queue_file = tmp_path / "idea_queue.csv"
    ideas_dir = tmp_path / "ideas"

    response_file.write_text(
        r"""
### Candidate 1: Possession Adjusted Defcon Expectation
1. **Concept & Football Hypothesis**: Scales Defcon expectation based on opponent defensive action demand.
2. **Mathematical Formulation**:
   $$\mu_{dc, i, o} = \lambda_{dc, i} \cdot M_{dc, o}$$
3. **Decoupled Architecture Placement**: Operates in $M_{\text{events}}$ (`xp_defcon`).
4. **Replaces / Integration Hook**: `ComponentBaselineModel._project_defcon_points`
5. **Parameter Sweep Grid**: `K_dc=1350,s_dc=0.25; K_dc=1800,s_dc=0.35`
6. **Small-Sample & Cold-Start Strategy**: Anchors to league average defcon rate.
7. **Budget-Constrained Optimizer Interaction**: Rewards low-cost defenders in high-tackle fixtures.
8. **Point-in-Time Feature Requirements**: `features.position`; `features.opponent_id`; `history.defensive_contribution`
9. **Python Code Skeleton**: (Omitted; mathematical formulation and parameter grid fully specified above)
""",
        encoding="utf-8",
    )

    rc = ingest.ingest_file(response_file, queue_path=queue_file, ideas_dir=ideas_dir)
    assert rc == 0
    assert queue_file.exists()

    df = pd.read_csv(queue_file)
    assert len(df) == 1
    assert df.loc[0, "status"] == "untested"
    assert df.loc[0, "component"] == "xp_defcon"

    spec_path = df.loc[0, "spec_path"]
    dossier = ideas_dir / Path(spec_path).name
    assert dossier.exists()

    content = dossier.read_text(encoding="utf-8")
    assert "from models.def_xg_shrink_challenger import DefXgShrinkChallengerModel" in content
    assert "class PossessionAdjustedDefconExpectationChallengerModel(DefXgShrinkChallengerModel):" in content
    assert "k_dc: float = 1350.0" in content
    assert "s_dc: float = 0.25" in content
    assert "def _project_defcon_points" in content


def test_scaffold_python_skeleton_sanitizes_identifiers() -> None:
    ingest = _load_skill_module("ingest_ideas", "ingest_ideas.py")
    idea = {
        "name": "60-Minute Sub Hazard",
        "grid": "lambda=0.5, 10min_decay=0.2; lambda=0.8, 10min_decay=0.4",
        "replaces": "DefXgShrinkChallengerModel._compute_participation_states",
    }
    skeleton = ingest._scaffold_python_skeleton(idea)
    assert "class Candidate60MinuteSubHazardChallengerModel(DefXgShrinkChallengerModel):" in skeleton
    assert "lambda_: float = 0.5" in skeleton
    assert "p_10min_decay: float = 0.2" in skeleton
    assert "parent_method = getattr(super(), '_compute_participation_states', None)" in skeleton


def test_ingest_preserves_py_code_fences(tmp_path: Path) -> None:
    ingest = _load_skill_module("ingest_ideas", "ingest_ideas.py")
    response_file = tmp_path / "response_py_fence.md"
    queue_file = tmp_path / "idea_queue.csv"
    ideas_dir = tmp_path / "ideas"

    response_file.write_text(
        r"""
### Candidate 1: Custom Py Fence Model
1. **Concept & Football Hypothesis**: Custom model with py fence.
3. **Decoupled Architecture Placement**: $M_{\text{mins}}$
4. **Replaces / Integration Hook**: `AdaptiveCausalChallengerModel._compute_participation_states`
9. **Python Code Skeleton**:
```py
class CustomPyFenceModel(AdaptiveCausalChallengerModel):
    def custom_method(self):
        return 42
```
""",
        encoding="utf-8",
    )

    rc = ingest.ingest_file(response_file, queue_path=queue_file, ideas_dir=ideas_dir)
    assert rc == 0
    df = pd.read_csv(queue_file)
    spec_path = df.loc[0, "spec_path"]
    dossier = ideas_dir / Path(spec_path).name
    content = dossier.read_text(encoding="utf-8")
    assert "class CustomPyFenceModel(AdaptiveCausalChallengerModel):" in content
    assert "def custom_method(self):" in content
    assert "(Auto-Scaffolded)" not in content


def test_generate_prompt_supports_artifact_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gen = _load_skill_module("generate_prompt", "generate_prompt.py")
    out_file = tmp_path / "prompt.md"
    artifact_file = tmp_path / "artifact_prompt.md"

    test_args = [
        "generate_prompt.py",
        "--focus",
        "general",
        "--out",
        str(out_file),
        "--artifact-out",
        str(artifact_file),
    ]
    monkeypatch.setattr(sys, "argv", test_args)
    gen.main()

    assert out_file.exists()
    assert artifact_file.exists()
    out_content = out_file.read_text(encoding="utf-8")
    art_content = artifact_file.read_text(encoding="utf-8")
    assert out_content == art_content
    assert "Critical Operational Directive" in art_content
    assert "```markdown\nYou are a Principal" not in art_content


def test_prompt_contains_data_catalog_and_adr0066_alignment() -> None:
    gen = _load_skill_module("generate_prompt", "generate_prompt.py")
    prompt_text = gen.build_prompt_markdown("general")

    # Data catalog and negative constraints present
    assert "### Observed Operational Data Catalog & Permitted Input Covariates" in prompt_text
    assert "#### 1. Target Gameweek Pre-Match Features (`features.<col>`)" in prompt_text
    assert "#### 2. Historical Match Performance Primitives (`history.<col>`)" in prompt_text
    assert "### Strict Negative Data Constraints (Forbidden / Unobserved Telemetry — DO NOT PROPOSE)" in prompt_text
    assert "Tracking & Spatial Data" in prompt_text
    assert "Betting Markets & Odds" in prompt_text

    # Consistent ADR 0066 15-player £100m squad framing
    assert "15-player £100.0m squad" in prompt_text
    assert "Rolling Transfer Plan Net FPL Points" in prompt_text
    assert "Expected Goal Involvement (xGI) Market Asymmetry for Budget Starters" in prompt_text

    # Hallucinated telemetry purged from exemplar and vectors
    assert "opp_pace_per90_eb" not in prompt_text
    assert "exp_goal_diff_eb" not in prompt_text
    assert "bookmaker spreads" not in prompt_text


def test_validate_inputs_manifest() -> None:
    schema = _load_skill_module("schema", "schema.py")

    # Valid combinations with aliases and parenthetical qualifiers
    valid_inputs = (
        "features.now_cost; features.position_id; features.team_id; "
        "history.minutes (rolling 5-GW EWM); history.expected_goals; history.xg; "
        "features.per90_xg * features.team_attack_strength"
    )
    valid_list, invalid_list = schema.validate_inputs_manifest(valid_inputs)
    assert not invalid_list
    assert len(valid_list) >= 5

    # Invalid covariates with forbidden telemetry
    invalid_inputs = "history.opp_pace_per90_eb; features.betting_odds; history.possession_pct; tracking_speed; features.fake_stat"
    _, invalid_res = schema.validate_inputs_manifest(invalid_inputs)
    assert len(invalid_res) == 5
    assert any("pace" in r for r in invalid_res)
    assert any("odds" in r for r in invalid_res)
    assert any("possession" in r for r in invalid_res)
    assert any("tracking" in r for r in invalid_res)
    assert any("fake_stat" in r for r in invalid_res)


def test_ingest_blocks_unsupported_inputs(tmp_path: Path) -> None:
    ingest = _load_skill_module("ingest_ideas", "ingest_ideas.py")
    response_file = tmp_path / "response_blocked.md"
    queue_file = tmp_path / "idea_queue.csv"
    ideas_dir = tmp_path / "ideas"

    response_file.write_text(
        r"""
### Candidate 1: Real Grounded Model
1. **Concept & Football Hypothesis**: Grounded budget attacker mechanism.
3. **Decoupled Architecture Placement**: $M_{\text{events}}$
4. **Replaces / Integration Hook**: `CalibratedMatchupHybridModel._project_event_components`
8. **Point-in-Time Feature Requirements**: `features.now_cost; history.minutes; features.per90_xg`

### Candidate 2: Hallucinated Telemetry Model
1. **Concept & Football Hypothesis**: Uses non-existent tracking and bookmaker spreads.
3. **Decoupled Architecture Placement**: $M_{\text{events}}$
4. **Replaces / Integration Hook**: `CalibratedMatchupHybridModel._project_event_components`
8. **Point-in-Time Feature Requirements**: `features.betting_spread; history.opp_pace_per90_eb; tracking_coordinates`
""",
        encoding="utf-8",
    )

    rc = ingest.ingest_file(response_file, queue_path=queue_file, ideas_dir=ideas_dir)
    assert rc == 0
    df = pd.read_csv(queue_file)
    assert len(df) == 2

    # First idea: valid and untested
    assert df.loc[0, "name"] == "Real Grounded Model"
    assert df.loc[0, "status"] == "untested"
    assert df.loc[0, "ledger_result"] == "" or pd.isna(df.loc[0, "ledger_result"])

    # Second idea: blocked at ingestion
    assert df.loc[1, "name"] == "Hallucinated Telemetry Model"
    assert df.loc[1, "status"] == "blocked"
    assert "Blocked: unsupported input covariates" in str(df.loc[1, "ledger_result"])

    # Check dossier contents for block message
    spec_path_2 = df.loc[1, "spec_path"]
    dossier_2 = ideas_dir / Path(spec_path_2).name
    dossier_content = dossier_2.read_text(encoding="utf-8")
    assert "Input Covariate Validation Block" in dossier_content
    assert "Blocked by Operational Data Catalog" in dossier_content


def test_ledger_filtering_excludes_inconclusive_invalid_and_keeps_never_locks(tmp_path: Path) -> None:
    gen = _load_skill_module("generate_prompt", "generate_prompt.py")
    ingest = _load_skill_module("ingest_ideas", "ingest_ideas.py")

    synthetic_ledger = tmp_path / "synthetic_ledger.csv"
    synthetic_ledger.write_text(
        "\n".join(
            [
                "status,lever,tried_as,baseline,result,evidence_date,revisit_after,evidence_path",
                "dead,Permanent leakage oracle column,leak_v1,-,leakage,2026-09-28,never,docs/a.md",
                "dead,Dated regression omega mechanism,omega_v1,champ,harm breach,2026-11-24,2099-11-24,docs/b.md",
                "dead,Expired regression theta mechanism,theta_v1,champ,expired fail,2020-01-01,2021-01-01,docs/c.md",
                "inconclusive,Lifted alpha concession signal,alpha_v1,champ,ci spans zero,2026-11-22,,docs/d.md",
                "invalid,Lifted beta inert signal,beta_v1,champ,inert zero,2026-09-28,,docs/e.md",
                "open,Open gamma signal,gamma_v1,champ,dev pool,2026-11-28,,docs/f.md",
                "historically_qualified,Qualified delta signal,delta_v1,champ,s1+s2 pass,2026-11-28,,docs/g.md",
                "shipped,Shipped epsilon signal,epsilon_v1,champ,adopted,2026-09-28,,docs/h.md",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    active_gen = gen.load_active_dead_levers(today="2026-12-03", ledger_path=synthetic_ledger)
    assert [row["tried_as"] for row in active_gen] == ["leak_v1", "omega_v1"]

    active_ingest = ingest.load_dead_levers(today="2026-12-03", ledger_path=synthetic_ledger)
    assert active_ingest == ["Permanent leakage oracle column", "Dated regression omega mechanism"]

    live_active = gen.load_active_dead_levers(today="2026-12-03")
    live_tried_as = " ".join(row["tried_as"] for row in live_active)
    assert "m1_gkp_solo" not in live_tried_as
    assert "EXT-01_1" not in live_tried_as
    assert "static_goals_a" in live_tried_as
    assert "component_score_head" in live_tried_as
    assert any(row["revisit_after"] == "never" for row in live_active)

    response_file = tmp_path / "response_six_status.md"
    response_file.write_text(
        "\n".join(
            [
                "### Candidate 1: Alpha Concession Revisit Hypothesis",
                "1. **Concept & Football Hypothesis**: Lifted alpha concession signal test.",
                "3. **Decoupled Architecture Placement**: `xp_clean_sheets`",
                "8. **Point-in-Time Feature Requirements**: `features.position_id`; `history.minutes`",
                "",
                "### Candidate 2: Permanent Leakage Oracle Copy",
                "1. **Concept & Football Hypothesis**: Permanent leakage oracle column copy.",
                "3. **Decoupled Architecture Placement**: `xp_goals`",
                "8. **Point-in-Time Feature Requirements**: `features.position_id`; `history.minutes`",
                "",
                "### Candidate 3: Empirical Bayes Yellow Card Prior",
                "1. **Concept & Football Hypothesis**: Empirical Bayes yellow card rate check.",
                "3. **Decoupled Architecture Placement**: `xp_goals`",
                "8. **Point-in-Time Feature Requirements**: `features.position_id`; `history.minutes`",
            ]
        ),
        encoding="utf-8",
    )
    queue_file = tmp_path / "queue.csv"
    rc = ingest.ingest_file(
        response_file,
        queue_path=queue_file,
        ideas_dir=tmp_path / "ideas",
        ledger_path=synthetic_ledger,
    )
    assert rc == 0
    qdf = pd.read_csv(queue_file)
    assert qdf.loc[0, "status"] == "untested"
    assert qdf.loc[1, "status"] == "dead-match"
    assert qdf.loc[2, "status"] == "untested"


def test_prompt_syncs_adr0074_and_six_status_ledger_schema() -> None:
    gen = _load_skill_module("generate_prompt", "generate_prompt.py")
    md = gen.build_prompt_markdown("general")
    assert "Capped xMins Risk Ramp" in md
    assert "1-GW Common-State Paired Decision Value" in md
    assert "Complementary Bundling" in md
    for status_name in ("open", "historically_qualified", "shipped", "dead", "inconclusive", "invalid"):
        assert status_name in md




