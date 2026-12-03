"""Generate point-in-time candidate ideation prompts for external frontier models.

Assembles current Champion state, ADR 0066 Backtesting & Promotion Foundation rules, and
Candidate Ledger constraints into a prompt brief.
"""

from __future__ import annotations

import argparse
from datetime import date
import json
from pathlib import Path
import sys

import pandas as pd

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from schema import FEATURE_SCHEMA, FORBIDDEN_TELEMETRY, HISTORY_SCHEMA


def find_repo_root() -> Path:
    current = Path(__file__).resolve().parent
    for p in [current, *current.parents]:
        if (p / "pyproject.toml").exists():
            return p
    return Path(__file__).resolve().parents[3]


REPO_ROOT = find_repo_root()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backtesting.promotion import (  # noqa: E402
    BIAS_ABS_TOL,
    BOOTSTRAP_BLOCK_GWS,
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_MIN_P,
    CAPTAIN_REGRET_ABS_TOL,
    CHURN_GUARDRAIL_TOL,
    COLD_START_PARITY_TOL,
    CONFIRMATION_BOOTSTRAP_MIN_P,
    GUARDRAIL_REL_TOL,
    LATE_SEGMENT_REGRESSION_TOL,
    POOLED_BOOTSTRAP_MIN_P,
    SEGMENT_REGRESSION_TOL,
    SPEARMAN_ABS_TOL,
)
from backtesting.season_rules import load_season_lifecycle  # noqa: E402
from solver.scenarios import (  # noqa: E402
    BASE_STRATEGIC_HORIZON,
    DEFAULT_STRATEGIC_FT_SCHEDULE,
    DEFAULT_STRATEGIC_FT_USE_PENALTY,
    DEFAULT_STRATEGIC_OPTIONS,
    DEFAULT_STRATEGIC_SPARE_FT_HOLD_WEIGHT,
    LIVE_HIT_COST,
)

REPO_URL = "https://github.com/JubileeZ/fpl-jubilee-ascent"
DEFAULT_OUT = REPO_ROOT / "docs" / "research" / "candidate-ideation" / "candidate_model_ideation_prompt.md"
MODEL_SELECTION_PATH = REPO_ROOT / "config" / "model_selection.json"
LEDGER_PATH = REPO_ROOT / "docs" / "research" / "candidate-ledger" / "candidate_ledger.csv"

FOCUS_PROMPTS: dict[str, str] = {
    "general": (
        "Focus on comprehensive architectural breakthroughs across both participation/minutes ($M_{\\text{mins}}$) "
        "and event rates conditioned on minutes ($M_{\\text{events}}$)."
    ),
    "minutes": (
        "Focus specifically on the Participation Engine ($M_{\\text{mins}}$). Investigate position-specific "
        "early substitution hazard functions, yellow-card substitution risks, and duration offset priors "
        "without destabilizing $p_{\\text{start}}$."
    ),
    "events": (
        "Focus specifically on the Event Rate Engine ($M_{\\text{events}}$). Propose principled Bayesian shrinkage "
        "and decomposition mechanisms for underlying match events ($xG/90$, $xA/90$, $xCS$) that avoid "
        "small-sample variance spikes."
    ),
    "assists": (
        "Focus specifically on Key Pass and Assist modeling ($M_{\\text{events}}$). Explore receiver conversion "
        "quality, recipient finishing offsets, and passing danger profiles that outperform uncalibrated xA."
    ),
    "goalkeepers": (
        "Focus specifically on Goalkeeper and Defensive dynamics. Explore decoupled save intensity conditioned on "
        "opponent shot distance / volume-to-danger ratios, separating high-volume mid-table shot stoppers from elite low-event GKs."
    ),
    "budget-enablers": (
        "Focus specifically on Budget Enabler Pricing Efficiency (£4.5m–£5.5m outfield starters). In our 15-player £100.0m "
        "squad rolling transfer plan replay (ADR 0066), identifying accurate budget starters with high points-per-million "
        "frees up critical bank budget for premium talismans (Haaland, Salah) and yields massive primary delta over "
        "premium-heavy models without squad churn."
    ),
    "fixtures": (
        "Focus specifically on Fixture Context, Opponent Gradients, and Matchup Elasticity ($M_{\\text{events}} / M_{\\text{mins}}$). "
        "Investigate principled mechanisms ensuring fixture difficulty and venue gradients have an impactful, calibrated "
        "influence on player projections—overcoming the flat neutral collapse without breaching playable pool bias "
        "or repeating raw multiplier overprediction (ARCH-05)."
    ),
}


def load_champion_info() -> tuple[str, str]:
    if not MODEL_SELECTION_PATH.exists():
        return "def_xg_shrink_challenger", "provisional"
    with open(MODEL_SELECTION_PATH, encoding="utf-8") as f:
        data = json.load(f)
    return data.get("champion", "def_xg_shrink_challenger"), data.get("promotion_status", "provisional")


def load_ledger_stats(ledger_path: Path = LEDGER_PATH) -> tuple[int, int]:
    """Return (total_trials, dead_count) from candidate_ledger.csv."""
    if not ledger_path.exists():
        return 93, 82
    df = pd.read_csv(ledger_path)
    total = len(df)
    dead = int((df["status"] == "dead").sum())
    return total, dead


def classify_dead_lever(lever_name: str, tried_as: str = "") -> str:
    """Classify a candidate ledger dead lever into its target subsystem."""
    text = f"{lever_name} {tried_as}".lower()

    # 1. Structural / cross-cutting triggers
    if any(k in text for k in (
        "schedule congestion", "congestion shift", "early ml", "early-gw",
        "ridge g/a refit", "in-season ridge", "unregularized", "ensemble",
        "continuous-n_eff", "mass conservation", "fixture swing", "matchup multiplier",
        "neutral fixture scale", "shrinkage toward neutral"
    )):
        return "structural"

    # 2. Budget enablers & pricing
    if any(k in text for k in ("price", "budget", "cost", "now_cost", "tier", "enabler", "transfer market", "transfer churn")):
        return "budget"

    # 2. Bonus system
    if any(k in text for k in ("bonus", "bps", "plackett")):
        return "bonus"

    # 3. Saves & Goalkeepers
    if any(k in text for k in ("save", "sot", "goalkeeper", "gkp")):
        return "saves_gkp"

    # 4. Clean sheets, GC, Defcon
    if any(k in text for k in ("defcon", "clean sheet", "cs/", "/cs", "per90 gc", "defence link", "post-link cs")):
        return "defense_cs"

    # 5. Assists & Key Passes
    if any(k in text for k in ("assist", "xa", "creativity", "pass")):
        return "assists"

    # 6. Minutes & Participation
    if any(k in text for k in ("p(60", "p_60", "start", "sub", "mins", "minute", "participation", "nailed", "tenure", "dnp", "play-prob")):
        return "minutes"

    # 7. Goals, Finishing, xG
    if any(k in text for k in ("goal", "xg", "finish", "attack", "cameo", "sharp")):
        return "goals"

    return "structural"


def load_active_dead_levers(today: str | None = None, ledger_path: Path = LEDGER_PATH) -> list[dict[str, str]]:
    """Return active dead levers from candidate_ledger.csv locked by revisit_after date."""
    if not ledger_path.exists():
        return []
    df = pd.read_csv(ledger_path, dtype=str, keep_default_na=False)
    dead_df = df[df["status"] == "dead"].copy()
    if dead_df.empty:
        return []

    if today is None:
        today = date.today().isoformat()

    active: list[dict[str, str]] = []
    for _, row in dead_df.iterrows():
        revisit = str(row.get("revisit_after", "")).strip()
        if revisit.lower() == "never" or revisit > today:
            lever = str(row.get("lever", "")).strip()
            tried_as = str(row.get("tried_as", "")).strip()
            subsystem = classify_dead_lever(lever, tried_as)
            active.append({
                "status": "dead",
                "lever": lever,
                "tried_as": tried_as,
                "baseline": str(row.get("baseline", "")).strip(),
                "result": str(row.get("result", "")).strip(),
                "evidence_date": str(row.get("evidence_date", "")).strip(),
                "revisit_after": revisit,
                "evidence_path": str(row.get("evidence_path", "")).strip(),
                "subsystem": subsystem,
            })
    return active


def format_dead_levers_for_prompt(active_dead: list[dict[str, str]], focus: str) -> str:
    """Format dead levers filtered by subsystem into markdown negative constraints."""
    mins_levers = [r for r in active_dead if r["subsystem"] == "minutes"]
    goals_levers = [r for r in active_dead if r["subsystem"] == "goals"]
    assists_levers = [r for r in active_dead if r["subsystem"] == "assists"]
    saves_levers = [r for r in active_dead if r["subsystem"] == "saves_gkp"]
    def_levers = [r for r in active_dead if r["subsystem"] == "defense_cs"]
    bonus_levers = [r for r in active_dead if r["subsystem"] == "bonus"]
    budget_levers = [r for r in active_dead if r["subsystem"] == "budget"]
    structural_levers = [r for r in active_dead if r["subsystem"] == "structural"]

    def _render_list(items: list[dict[str, str]]) -> str:
        if not items:
            return "- None currently locked in this subsystem."
        lines = []
        for it in items:
            revisit_str = f"locked until {it['revisit_after']}" if it["revisit_after"] != "never" else "permanently locked"
            lines.append(f"- **{it['lever']}** (tried as: `{it['tried_as']}`, result: `{it['result']}`, {revisit_str})")
        return "\n".join(lines)

    lines: list[str] = []
    lines.append("### Strict Negative Constraints (Cross-Cutting Structural Dead Levers — DO NOT PROPOSE)")
    lines.append(
        "1. **Club 11-Man Mass Conservation** ($\\sum_{{\\text{{club}}}} p_{{\\text{{start}}}} = 11.0$): Rotating squads rotate ~12.5 starting mass across competitions; forcing 11.0 starves elite starters while inflating unplayable bench fodder ($\\Delta = -3.14 \\dots -4.13$ pts/GW, 0/3 segs).\n"
        "2. **Unregularized In-Season Ridge / Direct G/A Refits**: Small-sample cameo hauls cause unregularized regression weights to fluctuate wildly, degrading out-of-sample prediction ($\\Delta = -0.96$ pts/GW).\n"
        "3. **Relaxing Defender xG Shrinkage** ($K_{{\\text{{DEF}}}} < 2400$ pseudo-minutes / small-sample club priors): Defender xG split-half reliability is $r \\approx 0.15$; stacking club priors with relaxed shrinkage amplifies club-level small-sample noise ($\\Delta = -0.81 \\dots -0.84$ pts/GW).\n"
        "4. **Bonus Pool Saturation Caps** ($B_{{\\max}} \\in [1.2, 1.5]$): Compresses the expected return of talisman forwards (Haaland, Salah), distorting captaincy allocation ($\\Delta = -0.16 \\dots -0.38$ pts/GW).\n"
        "5. **Raw / Unshrunk Opponent Matchup Multipliers**: Raw Poisson multipliers or FDR tables drastically over-project returns in green fixtures and breach playable pool bias ($\\Delta = -0.68$ pts/GW).\n"
        "6. **Static Schedule Congestion Shifts** (e.g. flat $-0.20$ logit on $p_{{\\text{{start}}}}$ for $<3.5$ days rest): Penalizes nailed stamina outliers (Bruno Fernandes, Saliba) who play every 3 days without performance decay; failed confirmation ($-0.105$ pts/GW).\n"
        "7. **Discrete Step-Function Early ML Activation** (e.g. activating causal ML at GW8 or GW10, even with $[-10\\%, +10\\%]$ clamps): Early-season ML over-regularizes talisman hauls and degrades captaincy regret ($\\Delta = -2.28$ to $-5.78$ pts/GW). Preserve Champion GW1-19 fallback; continuous sample-size shrinkage does not reopen locked early-activation mechanisms.\n"
        "8. **Latent HMM Participation Modeling**: Discrete role transition matrices are noisy in 38-game samples; destroys minutes MAE guardrails ($\\Delta = -0.90 \\dots -3.70$ pts/GW).\n"
        "9. **Transfer Market Churn / Price Momentum as DNP Hazard**: Casual manager selling reflects lagged sentiment and fixture swings, not manager benching hazard ($\\Delta = -0.20 \\dots -1.34$ pts/GW).\n"
        "10. **Zero-Sum Teammate Absence xG Redistribution**: Sidelined talisman volume is absorbed by tactical shape changes and lower team quality, not linearly captured by remaining teammates ($\\Delta = -0.72 \\dots -2.28$ pts/GW).\n"
        "11. **Minutes-State & Venue Card Hazards**: Modeling sub-vs-start yellow card rates and home/away booking multipliers degrades discrimination without lifting lineup selection ($\\Delta = -0.20 \\dots -0.87$ pts/GW, 0/3 segs).\n"
        "12. **Defcon Dispersion Mixtures & Beta-Binomial Hit Rates**: Over-dispersion parameter estimation noise degrades defensive points ($\\Delta = -0.13 \\dots -1.22$ pts/GW).\n"
        "13. **Natural Rate Calibration / Slope Flattening**: Addresses elite rate inflation in dev (+0.355) but collapses in confirmation ($-0.449$ pts/GW).\n"
        "14. **Goalkeeper Fixture Slot Softmax**: Softmaxing GKP start probabilities per club fixture degrades minutes discrimination ($\\Delta = -0.11 \\dots -1.21$ pts/GW).\n"
        "15. **Fitted Plackett-Luce BPS Ridge Utility on Observed BPS**: Directly regressing observed BPS introduces severe overfitting ($\\Delta = -1.44 \\dots -1.81$ pts/GW)."
    )

    lines.append("\n### Active Dead Levers (Structural & Cross-Cutting Subsystem)")
    lines.append("Screen every proposal against these current ledger mechanisms, including continuous early-activation variants; matching mechanisms remain locked until their revisit dates:")
    lines.append(_render_list(structural_levers))

    if focus == "minutes":
        lines.append("\n### Active Dead Levers (Participation & Minutes Subsystem — Locked Until 1-Year Revisit Date)")
        lines.append("The following participation mechanisms were empirically evaluated and failed promotion or guardrails. They are under a mandatory 1-year freeze and MUST NOT be proposed:")
        lines.append(_render_list(mins_levers))
    elif focus == "assists":
        lines.append("\n### Active Dead Levers (Key Passes & Assists Subsystem — Locked Until 1-Year Revisit Date)")
        lines.append("The following assist mechanisms were empirically evaluated and failed promotion or guardrails. They are under a mandatory 1-year freeze and MUST NOT be proposed:")
        lines.append(_render_list(assists_levers))
    elif focus == "events":
        lines.append("\n### Active Dead Levers (Match Event Rates Subsystem — Locked Until 1-Year Revisit Date)")
        lines.append("The following event rate mechanisms were empirically evaluated and failed promotion or guardrails. They are under a mandatory 1-year freeze and MUST NOT be proposed:")
        lines.append("\n#### Goals & Finishing Dead Levers:")
        lines.append(_render_list(goals_levers))
        lines.append("\n#### Assists & Key Passes Dead Levers:")
        lines.append(_render_list(assists_levers))
        lines.append("\n#### Defensive Points & Clean Sheets Dead Levers:")
        lines.append(_render_list(def_levers))
        lines.append("\n#### Goalkeeper Saves Dead Levers:")
        lines.append(_render_list(saves_levers))
        lines.append("\n#### Bonus Point System Dead Levers:")
        lines.append(_render_list(bonus_levers))
    elif focus == "goalkeepers":
        lines.append("\n### Active Dead Levers (Goalkeepers & Defensive Contributions Subsystem — Locked Until 1-Year Revisit Date)")
        lines.append("The following goalkeeper and defensive mechanisms were empirically evaluated and failed promotion or guardrails. They are under a mandatory 1-year freeze and MUST NOT be proposed:")
        lines.append("\n#### Goalkeeper Saves Dead Levers:")
        lines.append(_render_list(saves_levers))
        lines.append("\n#### Clean Sheets & Defensive Expectations Dead Levers:")
        lines.append(_render_list(def_levers))
    elif focus == "budget-enablers":
        lines.append("\n### Active Dead Levers (Budget Enablers & Valuation Subsystem — Locked Until 1-Year Revisit Date)")
        lines.append("The following valuation and enabler mechanisms were empirically evaluated and failed promotion or guardrails. They are under a mandatory 1-year freeze and MUST NOT be proposed:")
        lines.append(_render_list(budget_levers or structural_levers))
    elif focus == "fixtures":
        lines.append("\n### Active Dead Levers (Fixture Swings & Matchup Multipliers Subsystem — Locked Until 1-Year Revisit Date)")
        lines.append("The following fixture-scaling mechanisms were empirically evaluated and failed promotion or guardrails. They are under a mandatory 1-year freeze and MUST NOT be proposed:")
        fixture_dead = [
            r for r in active_dead
            if any(k in f"{r['lever']} {r['tried_as']}".lower() for k in ("fixture", "matchup", "poisson lambda", "fdr", "neutral fixture"))
        ]
        lines.append(_render_list(fixture_dead or structural_levers))
    else:  # general
        lines.append(f"\n### Active Dead Levers by Subsystem Summary ({len(active_dead)} Locked Levers)")
        lines.append(
            f"{len(active_dead)} candidate levers are currently locked (`status == dead`) under the 1-year moratorium (`inconclusive`/`invalid` rows carry no lock). Proposals matching any of these locked archetypes will be rejected:\n"
            f"- **Participation & Minutes ({len(mins_levers)} dead levers)**: e.g. Beta-Binomial P(60|state), incumbent-return displacement, naive nailed-starter multipliers.\n"
            f"- **Goals & Finishing ({len(goals_levers)} dead levers)**: e.g. high-K finishing pools ($K \\ge 3600$), unsharp xG slope flattening, flat position goal scales.\n"
            f"- **Key Passes & Assists ({len(assists_levers)} dead levers)**: e.g. pooled assist finishing offsets, uncalibrated raw xA.\n"
            f"- **Goalkeepers & Saves ({len(saves_levers)} dead levers)**: e.g. club SoT volume x pooled save rate, slot probability softmax.\n"
            f"- **Defense & Clean Sheets ({len(def_levers)} dead levers)**: e.g. defcon venue/opposition pressure, post-link CS inflation, club-pooled per90 GC.\n"
            f"- **Bonus Points / BPS ({len(bonus_levers)} dead levers)**: e.g. BPS pool saturation caps, softmax temperature retuning.\n"
            f"- **Budget & Valuation ({len(budget_levers)} dead levers)**: pricing and budget mechanisms.\n"
            f"- **Structural & Cross-Cutting ({len(structural_levers)} dead levers)**: full current list above."
        )

    return "\n".join(lines)


def format_data_catalog_markdown() -> str:
    """Format the observed operational data catalog and forbidden telemetry into markdown."""
    lines: list[str] = [
        "### Observed Operational Data Catalog & Permitted Input Covariates",
        "Every proposed Candidate model must strictly derive from the following verified data sources.",
        "In Section 8, all input variables must be prefixed with `features.<col>` or `history.<col>`:\n",
        "#### 1. Target Gameweek Pre-Match Features (`features.<col>`)",
        "Computed point-in-time for target fixture $g$ prior to deadline $\\mathcal{H}_{<g}$:",
    ]
    for category, fields in FEATURE_SCHEMA.items():
        field_strs = [f"`{col}` ({desc})" for col, desc in fields.items()]
        lines.append(f"- **{category}**: {'; '.join(field_strs)}")

    lines.append("\n#### 2. Historical Match Performance Primitives (`history.<col>`)")
    lines.append(
        "Historical records from observed fixtures prior to target deadline $\\mathcal{H}_{<g}$. Candidates may propose "
        "new causal aggregations (EWM, Empirical Bayes shrinkage, Leave-One-Out club sums) computed strictly over these base primitives:"
    )
    for category, fields in HISTORY_SCHEMA.items():
        field_strs = [f"`{col}` ({desc})" for col, desc in fields.items()]
        lines.append(f"- **{category}**: {'; '.join(field_strs)}")

    lines.append("\n### Strict Negative Data Constraints (Forbidden / Unobserved Telemetry — DO NOT PROPOSE)")
    lines.append("Proposals requiring any of the following unobserved data sources will be **automatically blocked and rejected at ingestion**:\n")
    for i, (title, desc) in enumerate(FORBIDDEN_TELEMETRY, 1):
        lines.append(f"{i}. **{title}**: {desc}")

    return "\n".join(lines)


def build_prompt_markdown(focus: str) -> str:
    champ_name, champ_status = load_champion_info()
    total_trials, dead_count = load_ledger_stats()
    active_dead = load_active_dead_levers()
    focus_guidance = FOCUS_PROMPTS.get(focus, FOCUS_PROMPTS["general"])
    mae_mult = 1.0 + GUARDRAIL_REL_TOL
    dead_constraints_block = format_dead_levers_for_prompt(active_dead, focus)
    data_catalog_block = format_data_catalog_markdown()
    hit_friction: float = float(DEFAULT_STRATEGIC_OPTIONS["hit_friction"])
    gk_friction: float = float(DEFAULT_STRATEGIC_OPTIONS["gk_transfer_friction"])
    ft_schedule: str = ", ".join(f'"{bank}": {value:g}' for bank, value in DEFAULT_STRATEGIC_FT_SCHEDULE.items())

    if champ_name == "def_xg_shrink_challenger":
        champ_desc = (
            f"- **Active Model Champion**: `{champ_name}` ({champ_status}). It operates across all 38 Gameweeks "
            "using Empirical Bayes shrinkage on defender xG ($K_{\\text{DEF}}=2400$) combined with learned start "
            "probabilities, three-state participation modeling, calibrated opponent matchup shares ($s=0.40$), "
            "and face-value attack weights ($1.0 \\times xG$, $1.0 \\times xA$)."
        )
        lineage_block = """BaseModel (models/base.py)
  └── ComponentBaselineModel (models/component_baseline.py)
        └── MetricsComponentHybridModel (models/metrics_component_hybrid.py)
              └── ParticipationStateHybridModel (models/participation_state_hybrid.py)
                    └── CalibratedMatchupHybridModel (models/calibrated_matchup_hybrid.py)
                          └── HoldChaseChallengerModel (models/hold_chase_challenger.py)
                                └── FaceValueChallengerModel (models/face_value_challenger.py)
                                      └── MultiFeatureAssistChallengerModel (models/multi_feature_assist_challenger.py)
                                            └── LearnedStartChallengerModel (models/learned_start_challenger.py)
                                                  └── DefXgShrinkChallengerModel [CHAMPION] (models/def_xg_shrink_challenger.py)"""
        mechanisms_6_7 = """6. **Decoupled Architecture Seams (ADR 0064 & Issue #174)**:
   - Projections apply uniformly across all 38 Gameweeks from season open, avoiding artificial step-function activation cliffs while utilizing warm historical seed data ($N_{\\text{prior}}=1$).
   - Participation interventions ($M_{\\text{mins}}$) hook into `LearnedStartChallengerModel` (`_predict_participation_states`, `_p_start`, `p_sub`, `xp_minutes`).
   - Match event interventions ($M_{\\text{events}}$) hook into `CalibratedMatchupHybridModel` or `DefXgShrinkChallengerModel` (`_project_event_components`, `_project_clean_sheets`, `_project_defcon`, `xp_goals`, `xp_assists`, `xp_saves`, `xp_bonus`).
7. **Continuous $N_{\\text{eff}}$ Sample Accumulation**:
   - Hypotheses may explore continuous sample-size shrinkage using $N_{\\text{eff}, g} = 0.5 N_{\\text{seed}} + N_{\\text{in\\_season}, <g}$ ($N_{\\min}=3500, N_{\\text{full}}=7500$) to smoothly ramp in-season learned parameters without Nickell bias."""
        exemplar_import = "from models.def_xg_shrink_challenger import DefXgShrinkChallengerModel"
        exemplar_base = "DefXgShrinkChallengerModel"
    else:
        champ_desc = (
            f"- **Active Model Champion**: `{champ_name}` ({champ_status}). It builds upon `def_xg_shrink_challenger` "
            "with 100% Champion stability across Gameweeks 1–19, activating stacked zero-leakage Causal Panel ML models "
            "(Ridge logistic $p_{\\text{start}}$, Ridge duration offset, shrunk xG goals residual, leave-one-out assist finishing) "
            "from Gameweek 20 onward."
        )
        lineage_block = """BaseModel (models/base.py)
  └── ComponentBaselineModel (models/component_baseline.py)
        └── MetricsComponentHybridModel (models/metrics_component_hybrid.py)
              └── ParticipationStateHybridModel (models/participation_state_hybrid.py)
                    └── CalibratedMatchupHybridModel (models/calibrated_matchup_hybrid.py)
                          └── HoldChaseChallengerModel (models/hold_chase_challenger.py)
                                └── FaceValueChallengerModel (models/face_value_challenger.py)
                                      └── MultiFeatureAssistChallengerModel (models/multi_feature_assist_challenger.py)
                                            └── LearnedStartChallengerModel (models/learned_start_challenger.py)
                                                  └── DefXgShrinkChallengerModel (models/def_xg_shrink_challenger.py)
                                                        └── MLComponentChallengerModel (models/ml_component_challenger.py)
                                                              └── AdaptiveCausalChallengerModel [CHAMPION] (models/adaptive_causal_challenger.py)"""
        mechanisms_6_7 = """6. **Adaptive Causal ML Activation (ADR 0063)**:
   - **GW 1–19**: Evaluates purely through `def_xg_shrink_challenger`.
   - **GW 20+**: Activates stacked Causal Panel ML models. Executed default weight is $w_{\\text{ML}} = \\text{clip}((\\text{GW} - 3)/5, 0, 1)$, already 1.0 at GW20. The class docstring describes a five-GW ramp, but the inherited implementation anchors its formula at GW3:
     - **Tier 1 Minutes**: Ridge logistic regression on $p_{\\text{start}}$ ($H_1$) + Ridge linear regression on starter duration offset ($H_3$). Sub-in classifier ($H_2$) disabled.
     - **Tier 2 Events**: Group A Shrunk xG Goals Residual + Group B Calibrated Leave-One-Out (LOO) Assist Finishing ($\\omega = 0.95^{\\Delta \\text{GW}}$ exponential decay, bounded $[0.88, 1.15]$). Defensive and Bonus ML heads disabled.
7. **Empirical Bayes Priors & Continuous $N_{\\text{eff}}$ Shrinkage (ADR 0064 / Issue #168)**:
   - In `models/ml_panel_features.py`, short-panel features are regularized with Empirical Bayes positional price-tier priors ($K_{\\text{prior}} = 12.0$); panel rate prior is 1080 pseudo-minutes, separate from the inherited DEF 2400/360 projection adjustment.
   - Continuous sample-size shrinkage is available when `use_neff_alpha=True`. Active Champion inherits `use_neff_alpha=False`; this optional helper does not replace its current activation rule:
     $$\\alpha_g = \\text{clip}\\left(\\frac{N_{\\text{eff}, g} - N_{\\min}}{N_{\\text{full}} - N_{\\min}}, 0.0, 1.0\\right)$$
     where $N_{\\text{eff}, g} = 0.5 N_{\\text{seed}} + N_{\\text{in\\_season}, <g}$, with $N_{\\min} = 3500$, $N_{\\text{full}} = 7500$."""
        exemplar_import = "from models.adaptive_causal_challenger import AdaptiveCausalChallengerModel"
    mission_target = f"`{champ_name}`" if champ_name == "def_xg_shrink_challenger" else f"`{champ_name}` and `def_xg_shrink_challenger`"
    lifecycle = load_season_lifecycle()
    val_season = lifecycle.season_for_role("active_validation")
    dev_season = lifecycle.season_for_role("development")
    dev_seed = lifecycle.seasons[dev_season].prior_seed or "none"
    filter_season = lifecycle.season_for_role("historical_filter")
    filter_seed = lifecycle.seasons[filter_season].prior_seed or "none"

    return f"""# FPL Candidate Model Ideation Prompt Brief

You are a Principal Quantitative Sports Modeler and Machine Learning Engineer specializing in association football (soccer) analytics and combinatorial lineup optimization for Fantasy Premier League (FPL).

Use model-neutral language for the LLM producing this proposal: identify the source by specialist role and date, without LLM provider, product, version, or model names. Preserve exact FPL projection-model identifiers when discussing evaluated code.

### Critical Operational Directive
Execute this task immediately in a single comprehensive response. Do NOT ask clarifying questions, request permission, or provide conversational pleasantries. Output your candidate slate directly, beginning immediately with `### Candidate 1: <Name>`.

### Context & System Environment
You are advising the core quantitative modeling team of `fpl-jubilee-ascent`, an open-source FPL projection and combinatorial optimization engine. The codebase is publicly available on GitHub at:
{REPO_URL}

If you have web browsing capabilities, you may inspect the public repository to verify exact interfaces, prior constants, feature contracts, and ADR specifications:
- **Repository Root**: {REPO_URL}
- **Active Model Champion**: {REPO_URL}/blob/main/models/{champ_name}.py
- **Feature Contract & Processor**: {REPO_URL}/blob/main/features/builder.py and {REPO_URL}/blob/main/features/processor.py
- **Authoritative Candidate Ledger**: {REPO_URL}/blob/main/docs/research/candidate-ledger/candidate_ledger.csv
- **Promotion Foundation (ADR 0066 & ADR 0074)**: {REPO_URL}/blob/main/docs/adr/0066-backtesting-and-promotion-foundation.md and {REPO_URL}/blob/main/docs/adr/0074-evaluation-reform-solver-risk-ramp-and-tiered-guards.md
- **Constrained XI Gate & Evaluation Rigor (ADR 0064)**: {REPO_URL}/blob/main/docs/adr/0064-promotion-gate-and-evaluation-rigor-overhaul.md
- **Archive Testing & Leakage Boundary**: {REPO_URL}/blob/main/docs/testing/archive-testing.md

We operate under strict empirical model governance:
{champ_desc}
- **Critical ADR 0066 & ADR 0064 Finding**: Under realistic squad constraints, `def_xg_shrink_challenger` decisively outperformed `adaptive_causal_challenger` on the 2025–26 Dev season ($\\Delta = +0.8947$ pts/GW). The apparent unconstrained margin of earlier ML models was an artifact of selecting £110m+ illegal squads of all premiums. True predictive alpha in FPL requires accurately valuing £4.5m–£5.5m budget enablers within the 15-player £100.0m squad to fund premium assets, rather than over-indexing on expensive premiums with fragile rotation bench cover.
- **Downstream Consumer**: Multi-period HiGHS MILP solver optimizing transfer paths and lineups over a 1-10 GW horizon subject to 5 "Strategic" variance constraints (ADR 0061, with ADR 0074 `[35m, 65m]` Capped xMins Risk Ramp + soft bench cover replacing the binary `65m` cliff), horizon-scaled hit/GK friction, and diminishing emergency Free Transfer Value schedule (ADR 0065).
- **Historical Qualification & Promotion Gate (ADR 0066 & ADR 0074)**: Historical qualification evaluates **1-GW Common-State Paired Decision Value** (`50/50 Blended` primary from Champion's verified causal `pre_state` bank + `Realized >= 0.0` co-check; `S-1` MPES `>= +10.0` pts, `>= 6` nonzero GWs, `p_sup <= 0.10`; positive sub-MPES `0 < blend50 < +10` levers eligible for `K <= 4` Complementary Bundling on `S-1` without spending `S-2`; 1 frozen finalist/bundle per family on untuned `S-2` `blend50 > 0.0` & `realized >= 0.0`; `K=3` Multi-Calendar Rolling Guardrail on both seasons; `10` Hard Core `PASS` / `5` Micro-Event Tail `FAIL`-only guard tiers). Active-season `S` confirmation still evaluates **Rolling Transfer Plan Net FPL Points** (Realized) under independent 6-GW Strategic transfer plan replay (15-player £100.0m squad, neutral GW1 ownership anchor), calibrated one-sided Kendall-PW/HAC at the ADR 0070 checkpoints with $\\text{{FWER}} \\le 0.05$, and supporting Constrained Legal Formation XI (£83.5m) / churn diagnostics. Four-way scientific verdicts (`pass`, `fail`, `inconclusive`, `invalid`) stay distinct from the 6-status ledger (`open`, `historically_qualified`, `shipped`, `dead`, `inconclusive`, `invalid`): only demonstrated regression/calibrated material-harm breach (`revisit_after = evidence_date + 1 year`) or prediction-time-unavailable leakage (`revisit_after = never`) earns `dead`; `inconclusive`/`invalid` carry no Dead Lever lock (Hard Core `INCONCLUSIVE` still blocks qualification).
- **Historical Ledger**: {total_trials} candidate model levers recorded. {dead_count} logged `dead` levers ({len(active_dead)} currently locked under 1-year or permanent moratorium; lifted `inconclusive`/`invalid` rows carry no lock). We maintain an authoritative taxonomy of proven dead levers that must NOT be proposed.
- **Evaluation Boundary & Season Lifecycle (ADR 0069)**: Develop on {dev_season} with {dev_seed} seed. Freeze each Candidate before its single {filter_season} confirmation run with {filter_seed} seed; never tune on confirmation. `{val_season}` is assigned to `active_validation` (`config/season_lifecycle.json`): zero ideation evidence, tuning, smoke tests, or ablations from `{val_season}`; frozen finalist validation & live capture only.
  - **CRITICAL FOR WEB-BROWSING MODELS**: Do NOT inspect, query, or infer features from `data/archive/{val_season}/` or any live {val_season} performance files in the public repository. All proposals must derive strictly from {dev_season} developmental principles.

### Your Mission
Generate an actionable, innovative, and mathematically sound slate of 5 to 7 NEW Candidate Projection Models (or component mechanisms) that can defeat {mission_target} under the ADR 0066 & ADR 0074 Historical Qualification and Promotion Gate.

**Focus Area**: {focus_guidance}

{dead_constraints_block}

{data_catalog_block}

### Required Output Structure for Each Candidate Idea
Format each proposed candidate with a level-3 markdown heading `### Candidate <N>: <Concise Name>` followed by these exact numbered sections (parsed directly by our queue ingestion tool):
1. **Concept & Football Hypothesis**: Concrete statement of the physical football phenomenon or market inefficiency captured, and why existing Champion mechanisms miss it.
2. **Mathematical Formulation**: Exact equations, prior distributions, likelihoods, shrinkage parameters ($K$, $\\lambda$), and link functions.
3. **Decoupled Architecture Placement**: State whether this operates in $M_{{\\text{{mins}}}}$ (`xp_minutes`) or $M_{{\\text{{events}}}}$ (`xp_goals`, `xp_assists`, `xp_clean_sheets`, `xp_saves`, `xp_defcon`, `xp_bonus`).
4. **Replaces / Integration Hook**: Exact Champion method or component hook this mechanism replaces or modifies.
5. **Parameter Sweep Grid**: Semicolon-separated list of $\\le 6$ concrete hyperparameter variants for smoke testing (e.g. `K=600; K=1200; K=1800`).
6. **Small-Sample & Cold-Start Strategy**: How does it integrate with warm historical seeding ($N_{{\\text{{prior}}}}=1$) and continuous $N_{{\\text{{eff}}}}$ sample shrinkage ($N_{{\\min}}=3500, N_{{\\text{{full}}}}=7500$), avoiding Nickell bias and early-season over-regularization?
7. **Full Squad & Budget-Constrained Optimizer Interaction**: Why does this proposed profile resist the Optimizer's Curse under the 15-player £100.0m squad rolling transfer plan replay and rolling squad churn guardrail ($\\le {CHURN_GUARDRAIL_TOL:.2f}$ players/GW)? How does accurately valuing £4.5m–£5.5m starters fund premium talismans without triggering costly transfer hits?
8. **Point-in-Time Feature Requirements**: Semicolon-separated manifest of point-in-time covariates needed (must use strictly permitted fields from our Observed Data Catalog, prefixed with `features.<col>` or `history.<col>`, strictly pre-match deadline $\\mathcal{{H}}_{{<g}}$; zero terminal leakage; no unobserved telemetry).
9. **Python Code Skeleton (Optional)**: Class definition stub conforming to `{exemplar_base}` or `BaseModel`. If response length is constrained, this can be an abbreviated stub or omitted if mathematical formulation and parameter sweep grid are fully specified; our tooling will auto-scaffold class skeletons.

### 1-Shot Concrete Exemplar

### Candidate 1: Expected Goal Involvement (xGI) Market Asymmetry for Budget Starters
1. **Concept & Football Hypothesis**: Under the 15-player £100.0m squad constraint, identifying accurate budget starters (£4.5m–£5.5m) is the primary determinant of transfer plan success because it frees bank capacity for premium talismans (Haaland/Salah). However, current attack projections apply uniform shrinkage ($K=360$) and face-value weighting ($1.0 \\times xG, 1.0 \\times xA$) across all price tiers. Budget starters with high underlying per-minute xGI who play on lower-table sides have their finishing expectations excessively depressed by club-wide attack priors, creating an exploitable market inefficiency.
2. **Mathematical Formulation**:
   $$\\lambda_{{xG, i}}^*(g) = \\hat{{\\lambda}}_{{xG, i}} \\cdot \\left(1.0 + \\gamma_{{\\text{{cost}}}} \\cdot \\max\\left(0.0, \\frac{{55.0 - \\text{{Cost}}_i}}{{10.0}}\\right) \\cdot \\frac{{\\text{{xGI}}_{{90, i}} - \\bar{{\\mu}}_{{\\text{{xGI}}, \\text{{pos}}}}}}{{\\bar{{\\sigma}}_{{\\text{{xGI}}, \\text{{pos}}}} + \\epsilon}}\\right)$$
   $$\\lambda_{{xA, i}}^*(g) = \\hat{{\\lambda}}_{{xA, i}} \\cdot \\left(1.0 + \\gamma_{{\\text{{cost}}}} \\cdot \\max\\left(0.0, \\frac{{55.0 - \\text{{Cost}}_i}}{{10.0}}\\right) \\cdot \\frac{{\\text{{xGI}}_{{90, i}} - \\bar{{\\mu}}_{{\\text{{xGI}}, \\text{{pos}}}}}}{{\\bar{{\\sigma}}_{{\\text{{xGI}}, \\text{{pos}}}} + \\epsilon}}\\right)$$
   where $\\text{{Cost}}_i$ is `now_cost` in £0.1m, and $\\gamma_{{\\text{{cost}}}} \\in [0.10, 0.25]$ scales the responsiveness for players priced $\\le £5.5\\text{{m}}$.
3. **Decoupled Architecture Placement**: Operates in $M_{{\\text{{events}}}}$ (`xp_goals`, `xp_assists`).
4. **Replaces / Integration Hook**: `CalibratedMatchupHybridModel._project_event_components`
5. **Parameter Sweep Grid**: `gamma_cost=0.10,k_budget=360; gamma_cost=0.15,k_budget=540; gamma_cost=0.20,k_budget=540; gamma_cost=0.15,k_budget=720; gamma_cost=0.25,k_budget=360`
6. **Small-Sample & Cold-Start Strategy**: $\\text{{xGI}}_{{90, i}}$ is shrunk toward position baseline via Empirical Bayes pseudo-minutes ($K_{{\\text{{budget}}}} \\in [360, 720]$) using warm historical seed data ($N_{{\\text{{prior}}}}=1$), preventing small-sample cameo noise from inflating unproven enablers.
7. **Full Squad & Budget-Constrained Optimizer Interaction**: Increases projection confidence on legitimate budget talisman starters (e.g. £5.0m–£5.5m attacking midfielders), enabling the HiGHS MILP to lock them as stable 11th starters without taking transfer hits, leaving the remaining £89m+ budget for two premium talismans.
8. **Point-in-Time Feature Requirements**: `features.now_cost; features.position_id; features.per90_xg; features.per90_xa; features.team_attack_strength; history.minutes; history.starts; history.expected_goals; history.expected_assists`
9. **Python Code Skeleton (Optional)**:
```python
{exemplar_import}

class BudgetXgiAsymmetryChallengerModel({exemplar_base}):
    def __init__(self, gamma_cost: float = 0.15, k_budget: float = 540.0, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self.gamma_cost = float(gamma_cost)
        self.k_budget = float(k_budget)
```

Review the complete technical architecture and system specification below before generating candidate recommendations.

---

## Part 2: Technical Architecture & System Specification

```mermaid
flowchart TD
    API["Official FPL API / Archive Parquet"] --> Processor["features/processor.py (Point-in-Time Parquet)"]
    Processor --> Features["features/builder.py (FeatureContract)"]
    Features --> Decoupled["Decoupled Projection Architecture"]
    
    subgraph Decoupled ["Decoupled Projection Engine"]
        Mins["M_mins: Participation Engine\\n(p_start, p_sub, p_dnp, xmins)"]
        Events["M_events: Event Rate Engine\\n(xG/90, xA/90, xCS, xGC, xSaves, xDefcon)"]
        Matchup["Calibrated Matchup Share (ADR 0040)\\n(s=0.40 shrinkage toward neutral)"]
        Matrix["Scoring Matrix Reconstruct (ADR 0003)\\n(13 FPL scoring rules + NegBin + Plackett-Luce)"]
        
        Mins --> Matrix
        Events --> Matchup --> Matrix
    end
    
    Matrix --> Contract["projections/contract.py (ProjectionContract: xP, xP/GW)"]
    Contract --> Gate["Active-Season Confirmation (ADR 0070)\\n15-Player £100m Rolling Replay (HiGHS MILP) + calibrated Kendall-PW/HAC\\nSupporting Screen: ADR 0064 Constrained Formation XI (£83.5m)"]
    Contract --> Solver["solver/solver.py (HiGHS MILP 5 Strategic Constraints)"]
    Solver --> Output["Transfer Plans (data/solution.json) & Lineup Cards"]
```

### 1. The Active Model Champion: `{champ_name}` ({champ_status})

Source: [`{champ_name}.py`]({REPO_URL}/blob/main/models/{champ_name}.py)

The active Champion uses an object-oriented inheritance lineage terminating in `{exemplar_base}`:

```
{lineage_block}
```

#### Lineage Mechanism Breakdown:
1. **Event-Level Empirical Bayes & Scoring Matrix Reconstruct (ADR 0003)**:
   - Projections do not predict raw fantasy points directly. They project underlying match events and pass them through exact FPL rule calculations:
     - Goals: Position-weighted (GK/DEF: 6, MID: 5, FWD: 4).
     - Clean Sheets: Pitch clean sheet probability $e^{{-\\lambda_{{\\text{{pitch}}}}}} \\times P(60+\\text{{ mins}})$ (GK/DEF: 4, MID: 1).
     - Goals Conceded: Negative Binomial expectation $\\mathbb{{E}}[\\lfloor X/2 \\rfloor]$ with dispersion $r=3.0$ ($-1$ pt per 2 GC for GK/DEF).
     - Defensive Contributions (Defcon): Negative Binomial probability of $\\ge 10$ (DEF) or $\\ge 12$ (MID/FWD) CBI/tackles (+2 pts).
     - Saves: Poisson expectation $\\mathbb{{E}}[\\lfloor \\text{{saves}}/3 \\rfloor]$ (+1 pt per 3 saves for GK).
     - Bonus Points System (xBPS): Synthetic BPS score modeled via Plackett-Luce rank choice.
2. **Three-State Participation Engine**:
   - For every player and fixture:
     $$P(\\text{{DNP}}) + P(\\text{{Start}}) + P(\\text{{Sub-in}}) = 1.0$$
   - Expected minutes: $\\mathbb{{E}}[\\text{{Mins}}] = P(\\text{{Start}}) \\cdot xMins_{{\\text{{start}}}} + P(\\text{{Sub-in}}) \\cdot xMins_{{\\text{{sub}}}}$ (where baseline $xMins_{{\\text{{start}}}} \\approx 78.0$, $xMins_{{\\text{{sub}}}} \\approx 18.0$).
   - $P(60+\\mid \\text{{state}}) = \\text{{clip}}\\left(\\frac{{\\text{{minutes}} - 45.0}}{{30.0}}, 0.0, 1.0\\right)$.
   - Operational Hard DNP (ADR 0056): FPL injury status $\\in \\{{'i', 's', 'u', 'n'\\}}$ or `chance_of_playing == 0` forces $P(\\text{{DNP}}) = 1.0$.
3. **Calibrated Matchup Share (ADR 0040)**:
   - Eliminates volatile FDR tables. Multipliers scale club attacking and defensive strength relative to league averages, shrunk by $s = 0.40$ toward neutral ($1.0$).
4. **Face-Value Attack & Minute-Pooled Goal Finishing (ADR 0045)**:
   - Fixed weights: $1.0 \\times xG$ and $1.0 \\times xA$ (raw threat/creativity zeroed out).
   - Finishing skill offset over $K=1800$ pseudo-minutes:
     $$\\text{{Offset}}_i = \\frac{{\\sum (\\text{{Goals}}_i - xG_i) \\cdot 90}}{{\\sum \\text{{Minutes}}_i + 1800.0}}$$
5. **Defender xG Shrinkage (ADR 0055)**:
   - Defenders exhibit split-half xG reliability of $r \\approx 0.15$. The Champion shrinks defender xG/90 toward the position mean using $K_{{\\text{{DEF}}}}=2400$ pseudo-minutes (attackers use $K=360$):
     $$\\hat{{\\lambda}}_{{xG, \\text{{DEF}}}} = \\frac{{\\sum xG_{{\\text{{observed}}}} \\cdot 90 + K_{{\\text{{DEF}}}} \\cdot \\bar{{\\lambda}}_{{\\text{{pos}}}}}}{{\\sum \\text{{Minutes}} + K_{{\\text{{DEF}}}}}}$$
   - Prevents the optimizer from loading up on center-backs who head home early fluke goals.
{mechanisms_6_7}

---

### 2. Downstream Optimization: HiGHS MILP Solver & Strategic Constraints (ADR 0061, ADR 0065)

The solver optimizes a multi-period Mixed-Integer Linear Program over horizon $W \\in [1, 10]$ gameweeks, balancing squad transfers, bank value, captaincy, and bench order:

$$\\max_{{\\mathbf{{x}}, \\mathbf{{c}}, \\mathbf{{b}}, \\mathbf{{t}}_{{\\text{{in}}}}, \\mathbf{{t}}_{{\\text{{out}}}}}} \\sum_{{w=1}}^W \\gamma^{{w-1}} \\left( \\sum_{{p=1}}^P \\left( x_{{p,w}} \\hat{{y}}_{{p,w}} + c_{{p,w}} \\hat{{y}}_{{p,w}} + b_{{p,w}} v_b \\hat{{y}}_{{p,w}} \\right) - \\text{{Cost}}(w) - \\text{{Penalties}}(w) \\right)$$

Where:
- $x_{{p,w}} \\in \\{{0, 1\\}}$: Starting lineup indicator (exactly 11 players, 1 GKP, 3–5 DEF, 2–5 MID, 1–3 FWD).
- $c_{{p,w}} \\in \\{{0, 1\\}}$: Captain indicator ($\\sum_p c_{{p,w}} = 1$, $c_{{p,w}} \\le x_{{p,w}}$).
- $b_{{p,w}} \\in \\{{0, 1\\}}$: Bench players ($v_b \\approx 0.10$ expected autosub weight).
- $\\text{{Cost}}(w)$: Transfer hit cost ($4.0$ pts per paid transfer above free transfer limit).

#### The 5 Strategic Variance Constraints (ADR 0061)
Because optimizers aggressively exploit uncalibrated variance (The Optimizer's Curse), unconstrained solves select fragile, rotation-prone assets. ADR 0061 embeds 5 linear constraints with continuous slack variables:

ADR 0065 scales one-off hit/GK friction by cumulative discounted horizon relative to $H_0={BASE_STRATEGIC_HORIZON}$ (default decay $\\delta=0.85$):
$$s(H) = \\frac{{\\sum_{{k=0}}^{{H-1}} \\delta^k}}{{\\sum_{{k=0}}^{{{BASE_STRATEGIC_HORIZON - 1}}} \\delta^k}}$$

1. **Hit Friction Buffer**:
   $$\\text{{Penalty}}_{{\\text{{hit}}}}(w) = {hit_friction:.1f} \\cdot s(H) \\cdot \\text{{PaidHits}}(w)$$
   Effective hit hurdle: ${LIVE_HIT_COST:.1f} + {hit_friction:.1f} \\cdot s(H)$ projected points (${LIVE_HIT_COST + hit_friction:.1f}$ at $H={BASE_STRATEGIC_HORIZON}$).
2. **Starter Expected Minutes Risk Ramp (`[35m, 65m]` under ADR 0074; replaces binary `65m` cliff)**:
   $$\\forall p \\in \\text{{Outfield Starters}}, \\quad r_{{\\text{{start}}}}(m_{{p,w}}) = 10.0 \\cdot \\mathrm{{clip}}\\left(\\frac{{65.0 - m_{{p,w}}}}{{30.0}},\\, 0.0,\\, 1.0\\right)$$
   Zero penalty for $m \\ge 65.0$, eliminating the `65m` cliff (`xmins_ramp_width=30.0`) without taxing `65m+` starters.
3. **First-Bench Cover Soft Nailedness (ADR 0074)**:
   $$\\sum_{{p \\in \\text{{Squad}}}} \\mathrm{{clip}}\\left(\\frac{{m_{{p,w}} - 35.0}}{{30.0}},\\, 0.0,\\, 1.0\\right) \\cdot \\text{{active}}_{{p,w}} + s^{{\\text{{bench}}}}_w \\ge 12.0, \\quad s^{{\\text{{bench}}}}_w \\ge 0$$
   Objective penalty: $-1.5 \\cdot s^{{\\text{{bench}}}}_w$. Ensures soft bench cover without binary discontinuities.
4. **Defensive Stack Limiter**:
   $$\\forall c \\in \\text{{Clubs}}, \\quad \\sum_{{p \\in \\text{{DEF}} \\cup \\text{{GKP}}, \\text{{club}}(p)=c}} x_{{p,w}} - s^{{\\text{{stack}}}}_{{c,w}} \\le 2, \\quad s^{{\\text{{stack}}}}_{{c,w}} \\ge 0$$
   Objective penalty: $-1.2 \\cdot s^{{\\text{{stack}}}}_{{c,w}}$. Prevents triple-defense correlation wipeouts on single match outcomes.
5. **Goalkeeper Transfer Friction**:
   $$-{gk_friction:.1f} \\cdot s(H)\\text{{ pt objective penalty on non-Wildcard/non-Free-Hit GKP transfer-in}}.$$

#### Emergency Free Transfer Value (ADR 0065, amended #231)
Strategic marginal FT values for post-transfer carried bank states 2-5 (`fts[w + 1]`): unscaled `ft_value_list = {{{ft_schedule}}}` across $1 \\le H \\le 10$ with `spare_ft_hold_weight = {DEFAULT_STRATEGIC_SPARE_FT_HOLD_WEIGHT:g}` (waived on Wildcard/Free Hit weeks and 5-FT cap-overflow transitions) and `ft_use_penalty = {DEFAULT_STRATEGIC_FT_USE_PENALTY:g}`. Weekly starter/bench/defensive slack penalties remain unscaled. `unconstrained` and `no_hit` arms clear this schedule.

---

### 3. The Historical Qualification & Promotion Gate (ADR 0066, ADR 0074 & ADR 0064)

A Candidate or frozen Complementary Bundle (`K <= 4`) must pass historical qualification across Development ({dev_season}, seeded with {dev_seed}) and Historical Filter Confirmation ({filter_season}, warm-seeded with {filter_seed}) seasons, followed by registered `GW15`/`GW30`/`GW38` confirmation on quarantined `{val_season}`:

```python
# backtesting/promotion.py supporting screen constants
BOOTSTRAP_DRAWS = {BOOTSTRAP_DRAWS:_}
BOOTSTRAP_BLOCK_GWS = {BOOTSTRAP_BLOCK_GWS}  # Non-wrapping Moving Block Bootstrap (L={BOOTSTRAP_BLOCK_GWS})
BOOTSTRAP_MIN_P = {BOOTSTRAP_MIN_P}  # Dev season threshold
CONFIRMATION_BOOTSTRAP_MIN_P = {CONFIRMATION_BOOTSTRAP_MIN_P}  # Warm-seeded confirmation threshold
POOLED_BOOTSTRAP_MIN_P = {POOLED_BOOTSTRAP_MIN_P}  # Pooled 2-season stratified threshold
CHURN_GUARDRAIL_TOL = {CHURN_GUARDRAIL_TOL}  # Max excess squad churn players/GW
```

#### Requirement 1: Historical `1-GW` Paired Decision Value & Active Rolling Net Points Primary (ADR 0074 / ADR 0066)
- **Historical Qualification (`S-1` / `S-2`, ADR 0074):** `1-GW` Common-State Paired Decision Value from Champion's verified causal `pre_state` bank under the `[35m, 65m]` Capped xMins Risk Ramp (`blend50` primary + `Realized >= 0.0` co-check; `S-1` MPES `>= +10.0` pts, `>= 6` nonzero GWs, one-sided `p_sup <= 0.10`; positive sub-MPES `0 < blend50 < +10` levers eligible for `K <= 4` Complementary Bundling with `S-1`-only LOO strictly positive check; `<= 1` frozen candidate/bundle per family on untuned `S-2` `blend50 > 0.0` & `realized >= 0.0`).
- **Historical Guardrails (`ADR 0074`):** `K=3` Multi-Calendar Rolling Guardrail on both `S-1` and `S-2` (`t_season < -1.50` / `-2.5 SE` `cold_start` / `-2.0 SE` `early_mid`/`late`) and `10` Hard Core (`PASS` required; `INCONCLUSIVE` blocks without `dead` lock) + `5` Micro-Event Tail (`FAIL`-only block) Projection Guards.
- **Active Season `S` Confirmation (`ADR 0066` / `ADR 0070`):** Actual cumulative Realized Net FPL Points under independent rolling 6-Gameweek Strategic transfer plan replay (`backtesting/rolling_replay.py`, 15-player £100.0m squad from neutral GW1 ownership anchor).

#### Supporting Diagnostic Screen: £100.0m 15-Player Squad + Legal Formation XI Regret (`select_squad_and_formation_xi`)
Fast single-gameweek diagnostic screen using `select_squad_and_formation_xi`, solved via HiGHS/scipy MILP enforcing:
- $\\le 3$ players per club across a legal 15-player squad (`2 GKP, 5 DEF, 5 MID, 3 FWD`).
- Full 15-player squad budget cap: $B_{{\\text{{squad}}}} \\le £100.0\\text{{m}}$ ($1000.0$ in FPL 0.1m units), partitioned into 11 legal starters ($1.0\\times$ weight) and 4 ordered bench players ($0.10\\times$ weight) scored with official FPL automatic bench substitutions (`resolve_autosubs`).
- Deterministic tie-breaking: `[pred DESC, cost ASC, id ASC]`.
- Combined Primary Delta: $\\bar{{\\Delta}} = \\overline{{\\text{{Regret}}}}_{{\\text{{champ}}}} - \\overline{{\\text{{Regret}}}}_{{\\text{{cand}}}} > 0.0$ pts/GW.

#### Supporting Historical Screens & Legacy Promotion Diagnostics (superseded for `S-1`/`S-2` qualification by ADR 0074 above)
- **Requirement 2: Squad Churn Guardrail (Issue #169):** Rolling top-15 budget-feasible squad churn prevents models from generating thrashing lineups that degrade rolling MILP transfer plans:
  $$\\text{{Churn}}_g = 15 - |\\mathcal{{S}}_g \\cap \\mathcal{{S}}_{{g-1}}|, \\quad \\overline{{\\text{{Churn}}}}_{{\\text{{cand}}}} \\le \\overline{{\\text{{Churn}}}}_{{\\text{{champ}}}} + {CHURN_GUARDRAIL_TOL:.2f} \\text{{ players/GW}}$$
- **Requirement 3: Legacy Non-Wrapping MBB & Pooled Screen (Issue #171; historical diagnostic only — ADR 0074 uses `1-GW` `p_sup <= 0.10` + active `S` `FWER <= 0.05`):** Complete blocks of length $L={BOOTSTRAP_BLOCK_GWS}$ consecutive gameweeks ($0 \\le s \\le n - L$):
  - Dev Season: $P_{{\\text{{dev}}}}(\\bar{{\\Delta}}^* > 0) \\ge {BOOTSTRAP_MIN_P:.2f}$
  - Confirmation Season (warm-seeded): $P_{{\\text{{conf}}}}(\\bar{{\\Delta}}^* > 0) \\ge {CONFIRMATION_BOOTSTRAP_MIN_P:.2f}$
  - Pooled 2-Season Stratified: $P_{{\\text{{pooled}}}}(\\bar{{\\Delta}}^* > 0) \\ge {POOLED_BOOTSTRAP_MIN_P:.2f}$
- **Requirement 4: Legacy $\\sqrt{{n_s}}$-Scaled Segment Floors (Issue #172; superseded for historical qualification by ADR 0074 `K=3` data-driven guardrail):**
  - `cold_start` ($n=4$): $\\Delta_{{\\text{{cold\\_start}}}} \\ge -{COLD_START_PARITY_TOL:.2f}$ pts/GW (max $-{COLD_START_PARITY_TOL * 4:.2f}$ cumulative pt)
  - `early_mid` ($n=15$): $\\Delta_{{\\text{{early\\_mid}}}} \\ge -{SEGMENT_REGRESSION_TOL:.2f}$ pts/GW (max $-{SEGMENT_REGRESSION_TOL * 15:.2f}$ cumulative pts)
  - `late` ($n=19$): $\\Delta_{{\\text{{late}}}} \\ge -{LATE_SEGMENT_REGRESSION_TOL:.2f}$ pts/GW (max $-{LATE_SEGMENT_REGRESSION_TOL * 19:.2f}$ cumulative pts)
  - Active in-season win: $\\max(\\Delta_{{\\text{{early\\_mid}}}}, \\Delta_{{\\text{{late}}}}) > 0.0$ pts/GW.
- **Requirement 5: Supporting Dual-Window Playable-Pool Screen (Issue #170; superseded for historical qualification by ADR 0074 10 Hard Core / 5 Micro-Event Tail Guard Tiers):**
  Evaluated across both full season (38 GWs) and active gameweeks $\\mathcal{{G}}_{{\\text{{active}}}} = \\{{g : \\max_i |\\hat{{y}}^{{\\text{{cand}}}}_{{i,g}} - \\hat{{y}}^{{\\text{{champ}}}}_{{i,g}}| > 10^{{-6}}\\}}$:
  - **Playable Pool MAE**: $\\text{{MAE}}_{{\\text{{cand}}}} \\le \\text{{MAE}}_{{\\text{{champ}}}} \\times {mae_mult:.2f}$
  - **Playable Pool Bias**: $|\\text{{Bias}}_{{\\text{{cand}}}}| \\le |\\text{{Bias}}_{{\\text{{champ}}}}| + {BIAS_ABS_TOL:.2f}$
  - **Captaincy Regret**: $\\text{{CapRegret}}_{{\\text{{cand}}}} \\le \\text{{CapRegret}}_{{\\text{{champ}}}} + {CAPTAIN_REGRET_ABS_TOL:.2f}$ pts/GW
  - **Minutes MAE**: $\\text{{xMinsMAE}}_{{\\text{{cand}}}} \\le \\text{{xMinsMAE}}_{{\\text{{champ}}}} \\times {mae_mult:.2f}$
  - **Spearman Correlation**: $\\rho_{{\\text{{cand}}}} \\ge \\rho_{{\\text{{champ}}}} - {SPEARMAN_ABS_TOL:.3f}$

---

### 4. Verified Dead-Lever Archetypes (from {total_trials} Historical Trials)

| Archetype ID | Tested Hypotheses | Empirical Fate | Mathematical Cause of Failure |
|---|---|---|---|
| **ARCH-01** | Club 11-Man Mass Conservation ($\\sum p_{{\\text{{start}}}} = 11.0$) | Dev $\\Delta = -3.14 \\dots -4.13$, 0/3 segs. | Pep/Arteta squads rotate ~12.5 starting mass across competitions; forcing 11.0 starves elite assets while inflating unplayable bench fodder. |
| **ARCH-02** | In-Season Unregularized Ridge / Direct G/A Refits | Dev $\\Delta = -0.13 \\dots -1.41$, bias up. | Small-sample cameo hauls cause regression weights to fluctuate wildly; explodes out-of-sample prediction error. |
| **ARCH-03** | Relaxing Defender xG Shrinkage ($K < 2400$) & Club Prior Stacking | Dev $\\Delta = -0.81 \\dots -0.84$, 0/3 segs, $P \\le 0.005$. | Defender attacking split-half reliability is $r \\approx 0.15$; club priors on relaxed $K$ amplify small-sample noise. |
| **ARCH-04** | Bonus Pool Saturation ($B_{{\\max}} \\in [1.2, 1.5]$) | Dev $\\Delta = -0.16 \\dots -0.38$, boot $P \\le 0.37$. | Cap compresses expected return of talisman forwards (Haaland/Salah), distorting captaincy allocation. |
| **ARCH-05** | Raw / Unshrunk Opponent Matchup Multipliers | Dev $\\Delta = -0.68$, Easy bias $+0.75$. | Jensen's inequality and over-dispersion cause multiplicative swings to drastically over-project returns in green fixtures. |
| **ARCH-06** | Static Schedule Congestion Logit Shifts (-0.20 logit) | Dev $+0.063$, Confirmation $-0.105$. | Flat shifts misclassify nailed stamina outliers (Bruno Fernandes, Saliba) who play 90 mins every 3 days without decay. |
| **ARCH-07** | Latent-Role HMM Participation Modeling | Dev $\\Delta = -0.90 \\dots -3.70$, 0/3 segs. | Discrete role transition matrices are noisy in 38-game samples; severe degradation of minutes MAE guardrails. |
| **ARCH-08** | Step-Function Early ML Activation (GW8–12) | Confirm $\\Delta = -2.28$, $P_{{\\text{{pooled}}}} = 0.000$. | Early ML without sufficient panel samples distorts captaincy allocation and causes catastrophic early-mid collapse. |
| **ARCH-09** | Transfer Churn / Price Velocity as DNP Hazard | Dev $\\Delta = -0.20 \\dots -1.34$. | Casual manager selling activity reflects lagged sentiment and fixture swings, not manager benching hazard. |
| **ARCH-10** | Teammate Absence Share Redistribution | Dev $\\Delta = -0.72 \\dots -2.28$. | Sidelined talisman volume is absorbed by tactical shape changes and lower team quality, not linearly captured by teammates. |
| **ARCH-11** | Minutes-State & Venue Card Hazards | Dev $\\Delta = -0.20 \\dots -0.87$, 0/3 segs, $P \\le 0.024$. | Sub-vs-start and venue booking multipliers degrade discrimination without improving lineup selection. |
| **ARCH-12** | Defcon Over-Dispersion Mixtures & Beta-Binomial | Dev $\\Delta = -0.13 \\dots -1.22$, 0/3 segs. | Parametric mixture fitting on sparse defensive event counts introduces high estimation variance. |
| **ARCH-13** | Natural Rate Slope / Untrimmed Low-xG Calibration | Dev PASS $+0.355$, Conf FAIL $-0.449$. | Rate adjustments on elite assets fail to replicate out-of-sample across different seasonal scoring baselines. |

---

### 5. High-Priority Exploration Vectors (Grounded in Technical Feasibility)

Candidates are strongly encouraged to explore mechanisms within these unreserved design spaces:
1. **Budget Enabler Pricing Efficiency under £100m Squad Cap ($M_{{\\text{{events}}}} / M_{{\\text{{mins}}}}$)**:
   - Under the 15-player £100.0m squad rolling replay, identifying stable £4.5m–£5.5m outfield starters with high underlying event generation enables funding premium captaincy assets. Modeling decoupled price-band shrinkage and role persistence using `now_cost`, `per90_xg`, `per90_xa`, and `p_start`.
2. **Opta Event Finishing Volatility & Venue Gradients ($M_{{\\text{{events}}}}$)**:
   - Attackers exhibit distinct home/away finishing efficiency and xG conversion rates. Modeling venue-conditioned Empirical Bayes finishing offsets using `expected_goals`, `expected_assists`, `goals_scored`, `assists`, and `is_home` without raw FDR multipliers.
3. **Defcon Action Demand & Opponent Strength Gradients ($M_{{\\text{{events}}}}$)**:
   - Defensive action volume (tackles won + CBI) increases when defending against high-possession/high-attack clubs. Modeling Defcon threshold probabilities conditioned on `opponent_attack_strength` and `team_defence_strength` using observed `defensive_contribution`.
4. **Goalkeeper Save Volume Floor conditioned on Opponent Attack/Defence Gradients ($M_{{\\text{{events}}}}$)**:
   - Mid-table goalkeepers facing high-threat attacks generate high save volume despite conceding goals. Modeling save expectation conditioned on opponent strength ratio `opponent_attack_strength / team_defence_strength` using `per90_saves` and historical `saves`.
5. **Position-Conditioned Micro-Cycle Minutes Hazard ($M_{{\\text{{mins}}}}$)**:
   - High-sprint outfielders (wingers, fullbacks) face non-linear substitution risks and rotation across 3-day fixture turnarounds. Modeling position-specific participation hazards using `kickoff_time`, `starts`, `minutes`, `n_starts_historical`, and `chance_of_playing` without external fitness telemetry.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate point-in-time candidate ideation prompt.")
    parser.add_argument(
        "--focus",
        choices=["general", "minutes", "events", "assists", "goalkeepers", "budget-enablers", "fixtures"],
        default="general",
        help="Subsystem focus area for targeted ideation.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help="Output path for prompt brief markdown.",
    )
    parser.add_argument(
        "--artifact-out",
        type=Path,
        default=None,
        help="Optional path to dual-write prompt as UI artifact.",
    )
    args = parser.parse_args()

    content = build_prompt_markdown(args.focus)
    targets = [p for p in dict.fromkeys([args.out, args.artifact_out]) if p is not None]
    for target in targets:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    print(f"Candidate ideation prompt generated at: {args.out} (focus: {args.focus})")
    if args.artifact_out:
        print(f"UI Artifact prompt written to: {args.artifact_out}")


if __name__ == "__main__":
    main()
