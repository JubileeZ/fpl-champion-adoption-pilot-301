# Active Task: Wayfinder Map #297 — Champion Adoption 10/10 Rollout & First Finalist Freeze

- **Status:** In Progress (`[T1]`, `[G1]`, `[T2]` done & merged/ready; next frontier `[T3]` -> `[T4]`)
- **Objective:** Complete positive isolated pilot (`[T3]`, Gate 9 -> `9/10`), promote qualified finalist `bundle_292_minutes_goals` into `models/`, seal `M=1` slate (`2026-27`), and reach `10/10` read-only `production-preflight` for manual operator sign-off (`[T4]`).
- **Acceptance:** `docs/testing/champion-adoption-pilot-attestation.json` committed + `commands.inventory_pilot_fixture` `gate9_pilot_readiness_passed=true` (`[T3]`); `bundle_292_minutes_goals` sealed as `Provisional Active` in `config/model_selection.json` + `production-preflight` `10/10` pass + `bash tests/verify.sh` pass (`[T4]`).
- **Issue/Ticket:** [Wayfinder Map #297](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/297) · [Ticket #301 (`[T3]`)](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/301) · [Ticket #302 (`[T4]`)](https://github.com/JubileeZ/fpl-jubilee-ascent/issues/302)

## Work Packet (SFDBN)

- **Status:** `[T1]` (`#298`), `[G1]` (`#300`), `[T2]` (`#299`) closed. `bundle_292_minutes_goals` promoted to `historically_qualified` (`S-1`: `+17.590` blend50, `K=3` `+42`; `S-2`: Path 2 `-9.425` blend50 `t=-0.5054`, `-10.0` realized `t=-0.4133`, `points_mse -0.01717` `95% CI < 0`, `14/14` guards PASS, `K=3` `+73/+63/-6` mean `+43.333` `t=+0.7188`, `3/3` segments PASS, podium `-1.3205`).
- **Files:**
  - Accepted ADRs: `docs/adr/0076-s2-two-path-non-inferiority-and-forecast-fidelity-gate.md` (`89da8f55`), `docs/adr/0077-champion-adoption-gate9-pilot-attestation.md` (`7cdf9391`)
  - Qualification & ledger: `backtesting/historical_qualification.py`, `docs/research/non-minutes-legacy-retest/evidence/issue-299/`, `docs/research/candidate-ledger/candidate_ledger.csv` (`dc0ff14e`)
  - Pilot & preflight gating: `commands/inventory_pilot_fixture.py`, `commands/manage_champion_adoption.py`
  - First finalist prototype: `docs/research/non-minutes-legacy-retest/evidence/issue-292/bundle_292_minutes_goals/prototypes.py` (`source_sha256=377a1cd096bd3f17b723d4b2c3f175d9d93b38cc644c3c4c409b4a1976747c69`)
- **Decisions:**
  - `ADR 0076`: Two-path Layer 1 `S-2` qualification (Path 1 strictly positive OR Path 2 `t >= -1.50` on `blend50`/`realized` + `S-2` `points_mse` 95% `ci_upper < 0.0` + mandatory `S-2` `K=3`), podium formula `0.3*S1 + 0.7*S2` unchanged.
  - `ADR 0077`: Gate 9 passes via Path B (hydrated verified non-live prefixes `2025-26 GW1..7` / `2024-25 GW1` + certified protocol `243962e549d2516b2008d96f874a569e0b208cea28b2c72912d5e4889b8cfb6a` + committed `docs/testing/champion-adoption-pilot-attestation.json`); production `empirical_admission=True` stays fail-closed.
- **Blocked:** Production preflight at `8/10`: Gate 9 (`admissible_historical_passing_fixture`) awaits `[T3]`; Gate 10 (`sealed_slate_and_operator_signoff`) awaits `[T4]` + manual operator sign-off.
- **Next:**
  1. Load Wayfinder context: `gh issue view 297 && gh issue view 301 --comments && gh issue view 302 --comments`.
  2. Execute `[T3]` (`#301`) in isolated throwaway `$0` public parity repo -> commit `docs/testing/champion-adoption-pilot-attestation.json` + update `docs/testing/champion-adoption-pilot-report.md` -> verify `commands.inventory_pilot_fixture` & `9/10` preflight.
  3. Execute `[T4]` (`#302`): register `bundle_292_minutes_goals` under `models/` with exact parity test -> run `commands.produce_validation_evidence freeze` (`M=1`, `2026-27`, `600s` gap `0.0`, digest `243962e549d2516b2008d96f874a569e0b208cea28b2c72912d5e4889b8cfb6a`) -> verify `10/10` preflight (`CHAMPION_ADOPTION_LIVE_ENABLED=false`) -> present operator sign-off checklist.

## Todo
- [ ] `[T3]` (#301) Run positive isolated throwaway pilot (`GitHubIssueMailProvider` open/comment/close, `champion-adoption-approval` + App `5858656` shared reservation atomic merge on protected `main`, post-merge `StaleCheckoutError`, retire pilot repo)
- [ ] `[T3]` (#301) Commit valid `docs/testing/champion-adoption-pilot-attestation.json` (`schema_version=1`, `pilot_scope="isolated_throwaway_parity_repo"`, `production_empirical_admission_untouched=true`, `pilot_repo != "JubileeZ/fpl-jubilee-ascent"`, `receipt_sha256` 64-hex, `review_issue_number > 0`, all 4 boolean flags `true`) & close `#301`
- [ ] `[T4]` (#302) Promote `bundle_292_minutes_goals` (`hdecay_070` + `ext_38_k08_d16`, params `{"horizon_decay": 0.7, "k": 8.0, "k_def": 16.0, "correction_scale": 1.0, "correct_defenders": true}`) into `models/` with parity test vs `prototypes.py`
- [ ] `[T4]` (#302) Run `commands.produce_validation_evidence freeze` (`--season 2026-27 --development-season 2025-26 --champion def_xg_shrink_challenger --candidates bundle_292_minutes_goals --time-limit-seconds 600 --protocol-version v2.0`), verify `10/10` `production-preflight`, close `#302`, delete `.agents/work-packets/wayfinder-297-adoption-rollout.md` + `.agents/handoff-pointer`

## Blockers / Notes
- Hard invariants: NEVER edit `2026-27` outcomes (`load_season_lifecycle().assert_access`); NEVER touch 5 `EVALUATOR_REVISION_PATHS` files (`243962e549d2516b2008d96f874a569e0b208cea28b2c72912d5e4889b8cfb6a`); keep `CHAMPION_ADOPTION_LIVE_ENABLED=false` until operator manually signs off after `10/10` preflight.
- Do not stage pre-existing local data changes under `data/archive/2026-27/` unless refreshing live data intentionally.
