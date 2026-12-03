# PRD — Football Fixture AI 1.0 (MVP)

| | |
|---|---|
| Version | 1.0 MVP |
| Status | MVP built; pending a data-provider key for the full 30-day window |
| Date | 2026-12-03 |
| Product type | Analytics pipeline + dashboard |
| League | Premier League (configurable, one league) |
| Horizon | Rolling next 30 days |
| Model | Hybrid: Elo + Poisson goal model (selected on validation) |
| Outputs | Fixture difficulty ranking (FDR), expected points, 1X2 probabilities, Monte Carlo points range |

Derived from the original Polish PRD ("PRD — Football Fixture AI 1.0"). This document fixes the MVP
scope, records the decisions taken during the build and lists what is still open.

---

## 1. Problem

A team's league position is a poor measure of how hard its upcoming fixtures are. It ignores current
strength, quality of play, home advantage, form and fixture congestion. Users need a comparable,
explainable measure of schedule difficulty plus an honest forecast of points — with uncertainty,
not a single number.

## 2. Goals

1. Show which teams have the hardest and easiest league fixtures in the next 30 days.
2. Estimate expected points per team for that period.
3. Show uncertainty (P10–P90 range, probability of reaching a points threshold).
4. Explain each match: 1X2 probabilities, expected goals, difficulty, rest, data quality.
5. Prove model quality with a repeatable, leakage-free validation against simple benchmarks.

**Product principle:** FDR describes how hard the schedule is; Expected Points describes how many
points a team is likely to take. They are related but distinct, and both are always shown with
their components.

## 3. Users and use cases

**Primary user:** someone analysing club form and fixtures who wants a fast comparison of upcoming
schedules and predicted results.

| # | Use case | MVP |
|---|---|---|
| U1 | Open the dashboard and see the league FDR ranking for the next 30 days | ✅ |
| U2 | Compare FDR and expected points across teams (sortable table + scatter) | ✅ |
| U3 | Open a team and inspect each match in the window | ✅ |
| U4 | Inspect one match: 1X2, expected goals, EP and difficulty for both sides | ✅ |
| U5 | See the likely points range and the risk of a weak spell (Monte Carlo) | ✅ |
| U6 | Operator checks data freshness, model version and pipeline status | ✅ |

## 4. Scope

### In the MVP
- One configurable league (default Premier League), rolling 30-day window.
- Automatic fetch of fixtures and results; raw responses kept with source and fetch timestamp.
- Historical data from 2020/21 for features and training.
- Elo ratings, form (rolling and time-decayed), rest and congestion features, home flag.
- Goal models (Poisson GLM, gradient boosting with Poisson loss) and a W/D/L logistic benchmark.
- Hybrid blend of Elo and the goal model, weights tuned on validation.
- Match Difficulty, FDR (AVG + Peak 7), Expected Points, 20 000-run Monte Carlo.
- Streamlit dashboard: ranking, team, match, model-quality views; data-status sidebar.
- Chronological validation, untouched test season, rolling 30-day backtest.
- CLI with a `daily` job suitable for cron; error logging and data warnings.

### Out of scope (MVP)
- Betting odds prediction or betting advice.
- Multiple leagues at once; all-competitions ranking.
- Injury prediction, line-up or real-time tactical modelling.
- Native mobile apps, user accounts, payments.
- Public REST API (planned for the next iteration, see §12).

### Cup competitions
Cup games affect rest and congestion features only. They do not count towards league FDR or league
expected points. Controlled by `include_cups_in_fatigue` in `config.py`.

## 5. Definitions

| Term | Definition |
|---|---|
| EP (Expected Points) | `3·P(win) + P(draw)` for one match, range 0–3 |
| Match Difficulty | `100·(1 − EP/3)`, range 0–100, from the given team's perspective |
| AVG | Mean difficulty of the team's league matches in the window |
| Peak 7 | Highest mean difficulty over any 7-calendar-day window (date-based, not "next 7 records") |
| FDR 30d | `0.65·AVG + 0.35·Peak 7` (start weights) |
| Expected Points 30d | Sum of EP over the window |
| Elo | Dynamic team-strength rating, stored as "before match" |
| Schedule Pressure | `FDR · (1 − TeamStrength/100)`, TeamStrength = Elo min–max scaled to 0–100. **Experimental.** |

Difficulty bands: 0–20 very easy · 20–40 easy · 40–60 medium · 60–80 hard · 80–100 very hard.

A team with no league matches in the window gets FDR = **null** ("no matches"), never 0.

## 6. Data

### Sources (adapter pattern — business logic never calls a provider directly)

| Source | Used for | Access | Status |
|---|---|---|---|
| football-data.co.uk | Historical results, shots, shots on target; near-term fixtures | Free CSV, no key | ✅ in use |
| football-data.org v4 | Full 30-day fixtures, statuses, Champions League games | Free API key (`FOOTBALL_DATA_API_KEY`) | ✅ built, **key needed** |
| Understat (xG) | xG / xGA | No official API, unclear terms | ❌ not used |
| ClubElo | External Elo | — | ❌ not needed (own Elo) |

Without the API key the fixture list comes from the CSV feed, which covers about one week ahead. The
pipeline still runs but the window is incomplete, and a warning is shown in the dashboard.

### Data quality rules
- Every record carries `source` and `fetched_at`; raw responses are stored unmodified in `data/raw/`.
- Team names are mapped to one canonical name. Unknown names are reported, never guessed.
- Validation flags duplicates, same-team fixtures, finished matches without a score, "finished"
  matches in the future, stale unplayed past matches, and missing xG.
- Merging prefers a finished record, then the most complete, then the freshest.
- League match IDs are `season + home + away`, so a rescheduled match keeps its ID.
- No xG → shots on target are used as a proxy and predictions are labelled `medium` quality;
  a team with no recent league history is labelled `low`.

## 7. Model

### 7.1 Features (all computed strictly before kickoff)
Per team: points/goals/shots-on-target averages over 5 and 10 matches, exponentially weighted form
(half-life 21 days), goal difference, home-only and away-only form, rest days, matches in the last
7 and 14 days, fatigue `max(0, 5 − rest)`. Per match: Elo before the match and differences.

Leakage guard: form states are recorded after each finished match and attached to later matches
with a strictly-earlier as-of join. A unit test changes one result and checks that only later
matches' features change.

### 7.2 Elo
`E_A = 1 / (1 + 10^((R_B − R_A)/400))`, `R_new = R_old + K·M·(S − E)`

| Parameter | Value |
|---|---|
| Initial rating | 1500 |
| K | 20 |
| Home advantage | +60 |
| Margin multiplier M | 1 (≤1 goal), 1.5 (2), (11+gd)/8 (≥3) |
| Season regression to mean | 25% |
| Promoted club start | league mean − 75 |

Elo 1X2 probabilities come from a multinomial logistic regression on the Elo difference (this also
calibrates them before blending).

### 7.3 Goal models
Each match becomes two rows (home and away perspective); one model predicts each side's expected
goals. 1X2 probabilities come from an independent-Poisson score matrix (0–10 goals).
- **Poisson GLM** — benchmark.
- **Gradient boosting (Poisson loss)** — scikit-learn `HistGradientBoostingRegressor`.
The better of the two on validation becomes the "ML" component.

### 7.4 Hybrid
`P_hybrid = α·P_Elo + (1 − α)·P_ML`, normalised to sum to 1. α is grid-searched (step 0.05) on
validation log loss; start value 0.35. Hybrid is the default **only if** it beats both components on
validation. Calibration (vector scaling) is applied only if 5-fold CV on validation shows it helps.

### 7.5 Monte Carlo
20 000 simulations per team; each match drawn W/D/L from the hybrid probabilities. Reports mean,
median, P10, P90 and P(≥ N points). Seeded in tests. **Limitation:** matches are independent given
their probabilities; parameter uncertainty is not modelled.

## 8. Validation

Chronological split: 2020/21 Elo burn-in · 2021/22–2023/24 train · 2024/25 validation · 2025/26 test.
All choices (ML model, α, calibration, default model) use validation only; test is reported, never tuned on.
The production model is then refit on every finished match.

### Results (2026-12-03)

| Model | Val log loss | Test log loss | Test Brier |
|---|---|---|---|
| Baseline (league outcome frequencies) | 1.083 | 1.086 | 0.657 |
| Elo | 0.991 | 1.032 | 0.621 |
| Poisson GLM | 0.985 | 1.033 | 0.620 |
| Gradient boosting | 0.990 | 1.061 | 0.641 |
| Logistic W/D/L | 1.025 | 1.068 | 0.639 |
| **Hybrid (α_Elo = 0.30, Elo + Poisson GLM)** | **0.984** | **1.029** | **0.618** |

Decisions: ML component = Poisson GLM; α = 0.30; calibration off (did not help); default = hybrid.

### 30-day schedule backtest (2025/26)
For 37 weekly as-of dates, every result after the date is hidden, features and Elo are rebuilt, and
the next 30 days are predicted; the prediction is compared with points actually won.

| Metric | Value |
|---|---|
| Team-windows | 740 |
| Expected-points MAE | **2.16** (league-average baseline 2.47) |
| Expected-points RMSE | 2.64 |
| Mean bias | +0.06 pts |
| Correlation FDR ↔ actual points per game | −0.45 |

## 9. Dashboard (Streamlit)

- **League ranking:** rank, team, FDR 30d, AVG, Peak 7, matches, expected points, EP/match,
  P10–P90, all-competition matches; sort by FDR (default, hardest first), expected points or matches;
  FDR vs expected points scatter.
- **Team:** FDR, expected points, match count, P10–P90, Elo; match list with date, opponent, H/A,
  W/D/L, expected goals, EP, difficulty, band, rest days, data quality; points distribution chart and
  threshold probabilities.
- **Match:** 1X2 bars, both sides' expected goals, EP, difficulty, Elo, rest, form; Elo vs ML
  components; data quality and model version.
- **Model quality:** validation/test metrics, chosen α and split, backtest summary.
- **Sidebar:** pipeline status, fixture/result fetch times, training time, model version, window,
  data warnings. Every page states that numbers are predictions, not results.

## 10. Operations

| Command | Does |
|---|---|
| `main.py update` | Fetch history + fixtures, validate, store |
| `main.py train` | Evaluate candidates, choose default, save versioned bundle (manual) |
| `main.py predict` | Predictions, ranking, simulations → `artifacts/` |
| `main.py backtest` | Rolling 30-day backtest |
| `main.py daily` | update + predict, records pipeline status (cron, once a day) |

Training and inference are separate. Every output row carries `model_version`
(`<timestamp>-<model>-<data hash>`) and `calculated_at`. API keys come from environment variables.

## 11. Acceptance criteria

| # | Criterion | Status |
|---|---|---|
| 1 | One configurable league | ✅ |
| 2 | Fetch fixtures and results from a chosen source | ✅ (full window needs API key) |
| 3 | Historical features without future information | ✅ tested |
| 4 | Elo computed and updated | ✅ |
| 5 | 1X2 probabilities for upcoming matches | ✅ |
| 6 | Probabilities non-negative and sum to 1 | ✅ tested |
| 7 | Elo and ML blended into a hybrid | ✅ |
| 8 | EP and Match Difficulty for both teams | ✅ |
| 9 | FDR ranking for the next 30 days | ✅ |
| 10 | Monte Carlo with percentiles | ✅ |
| 11 | Dashboard: ranking, team, match | ✅ |
| 12 | Data freshness and model version visible | ✅ |
| 13 | Backtest compares Elo, ML and hybrid | ✅ |
| 14 | Unit tests for formulas, edge cases, missing data | ✅ 40 tests |

## 12. Deviations from the original PRD

| Original | MVP | Why |
|---|---|---|
| xG/xGA features | Shots-on-target proxy, quality flag | No licensed xG source |
| PostgreSQL + SQLAlchemy | CSV/JSON files (`data_pipeline/store.py`) | Simpler for one user; one swap point |
| CatBoost / XGBoost | scikit-learn gradient boosting | Same model family, fewer dependencies; lost to GLM anyway |
| FastAPI endpoints | Not built; outputs in `artifacts/` | PRD allowed "MVP or next iteration" |
| All cup competitions | Champions League only | Free API tier |

## 13. Risks

| Risk | Mitigation |
|---|---|
| No / poor xG | Shots proxy, quality label; xG columns wired for a future source |
| API limits and licences | Adapter layer; terms checked per provider; CSV fallback |
| Small sample (~380 matches/season) | Regularised GLM wins; complex model only if validation says so |
| Data leakage | As-of joins, masked backtest, leakage unit test |
| Overfitting | Chronological split, untouched test season |
| Postponed matches | Status tracked; window recomputed daily |
| Draw underestimation by independent Poisson | Next step: Dixon–Coles correction |
| Team-name drift across providers | Canonical map; unknown names surface as warnings |

## 14. Open decisions and next steps

1. **Get a football-data.org key** (blocker for a full 30-day window and Champions League fatigue).
2. Tune FDR weights (65/35) and Elo K / home advantage on validation; they are still start values.
3. Add a licensed xG source and re-evaluate the gradient-boosting model with it.
4. Dixon–Coles draw correction; simulate exact scores for goal-difference outputs.
5. FastAPI layer (`/rankings/fixture-difficulty`, `/teams/{id}/schedule`, `/matches/{id}/prediction`, `/metadata`).
6. PostgreSQL storage once multiple users or leagues are needed.
7. Validate Schedule Pressure historically before showing it as more than experimental.
8. Separate all-competitions ranking.
