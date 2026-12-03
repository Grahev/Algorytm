# Algorytm — Football Fixture AI 1.0

Product spec: [docs/PRD.md](docs/PRD.md).

Ranks Premier League teams by how hard their next 30 days of fixtures are (FDR) and forecasts the
points they will take, with Monte Carlo uncertainty. Hybrid model: Elo + Poisson goal model,
blended on validation log loss.

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
export FOOTBALL_DATA_API_KEY=...   # free key from https://www.football-data.org/client/register
```

Without the key the app still runs, but upcoming fixtures come from football-data.co.uk's
`fixtures.csv`, which lists only about one week ahead — the 30-day window will be incomplete and
cup games (for fatigue) are missing. The dashboard shows a warning when this happens.

## Run

```bash
.venv/bin/python main.py update     # fetch history + fixtures → data/processed/matches.csv
.venv/bin/python main.py train      # evaluate models, choose default, save artifacts/model_bundle.joblib
.venv/bin/python main.py predict    # 30-day predictions, FDR ranking, simulations → artifacts/
.venv/bin/python main.py backtest   # rolling 30-day backtest on the test season
.venv/bin/streamlit run football_fixture_ai/app/dashboard.py
.venv/bin/python -m pytest
```

Daily automation (training stays a separate, manual step, as the PRD requires):

```cron
0 6 * * * cd /path/to/algorytm && FOOTBALL_DATA_API_KEY=... .venv/bin/python main.py daily >> logs/daily.log 2>&1
```

## Current results (data up to 2026-12-03)

Chronological split: 2020/21 Elo burn-in · 2021/22–2023/24 train · 2024/25 validation · 2025/26 test.

| Model (log loss, lower is better) | Validation | Test |
|---|---|---|
| Baseline (league outcome frequencies) | 1.083 | 1.086 |
| Elo | 0.991 | 1.032 |
| Poisson GLM | 0.985 | 1.033 |
| Gradient boosting (Poisson loss) | 0.990 | 1.061 |
| **Hybrid (α_Elo = 0.30, + Poisson)** | **0.984** | **1.029** |

The hybrid model is the default because it wins on validation and holds up on the untouched test set
(PRD §22). The gradient-boosting model loses to the plain Poisson GLM, so the hybrid blends Elo with
the GLM. Calibration was tested with 5-fold CV on validation; it did not help, so it is off.

30-day backtest on 2025/26 (37 weekly as-of dates; results after each date hidden):
expected-points MAE **2.16** vs 2.47 for the league-average baseline, bias +0.06 pts,
FDR vs. actual points-per-game correlation −0.45.

## How it maps to the PRD

| PRD | Where |
|---|---|
| §6 data sources, adapters, quality rules | `data_pipeline/sources.py`, `validation.py`, `team_names.py` |
| §8 features (form, EWM half-life 21d, fatigue, home) | `features/` — every feature is joined strictly before kickoff |
| §9 Elo | `models/elo_model.py` (K=20, home +60, margin multiplier, season regression, promoted −75) |
| §10 ML | `models/goal_model.py`, `models/result_model.py` |
| §11 hybrid | `models/hybrid_model.py`, selection in `models/training.py` |
| §12–14 EP, Match Difficulty, FDR, Peak 7 | `engines/expected_points.py`, `engines/fixture_difficulty.py` |
| §15 Monte Carlo (20 000 sims) | `engines/monte_carlo.py` |
| §16 Schedule Pressure (experimental) | `rankings.csv` column `schedule_pressure` |
| §17 dashboard | `app/dashboard.py` |
| §22 validation and backtest | `models/training.py`, `evaluation/` |

## Deviations from the PRD

- **No xG.** Understat has no official API and its terms don't clearly allow automated use, so
  xG is not fetched. Shots on target stand in for it, and predictions are labelled
  `medium` quality. The xG columns and features are already wired in for when a licensed source is added.
- **Storage is CSV/JSON files**, not PostgreSQL. `data_pipeline/store.py` is the single swap point.
- **Gradient boosting uses scikit-learn's `HistGradientBoostingRegressor`** (Poisson loss) instead of
  CatBoost/XGBoost: same model family, one dependency fewer. It currently loses to the GLM anyway.
- **Cup games**: only the Champions League (football-data.org free tier). The FA Cup and League Cup need a paid plan.
- **No FastAPI layer yet.** The PRD marks the API as MVP-or-later. Outputs are in `artifacts/*.csv|json`,
  and each output carries a model version and a calculation time.
- Layout: modules live in the `football_fixture_ai/` package. The PRD's `fetch_fixtures.py` /
  `fetch_results.py` / `fetch_statistics.py` are merged into one adapter module.

## Known limitations

- Monte Carlo treats matches as independent given their probabilities (PRD §15).
- Independent-Poisson score model underestimates draws slightly. A Dixon–Coles correction is a natural next step.
- Weights still at their PRD start values and not yet tuned: FDR 65/35 and Elo K / home advantage.
