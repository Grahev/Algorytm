"""Streamlit dashboard (PRD §17). Run: streamlit run football_fixture_ai/app/dashboard.py

Reads only the artifacts written by `python main.py predict`; it never computes predictions itself.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from football_fixture_ai.config import ARTIFACTS_DIR, CONFIG  # noqa: E402

st.set_page_config(page_title="Football Fixture AI", layout="wide")


@st.cache_data(ttl=300)
def load():
    def csv(name, dates=()):
        p = ARTIFACTS_DIR / name
        return pd.read_csv(p, parse_dates=list(dates)) if p.exists() else pd.DataFrame()

    def js(name):
        p = ARTIFACTS_DIR / name
        return json.loads(p.read_text()) if p.exists() else {}

    return (csv("rankings.csv"), csv("team_matches.csv", ["kickoff_at"]), csv("predictions.csv", ["kickoff_at"]),
            js("simulations.json"), js("metadata.json"), js("training_report.json"), js("backtest_report.json"))


rankings, team_matches, predictions, sims, meta, train_rep, bt = load()

st.title(f"Football Fixture AI — {CONFIG.league_name}")
st.caption("All numbers below are **predictions** (expected values and probabilities), not results.")

# ---- data freshness (PRD §17.4)
with st.sidebar:
    st.header("Data status")
    st.write(f"**Pipeline:** {meta.get('pipeline_status', 'n/a')}")
    st.write(f"**Fixtures fetched:** {meta.get('last_fixture_fetch', 'n/a')[:16]}")
    st.write(f"**Results updated:** {meta.get('last_results_update', 'n/a')[:16]}")
    st.write(f"**Fixture source:** {meta.get('fixture_source', 'n/a')}")
    st.write(f"**Models trained:** {meta.get('last_training', 'n/a')[:16]}")
    st.write(f"**Model version:** `{meta.get('model_version', 'n/a')}`")
    st.write(f"**Window:** {meta.get('period_start', '')[:10]} → {meta.get('period_end', '')[:10]}")
    for w in meta.get("data_warnings", []):
        st.warning(w)

if rankings.empty:
    st.error("No outputs yet. Run `python main.py update && python main.py train && python main.py predict`.")
    st.stop()

tab_rank, tab_team, tab_match, tab_model = st.tabs(["League ranking", "Team", "Match", "Model quality"])

# ---- 17.1 ranking
with tab_rank:
    sort_by = st.radio("Sort by", ["FDR", "Expected Points", "Matches"], horizontal=True)
    col = {"FDR": "fdr", "Expected Points": "expected_points", "Matches": "match_count"}[sort_by]
    view = rankings.sort_values(col, ascending=(col == "expected_points"), na_position="last")
    table = pd.DataFrame({
        "Rank": view["rank"].astype("Int64"), "Team": view["team"], "FDR 30d": view["fdr"],
        "AVG": view["avg_difficulty"], "Peak 7": view["peak_7_difficulty"], "Matches": view["match_count"],
        "Expected Points": view["expected_points"], "EP / match": view["ep_per_match"],
        "P10–P90": [f"{a:.0f}–{b:.0f}" if pd.notna(a) else "no matches" for a, b in zip(view["sim_p10"], view["sim_p90"])],
        "All comps": view["all_comp_matches"],
    })
    st.dataframe(table.round(2), hide_index=True, width="stretch",
                 column_config={"FDR 30d": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f")})
    has = rankings.dropna(subset=["fdr"])
    if not has.empty:
        fig = px.scatter(has, x="fdr", y="expected_points", text="team", size="match_count",
                         labels={"fdr": "FDR 30d (harder →)", "expected_points": "Expected points"})
        fig.update_traces(textposition="top center")
        st.plotly_chart(fig, width="stretch")
    st.caption("FDR = 0.65·AVG + 0.35·Peak 7 (start weights). Teams without league matches in the window show no FDR.")

# ---- 17.2 team
with tab_team:
    team = st.selectbox("Team", rankings["team"].tolist())
    r = rankings[rankings["team"] == team].iloc[0]
    c = st.columns(5)
    c[0].metric("FDR 30d", "—" if pd.isna(r["fdr"]) else f"{r['fdr']:.1f}")
    c[1].metric("Expected points", "—" if pd.isna(r["expected_points"]) else f"{r['expected_points']:.2f}")
    c[2].metric("League matches", int(r["match_count"]))
    c[3].metric("P10–P90", "—" if pd.isna(r["sim_p10"]) else f"{r['sim_p10']:.0f}–{r['sim_p90']:.0f}")
    c[4].metric("Elo", f"{r['elo']:.0f}" if pd.notna(r["elo"]) else "—")

    g = team_matches[team_matches["team"] == team]
    if g.empty:
        st.info("No league matches in the analysed window.")
    else:
        st.dataframe(pd.DataFrame({
            "Date": g["kickoff_at"].dt.strftime("%a %d %b %H:%M"), "Opponent": g["opponent"], "H/A": g["venue"],
            "Win": g["p_win"], "Draw": g["p_draw"], "Loss": g["p_loss"],
            "xG for": g["xg_for"], "xG against": g["xg_against"], "EP": g["ep"],
            "Difficulty": g["difficulty"], "Band": g["band"], "Rest days": g["rest_days"],
            "Data quality": g["data_quality"],
        }).round(2), hide_index=True, width="stretch")
        dist = sims.get(team, {}).get("distribution", {})
        if dist:
            d = pd.DataFrame({"points": [int(k) for k in dist], "probability": list(dist.values())})
            st.plotly_chart(px.bar(d, x="points", y="probability", title="Monte Carlo: total points in window"),
                            width="stretch")
            summ = sims[team]["summary"]
            st.write(" · ".join(f"P(≥{k.split('_')[-1]} pts) = {v:.0%}" for k, v in summ.items() if k.startswith("p_at_least")))
    st.caption("Win/draw/loss already include home advantage and rest, so difficulty does not add them again.")

# ---- 17.3 match
with tab_match:
    if predictions.empty:
        st.info("No upcoming matches in the window.")
    else:
        labels = [f"{k:%d %b} {h} – {a}" for k, h, a in
                  zip(predictions["kickoff_at"], predictions["home_team"], predictions["away_team"])]
        i = st.selectbox("Match", range(len(labels)), format_func=lambda j: labels[j])
        m = predictions.iloc[i]
        fig = go.Figure(go.Bar(x=[m["p_home_win"], m["p_draw"], m["p_away_win"]],
                               y=[f"{m['home_team']} win", "Draw", f"{m['away_team']} win"], orientation="h",
                               text=[f"{v:.0%}" for v in (m["p_home_win"], m["p_draw"], m["p_away_win"])]))
        fig.update_layout(height=220, margin=dict(l=0, r=0, t=10, b=0), xaxis=dict(range=[0, 1], tickformat=".0%"))
        st.plotly_chart(fig, width="stretch")
        st.dataframe(pd.DataFrame({
            "": [m["home_team"], m["away_team"]],
            "Expected goals": [m["expected_home_goals"], m["expected_away_goals"]],
            "Expected points": [m["ep_home"], m["ep_away"]],
            "Match difficulty": [m["difficulty_home"], m["difficulty_away"]],
            "Elo before": [m["elo_home_pre"], m["elo_away_pre"]],
            "Rest days": [m["home_rest_days"], m["away_rest_days"]],
            "Form (EWM pts)": [m["home_points_ewm"], m["away_points_ewm"]],
        }).round(2), hide_index=True, width="stretch")
        st.write(f"Components — Elo: {m['p_elo_home']:.0%}/{m['p_elo_draw']:.0%}/{m['p_elo_away']:.0%}, "
                 f"ML: {m['p_ml_home']:.0%}/{m['p_ml_draw']:.0%}/{m['p_ml_away']:.0%}")
        st.write(f"Data quality: **{m['data_quality']}** · model `{m['model_version']}`")

# ---- model quality
with tab_model:
    if train_rep:
        st.write(f"Default model: **{train_rep['default_model']}**, Elo weight α = {train_rep['alpha_elo']} "
                 f"(start value {train_rep['alpha_start']}), calibration: {train_rep['use_calibration']}")
        st.write(f"Split: {train_rep['split']}")
        for part in ("validation", "test"):
            st.subheader(part.capitalize())
            st.dataframe(pd.DataFrame(train_rep[part]).T.round(4), width="stretch")
    if bt:
        st.subheader("30-day backtest (expected vs actual points)")
        st.json(bt["summary"])
        st.dataframe(pd.DataFrame(bt["by_fdr_band"]), hide_index=True)
