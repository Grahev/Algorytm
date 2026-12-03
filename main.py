"""Football Fixture AI — command line.

  python main.py update     fetch fixtures/results → data/processed/matches.csv
  python main.py train      evaluate candidates, pick default model, save artifacts/model_bundle.joblib
  python main.py predict    30-day predictions, FDR ranking, Monte Carlo → artifacts/
  python main.py backtest   rolling 30-day backtest on the test season
  python main.py daily      update + predict (training stays a separate, manual step)
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone

from football_fixture_ai.config import ARTIFACTS_DIR, CONFIG

log = logging.getLogger("football_fixture_ai")


def cmd_update(_):
    from football_fixture_ai.data_pipeline.update_data import update
    meta = update(CONFIG)
    print(f"matches stored: {meta['n_matches']}  fixture source: {meta['fixture_source']}")


def cmd_train(_):
    from football_fixture_ai.data_pipeline import store
    from football_fixture_ai.features.feature_builder import build_match_features
    from football_fixture_ai.models.training import train_production
    feats, _ = build_match_features(store.load_matches(), CONFIG)
    _, report = train_production(feats, CONFIG)
    (ARTIFACTS_DIR / "training_report.json").write_text(json.dumps(report, indent=2, default=str))
    store.update_metadata(last_training=report["trained_at"], model_version=report["model_version"],
                          default_model=report["default_model"], alpha_elo=report["alpha_elo"])
    print(f"model {report['model_version']}  default={report['default_model']}  alpha_elo={report['alpha_elo']}")
    for part in ("validation", "test"):
        print(f"\n{part} (log loss / brier):")
        for m, v in report[part].items():
            print(f"  {m:13s} {v['log_loss']:.4f}  {v['brier']:.4f}")


def cmd_predict(_):
    from football_fixture_ai.data_pipeline import store
    from football_fixture_ai.engines.schedule_ranking import build_rankings
    from football_fixture_ai.features.feature_builder import build_match_features
    from football_fixture_ai.models.training import load_bundle
    matches = store.load_matches()
    feats, ratings = build_match_features(matches, CONFIG)
    bundle = load_bundle()
    out = build_rankings(feats, matches, bundle["predictor"], ratings, cfg=CONFIG)
    out["rankings"].to_csv(ARTIFACTS_DIR / "rankings.csv", index=False)
    out["predictions"].to_csv(ARTIFACTS_DIR / "predictions.csv", index=False)
    out["team_matches"].to_csv(ARTIFACTS_DIR / "team_matches.csv", index=False)
    (ARTIFACTS_DIR / "simulations.json").write_text(json.dumps(out["simulations"]))
    store.update_metadata(last_prediction=out["calculated_at"], period_start=str(out["period_start"]),
                          period_end=str(out["period_end"]), n_upcoming_matches=len(out["predictions"]),
                          model_version=bundle["predictor"].version)
    r = out["rankings"]
    print(r[["rank", "team", "fdr", "avg_difficulty", "peak_7_difficulty", "match_count",
             "expected_points", "sim_p10", "sim_p90"]].round(2).to_string(index=False))


def cmd_backtest(_):
    from football_fixture_ai.data_pipeline import store
    from football_fixture_ai.evaluation.backtest import run_backtest
    from football_fixture_ai.models.training import load_bundle
    res = run_backtest(store.load_matches(), load_bundle()["report"], CONFIG)
    (ARTIFACTS_DIR / "backtest_report.json").write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps(res["summary"], indent=2))


def cmd_daily(args):
    try:
        cmd_update(args)
        cmd_predict(args)
        status = "ok"
    except Exception as e:
        log.exception("daily pipeline failed")
        status = f"failed: {e}"
    from football_fixture_ai.data_pipeline import store
    store.update_metadata(pipeline_status=status, pipeline_run_at=datetime.now(timezone.utc).isoformat())
    if status != "ok":
        sys.exit(1)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (("update", cmd_update), ("train", cmd_train), ("predict", cmd_predict),
                     ("backtest", cmd_backtest), ("daily", cmd_daily)):
        sub.add_parser(name).set_defaults(fn=fn)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
