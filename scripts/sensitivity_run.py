"""One MCT value's worth of the sensitivity analysis: relabel, retrain, score.

Run as its own process (see run_sensitivity.sh) so the four values don't share
a single process's memory footprint -- the same reason train.py splits its
dev-evaluation and --save-model paths. Writes a small JSON summary to
--out; src/evaluate_sensitivity.py combines the four into results/sensitivity.json.

Does not touch results/evaluation.json, results/evaluation.md, model.pkl, or
data/pairs/*.parquet -- pairs are rebuilt in memory from data/clean/ at the
given mct_min and never written to disk.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.calibration import CalibratedClassifierCV

from src import pairs as pairs_module
from src.features import FEATURE_COLUMNS, build_features
from src.train import (
    CALIB_FRACTION,
    SUBSAMPLE_SEED,
    SUBSAMPLE_TARGET_ROWS,
    chronological_split,
    compute_baseline_metrics,
    compute_model_metrics,
    fit_calibration_split,
    fit_model,
    reliability_table,
    stratified_subsample,
)


def build_pairs_at_mct(mct_min: int) -> pd.DataFrame:
    """All five airports, full year, at the given MCT -- everything else (slack
    window, candidate cap, sampling seed) at pairs.py's own committed defaults,
    passed explicitly so a future default change can't silently change this run."""
    cleaned_year = pairs_module.load_cleaned(pairs_module.ALL_MONTHS)
    frames = [
        pairs_module.build_pairs(
            cleaned_year,
            cleaned_year,
            airport,
            mct_min=mct_min,
            min_slack_min=pairs_module.MIN_SLACK_MIN,
            max_slack_min=pairs_module.MAX_SLACK_MIN,
            cap=pairs_module.MAX_CANDIDATES_PER_ARRIVAL,
            seed=pairs_module.DEFAULT_SEED,
        )
        for airport in pairs_module.AIRPORTS
    ]
    return pd.concat(frames, ignore_index=True)


def worst_reliability_gap(table: pd.DataFrame) -> float:
    gap = (table["predicted_rate"] - table["observed_rate"]).abs()
    return float(gap.max())


def run(mct_min: int) -> dict:
    pairs = build_pairs_at_mct(mct_min)
    total_pairs = len(pairs)
    base_rate = float(pairs["made"].mean())

    features = build_features(pairs)
    del pairs

    train_full, test = chronological_split(features)
    train = stratified_subsample(train_full, SUBSAMPLE_TARGET_ROWS, SUBSAMPLE_SEED)
    fit_set, calib_set = fit_calibration_split(train, CALIB_FRACTION, SUBSAMPLE_SEED)

    model = fit_model(fit_set)
    raw_prob = model.predict_proba(test[FEATURE_COLUMNS])[:, 1]
    model_metrics = compute_model_metrics(model, test, raw_prob)
    baseline_metrics = compute_baseline_metrics(test)

    calibrated = CalibratedClassifierCV(estimator=model, method="isotonic", cv="prefit")
    calibrated.fit(calib_set[FEATURE_COLUMNS], calib_set["made"])
    calibrated_prob = calibrated.predict_proba(test[FEATURE_COLUMNS])[:, 1]
    after_calibration = reliability_table(test["made"], calibrated_prob)

    return {
        "mct_min": mct_min,
        "total_pairs": total_pairs,
        "base_rate_made": base_rate,
        "model": model_metrics,
        "baselines": baseline_metrics,
        "worst_reliability_gap_after_calibration": worst_reliability_gap(after_calibration),
        "row_counts": {
            "train": len(fit_set),
            "calibration": len(calib_set),
            "test": len(test),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mct", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    result = run(args.mct)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
