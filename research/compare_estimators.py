"""Compare video-only estimates against the provisional breathing labels in training filenames."""

from pathlib import Path
import json
import os
import re
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


HERE = Path(__file__).resolve().parent
FEATURES = ["nasal_mean_peak_interval_br_min", "nasal_mean_spectral_br_min",
            "contrast_spectral_candidate_br_min", "contrast_peak_interval_br_min",
            "first_half_br_min", "second_half_br_min", "tracking_fraction",
            "peak_power_fraction", "control_correlation"]


def participant(filename):
    # First names are unique within this manifest. Normalize one spelling variant
    # and collapse suffixes such as faculty, surnames and pacing instructions.
    first = re.match(r"[a-z]+", Path(filename).stem.lower()).group()
    return {"surandra": "surendra"}.get(first, first)


def portable_fit(pipeline, x, y):
    """Fold standardization into the coefficients for version-independent inference."""
    pipeline.fit(x, y)
    imputer, scaler, ridge = [step for _, step in pipeline.steps]
    weights = ridge.coef_ / scaler.scale_
    return {"weights": weights.tolist(), "fill": imputer.statistics_.tolist(),
            "intercept": float(ridge.intercept_ - weights @ scaler.mean_)}


def main():
    data = pd.read_csv(HERE / "video_estimates.csv").dropna(subset=["filename_reference"]).copy()
    groups = data["video"].map(participant)
    x, y = data[FEATURES], data["filename_reference"]
    folds = list(LeaveOneGroupOut().split(x, y, groups))
    linear = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10))
    data["ridge"] = cross_val_predict(linear, x, y, cv=folds)
    data["median_baseline"] = cross_val_predict(DummyRegressor(strategy="median"), x, y, cv=folds)
    results = []
    for kind, subset in [("all", data), *data.groupby("reference_type")]:
        for name, column in [
            ("training-fold median", "median_baseline"), ("subject-held-out ridge", "ridge"),
            ("nasal luminance peak interval", "nasal_mean_peak_interval_br_min"),
            ("nasal luminance spectrum", "nasal_mean_spectral_br_min"),
            ("nasal-minus-cheek spectrum", "contrast_spectral_candidate_br_min"),
            ("nasal-minus-cheek spectrum with quality checks", "rr_estimate_br_min")]:
            paired = subset.dropna(subset=[column])
            errors = paired[column] - paired["filename_reference"]
            results.append({
                "filename_reference_group": kind, "method": name, "analyzable": len(paired),
                "total": len(subset), "coverage": len(paired)/len(subset),
                "mae_br_min": errors.abs().mean(), "bias_br_min": errors.mean(),
                "within_2_br_min_fraction": (errors.abs() <= 2).mean() if len(errors) else np.nan})
    scores = pd.DataFrame(results).round(3)
    scores.to_csv(HERE / "training_comparison.csv", index=False)
    model = {"features": FEATURES, "n_videos": len(y), "n_participants": groups.nunique(),
             "full": portable_fit(linear, x, y), "held_out": {},
             "training_groups": dict(zip(data["video"], groups)),
             "metrics": scores.to_dict(orient="records")}
    for train, test in folds:
        model["held_out"][groups.iloc[test[0]]] = portable_fit(linear, x.iloc[train], y.iloc[train])
    target = HERE.parent / "models" / "breathing_ridge.json"
    target.parent.mkdir(exist_ok=True)
    with NamedTemporaryFile("w", dir=target.parent, delete=False, encoding="utf-8") as f:
        json.dump(model, f, allow_nan=False, indent=2)
        temp = f.name
    os.replace(temp, target)
    print(f"{len(data)} training videos across {groups.nunique()} inferred participant groups")
    print(scores.to_string(index=False))


if __name__ == "__main__":
    main()
