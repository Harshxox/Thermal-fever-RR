"""Nested participant-held-out comparison of learned spectrum/ridge combinations."""

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from compare_estimators import FEATURES, HERE, participant
from estimate_video_rates import ROOT  # Adds the project root when run as a script.
from breathing_validation import matched_rate, timed_counts


SPECTRUM = "nasal_mean_spectral_br_min"


def disagreement(x):
    alternatives = x[["contrast_spectral_candidate_br_min", "first_half_br_min",
                      "second_half_br_min", "nasal_mean_peak_interval_br_min"]]
    gap = alternatives.sub(x[SPECTRUM], axis=0).abs().median(axis=1)
    # A median disagreement of 6 breaths/min or greater uses the high-disagreement weight.
    return (gap.fillna(6) / 6).clip(0, 1).to_numpy()


def learn_weights(x, ridge, y, adaptive):
    spectrum = x[SPECTRUM].to_numpy()
    difference = (ridge - spectrum)[:, None]
    if adaptive:
        gap = disagreement(x)
        difference = difference * np.column_stack([1 - gap, gap])
    # Minimize absolute error, constraining the predicted rate to lie between the two inputs.
    n, k = difference.shape
    residual = y - spectrum
    constraints = np.block([[difference, -np.eye(n)], [-difference, -np.eye(n)]])
    fit = linprog(np.r_[np.zeros(k), np.ones(n)], A_ub=constraints,
                  b_ub=np.r_[residual, -residual], bounds=[(0, 1)] * k + [(0, None)] * n)
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x[:k]


def predict_fold(train, held):
    x, y = train[FEATURES], train.filename_reference.to_numpy()
    ridge = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10))
    inner = LeaveOneGroupOut().split(x, y, train.participant_group)
    inner_ridge = cross_val_predict(ridge, x, y, cv=inner)
    held_ridge = ridge.fit(x, y).predict(held[FEATURES])
    spectrum = held[SPECTRUM].to_numpy()
    gap = disagreement(held)
    result = held[["video", "participant_group", "reference_type", "filename_reference", "analyzed_seconds", SPECTRUM]].copy()
    result["ridge"] = held_ridge
    for name, adaptive in [("constant_blend", False), ("adaptive_blend", True)]:
        weights = learn_weights(x, inner_ridge, y, adaptive)
        weight = (1-gap)*weights[0] + gap*weights[-1]
        result[name] = spectrum + weight*(held_ridge-spectrum)
        result[name + "_ridge_weight"] = weight
    return result


def main():
    data = pd.read_csv(HERE / "video_estimates.csv")
    train = data[data.video.str.startswith("video/traning/")].copy()
    test = data[data.video.str.startswith("video/test/")].copy()
    train["participant_group"] = train.video.map(participant)
    test["participant_group"] = None
    if train.filename_reference.isna().any() or not test.filename_reference.isna().all():
        raise ValueError("Unexpected split or missing training label")
    folds = LeaveOneGroupOut().split(train, groups=train.participant_group)
    held = pd.concat([predict_fold(train.iloc[a], train.iloc[b]) for a, b in folds])
    candidates = predict_fold(train, test)
    reference = pd.read_csv(HERE / "waveform_cnn_predictions.csv")
    predictions = pd.concat([held, candidates]).merge(
        reference[["video", "ols", "mlp_seed_42", "cnn_br_min"]], on="video", validate="one_to_one", how="left")
    counts = timed_counts(ROOT / "research/timed_breath_counts.csv")
    predictions["timed_reference_br_min"] = [matched_rate(counts, row.video, row.analyzed_seconds)
                                             for row in predictions.itertuples()]
    predictions.to_csv(HERE / "breathing_blend_predictions.csv", index=False, float_format="%.6f")
    labeled = predictions.dropna(subset=["filename_reference"])
    methods = [SPECTRUM, "ridge", "ols", "mlp_seed_42", "cnn_br_min", "constant_blend", "adaptive_blend"]
    if len(labeled) != len(train) or labeled[methods].isna().any().any():
        raise ValueError("Incomplete paired comparison")
    errors = labeled[methods].sub(labeled.filename_reference, axis=0).abs()
    summary = errors.mean().rename("all").to_frame().join(errors.groupby(labeled.reference_type).mean().T)
    summary["within_2_fraction"] = (errors <= 2).mean()
    # Paired descriptive uncertainty, resampling entire participants. The folds stay fixed.
    totals = errors.groupby(labeled.participant_group).sum()
    sizes = labeled.groupby("participant_group").size().to_numpy()
    draws = np.random.default_rng(42).integers(len(sizes), size=(10000, len(sizes)))
    deltas = totals.sub(totals[SPECTRUM], axis=0).to_numpy()
    boot = deltas[draws].sum(axis=1) / sizes[draws].sum(axis=1)[:, None]
    summary["mae_minus_spectrum"] = summary["all"] - summary.loc[SPECTRUM, "all"]
    summary[["bootstrap_low", "bootstrap_high"]] = np.quantile(boot, [.025,.975], axis=0).T
    summary.to_csv(HERE / "breathing_blend_comparison.csv", index_label="method", float_format="%.6f")
    print(summary.round(3).to_string())
    timed = predictions[predictions.filename_reference.isna()].dropna(subset=["timed_reference_br_min"])
    print("Test clips with matched independent counts:", len(timed))
    if len(timed):
        print(timed[[SPECTRUM, "ridge", "constant_blend", "adaptive_blend"]]
              .sub(timed.timed_reference_br_min, axis=0).abs().mean())

    import matplotlib.pyplot as plt

    names = {"constant_blend": "Learned blend", SPECTRUM: "Nasal spectrum",
             "adaptive_blend": "Adaptive blend", "ols": "Linear regression", "ridge": "Ridge",
             "mlp_seed_42": "Feature neural network", "cnn_br_min": "Waveform CNN"}
    ordered = summary["all"].sort_values()
    fig, ax = plt.subplots(figsize=(8, 4.6), constrained_layout=True)
    bars = ax.barh([names[k] for k in ordered.index], ordered,
                   color=["#21716b" if k == "constant_blend" else "#677b90" for k in ordered.index])
    ax.bar_label(bars, fmt="%.3f", padding=4)
    ax.invert_yaxis()
    ax.set_xlim(0, ordered.max() * 1.16)
    ax.set_xlabel("Mean absolute difference from provisional reference (breaths/min)")
    ax.set_title("Breathing estimates on 74 clips from 29 participant groups", loc="left")
    fig.savefig(HERE / "breathing_blend_comparison.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
