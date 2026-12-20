"""Train and evaluate a small temporal CNN on the filtered nasal waveform."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from jax.example_libraries import optimizers
from sklearn.model_selection import LeaveOneGroupOut

from estimate_video_rates import FS, HERE, ROOT, WIDTH, decoded_clip, measure_regions
from breathing_signal import spectral_rate
from breathing_validation import matched_rate, timed_counts


def extract_waveform(row, cache):
    coords = [round(row[k] * WIDTH / 120) for k in ("x_in_120", "y_in_160", "half_width_in_120")]
    with decoded_clip(ROOT / row["video"], cache) as frames:
        _, trace, _, _ = measure_regions(frames, *coords)
    # Detect mismatched cache entries or changed source data before comparing models.
    if len(trace) / FS != row["analyzed_seconds"] or round(spectral_rate(trace)[0], 1) != row["nasal_mean_spectral_br_min"]:
        raise ValueError(f"Waveform differs from the baseline analysis for {row['video']}")
    return trace


def prepare_inputs(traces):
    length = max(map(len, traces))
    inputs = np.zeros((len(traces), length, 1), np.float32)
    mask = np.zeros_like(inputs)
    for i, trace in enumerate(traces):
        inputs[i, :len(trace), 0] = (trace - trace.mean()) / max(trace.std(), 1e-6)
        mask[i, :len(trace)] = 1
    return jnp.asarray(inputs), jnp.asarray(mask)


def initialize(seed):
    rng = np.random.default_rng(seed)
    def kernel(width, inputs, outputs):
        return jnp.asarray(rng.normal(0, (2 / (width * inputs)) ** .5,
                                      (width, inputs, outputs)), dtype=jnp.float32)
    return (kernel(15, 1, 8), jnp.zeros(8), kernel(9, 8, 4), jnp.zeros(4),
            kernel(1, 4, 1).reshape(4), jnp.zeros(()))


def forward(params, signal, mask):
    first, b1, second, b2, output, bias = params
    for weights, offset, dilation in ((first, b1, 1), (second, b2, 2)):
        signal = jax.lax.conv_general_dilated(signal, weights, (1,), "SAME",
                    rhs_dilation=(dilation,), dimension_numbers=("NWC", "WIO", "NWC"))
        signal = jax.nn.relu(signal + offset) * mask
    pooled = signal.sum(axis=1) / jnp.maximum(mask.sum(axis=1), 1)
    return pooled @ output + bias


opt_init, opt_update, get_params = optimizers.adam(.005)


@jax.jit
def train_step(step, state, inputs, mask, targets, sample_weights):
    def loss(params):
        error = forward(params, inputs, mask) - targets
        return (error**2 * sample_weights).sum() / sample_weights.sum()
    grad = jax.grad(loss)(get_params(state))
    return opt_update(step, grad, state)


def fit_predict(inputs, mask, y, train, test):
    center, scale = y[train].mean(), max(y[train].std(), 1e-6)
    # Fixed batch shape reuses the compiled gradient across folds. Padding carries
    # zero weight and contains no held-out participant samples.
    slots = np.pad(train, (0, len(y)-len(train)), mode="edge")
    weights = jnp.asarray(np.arange(len(y)) < len(train))
    train_x, train_mask = inputs[slots], mask[slots]
    target = jnp.asarray((y[slots] - center) / scale, dtype=jnp.float32)
    state = opt_init(initialize(42))
    for step in range(100):
        state = train_step(step, state, train_x, train_mask, target, weights)
    params = get_params(state)
    prediction = np.asarray(forward(params, inputs[test], mask[test])) * scale + center
    return prediction, params, center, scale


def score_predictions(table):
    counts = timed_counts(HERE / "timed_breath_counts.csv")
    table["timed_reference_br_min"] = [matched_rate(counts, row.video, row.analyzed_seconds)
                                       for row in table.itertuples()]
    columns = ["video", "participant_group", "evaluation", "reference_type", "filename_reference",
               "analyzed_seconds", "nasal_mean_spectral_br_min", "ols", "ridge", "mlp_seed_42",
               "cnn_br_min", "timed_reference_br_min"]
    table[columns].to_csv(HERE / "waveform_cnn_predictions.csv", index=False, float_format="%.6f")
    labeled = table[table.evaluation == "participant held out"]
    for name, rows in [("all", labeled), *labeled.groupby("reference_type")]:
        print(name, len(rows), "CNN MAE", (rows.cnn_br_min - rows.filename_reference).abs().mean(),
              "ridge MAE", (rows.ridge - rows.filename_reference).abs().mean())
    paired = table[table.evaluation == "full training fit"].dropna(
        subset=["timed_reference_br_min", "cnn_br_min", "ridge"])
    print("Independent test pairs:", len(paired))
    for method in ("cnn_br_min", "ridge"):
        if len(paired):
            print(method, "timed-count MAE:", (paired[method] - paired.timed_reference_br_min).abs().mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, help="Existing 4 Hz FFV1 cache for the same source files")
    parser.add_argument("--score-only", action="store_true", help="Refresh comparisons after adding timed counts")
    args = parser.parse_args()
    if args.score_only:
        score_predictions(pd.read_csv(HERE / "waveform_cnn_predictions.csv"))
        return
    table = pd.read_csv(HERE / "video_estimates.csv").merge(
        pd.read_csv(HERE / "nasal_regions.csv"), on="video", how="left", validate="one_to_one")
    baselines = pd.read_csv(HERE / "breathing_model_predictions.csv")
    table = table.merge(baselines[["video", "participant_group", "ridge", "ols", "mlp_seed_42"]],
                        on="video", how="left", validate="one_to_one")
    train = table["video"].str.startswith("video/traning/")
    if not (train == table.participant_group.notna()).all() or not (train == table.filename_reference.notna()).all():
        raise ValueError("Training groups and references must match the labeled recordings.")
    deployed = pd.read_csv(HERE / "breathing_results.csv").set_index("recording")
    table.loc[~train, "ridge"] = table.loc[~train, "video"].map(deployed["ridge_br_min"])
    table = table.sort_values("participant_group", na_position="last").reset_index(drop=True)
    n_train = int(train.sum())
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=3) as pool:
        traces = list(pool.map(partial(extract_waveform, cache=args.cache_dir), table.to_dict("records")))
    inputs, mask = prepare_inputs(traces)
    y = table.filename_reference.to_numpy()[:n_train]
    groups = table.participant_group.iloc[:n_train]
    predictions = np.full(len(table), np.nan)
    for fit, held in LeaveOneGroupOut().split(y, groups=groups):
        predictions[held], _, _, _ = fit_predict(inputs, mask, y, fit, held)
    test = np.arange(n_train, len(table))
    predictions[test], params, center, scale = fit_predict(inputs, mask, y, np.arange(n_train), test)
    if not np.isfinite(predictions).all():
        raise ValueError("Incomplete CNN predictions.")
    np.savez(ROOT / "models/breathing_waveform_cnn.npz", **dict(zip(
        ("kernel1", "bias1", "kernel2", "bias2", "output", "bias"), map(np.asarray, params))),
        target_mean=center, target_scale=scale)
    table["cnn_br_min"] = predictions
    table["evaluation"] = np.where(table.participant_group.notna(), "participant held out", "full training fit")
    score_predictions(table)


if __name__ == "__main__":
    main()
