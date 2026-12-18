"""Benchmark the hybrid CNN-LSTM against baselines on the same split and windows.

    python -m src.compare --data data/nasa_power_golden_co_2023_2023.csv

Models:
  Persistence (t-1)   next hour = this hour
  Persistence (24h)   next hour = same hour yesterday (standard solar baseline)
  Ridge regression    linear model on the flattened window
  Gradient boosting   sklearn HistGradientBoosting on the flattened window
  CNN only / LSTM only / CNN-LSTM   neural ablations with the same training setup
  CNN-LSTM + fuzzy    hybrid with fuzzy sky-condition degrees as extra inputs

Forecast skill = 1 - RMSE_model / RMSE_persistence24 (positive = beats the baseline).
"""
import argparse
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from .config import DEFAULT_BATCH_SIZE, DEFAULT_EPOCHS, DEFAULT_WINDOW_SIZE, RANDOM_SEED, TARGET_COLUMN
from .data_pipeline import load_and_clean_data, prepare_data
from .evaluation import regression_metrics
from .fuzzy import plot_membership_functions
from .model import build_cnn_lstm, build_cnn_only, build_lstm_only


def fit_keras(builder, data, epochs, batch_size, seed):
    tf.keras.utils.set_random_seed(seed)
    model = builder(data["X_train"].shape[1:])
    model.fit(
        data["X_train"], data["y_train"], validation_split=0.15, epochs=epochs,
        batch_size=batch_size, verbose=0,
        callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=7,
                                                    restore_best_weights=True)],
    )
    return model.predict(data["X_test"], verbose=0)


def main():
    p = argparse.ArgumentParser(description="Compare CNN-LSTM against baselines.")
    p.add_argument("--data", default="data/sample_solar_data.csv")
    p.add_argument("--window", type=int, default=DEFAULT_WINDOW_SIZE)
    p.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--runs", type=int, default=3,
                   help="Seeds per neural model; results report mean prediction and RMSE spread.")
    p.add_argument("--output-dir", default="outputs")
    a = p.parse_args()
    if a.window < 24:
        raise SystemExit("--window must be at least 24 so the 24h persistence baseline exists.")

    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    df, features = load_and_clean_data(a.data)
    data = prepare_data(df, features, window_size=a.window)
    inv = lambda y: data["target_scaler"].inverse_transform(np.asarray(y).reshape(-1, 1)).ravel()

    # Persistence baselines read GHI straight from the input window (feature-scaled).
    gi = features.index(TARGET_COLUMN)
    fs = data["feature_scaler"]
    unscale_ghi = lambda v: v * fs.data_range_[gi] + fs.data_min_[gi]
    preds = {
        "Persistence (t-1)": unscale_ghi(data["X_test"][:, -1, gi]),
        "Persistence (24h)": unscale_ghi(data["X_test"][:, -24, gi]),
    }

    flat_train = data["X_train"].reshape(len(data["X_train"]), -1)
    flat_test = data["X_test"].reshape(len(data["X_test"]), -1)
    print("Training Ridge regression ...")
    preds["Ridge regression"] = inv(Ridge(alpha=1.0).fit(flat_train, data["y_train"].ravel()).predict(flat_test))
    print("Training gradient boosting ...")
    gb = HistGradientBoostingRegressor(max_iter=300, random_state=RANDOM_SEED)
    preds["Gradient boosting"] = inv(gb.fit(flat_train, data["y_train"].ravel()).predict(flat_test))

    actual = data["y_test_original"]
    rmse_std = {}
    for name, builder in [("CNN only", build_cnn_only), ("LSTM only", build_lstm_only),
                          ("CNN-LSTM (hybrid)", build_cnn_lstm)]:
        runs = []
        for r in range(a.runs):
            print(f"Training {name} (run {r + 1}/{a.runs}) ...")
            runs.append(np.clip(inv(fit_keras(builder, data, a.epochs, a.batch_size, RANDOM_SEED + r)), 0, None))
        rmse_std[name] = float(np.std([regression_metrics(actual, x)["RMSE"] for x in runs]))
        preds[name] = np.mean(runs, axis=0)  # report the seed-averaged forecast

    # Neuro-fuzzy variant: same split and targets, extra fuzzy input channels.
    df_f, features_f = load_and_clean_data(a.data, fuzzy=True)
    plot_membership_functions(out / "fuzzy_membership.png")
    data_f = prepare_data(df_f, features_f, window_size=a.window)
    runs = []
    for r in range(a.runs):
        print(f"Training CNN-LSTM + fuzzy (run {r + 1}/{a.runs}) ...")
        runs.append(np.clip(inv(fit_keras(build_cnn_lstm, data_f, a.epochs, a.batch_size, RANDOM_SEED + r)), 0, None))
    rmse_std["CNN-LSTM + fuzzy"] = float(np.std([regression_metrics(actual, x)["RMSE"] for x in runs]))
    preds["CNN-LSTM + fuzzy"] = np.mean(runs, axis=0)

    rows = []
    for name, pr in preds.items():
        pr = np.clip(pr, 0, None)  # irradiance cannot be negative
        preds[name] = pr
        rows.append({"model": name, **regression_metrics(actual, pr), "RMSE_std_across_runs": rmse_std.get(name, 0.0)})
    table = pd.DataFrame(rows)
    ref = table.loc[table["model"] == "Persistence (24h)", "RMSE"].item()
    table["skill_vs_persistence24"] = 1 - table["RMSE"] / ref
    table = table.sort_values("RMSE").reset_index(drop=True)
    table.to_csv(out / "model_comparison.csv", index=False)

    pd.DataFrame({"timestamp": data["test_timestamps"], "actual_GHI": actual, **preds}) \
        .to_csv(out / "comparison_predictions.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    colors = ["#d62728" if "hybrid" in m else "#2ca02c" if "fuzzy" in m else "#1f77b4" for m in table["model"]]
    ax.barh(table["model"][::-1], table["RMSE"][::-1], color=colors[::-1])
    ax.set_xlabel("RMSE (W/m², lower is better)")
    ax.set_title("Model comparison on held-out test period")
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "model_comparison.png", dpi=150)
    plt.close(fig)

    with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 200, "display.max_columns", None):
        print("\n", table[["model", "MAE", "RMSE", "R2", "daytime_RMSE", "RMSE_std_across_runs",
                     "skill_vs_persistence24"]])
    print(f"\nSaved model_comparison.csv/.png and comparison_predictions.csv to {out.resolve()}")


if __name__ == "__main__":
    main()
