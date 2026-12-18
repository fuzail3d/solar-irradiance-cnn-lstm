"""Multi-horizon forecasting: how far ahead can the CNN-LSTM predict usefully?

    python -m src.horizons --data data/nasa_power_golden_co_2023_2023.csv

Trains one CNN-LSTM per lead time (direct multi-step strategy) and compares each with
24h persistence for the same target hour. Horizons are limited to <= 24 steps so the
persistence value (same hour yesterday) is always inside the input window.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .compare import fit_keras
from .config import DEFAULT_BATCH_SIZE, DEFAULT_EPOCHS, DEFAULT_WINDOW_SIZE, RANDOM_SEED, TARGET_COLUMN
from .data_pipeline import load_and_clean_data, prepare_data
from .evaluation import regression_metrics
from .model import build_cnn_lstm


def main():
    p = argparse.ArgumentParser(description="Evaluate CNN-LSTM at several forecast horizons.")
    p.add_argument("--data", default="data/sample_solar_data.csv")
    p.add_argument("--horizons", type=int, nargs="+", default=[1, 3, 6, 12, 24])
    p.add_argument("--window", type=int, default=DEFAULT_WINDOW_SIZE)
    p.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--output-dir", default="outputs")
    a = p.parse_args()
    if a.window < 24 or any(not 1 <= h <= 24 for h in a.horizons):
        raise SystemExit("Use --window >= 24 and horizons between 1 and 24.")

    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    df, features = load_and_clean_data(a.data)
    gi = features.index(TARGET_COLUMN)

    rows, samples = [], {}
    for h in sorted(a.horizons):
        print(f"Horizon t+{h}: training CNN-LSTM ...")
        data = prepare_data(df, features, window_size=a.window, horizon=h)
        inv = lambda y: data["target_scaler"].inverse_transform(np.asarray(y).reshape(-1, 1)).ravel()
        actual = data["y_test_original"]
        pred = np.clip(inv(fit_keras(build_cnn_lstm, data, a.epochs, a.batch_size, RANDOM_SEED)), 0, None)

        # Same hour yesterday sits at window position (window + h - 1 - 24).
        fs = data["feature_scaler"]
        pers = data["X_test"][:, a.window + h - 25, gi] * fs.data_range_[gi] + fs.data_min_[gi]

        m, pm = regression_metrics(actual, pred), regression_metrics(actual, pers)
        rows.append({"horizon_steps": h, **m, "persistence24_RMSE": pm["RMSE"],
                     "skill_vs_persistence24": 1 - m["RMSE"] / pm["RMSE"]})
        samples[h] = pd.DataFrame({"timestamp": data["test_timestamps"], "actual_GHI": actual,
                                   f"pred_t+{h}": pred})

    table = pd.DataFrame(rows)
    table.to_csv(out / "horizon_metrics.csv", index=False)

    merged = None
    for h, s in samples.items():
        merged = s if merged is None else merged.merge(s.drop(columns="actual_GHI"), on="timestamp", how="outer")
    merged.sort_values("timestamp").to_csv(out / "horizon_predictions.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(table["horizon_steps"], table["RMSE"], "o-", label="CNN-LSTM")
    ax.plot(table["horizon_steps"], table["persistence24_RMSE"], "s--", label="Persistence (24h)")
    ax.set_xlabel("Forecast horizon (steps ahead)")
    ax.set_ylabel("RMSE (W/m²)")
    ax.set_title("Forecast error vs horizon")
    ax.set_xticks(table["horizon_steps"])
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "horizon_rmse.png", dpi=150)
    plt.close(fig)

    with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 200, "display.max_columns", None):
        print("\n", table[["horizon_steps", "MAE", "RMSE", "R2", "persistence24_RMSE", "skill_vs_persistence24"]])
    print(f"\nSaved horizon_metrics.csv, horizon_predictions.csv, horizon_rmse.png to {out.resolve()}")


if __name__ == "__main__":
    main()
