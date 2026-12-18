
import argparse
import json
import os
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from .config import DEFAULT_EPOCHS, DEFAULT_WINDOW_SIZE, DEFAULT_BATCH_SIZE, RANDOM_SEED
from .data_pipeline import load_and_clean_data, prepare_data
from .evaluation import regression_metrics
from .model import build_cnn_lstm
from .visualization import (
    save_exploration_plots, save_training_plot, save_prediction_plot
)


def main():
    parser = argparse.ArgumentParser(description="Train the hybrid CNN-LSTM GHI predictor.")
    parser.add_argument("--data", default="data/sample_solar_data.csv",
                        help="Path to a CSV dataset (default: included demo dataset).")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW_SIZE,
                        help="Number of previous observations used to predict the next one.")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--fuzzy", action="store_true",
                        help="Add fuzzy sky-condition degrees (src/fuzzy.py) as model inputs.")
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()

    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    tf.random.set_seed(RANDOM_SEED)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n[1/6] Loading and cleaning dataset...")
    df, features = load_and_clean_data(args.data, fuzzy=args.fuzzy)
    print(f"Usable observations: {len(df)}")
    print(f"Input features: {features}")
    print(f"Time range: {df['timestamp'].min()} to {df['timestamp'].max()}")

    print("\n[2/6] Creating exploratory plots...")
    save_exploration_plots(df, output_dir)
    if args.fuzzy:
        from .fuzzy import plot_membership_functions
        plot_membership_functions(output_dir / "fuzzy_membership.png")

    print("\n[3/6] Scaling data and creating time windows...")
    data = prepare_data(df, features, window_size=args.window)
    print(f"Training sequences: {len(data['X_train'])}")
    print(f"Testing sequences:  {len(data['X_test'])}")
    print(f"Input tensor shape: {data['X_train'].shape}")

    print("\n[4/6] Building and training CNN-LSTM...")
    model = build_cnn_lstm(input_shape=data["X_train"].shape[1:])
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=7, restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(output_dir / "best_cnn_lstm.keras"),
            monitor="val_loss", save_best_only=True
        ),
    ]

    history = model.fit(
        data["X_train"], data["y_train"],
        validation_split=0.15,
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        shuffle=True,
        verbose=1,
    )
    save_training_plot(history, output_dir)

    print("\n[5/6] Evaluating on the chronological held-out test period...")
    predicted_scaled = model.predict(data["X_test"], verbose=0)
    predicted = np.clip(data["target_scaler"].inverse_transform(predicted_scaled).ravel(), 0, None)  # GHI >= 0
    actual = data["y_test_original"]

    scores = regression_metrics(actual, predicted)
    mae, rmse, r2 = scores["MAE"], scores["RMSE"], scores["R2"]

    metrics = {
        **scores,
        "target": "GHI",
        "target_unit": "same unit as source CSV (commonly W/m²)",
        "train_observations": int(len(data["X_train"])),
        "test_observations": int(len(data["X_test"])),
        "window_size": int(args.window),
        "features": features,
        "dataset": str(args.data),
        "fuzzy": bool(args.fuzzy),
    }
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    results = pd.DataFrame({
        "timestamp": data["test_timestamps"],
        "actual_GHI": actual,
        "predicted_GHI": predicted,
        "absolute_error": np.abs(actual - predicted),
    })
    results.to_csv(output_dir / "predictions.csv", index=False)
    save_prediction_plot(data["test_timestamps"], actual, predicted, output_dir)

    # Save all information needed for a later one-step prediction.
    model.save(output_dir / "cnn_lstm_solar_irradiance.keras")
    joblib.dump({
        "feature_scaler": data["feature_scaler"],
        "target_scaler": data["target_scaler"],
        "features": features,
        "window_size": args.window,
        "fuzzy": bool(args.fuzzy),
        "timestamp_column": "timestamp",
        "target_column": "GHI",
    }, output_dir / "preprocessing_bundle.joblib")

    print("\n[6/6] Finished.")
    print(f"MAE : {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R²  : {r2:.4f}" if r2 is not None else "R²  : not available")
    if scores["daytime_MAE"] is not None:
        print(f"Daytime only -> MAE {scores['daytime_MAE']:.4f} · RMSE {scores['daytime_RMSE']:.4f}"
              f" · R² {scores['daytime_R2']:.4f}")
    print(f"\nFiles saved in: {output_dir.resolve()}")
    print("Key outputs: metrics.json, predictions.csv, actual_vs_predicted.png,")
    print("             training_loss.png, cnn_lstm_solar_irradiance.keras")


if __name__ == "__main__":
    main()
