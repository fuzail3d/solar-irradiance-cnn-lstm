
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from .data_pipeline import add_time_features
from .fuzzy import add_fuzzy_features


def main():
    parser = argparse.ArgumentParser(
        description="Predict the next GHI value using the trained CNN-LSTM."
    )
    parser.add_argument("--data", required=True, help="CSV containing the latest observations.")
    parser.add_argument("--model-dir", default="outputs")
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    model_path = model_dir / "cnn_lstm_solar_irradiance.keras"
    bundle_path = model_dir / "preprocessing_bundle.joblib"
    if not model_path.exists() or not bundle_path.exists():
        raise FileNotFoundError("Train the model first; saved model/bundle were not found.")

    bundle = joblib.load(bundle_path)
    df = pd.read_csv(args.data)
    df.columns = [str(c).strip() for c in df.columns]
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = add_time_features(df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True))
    if bundle.get("fuzzy"):
        df = add_fuzzy_features(df)

    features = bundle["features"]
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise ValueError(f"Prediction CSV is missing required feature columns: {missing}")

    for col in features:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df[features] = df[features].interpolate(limit_direction="both")
    df = df.dropna(subset=features)

    window = int(bundle["window_size"])
    if len(df) < window:
        raise ValueError(f"At least {window} recent rows are required; received {len(df)}.")

    recent = df[features].tail(window).to_numpy(dtype=float)
    scaled = bundle["feature_scaler"].transform(recent)
    X = np.expand_dims(scaled.astype(np.float32), axis=0)

    model = tf.keras.models.load_model(model_path)
    pred_scaled = model.predict(X, verbose=0)
    prediction = max(float(bundle["target_scaler"].inverse_transform(pred_scaled)[0, 0]), 0.0)  # GHI cannot be negative

    print("\nNext-step solar irradiance prediction")
    print(f"Last input timestamp: {df['timestamp'].iloc[-1]}")
    print(f"Predicted GHI: {prediction:.3f} (same unit as training CSV)")
    print("Forecast horizon: one dataset time step after the last input record.")
    print("Note: this is a model estimate, not a live sensor/API measurement.")


if __name__ == "__main__":
    main()
