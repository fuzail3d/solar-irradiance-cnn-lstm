
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from .config import TIMESTAMP_COLUMN, TARGET_COLUMN, DEFAULT_FEATURES, TIME_FEATURES, TRAIN_RATIO


def add_time_features(df):
    """Encode hour of day and day of year as sin/cos so 23:00 sits next to 00:00."""
    ts = df[TIMESTAMP_COLUMN]
    hour = ts.dt.hour + ts.dt.minute / 60
    doy = ts.dt.dayofyear
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return df


def load_and_clean_data(csv_path: str, fuzzy: bool = False):
    """Load CSV, normalize column names, clean timestamps and numeric values.

    fuzzy=True appends the fuzzy sky-condition degrees (src/fuzzy.py) as input features.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path.resolve()}")

    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]

    required = [TIMESTAMP_COLUMN, TARGET_COLUMN]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required column(s): {missing}. "
            f"Your CSV must contain '{TIMESTAMP_COLUMN}' and '{TARGET_COLUMN}'."
        )

    df[TIMESTAMP_COLUMN] = pd.to_datetime(df[TIMESTAMP_COLUMN], errors="coerce")
    df = df.dropna(subset=[TIMESTAMP_COLUMN, TARGET_COLUMN]).copy()
    df = df.sort_values(TIMESTAMP_COLUMN).drop_duplicates(
        subset=[TIMESTAMP_COLUMN], keep="last"
    )

    # Keep only features that are present; optional weather variables are excluded.
    features = [c for c in DEFAULT_FEATURES if c in df.columns]
    if TARGET_COLUMN not in features:
        features.insert(0, TARGET_COLUMN)

    for col in features:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Interpolate small gaps in time order, then remove any remaining invalid rows.
    df[features] = df[features].interpolate(limit_direction="both")
    df = df.dropna(subset=features).reset_index(drop=True)

    if len(df) < 100:
        raise ValueError(
            f"Only {len(df)} usable rows were found. Please provide at least "
            "100 timestamped observations; several days of hourly data are recommended."
        )

    if (df[TARGET_COLUMN] < 0).any():
        print("Warning: negative GHI values found; clipping them to zero.")
        df[TARGET_COLUMN] = df[TARGET_COLUMN].clip(lower=0)

    df = add_time_features(df)
    features = features + TIME_FEATURES
    if fuzzy:
        from .fuzzy import FUZZY_FEATURES, add_fuzzy_features
        df = add_fuzzy_features(df)
        features = features + FUZZY_FEATURES
    return df, features


def make_sequences(feature_array, target_array, window_size, horizon=1):
    """Create [samples, time steps, features] windows and retain target row indices.

    The target is `horizon` steps after the last row of the window (1 = next step).
    """
    X, y, target_indices = [], [], []
    for end in range(window_size, len(feature_array) - horizon + 1):
        target_idx = end + horizon - 1
        X.append(feature_array[end-window_size:end])
        y.append(target_array[target_idx])
        target_indices.append(target_idx)
    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32), np.asarray(target_indices)


def prepare_data(df, features, window_size=24, train_ratio=TRAIN_RATIO, horizon=1):
    """Chronological split; scalers are fitted only on the training period."""
    split_idx = int(len(df) * train_ratio)
    if split_idx <= window_size or len(df) - split_idx < 1:
        raise ValueError("Not enough rows for the selected window and train/test split.")

    feature_scaler = MinMaxScaler()
    target_scaler = MinMaxScaler()

    train_features = df.loc[:split_idx-1, features].to_numpy(dtype=float)
    all_features = df[features].to_numpy(dtype=float)
    all_target = df[[TARGET_COLUMN]].to_numpy(dtype=float)

    feature_scaler.fit(train_features)
    target_scaler.fit(df.loc[:split_idx-1, [TARGET_COLUMN]].to_numpy(dtype=float))

    scaled_features = feature_scaler.transform(all_features)
    scaled_target = target_scaler.transform(all_target)

    X, y, target_indices = make_sequences(scaled_features, scaled_target, window_size, horizon)

    train_mask = target_indices < split_idx
    test_mask = target_indices >= split_idx

    X_train, y_train = X[train_mask], y[train_mask]
    X_test, y_test = X[test_mask], y[test_mask]

    if len(X_train) == 0 or len(X_test) == 0:
        raise ValueError("Sequence generation produced an empty train or test set.")

    test_timestamps = df.loc[target_indices[test_mask], TIMESTAMP_COLUMN].reset_index(drop=True)
    y_test_original = target_scaler.inverse_transform(y_test.reshape(-1, 1)).ravel()

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
        "y_test_original": y_test_original,
        "test_timestamps": test_timestamps,
        "feature_scaler": feature_scaler,
        "target_scaler": target_scaler,
        "split_idx": split_idx,
        "features": features,
    }
