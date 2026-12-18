
"""Project configuration. Edit these values if your real CSV uses other columns."""

TIMESTAMP_COLUMN = "timestamp"
TARGET_COLUMN = "GHI"

# The target GHI is also used as a historical input feature.
DEFAULT_FEATURES = [
    "GHI",
    "temperature",
    "relative_humidity",
    "wind_speed",
]

# Cyclical calendar features computed from the timestamp (see data_pipeline.add_time_features).
TIME_FEATURES = ["hour_sin", "hour_cos", "doy_sin", "doy_cos"]

# GHI at or below this (W/m²) counts as night/low light for daytime-only metrics.
DAYTIME_GHI_THRESHOLD = 20.0

TRAIN_RATIO = 0.80
DEFAULT_WINDOW_SIZE = 24
DEFAULT_EPOCHS = 40
DEFAULT_BATCH_SIZE = 32
RANDOM_SEED = 42
