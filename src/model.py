
from tensorflow import keras
from tensorflow.keras import layers


def build_cnn_lstm(input_shape):
    """Compact 1D CNN -> optional max pooling -> LSTM -> dense regression model."""
    inputs = keras.Input(shape=input_shape, name="weather_history")

    x = layers.Conv1D(
        filters=32, kernel_size=3, activation="relu",
        padding="same", name="cnn_feature_extractor"
    )(inputs)
    # Pooling is deliberately omitted for short windows to preserve time resolution.
    x = layers.LSTM(48, name="temporal_lstm")(x)
    x = layers.Dense(32, activation="relu", name="dense_features")(x)
    outputs = layers.Dense(1, name="predicted_ghi")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="Hybrid_CNN_LSTM")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="mse",
        metrics=["mae"],
    )
    return model


def _compile(inputs, outputs, name):
    model = keras.Model(inputs=inputs, outputs=outputs, name=name)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001), loss="mse", metrics=["mae"])
    return model


def build_lstm_only(input_shape):
    """Ablation: same network without the CNN front end."""
    inputs = keras.Input(shape=input_shape)
    x = layers.LSTM(48)(inputs)
    x = layers.Dense(32, activation="relu")(x)
    return _compile(inputs, layers.Dense(1)(x), "LSTM_only")


def build_cnn_only(input_shape):
    """Ablation: same network with the LSTM replaced by flatten (keeps time order)."""
    inputs = keras.Input(shape=input_shape)
    x = layers.Conv1D(32, 3, activation="relu", padding="same")(inputs)
    x = layers.Conv1D(32, 3, activation="relu", padding="same")(x)
    x = layers.Flatten()(x)
    x = layers.Dense(32, activation="relu")(x)
    return _compile(inputs, layers.Dense(1)(x), "CNN_only")
