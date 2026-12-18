"""Fuzzy sky-condition system (Mamdani-style rules, min/max inference), pure NumPy.

Inputs, computed at each hour using only data up to that hour:
  clearness  kt  = GHI / clear-sky GHI                        (0 = dark sky, ~1 = clear)
  variability    = std of kt over the last 3 hours            (cloud movement)
  humidity       = relative humidity, %                        (moist air favours cloud)

Outputs are rule-firing degrees for three sky classes, normalised to sum to 1:
  fuzzy_clear, fuzzy_partly, fuzzy_overcast
They are fed to the CNN-LSTM as extra input channels (a neuro-fuzzy hybrid).

Clear-sky GHI comes from the dataset's `clearsky_GHI` column (NASA POWER provides it).
Without it, a causal fallback uses the max GHI seen at that hour over the previous 30 days.

Run `python -m src.fuzzy` for a self-check and a membership-function plot.
"""
import numpy as np
import pandas as pd

FUZZY_FEATURES = ["fuzzy_clear", "fuzzy_partly", "fuzzy_overcast"]
MIN_CLEARSKY = 20.0  # W/m²; below this the sun is (nearly) down and the sky class is undefined


def trap(x, a, b, c, d):
    """Trapezoidal membership: 0 below a, rises to 1 at b, flat to c, falls to 0 at d."""
    x = np.asarray(x, float)
    rise = np.ones_like(x) if b == a else np.clip((x - a) / (b - a), 0, 1)
    fall = np.ones_like(x) if d == c else np.clip((d - x) / (d - c), 0, 1)
    return np.minimum(rise, fall)


def tri(x, a, b, c):
    return trap(x, a, b, b, c)


# Linguistic terms: (function, parameters). Kept here so the report and plot use the same values.
MF = {
    "clearness": {
        "low":  (trap, (0.0, 0.0, 0.3, 0.5)),
        "mid":  (tri,  (0.3, 0.55, 0.8)),
        "high": (trap, (0.65, 0.85, 1.5, 1.5)),
    },
    "variability": {
        "stable":   (trap, (0.0, 0.0, 0.05, 0.12)),
        "variable": (trap, (0.08, 0.2, 1.0, 1.0)),
    },
    "humidity": {
        "dry":   (trap, (0.0, 0.0, 40.0, 60.0)),
        "humid": (trap, (50.0, 75.0, 100.0, 100.0)),
    },
}

RULES = """
R1  IF clearness is high AND variability is stable              THEN sky is clear
R2  IF clearness is high AND variability is variable            THEN sky is partly cloudy
R3  IF clearness is mid                                          THEN sky is partly cloudy
R4  IF clearness is low  AND humidity is dry                     THEN sky is partly cloudy
R5  IF clearness is low  AND humidity is humid                   THEN sky is overcast
R6  IF clearness is mid  AND humidity is humid AND variability is variable THEN sky is overcast
""".strip()


def mu(var, term, x):
    f, params = MF[var][term]
    return f(x, *params)


def infer(clearness, variability, humidity):
    """Return (clear, partly, overcast) degrees; AND = min, rule aggregation = max."""
    k = {t: mu("clearness", t, clearness) for t in MF["clearness"]}
    v = {t: mu("variability", t, variability) for t in MF["variability"]}
    h = {t: mu("humidity", t, humidity) for t in MF["humidity"]}
    clear = np.minimum(k["high"], v["stable"])                                   # R1
    partly = np.maximum.reduce([np.minimum(k["high"], v["variable"]),            # R2
                                k["mid"],                                         # R3
                                np.minimum(k["low"], h["dry"])])                  # R4
    overcast = np.maximum(np.minimum(k["low"], h["humid"]),                       # R5
                          np.minimum.reduce([k["mid"], h["humid"], v["variable"]]))  # R6
    out = np.stack([clear, partly, overcast], axis=-1)
    total = out.sum(axis=-1, keepdims=True)
    return np.divide(out, total, out=np.zeros_like(out), where=total > 0)


def add_fuzzy_features(df):
    """Append FUZZY_FEATURES to df (sorted by timestamp, hourly). Uses only past/current data."""
    ghi = df["GHI"].astype(float)
    if "clearsky_GHI" in df.columns:
        clearsky = df["clearsky_GHI"].astype(float).interpolate(limit_direction="both")
    else:
        # shortcut: empirical envelope is rough for the first weeks of data; prefer a real clear-sky column.
        hour = df["timestamp"].dt.hour
        clearsky = ghi.groupby(hour).transform(lambda s: s.rolling(30, min_periods=1).max())

    sun_up = clearsky > MIN_CLEARSKY
    kt = (ghi / clearsky.where(sun_up)).clip(0, 1.5)
    variability = kt.rolling(3, min_periods=1).std().fillna(0)
    humidity = df["relative_humidity"] if "relative_humidity" in df.columns else pd.Series(50.0, index=df.index)

    deg = infer(kt.fillna(0).to_numpy(), variability.to_numpy(), humidity.to_numpy(float))
    deg[~sun_up.to_numpy()] = 0.0  # night: no sky class
    for i, name in enumerate(FUZZY_FEATURES):
        df[name] = deg[:, i]
    return df


def plot_membership_functions(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ranges = {"clearness": np.linspace(0, 1.3, 400), "variability": np.linspace(0, 0.4, 400),
              "humidity": np.linspace(0, 100, 400)}
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    for ax, (var, xs) in zip(axes, ranges.items()):
        for term in MF[var]:
            ax.plot(xs, mu(var, term, xs), label=term, linewidth=2)
        ax.set_title(var)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend()
    axes[0].set_ylabel("membership degree")
    fig.suptitle("Fuzzy sky-condition system: input membership functions")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    # Self-check on clear-cut cases.
    c, p, o = infer(np.array([0.95, 0.55, 0.15]), np.array([0.02, 0.1, 0.05]), np.array([30, 50, 90])).T
    assert c[0] > 0.99, "clear, steady, dry sky must be 'clear'"
    assert p[1] > 0.99, "mid clearness must be 'partly cloudy'"
    assert o[2] > 0.99, "dark, humid sky must be 'overcast'"
    ts = pd.date_range("2023-06-01", periods=48, freq="h")
    demo = pd.DataFrame({"timestamp": ts, "GHI": np.r_[[0] * 6, [500] * 12, [0] * 30],
                         "clearsky_GHI": np.r_[[0] * 6, [600] * 12, [0] * 30], "relative_humidity": 40.0})
    d = add_fuzzy_features(demo)
    assert (d.loc[:5, FUZZY_FEATURES] == 0).all().all(), "night rows must be all zero"
    assert np.allclose(d.loc[6:17, FUZZY_FEATURES].sum(axis=1), 1), "daytime degrees must sum to 1"
    print("fuzzy self-check passed")
    print(RULES)
