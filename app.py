"""Interactive dashboard for the solar irradiance project.

Run after training:  streamlit run app.py
It only reads files that src.train writes into outputs/, so it never retrains.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src.data_pipeline import add_time_features
from src.fuzzy import add_fuzzy_features

OUT = Path("outputs")
DATA = Path("data")

st.set_page_config(page_title="Solar Irradiance Forecasting", page_icon="☀️", layout="wide")


def _mtime(path):
    return Path(path).stat().st_mtime if Path(path).exists() else None


# mtime is part of the cache key so retrained outputs show up without restarting the server.
@st.cache_data
def _load_json(path, mtime):
    return json.loads(Path(path).read_text(encoding="utf-8")) if mtime else None


@st.cache_data
def _load_csv(path, mtime, parse_ts):
    if not mtime:
        return None
    df = pd.read_csv(path)
    if parse_ts and "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def load_json(path):
    return _load_json(str(path), _mtime(path))


def load_csv(path, parse_ts=True):
    return _load_csv(str(path), _mtime(path), parse_ts)


metrics = load_json(OUT / "metrics.json")
preds = load_csv(OUT / "predictions.csv")

st.title("☀️ Hybrid CNN-LSTM Solar Irradiance Forecasting")
if metrics is None or preds is None:
    st.error("No trained results found in `outputs/`. Run `python -m src.train` first.")
    st.stop()

st.caption(f"Dataset: `{metrics['dataset']}` · window {metrics['window_size']} steps · "
           f"features: {', '.join(metrics['features'])}")

TAB_NAMES = ["Overview", "Model comparison", "Forecast horizons", "Fuzzy logic",
             "Forecast explorer", "Error analysis", "Dataset", "Predict"]
T = dict(zip(TAB_NAMES, st.tabs(TAB_NAMES)))

# ---------------- Overview ----------------
with T["Overview"]:
    c = st.columns(4)
    c[0].metric("MAE", f"{metrics['MAE']:.1f} W/m²")
    c[1].metric("RMSE", f"{metrics['RMSE']:.1f} W/m²")
    c[2].metric("R²", f"{metrics['R2']:.3f}" if metrics["R2"] is not None else "n/a")
    c[3].metric("Test hours", metrics["test_observations"])
    if metrics.get("daytime_MAE") is not None:
        d = st.columns(4)
        d[0].metric("Daytime MAE", f"{metrics['daytime_MAE']:.1f} W/m²")
        d[1].metric("Daytime RMSE", f"{metrics['daytime_RMSE']:.1f} W/m²")
        d[2].metric("Daytime R²", f"{metrics['daytime_R2']:.3f}")
        d[3].caption("Daytime = hours with actual GHI above 20 W/m². Night hours are easy "
                     "(≈0) and inflate all-hours scores.")

    st.subheader("Actual vs predicted (held-out test period)")
    st.line_chart(preds.set_index("timestamp")[["actual_GHI", "predicted_GHI"]], height=380)

    left, right = st.columns(2)
    for col, img, cap in [(left, "training_loss.png", "Training history"),
                          (right, "correlation_matrix.png", "Feature correlation")]:
        if (OUT / img).exists():
            col.image(str(OUT / img), caption=cap, width="stretch")

# ---------------- Model comparison ----------------
with T["Model comparison"]:
    comp = load_csv(OUT / "model_comparison.csv", parse_ts=False)
    if comp is None:
        st.info("Run `python -m src.compare --data <csv>` to benchmark against baselines.")
    else:
        st.write("All models use the same chronological split and 24-step windows. "
                 "Neural models are averaged over several random seeds. **Skill** = "
                 "1 − RMSE / RMSE of 24h persistence (same hour yesterday); higher is better.")
        show = comp[["model", "MAE", "RMSE", "R2", "daytime_RMSE", "RMSE_std_across_runs",
                     "skill_vs_persistence24"]]
        st.dataframe(show.style.format(precision=3).highlight_min(subset=["RMSE"], color="#1f6f3f"),
                     width="stretch", hide_index=True)
        st.bar_chart(comp.set_index("model")["skill_vs_persistence24"], height=300, horizontal=True)

        cp = load_csv(OUT / "comparison_predictions.csv")
        if cp is not None:
            models = [m for m in cp.columns if m not in ("timestamp", "actual_GHI")]
            pick = st.multiselect("Overlay models", models,
                                  default=[m for m in models if "hybrid" in m or "24h" in m])
            cdays = sorted(cp["timestamp"].dt.date.unique())
            r = st.select_slider("Days", options=cdays, value=(cdays[0], cdays[min(3, len(cdays) - 1)]),
                                 key="cmp_days")
            v = cp[(cp["timestamp"].dt.date >= r[0]) & (cp["timestamp"].dt.date <= r[1])]
            st.line_chart(v.set_index("timestamp")[["actual_GHI"] + pick], height=360)

# ---------------- Forecast horizons ----------------
with T["Forecast horizons"]:
    hz = load_csv(OUT / "horizon_metrics.csv", parse_ts=False)
    if hz is None:
        st.info("Run `python -m src.horizons --data <csv>` to evaluate several lead times.")
    else:
        st.write("One CNN-LSTM is trained per lead time (direct multi-step forecasting). "
                 "Error grows with the horizon; beyond a few hours the daily cycle dominates "
                 "and the gain over persistence shrinks.")
        st.line_chart(hz.set_index("horizon_steps")[["RMSE", "persistence24_RMSE"]], height=320)
        st.dataframe(hz[["horizon_steps", "MAE", "RMSE", "R2", "daytime_RMSE", "persistence24_RMSE",
                         "skill_vs_persistence24"]].style.format(precision=3),
                     width="stretch", hide_index=True)
        hp = load_csv(OUT / "horizon_predictions.csv")
        if hp is not None:
            h = st.selectbox("Horizon to plot", [c for c in hp.columns if c.startswith("pred_")])
            hdays = sorted(hp["timestamp"].dt.date.unique())
            r = st.select_slider("Days", options=hdays, value=(hdays[0], hdays[min(3, len(hdays) - 1)]),
                                 key="hz_days")
            v = hp[(hp["timestamp"].dt.date >= r[0]) & (hp["timestamp"].dt.date <= r[1])]
            st.line_chart(v.set_index("timestamp")[["actual_GHI", h]], height=320)

# ---------------- Fuzzy logic ----------------
with T["Fuzzy logic"]:
    from src.fuzzy import FUZZY_FEATURES, RULES, infer

    st.write("A Mamdani-style fuzzy system classifies the sky from the **clearness index** "
             "(GHI ÷ clear-sky GHI), its **variability** over the last 3 hours and **humidity**. "
             "Its rule degrees are fed into the CNN-LSTM as extra inputs (neuro-fuzzy hybrid).")
    if (OUT / "fuzzy_membership.png").exists():
        st.image(str(OUT / "fuzzy_membership.png"), width="stretch")
    st.code(RULES, language=None)

    st.subheader("Try the fuzzy inference")
    s1, s2, s3 = st.columns(3)
    kt = s1.slider("Clearness index", 0.0, 1.3, 0.7, 0.01)
    var = s2.slider("Variability (3h std of clearness)", 0.0, 0.4, 0.05, 0.01)
    rh = s3.slider("Relative humidity (%)", 0, 100, 50)
    deg = infer(np.array([kt]), np.array([var]), np.array([float(rh)]))[0]
    st.bar_chart(pd.Series(deg, index=["Clear", "Partly cloudy", "Overcast"]), height=240)

    raw_f = load_csv(metrics["dataset"])
    if raw_f is not None and "relative_humidity" in raw_f.columns:
        from src.fuzzy import add_fuzzy_features as _aff
        fz = _aff(raw_f.sort_values("timestamp").reset_index(drop=True))
        day = fz[fz[FUZZY_FEATURES].sum(axis=1) > 0]
        st.subheader("Sky classes in this dataset (daylight hours)")
        share = day[FUZZY_FEATURES].idxmax(axis=1).value_counts(normalize=True)
        st.bar_chart(share.rename(lambda c: c.replace("fuzzy_", "")), height=220)

# ---------------- Forecast explorer ----------------
with T["Forecast explorer"]:
    days = sorted(preds["timestamp"].dt.date.unique())
    start, end = st.select_slider("Date range", options=days, value=(days[0], days[min(2, len(days) - 1)]))
    view = preds[(preds["timestamp"].dt.date >= start) & (preds["timestamp"].dt.date <= end)]
    st.line_chart(view.set_index("timestamp")[["actual_GHI", "predicted_GHI"]], height=380)
    v = st.columns(3)
    v[0].metric("MAE in range", f"{view['absolute_error'].mean():.1f} W/m²")
    v[1].metric("Peak actual", f"{view['actual_GHI'].max():.0f} W/m²")
    v[2].metric("Peak predicted", f"{view['predicted_GHI'].max():.0f} W/m²")
    st.dataframe(view, width="stretch", hide_index=True)

# ---------------- Error analysis ----------------
with T["Error analysis"]:
    e = preds.assign(hour=preds["timestamp"].dt.hour,
                     error=preds["predicted_GHI"] - preds["actual_GHI"])
    st.subheader("Mean absolute error by hour of day")
    st.bar_chart(e.groupby("hour")["absolute_error"].mean(), height=300)
    st.caption("Errors concentrate around midday, where cloud-driven swings are largest.")

    st.subheader("Predicted vs actual")
    st.scatter_chart(e, x="actual_GHI", y="predicted_GHI", height=350)

    st.subheader("Error distribution (predicted − actual)")
    hist, edges = np.histogram(e["error"], bins=40)
    st.bar_chart(pd.Series(hist, index=np.round(edges[:-1]).astype(int)), height=250)

# ---------------- Dataset ----------------
with T["Dataset"]:
    raw = load_csv(metrics["dataset"])
    if raw is None:
        st.info(f"Dataset `{metrics['dataset']}` not found.")
    else:
        st.write(f"{len(raw):,} rows · {raw['timestamp'].min()} → {raw['timestamp'].max()}")
        num = [c for c in raw.columns if c != "timestamp"]
        pick = st.multiselect("Variables", num, default=num[:1])
        if pick:
            st.line_chart(raw.set_index("timestamp")[pick], height=320)
        st.dataframe(raw.describe().T, width="stretch")

# ---------------- Predict ----------------
with T["Predict"]:
    st.write(f"Upload a CSV with at least {metrics['window_size']} recent rows "
             f"(columns: timestamp, {', '.join(metrics['features'])}). "
             "The model predicts GHI for the next time step.")
    up = st.file_uploader("Recent observations", type="csv")
    if up is not None:
        import joblib
        import tensorflow as tf

        bundle = joblib.load(OUT / "preprocessing_bundle.joblib")
        df = pd.read_csv(up)
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        df = add_time_features(df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True))
        if bundle.get("fuzzy"):
            df = add_fuzzy_features(df)
        missing = [f for f in bundle["features"] if f not in df.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        elif len(df) < bundle["window_size"]:
            st.error(f"Need at least {bundle['window_size']} rows, got {len(df)}.")
        else:
            window = df[bundle["features"]].apply(pd.to_numeric, errors="coerce") \
                .interpolate(limit_direction="both").tail(bundle["window_size"])
            X = bundle["feature_scaler"].transform(window.to_numpy(float))[None].astype("float32")
            model = tf.keras.models.load_model(OUT / "cnn_lstm_solar_irradiance.keras")
            pred = float(bundle["target_scaler"].inverse_transform(model.predict(X, verbose=0))[0, 0])
            st.metric(f"Predicted GHI after {df['timestamp'].iloc[-1]}", f"{max(pred, 0):.1f} W/m²")
            st.line_chart(df.set_index("timestamp")[["GHI"]].tail(48), height=250)
