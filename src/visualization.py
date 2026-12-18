
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def save_exploration_plots(df, output_dir):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(df["timestamp"], df["GHI"], linewidth=0.8)
    ax.set_title("Solar Irradiance (GHI) Over Time")
    ax.set_xlabel("Timestamp")
    ax.set_ylabel("GHI (dataset units; commonly W/m²)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "ghi_over_time.png", dpi=150)
    plt.close(fig)

    numeric = df.select_dtypes(include="number")
    if len(numeric.columns) > 1:
        fig, ax = plt.subplots(figsize=(7, 5))
        corr = numeric.corr()
        image = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr.columns)), corr.columns, rotation=45, ha="right")
        ax.set_yticks(range(len(corr.columns)), corr.columns)
        ax.set_title("Feature Correlation Matrix")
        fig.colorbar(image, ax=ax, label="Correlation")
        fig.tight_layout()
        fig.savefig(out / "correlation_matrix.png", dpi=150)
        plt.close(fig)

    # A day/night diagnostic; threshold is a simple reporting convention, not a physical sensor rule.
    day = (df["GHI"] > 20).sum()
    night = (df["GHI"] <= 20).sum()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(["Day (GHI > 20)", "Night/low light (GHI <= 20)"], [day, night])
    ax.set_title("Dataset Day/Night Distribution")
    ax.set_ylabel("Number of observations")
    fig.tight_layout()
    fig.savefig(out / "day_night_distribution.png", dpi=150)
    plt.close(fig)


def save_training_plot(history, output_dir):
    out = Path(output_dir)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(history.history["loss"], label="Training loss")
    if "val_loss" in history.history:
        ax.plot(history.history["val_loss"], label="Validation loss")
    ax.set_title("CNN-LSTM Training History")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean Squared Error (scaled target)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "training_loss.png", dpi=150)
    plt.close(fig)


def save_prediction_plot(timestamps, actual, predicted, output_dir):
    out = Path(output_dir)
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(timestamps, actual, label="Actual GHI", linewidth=1.2)
    ax.plot(timestamps, predicted, label="Predicted GHI", linewidth=1.2)
    ax.set_title("Actual vs Predicted Solar Irradiance")
    ax.set_xlabel("Timestamp")
    ax.set_ylabel("GHI (original dataset units)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "actual_vs_predicted.png", dpi=150)
    plt.close(fig)
