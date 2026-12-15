#!/usr/bin/env python3
"""
Data exploration for the UCI Accelerometer (fan vibration) dataset.

Run:   python data_exploration.py --data "accelerometer (1).csv"
Everything is written to results/exploration/ (nothing blocks on plot windows):
  exploration_log.txt        all printed output
  tables/*.csv               summary tables
  figures/*.png              all figures (incl. fig1_std_by_speed_panels.png for the paper)
"""
import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")  # save figures instead of opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ap = argparse.ArgumentParser()
ap.add_argument(
    "--data",
    default="accelerometer (1).csv")
ap.add_argument("--out", default=os.path.join("results", "exploration"))
args = ap.parse_args()

FIG_DIR = os.path.join(args.out, "figures")
TAB_DIR = os.path.join(args.out, "tables")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TAB_DIR, exist_ok=True)


class Tee:
    """Print to the console and to a log file at the same time."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for s in self.streams:
            if s is not None and not getattr(s, "closed", False):
                s.write(text)

    def flush(self):
        for s in self.streams:
            if s is not None and not getattr(s, "closed", False):
                s.flush()


def save_fig(fig, name):
    path = os.path.join(FIG_DIR, name)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"   saved {path}")


log_path = os.path.join(args.out, "exploration_log.txt")
original_stdout = sys.stdout

with open(log_path, "w", encoding="utf-8") as log:
    sys.stdout = Tee(sys.__stdout__, log)
    try:
        pd.set_option("display.width", 200)
        pd.set_option("display.max_columns", 50)

        # ---------------------------------------------------------------- 1. basics
        df = pd.read_csv(args.data)
        print("Dataset shape:", df.shape)
        print("\nFirst 5 rows:\n", df.head())
        print("\nColumns:", df.columns.tolist())
        print("\nInfo:")
        df.info()
        print("\nStatistical summary:\n", df.describe().to_string())
        print("\nMissing values:\n", df.isnull().sum())
        print("\nWeight configuration distribution:\n", df["wconfid"].value_counts().sort_index())
        print("\nFan speed levels:", sorted(int(v) for v in df["pctid"].unique()))

        # ------------------------------------------------------- 2. duplicates, counts
        dup_mask = df.duplicated()
        print("\nTotal exact duplicate rows:", int(dup_mask.sum()))
        dup_by_cfg = df[dup_mask].groupby("wconfid").size()
        print("Duplicate rows by configuration:\n", dup_by_cfg)
        dup_by_cfg.to_csv(os.path.join(TAB_DIR, "duplicates_by_configuration.csv"), header=["duplicates"])

        counts = df.groupby(["wconfid", "pctid"]).size().unstack()
        print("\nRecords per configuration and speed:\n", counts.to_string())
        counts.to_csv(os.path.join(TAB_DIR, "records_per_configuration_and_speed.csv"))

        # ------------------------------------------------------------- 3. outliers (IQR)
        rows = []
        for col in ["x", "y", "z"]:
            q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
            iqr = q3 - q1
            lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            n_out = int(((df[col] < lo) | (df[col] > hi)).sum())
            rows.append(dict(axis=col, lower=lo, upper=hi, n_outliers=n_out,
                             share=n_out / len(df), min=df[col].min(), max=df[col].max()))
        outl = pd.DataFrame(rows)
        print("\nOutliers (IQR rule):\n", outl.to_string(index=False))
        outl.to_csv(os.path.join(TAB_DIR, "outliers_iqr.csv"), index=False)

        # ------------------------------------------------ 4. mean / std by config and speed
        summary = df.groupby(["wconfid", "pctid"])[["x", "y", "z"]].agg(["mean", "std"])
        print("\nMean and std by configuration and speed:\n", summary.to_string())
        summary.to_csv(os.path.join(TAB_DIR, "mean_std_by_configuration_and_speed.csv"))

        # ------------------------------------------------------------------ 5. figures
        print("\nSaving figures:")
        for col in ["x", "y", "z"]:                              # distributions
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.histplot(data=df, x=col, bins=100, kde=True, ax=ax)
            ax.set(title=f"Distribution of {col}", xlabel=col, ylabel="Frequency")
            save_fig(fig, f"dist_{col}.png")

        for col in ["x", "y", "z"]:                              # distribution by class
            fig, ax = plt.subplots(figsize=(9, 5))
            sns.kdeplot(data=df, x=col, hue="wconfid", fill=False, ax=ax)
            ax.set(title=f"{col} distribution by weight configuration", xlabel=col, ylabel="Density")
            save_fig(fig, f"dist_{col}_by_configuration.png")

        for col in ["x", "y", "z"]:                              # std across speeds (one figure each)
            fig, ax = plt.subplots(figsize=(9, 5))
            sns.lineplot(data=df, x="pctid", y=col, hue="wconfid", estimator="std",
                         errorbar=None, marker="o", ax=ax)
            ax.set(title=f"{col} standard deviation across speeds",
                   xlabel="Fan speed (%)", ylabel="Standard deviation")
            ax.grid(True)
            save_fig(fig, f"std_{col}_across_speeds.png")

        # three-panel version = Figure 1 of the paper
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharex=True)
        for ax, col in zip(axes, ["x", "y", "z"]):
            sns.lineplot(data=df, x="pctid", y=col, hue="wconfid", estimator="std",
                         errorbar=None, marker="o", ax=ax, legend=(col == "x"))
            ax.set(title=f"{col}", xlabel="Fan speed (%)", ylabel="Standard deviation" if col == "x" else "")
            ax.grid(True)
        if axes[0].get_legend() is not None:
            axes[0].legend(title="wconfid")
        save_fig(fig, "fig1_std_by_speed_panels.png")

        print("\nDone. Everything is in:", args.out)
    finally:
        sys.stdout = original_stdout
