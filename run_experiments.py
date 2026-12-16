#!/usr/bin/env python3
"""
Random vs. speed-wise holdout evaluation for fan-vibration classification
(UCI "Accelerometer" dataset, target = wconfid, speed = pctid).

Protocols
---------
A   Random row-wise split: stratified 80/20, repeated over SEEDS.
B1  Repeated group k-fold: the 17 speed levels are randomly assigned to 5 folds
    (new assignment per seed); every test fold contains speeds absent from training.
B2  Leave-one-speed-out: 17 folds, gives one score per held-out speed.
B3  Interpolation vs. extrapolation (4 held-out speeds each, 13 training speeds):
      interp       test = 35, 50, 65, 80   (interior speeds)
      extrap_high  test = 85, 90, 95, 100  (all test speeds above every training speed)
      extrap_low   test = 20, 25, 30, 35   (all test speeds below every training speed)

Feature sets: with_pctid (pctid, x, y, z) and without_pctid (x, y, z).
Models: Dummy (majority), Dummy (uniform), Logistic Regression, Decision Tree, Random Forest.
Dataset variants: "original" (all 153,000 rows) and "dedup" (exact duplicate rows removed).

Usage
-----
python run_experiments.py --data "accelerometer (1).csv" --variant both
python run_experiments.py --quick          # fast smoke test (3 seeds), NOT for the paper
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time
import warnings
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# Configuration (everything that affects the results is here)
# ----------------------------------------------------------------------------
TARGET = "wconfid"
GROUP = "pctid"
LABELS = [1, 2, 3]
FEATURE_SETS = {
    "with_pctid": ["pctid", "x", "y", "z"],
    "without_pctid": ["x", "y", "z"],
}
SEEDS = list(range(10))        # used by A (split + model seed) and B1 (fold assignment + model seed)
B3_SEEDS = list(range(5))      # model seeds for B3 (the splits themselves are fixed)
B2_MODEL_SEED = 42             # model seed for leave-one-speed-out
N_FOLDS_B1 = 5
TEST_SIZE_A = 0.2
B3_SPLITS = {
    "interp": [35, 50, 65, 80],
    "extrap_high": [85, 90, 95, 100],
    "extrap_low": [20, 25, 30, 35],
}
METRICS = ["macro_f1", "balanced_acc", "accuracy"]
MODEL_ORDER = ["Dummy (majority)", "Dummy (uniform)", "Logistic Regression",
               "Decision Tree", "Random Forest"]


def make_models(seed):
    """Identical settings for every protocol (fair comparison). No tuning on test data."""
    return {
        "Dummy (majority)": DummyClassifier(strategy="most_frequent"),
        "Dummy (uniform)": DummyClassifier(strategy="uniform", random_state=seed),
        "Logistic Regression": Pipeline([          # scaler is fitted on the training part only
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000)),
        ]),
        "Decision Tree": DecisionTreeClassifier(random_state=seed),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1),
    }


# ----------------------------------------------------------------------------
# Splits (each returns: protocol, unit_id, fold, train_idx, test_idx)
# unit_id is the unit over which mean +- SD is computed:
#   A -> seed, B1 -> repeat (fold scores are averaged inside a repeat),
#   B2 -> held-out speed, B3 -> model seed
# ----------------------------------------------------------------------------
def generate_splits(y, speeds, seeds, b3_seeds):
    n = len(y)
    idx = np.arange(n)
    levels = np.unique(speeds)

    for seed in seeds:                                            # --- A
        tr, te = train_test_split(idx, test_size=TEST_SIZE_A, stratify=y, random_state=seed)
        yield "A_random", seed, 0, tr, te, seed

    for seed in seeds:                                            # --- B1
        rng = np.random.default_rng(seed)
        folds = np.array_split(rng.permutation(levels), N_FOLDS_B1)
        for k, fold_speeds in enumerate(folds):
            te_mask = np.isin(speeds, fold_speeds)
            yield "B1_group5fold", seed, k, idx[~te_mask], idx[te_mask], seed

    for s in levels:                                              # --- B2
        te_mask = speeds == s
        yield "B2_leave1speed", int(s), 0, idx[~te_mask], idx[te_mask], B2_MODEL_SEED

    for name, test_speeds in B3_SPLITS.items():                   # --- B3
        te_mask = np.isin(speeds, test_speeds)
        for seed in b3_seeds:
            yield f"B3_{name}", seed, 0, idx[~te_mask], idx[te_mask], seed


def check_split(protocol, tr, te, speeds):
    """Programmatic leakage checks."""
    assert len(np.intersect1d(tr, te)) == 0, f"{protocol}: row index shared by train and test"
    if protocol.startswith("B"):
        shared = set(speeds[tr]) & set(speeds[te])
        assert not shared, f"{protocol}: speed levels shared by train and test: {shared}"
    if protocol == "B3_extrap_high":
        assert speeds[tr].max() < speeds[te].min()
    if protocol == "B3_extrap_low":
        assert speeds[tr].min() > speeds[te].max()


# ----------------------------------------------------------------------------
def score(y_true, y_pred):
    return {
        "macro_f1": f1_score(y_true, y_pred, average="macro", labels=LABELS, zero_division=0),
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
        "accuracy": accuracy_score(y_true, y_pred),
    }


def run_variant(df, variant, out_dir, seeds, b3_seeds):
    os.makedirs(out_dir, exist_ok=True)
    y = df[TARGET].to_numpy()
    speeds = df[GROUP].to_numpy()
    xyz_hash = pd.util.hash_pandas_object(df[["x", "y", "z"]], index=False).to_numpy()

    splits = list(generate_splits(y, speeds, seeds, b3_seeds))
    n_fits = len(splits) * len(FEATURE_SETS) * len(MODEL_ORDER)
    print(f"[{variant}] {len(df):,} rows, {len(splits)} splits, {n_fits} model fits")

    records = []
    cms = {}
    t0 = time.time()
    for i, (protocol, unit, fold, tr, te, mseed) in enumerate(splits, 1):
        check_split(protocol, tr, te, speeds)
        # share of test rows whose exact (x, y, z) triple also occurs in the training rows
        copy_frac = float(np.isin(xyz_hash[te], xyz_hash[tr]).mean())
        for feat_name, feats in FEATURE_SETS.items():
            Xtr, Xte = df.iloc[tr][feats], df.iloc[te][feats]
            for model_name, model in make_models(mseed).items():
                pred = clone(model).fit(Xtr, y[tr]).predict(Xte)
                rec = dict(variant=variant, features=feat_name, protocol=protocol,
                           unit=unit, fold=fold, model=model_name,
                           n_train=len(tr), n_test=len(te),
                           test_speeds=" ".join(map(str, sorted(set(speeds[te])))),
                           xyz_copy_in_train=copy_frac, **score(y[te], pred))
                records.append(rec)
                key = (protocol, model_name, feat_name)
                cm = confusion_matrix(y[te], pred, labels=LABELS)
                cms[key] = cms.get(key, 0) + cm
        if i % 10 == 0 or i == len(splits):
            print(f"   split {i}/{len(splits)}  ({time.time() - t0:.0f}s)")

    rec_df = pd.DataFrame(records)
    rec_df.to_csv(os.path.join(out_dir, "all_runs.csv"), index=False)

    summary = summarize(rec_df)
    summary.to_csv(os.path.join(out_dir, "summary_table.csv"), index=False)
    save_confusions(cms, out_dir)
    plot_per_speed(rec_df, out_dir)
    plot_protocol_comparison(summary, out_dir)
    return summary


def summarize(rec):
    """Mean +- SD over units. For B1 the folds of one repeat are averaged first."""
    rows = []
    for (feat, proto, model), g in rec.groupby(["features", "protocol", "model"], sort=False):
        per_unit = g.groupby("unit")[METRICS + ["xyz_copy_in_train"]].mean()
        row = dict(features=feat, protocol=proto, model=model, n_units=len(per_unit),
                   mean_test_rows_per_fold=g["n_test"].mean())
        for m in METRICS:
            row[f"{m}_mean"] = per_unit[m].mean()
            row[f"{m}_sd"] = per_unit[m].std(ddof=1) if len(per_unit) > 1 else np.nan
        row["xyz_copy_in_train_mean"] = per_unit["xyz_copy_in_train"].mean()
        rows.append(row)
    out = pd.DataFrame(rows)
    out["model"] = pd.Categorical(out["model"], MODEL_ORDER, ordered=True)
    return out.sort_values(["features", "protocol", "model"]).reset_index(drop=True)


def save_confusions(cms, out_dir):
    d = os.path.join(out_dir, "confusion_matrices")
    os.makedirs(d, exist_ok=True)
    for (protocol, model, feat), cm in cms.items():
        if model.startswith("Dummy"):
            continue
        stem = f"cm_{protocol}_{model.replace(' ', '_')}_{feat}"
        pd.DataFrame(cm, index=[f"true_{l}" for l in LABELS],
                     columns=[f"pred_{l}" for l in LABELS]).to_csv(os.path.join(d, stem + ".csv"))
        norm = cm / cm.sum(axis=1, keepdims=True)           # row-normalised = per-class recall
        fig, ax = plt.subplots(figsize=(4.6, 4))
        ax.imshow(norm, vmin=0, vmax=1, cmap="Blues")
        for r in range(3):
            for c in range(3):
                ax.text(c, r, f"{norm[r, c]:.2f}", ha="center", va="center",
                        color="white" if norm[r, c] > 0.5 else "black")
        ax.set_xticks(range(3), LABELS)
        ax.set_yticks(range(3), LABELS)
        ax.set_xlabel("Predicted wconfid")
        ax.set_ylabel("True wconfid")
        ax.set_title(f"{protocol} | {model} | {feat}\n(rows normalised, pooled over test sets)", fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(d, stem + ".png"), dpi=200)
        plt.close(fig)


def plot_per_speed(rec, out_dir):
    b2 = rec[rec["protocol"] == "B2_leave1speed"]
    for feat, g in b2.groupby("features"):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for model in MODEL_ORDER:
            if model == "Dummy (majority)":
                continue
            s = g[g["model"] == model].sort_values("unit")
            ax.plot(s["unit"], s["macro_f1"], marker="o", ms=3,
                    ls="--" if model.startswith("Dummy") else "-", label=model)
        ax.set_xlabel("Held-out fan speed (%)")
        ax.set_ylabel("Macro F1")
        ax.set_ylim(0, 1)
        ax.set_title(f"Leave-one-speed-out Macro F1 ({feat})")
        ax.grid(alpha=.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"fig_per_speed_macroF1_{feat}.png"), dpi=200)
        plt.close(fig)


def plot_protocol_comparison(summary, out_dir):
    order = ["A_random", "B1_group5fold", "B2_leave1speed",
             "B3_interp", "B3_extrap_low", "B3_extrap_high"]
    models = ["Dummy (uniform)", "Logistic Regression", "Decision Tree", "Random Forest"]
    for feat, g in summary.groupby("features"):
        fig, ax = plt.subplots(figsize=(10, 4.5))
        w = 0.2
        for j, model in enumerate(models):
            vals = [g[(g.protocol == p) & (g.model == model)] for p in order]
            m = [v["macro_f1_mean"].iloc[0] if len(v) else np.nan for v in vals]
            s = [v["macro_f1_sd"].iloc[0] if len(v) else np.nan for v in vals]
            ax.bar(np.arange(len(order)) + (j - 1.5) * w, m, w, yerr=s, capsize=2, label=model)
        ax.set_xticks(range(len(order)), [p.replace("_", "\n", 1) for p in order])
        ax.set_ylabel("Macro F1 (mean ± SD)")
        ax.set_ylim(0, 1)
        ax.set_title(f"Macro F1 by evaluation protocol ({feat})")
        ax.grid(axis="y", alpha=.3)
        ax.legend(fontsize=8, ncol=4)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"fig_protocol_comparison_{feat}.png"), dpi=200)
        plt.close(fig)


# ----------------------------------------------------------------------------
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="accelerometer (1).csv")
    ap.add_argument("--out", default="results")
    ap.add_argument("--variant", choices=["original", "dedup", "both"], default="both")
    ap.add_argument("--quick", action="store_true", help="3 seeds only (smoke test)")
    args = ap.parse_args()

    seeds = SEEDS[:3] if args.quick else SEEDS
    b3_seeds = B3_SEEDS[:2] if args.quick else B3_SEEDS

    df = pd.read_csv(args.data)
    assert list(df.columns) == ["wconfid", "pctid", "x", "y", "z"], df.columns.tolist()
    assert not df.isna().any().any(), "missing values found"
    print("rows:", len(df), "| speeds:", sorted(df[GROUP].unique()))
    print("rows per class:", df[TARGET].value_counts().sort_index().to_dict())
    n_dup = int(df.duplicated().sum())
    print("exact duplicate rows:", n_dup)

    os.makedirs(args.out, exist_ok=True)
    info = dict(
        created=datetime.now().isoformat(timespec="seconds"),
        data_file=os.path.basename(args.data), data_sha256=sha256(args.data),
        n_rows=len(df), n_exact_duplicate_rows=n_dup,
        rows_per_class=df[TARGET].value_counts().sort_index().to_dict(),
        speeds=sorted(int(s) for s in df[GROUP].unique()),
        config=dict(SEEDS=seeds, B3_SEEDS=b3_seeds, B2_MODEL_SEED=B2_MODEL_SEED,
                    N_FOLDS_B1=N_FOLDS_B1, TEST_SIZE_A=TEST_SIZE_A, B3_SPLITS=B3_SPLITS,
                    FEATURE_SETS=FEATURE_SETS, quick=args.quick),
        versions=dict(python=sys.version.split()[0], platform=platform.platform(),
                      numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__,
                      matplotlib=matplotlib.__version__),
    )
    with open(os.path.join(args.out, "run_info.json"), "w") as f:
        json.dump(info, f, indent=2, default=str)

    variants = {"original": df, "dedup": df.drop_duplicates().reset_index(drop=True)}
    todo = ["original", "dedup"] if args.variant == "both" else [args.variant]
    for v in todo:
        summ = run_variant(variants[v], v, os.path.join(args.out, v), seeds, b3_seeds)
        cols = ["features", "protocol", "model", "macro_f1_mean", "macro_f1_sd",
                "balanced_acc_mean", "balanced_acc_sd"]
        print(summ[cols].round(4).to_string(index=False))
    print("Done. Outputs in", args.out)


if __name__ == "__main__":
    main()
