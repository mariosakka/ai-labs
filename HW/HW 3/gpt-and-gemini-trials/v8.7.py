#!/usr/bin/env python3
"""
Rice_Type Robust Pipeline (v8.7)

Improvements over v8.6:
- DOMAIN ADAPTATION: deterministic mean or mean+std matching for selected continuous columns.
- LEAK PROTECTION: train/test can be treated differently (stochastic noise defaults to train-only).
- SPEED OPTION: CV can skip predicting the huge test set; final training predicts test once per seed.
- MORE FEATURES: aspect sin/cos, hillshade range, log1p distance features.
- BETTER SHIFT DIAGNOSTICS: adversarial check uses a holdout AUC (not in-sample).
- MORE METRICS: reports OOF accuracy + logloss.
- PLOTS: per-fold + mean learning curves, confusion matrix, feature importance, predicted test distribution.
  (Optional save-to-disk in output run folder.)

Usage:
  python v8.7.py --config config_v8.7.json
"""

import argparse
import json
import os
import sys
import shutil
import warnings
from datetime import datetime
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import lightgbm as lgb

from sklearn.model_selection import StratifiedKFold, GroupKFold, StratifiedShuffleSplit
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, log_loss
from sklearn.preprocessing import LabelEncoder
from sklearn.cluster import KMeans

warnings.filterwarnings("ignore")

IDCOL = "Id"
TARGET = "Rice_Type"


# -------------------------
# Configuration
# -------------------------
def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def ensure_config(config_path: str, template_path: Optional[str] = None) -> dict:
    if not os.path.exists(config_path):
        if template_path and os.path.exists(template_path):
            shutil.copyfile(template_path, config_path)
            print(f"[Config] Copied template to {config_path}. Edit and re-run.")
            sys.exit(0)
        raise FileNotFoundError(f"Config {config_path} not found.")
    return load_config(config_path)

def make_out_dir() -> str:
    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join("outputs", f"run_{run_ts}")
    os.makedirs(out_dir, exist_ok=True)
    return out_dir

def cfg_get(cfg: dict, path: str, default=None):
    cur = cfg
    for p in path.split("."):
        if not isinstance(cur, dict) or p not in cur:
            return default
        cur = cur[p]
    return cur


# -------------------------
# Plotting Helpers
# -------------------------
def _maybe_savefig(out_dir: str, cfg: dict, name: str) -> None:
    if not bool(cfg_get(cfg, "plots.save_plots", True)):
        return
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name)
    path = os.path.join(out_dir, f"{safe}.png")
    plt.savefig(path, dpi=int(cfg_get(cfg, "plots.dpi", 150)))
    print(f"[Saved Plot] {path}")

def _show_and_close(out_dir: str, cfg: dict, name: str) -> None:
    plt.tight_layout()
    _maybe_savefig(out_dir, cfg, name)
    if bool(cfg_get(cfg, "plots.show_plots", True)):
        plt.show()
    plt.close()

def plot_learning_curves(
    histories: List[Tuple[dict, int]],
    metric: str,
    title: str,
    out_dir: str,
    cfg: dict,
):
    """Plot per-fold curves (faint) + mean curves (bold) and an average best-iter line."""
    if not histories:
        print("[Plots] No learning curves to plot.")
        return

    train_curves: List[List[float]] = []
    valid_curves: List[List[float]] = []
    best_iters: List[int] = []

    for h, bi in histories:
        tr = h.get("train", {}).get(metric, [])
        va = h.get("valid", {}).get(metric, [])
        if tr and va:
            train_curves.append(list(tr))
            valid_curves.append(list(va))
        if bi is not None:
            best_iters.append(int(bi))

    if not train_curves or not valid_curves:
        print("[Plots] Histories missing train/valid curves.")
        return

    max_len = max(max(len(c) for c in train_curves), max(len(c) for c in valid_curves))

    def pad_to(arr_list: List[List[float]], L: int) -> np.ndarray:
        M = np.full((len(arr_list), L), np.nan, dtype=np.float64)
        for i, c in enumerate(arr_list):
            cc = np.asarray(c, dtype=np.float64)
            M[i, : len(cc)] = cc
        return M

    trM = pad_to(train_curves, max_len)
    vaM = pad_to(valid_curves, max_len)
    tr_mean = np.nanmean(trM, axis=0)
    va_mean = np.nanmean(vaM, axis=0)

    plt.figure(figsize=(12, 7))

    # faint per-fold
    for c in train_curves:
        plt.plot(c, color="blue", alpha=0.08, linewidth=1)
    for c in valid_curves:
        plt.plot(c, color="orange", alpha=0.08, linewidth=1)

    # bold mean
    plt.plot(tr_mean, color="blue", linewidth=2.5, label="Train (mean)")
    plt.plot(va_mean, color="orange", linewidth=2.5, label="Valid (mean)")

    if best_iters:
        avg_stop = int(np.mean(best_iters))
        plt.axvline(x=avg_stop, color="red", linestyle="--", linewidth=2, label=f"Avg best_iter ({avg_stop})")

    plt.title(title)
    plt.xlabel("Boosting Round")
    plt.ylabel(metric)
    plt.yscale("log")
    plt.grid(True, alpha=0.3)
    plt.legend()
    _show_and_close(out_dir, cfg, f"learning_curves_{metric}")

def plot_feature_importance(importances: pd.DataFrame, title: str, out_dir: str, cfg: dict):
    plt.figure(figsize=(10, 6))
    sns.barplot(
        data=importances.head(25),
        x="gain",
        y="feature",
        hue="feature",
        palette="viridis",
        legend=False,
    )
    plt.title(title)
    _show_and_close(out_dir, cfg, "feature_importance")

def plot_confusion_matrix_heatmap(y_true, y_pred, classes, title: str, out_dir: str, cfg: dict):
    cm = confusion_matrix(y_true, y_pred)
    cmn = cm.astype("float") / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cmn, annot=True, fmt=".2f", xticklabels=classes, yticklabels=classes, cmap="Blues")
    plt.title(title)
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    _show_and_close(out_dir, cfg, "confusion_matrix")

def plot_target_distribution(y, classes, title: str, out_dir: str, cfg: dict):
    counts = pd.Series(y).value_counts().sort_index()
    plt.figure(figsize=(8, 4))
    sns.barplot(x=classes, y=counts.values, hue=classes, palette="pastel", legend=False)
    plt.title(title)
    _show_and_close(out_dir, cfg, "target_distribution")

def plot_alignment_hist(
    train_before: pd.Series,
    train_after: pd.Series,
    test_s: pd.Series,
    col: str,
    out_dir: str,
    cfg: dict,
):
    plt.figure(figsize=(10, 4))
    bins = int(cfg_get(cfg, "domain_adaptation.plot_bins", 60))
    plt.hist(train_before, bins=bins, alpha=0.4, label="Train (before)")
    plt.hist(train_after, bins=bins, alpha=0.4, label="Train (after)")
    plt.hist(test_s, bins=bins, alpha=0.4, label="Test")
    plt.title(f"Alignment check: {col}")
    plt.legend()
    _show_and_close(out_dir, cfg, f"align_{col}")


# -------------------------
# Feature Engineering
# -------------------------
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # 3D distance to hydrology
    df["Hydro_Dist_3D"] = np.sqrt(
        df["Horizontal_Distance_To_Hydrology"].astype(np.float32) ** 2
        + df["Vertical_Distance_To_Hydrology"].astype(np.float32) ** 2
    ).astype(np.float32)

    # Hillshade summary stats
    hs = df[["Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm"]].astype(np.float32)
    df["Hillshade_Mean"] = hs.mean(axis=1).astype(np.float32)
    df["Hillshade_Range"] = (hs.max(axis=1) - hs.min(axis=1)).astype(np.float32)

    # Aspect as a circle
    rad = np.deg2rad(df["Aspect"].astype(np.float32))
    df["Aspect_sin"] = np.sin(rad).astype(np.float32)
    df["Aspect_cos"] = np.cos(rad).astype(np.float32)

    # Log features for heavy-tailed distances
    for c in [
        "Horizontal_Distance_To_Roadways",
        "Horizontal_Distance_To_Fire_Points",
        "Horizontal_Distance_To_Hydrology",
    ]:
        if c in df.columns:
            df[f"log1p_{c}"] = np.log1p(df[c].clip(lower=0).astype(np.float32)).astype(np.float32)

    return df

def process_data(df: pd.DataFrame) -> pd.DataFrame:
    """Convert one-hots to indices + float32 for continuous."""
    df = df.copy()
    wild_cols = [c for c in df.columns if c.startswith("Wilderness_Area")]
    soil_cols = [c for c in df.columns if c.startswith("Soil_Type")]

    if wild_cols:
        df["Wilderness_Area_Index"] = np.argmax(df[wild_cols].values, axis=1).astype(np.int16) + 1
        df.drop(columns=wild_cols, inplace=True)

    if soil_cols:
        df["Soil_Type_Index"] = np.argmax(df[soil_cols].values, axis=1).astype(np.int16) + 1
        df.drop(columns=soil_cols, inplace=True)

    # cast floats
    fcols = df.select_dtypes(include=[float]).columns
    df[fcols] = df[fcols].astype(np.float32)

    # ensure indices are int
    for c in ("Wilderness_Area_Index", "Soil_Type_Index"):
        if c in df.columns:
            df[c] = df[c].astype(int)

    return df


# -------------------------
# Domain Adaptation (deterministic)
# -------------------------
def align_distributions(train_df: pd.DataFrame, test_df: pd.DataFrame, cfg: dict, out_dir: str) -> pd.DataFrame:
    da = cfg.get("domain_adaptation", {}) or {}
    if not bool(da.get("enabled", True)):
        return train_df

    method = str(da.get("method", "mean")).lower().strip()
    cols = da.get("align_cols") or da.get("align_means") or []
    if not cols:
        return train_df

    clip_q = da.get("clip_quantiles", None)
    plot_alignment = bool(da.get("plot_alignment", False))
    plot_n = int(da.get("plot_sample_n", 150_000))

    out = train_df.copy()

    for col in cols:
        if col not in out.columns or col not in test_df.columns:
            continue
        if not pd.api.types.is_numeric_dtype(out[col]):
            continue

        tr_before = out[col].astype(np.float64)
        te = test_df[col].astype(np.float64)

        tr_mean = float(tr_before.mean())
        te_mean = float(te.mean())
        diff = te_mean - tr_mean

        if method in ("mean_std", "zscore", "mean+std"):
            tr_std = float(tr_before.std(ddof=0))
            te_std = float(te.std(ddof=0))
            if tr_std < 1e-8 or te_std < 1e-8:
                print(f"  [Align] {col}: std too small -> mean shift only ({diff:+.4f})")
                out[col] = (out[col].astype(np.float64) + diff).astype(np.float32)
            else:
                print(
                    f"  [Align] {col}: mean {tr_mean:.2f}->{te_mean:.2f}, std {tr_std:.2f}->{te_std:.2f} (mean+std match)"
                )
                z = (out[col].astype(np.float64) - tr_mean) / tr_std
                out[col] = (z * te_std + te_mean).astype(np.float32)
        else:
            print(f"  [Align] {col}: shifting train by {diff:+.4f} (Train mean {tr_mean:.2f} -> Test mean {te_mean:.2f})")
            out[col] = (out[col].astype(np.float64) + diff).astype(np.float32)

        if clip_q is not None and isinstance(clip_q, (list, tuple)) and len(clip_q) == 2:
            qlo, qhi = float(clip_q[0]), float(clip_q[1])
            if 0.0 <= qlo < qhi <= 1.0:
                lo = float(te.quantile(qlo))
                hi = float(te.quantile(qhi))
                out[col] = out[col].clip(lo, hi).astype(np.float32)

        if plot_alignment:
            # sample for speed
            tr_b = tr_before.sample(n=min(plot_n, len(tr_before)), random_state=42).to_numpy()
            tr_a = out[col].astype(np.float64).sample(n=min(plot_n, len(out)), random_state=42).to_numpy()
            te_s = te.sample(n=min(plot_n, len(te)), random_state=42).to_numpy()
            plot_alignment_hist(tr_b, tr_a, te_s, col, out_dir, cfg)

    return out


# -------------------------
# Leak Protection (train/test aware)
# -------------------------
def apply_leakage_protection(
    df: pd.DataFrame,
    cfg: dict,
    *,
    is_train: bool,
    rng: np.random.Generator,
) -> pd.DataFrame:
    lp = cfg.get("leak_protection", {}) or {}
    df = df.copy()

    # Drop columns (both train/test)
    drop_list = lp.get("drop_columns", []) or []
    if drop_list:
        existing = [c for c in drop_list if c in df.columns]
        if existing:
            df.drop(columns=existing, inplace=True)

    # Apply to test?
    apply_to_test = bool(lp.get("apply_to_test", False))
    if (not is_train) and (not apply_to_test):
        # deterministic-only transforms: blur elevation if requested
        if "Elevation" in df.columns and float(lp.get("elevation_blur_meters", 0.0)) > 0:
            blur_m = float(lp.get("elevation_blur_meters", 0.0))
            df["Elevation"] = (df["Elevation"] / blur_m).round() * blur_m
            df["Elevation"] = df["Elevation"].astype(np.float32)
        return df

    # Elevation blur (deterministic)
    if "Elevation" in df.columns:
        blur_m = float(lp.get("elevation_blur_meters", 0.0))
        if blur_m > 0:
            df["Elevation"] = (df["Elevation"] / blur_m).round() * blur_m

        # Noise (stochastic)
        noise_key = "elevation_noise_std_train" if is_train else "elevation_noise_std_test"
        noise_std = lp.get(noise_key, lp.get("elevation_noise_std", 0.0))
        noise_std = float(noise_std)
        if noise_std > 0:
            df["Elevation"] = (df["Elevation"].astype(np.float32) + rng.normal(0, noise_std, len(df)).astype(np.float32)).astype(np.float32)

    # Soil type swap (stochastic)
    if "Soil_Type_Index" in df.columns:
        swap_key = "soil_type_noise_prob_train" if is_train else "soil_type_noise_prob_test"
        swap_prob = lp.get(swap_key, lp.get("soil_type_noise_prob", 0.0))
        swap_prob = float(swap_prob)
        if swap_prob > 0:
            mask = rng.random(len(df)) < swap_prob
            if mask.any():
                min_s, max_s = int(df["Soil_Type_Index"].min()), int(df["Soil_Type_Index"].max())
                df.loc[mask, "Soil_Type_Index"] = rng.integers(min_s, max_s + 1, size=int(mask.sum()))

    return df


# -------------------------
# Adversarial Leakage Check (holdout AUC)
# -------------------------
def check_adversarial_leakage(train_df: pd.DataFrame, test_df: pd.DataFrame, drop_cols: List[str], cfg: dict):
    print("\n[Adversarial Check] Train-vs-Test separability (holdout AUC)...")

    tr = train_df.drop(columns=drop_cols, errors="ignore").copy()
    te = test_df.drop(columns=drop_cols, errors="ignore").copy()
    tr["is_test"] = 0
    te["is_test"] = 1
    combined = pd.concat([tr, te], axis=0).reset_index(drop=True)

    X = combined.drop(columns=["is_test"])
    y = combined["is_test"].to_numpy(dtype=np.int32)

    # categorical columns (lightgbm)
    cat_cols = [c for c in X.columns if "Index" in c]

    # holdout split
    holdout = float(cfg_get(cfg, "checks.leakage_holdout_frac", 0.2))
    seed = int(cfg_get(cfg, "checks.leakage_seed", 42))
    sss = StratifiedShuffleSplit(n_splits=1, test_size=holdout, random_state=seed)
    tr_idx, va_idx = next(sss.split(np.zeros(len(y)), y))

    dtr = lgb.Dataset(X.iloc[tr_idx], label=y[tr_idx], categorical_feature=cat_cols, free_raw_data=False)
    dva = lgb.Dataset(X.iloc[va_idx], label=y[va_idx], categorical_feature=cat_cols, reference=dtr, free_raw_data=False)

    params = dict(cfg_get(cfg, "checks.leakage_lgb_params", {}))
    params.setdefault("objective", "binary")
    params.setdefault("metric", "auc")
    params.setdefault("verbosity", -1)
    params.setdefault("learning_rate", 0.05)
    params.setdefault("num_leaves", 31)
    params.setdefault("seed", seed)

    num_boost_round = int(cfg_get(cfg, "checks.leakage_num_boost_round", 500))
    early_stopping = int(cfg_get(cfg, "checks.leakage_early_stopping_rounds", 50))

    evals_result = {}
    model = lgb.train(
        params,
        dtr,
        num_boost_round=num_boost_round,
        valid_sets=[dtr, dva],
        valid_names=["train", "valid"],
        callbacks=[
            lgb.early_stopping(early_stopping, verbose=False),
            lgb.log_evaluation(0),
            lgb.record_evaluation(evals_result),
        ],
    )

    bi = int(model.best_iteration) if model.best_iteration else num_boost_round
    p_valid = model.predict(X.iloc[va_idx], num_iteration=bi)
    auc = float(roc_auc_score(y[va_idx], p_valid))
    print(f"[Adversarial Check] Holdout AUC = {auc:.4f} | best_iter={bi}")

    imp = pd.DataFrame({"feature": model.feature_name(), "gain": model.feature_importance("gain")})
    imp = imp.sort_values(by="gain", ascending=False).head(15)
    print("Top leak features (by gain):\n", imp.to_string(index=False))

    return auc, imp


# -------------------------
# CV splitter
# -------------------------
def make_splitter(cfg: dict, X: pd.DataFrame, y: np.ndarray, seed: int):
    strategy = str(cfg_get(cfg, "cv.strategy", "stratified")).lower().strip()
    folds = int(cfg_get(cfg, "cv.folds", 5))

    if strategy == "spatial_group":
        n_clusters = int(cfg_get(cfg, "cv.n_spatial_clusters", 20))
        group_cols = cfg_get(cfg, "cv.spatial_group_cols", None)
        exclude = set(cfg_get(cfg, "cv.spatial_group_exclude_cols", ["Soil_Type_Index", "Wilderness_Area_Index"]) or [])

        if group_cols:
            cols = [c for c in group_cols if c in X.columns and c not in exclude and pd.api.types.is_numeric_dtype(X[c])]
            Xg = X[cols].copy()
        else:
            Xg = X.select_dtypes(include=[np.number]).copy()
            Xg = Xg.drop(columns=[c for c in Xg.columns if c in exclude], errors="ignore")

        Xmat = Xg.to_numpy(dtype=np.float32, copy=False)
        km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
        groups = km.fit_predict(Xmat)

        gkf = GroupKFold(n_splits=folds)
        return gkf.split(X, y, groups)

    # default
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    return skf.split(np.zeros(len(y)), y)


# -------------------------
# Main
# -------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config_v8.7.json")
    args = parser.parse_args()
    cfg = ensure_config(args.config)

    out_dir = make_out_dir()
    print(f"[Run] Output directory: {out_dir}")
    with open(os.path.join(out_dir, "config_used.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=4)

    # RNG for deterministic corruption (if enabled)
    lp_seed = int(cfg_get(cfg, "leak_protection.random_seed", 42))
    rng = np.random.default_rng(lp_seed)

    print("[Load] Loading Data...")
    train = pd.read_csv(cfg["paths"]["train"])
    test = pd.read_csv(cfg["paths"]["test"])
    sample = pd.read_csv(cfg["paths"]["sample_submission"])

    if IDCOL not in train.columns or TARGET not in train.columns:
        raise ValueError(f"Train must contain {IDCOL} and {TARGET}")
    if IDCOL not in test.columns:
        raise ValueError(f"Test must contain {IDCOL}")
    if list(sample.columns) != [IDCOL, TARGET]:
        raise ValueError("sample_submission must have columns: Id,Rice_Type")

    le = LabelEncoder()
    y_raw = le.fit_transform(train[TARGET])
    classes = le.classes_
    num_classes = len(classes)

    # Base features
    train_eng = process_data(add_features(train))
    test_eng = process_data(add_features(test))

    # Domain adaptation (deterministic)
    if "domain_adaptation" in cfg:
        print("[Domain Adaptation] Aligning distributions...")
        train_eng = align_distributions(train_eng, test_eng, cfg, out_dir)

    # Leak protection (train/test-aware)
    print("[Protect] Applying leak protection...")
    train_eng = apply_leakage_protection(train_eng, cfg, is_train=True, rng=rng)
    test_eng = apply_leakage_protection(test_eng, cfg, is_train=False, rng=rng)

    feature_cols = [c for c in train_eng.columns if c not in [TARGET, IDCOL]]
    cat_cols = [c for c in feature_cols if "Index" in c]
    X = train_eng[feature_cols]
    y = y_raw
    X_test = test_eng[feature_cols]

    # Optional: adversarial leakage check
    if bool(cfg_get(cfg, "checks.check_leakage", True)):
        auc, imp = check_adversarial_leakage(train_eng, test_eng, [TARGET, IDCOL], cfg)
        # plot
        if imp is not None and not imp.empty:
            plot_feature_importance(imp.rename(columns={"gain": "gain"}), "Top Train-vs-Test Leak Features", out_dir, cfg)

    # CV settings
    seeds = list(cfg_get(cfg, "cv.seeds", [42]))
    n_folds = int(cfg_get(cfg, "cv.folds", 5))
    predict_test_in_cv = bool(cfg_get(cfg, "run.predict_test_in_cv", False))
    do_final_train = bool(cfg_get(cfg, "final.enabled", True))

    oof_probs_total = np.zeros((len(X), num_classes), dtype=np.float32)
    test_probs = np.zeros((len(X_test), num_classes), dtype=np.float32) if predict_test_in_cv else None

    feature_importance_df = pd.DataFrame()
    histories: List[Tuple[dict, int]] = []
    best_iters_all: List[int] = []

    print(f"\n[Training] CV: {len(seeds)} seeds x {n_folds} folds | predict_test_in_cv={predict_test_in_cv}")
    for seed in seeds:
        splitter = make_splitter(cfg, X, y, seed=int(seed))

        for fold, (tr_idx, va_idx) in enumerate(splitter):
            X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
            y_tr, y_va = y[tr_idx], y[va_idx]

            dtr = lgb.Dataset(X_tr, label=y_tr, categorical_feature=cat_cols, free_raw_data=False)
            dva = lgb.Dataset(X_va, label=y_va, categorical_feature=cat_cols, reference=dtr, free_raw_data=False)

            params = cfg["lgb_params"].copy()
            params["num_class"] = num_classes
            params["seed"] = int(seed)

            evals_result = {}
            model = lgb.train(
                params,
                dtr,
                num_boost_round=int(cfg["train"]["num_boost_round"]),
                valid_sets=[dtr, dva],
                valid_names=["train", "valid"],
                callbacks=[
                    lgb.early_stopping(int(cfg["train"]["early_stopping_rounds"]), verbose=False),
                    lgb.log_evaluation(0),
                    lgb.record_evaluation(evals_result),
                ],
            )

            bi = int(model.best_iteration) if model.best_iteration else int(cfg["train"]["num_boost_round"])
            best_iters_all.append(bi)
            histories.append((evals_result, bi))

            val_p = model.predict(X_va, num_iteration=bi)
            oof_probs_total[va_idx] += val_p.astype(np.float32) / float(len(seeds))

            if predict_test_in_cv:
                test_probs += model.predict(X_test, num_iteration=bi).astype(np.float32) / float(len(seeds) * n_folds)

            fold_imp = pd.DataFrame({"feature": model.feature_name(), "gain": model.feature_importance("gain")})
            feature_importance_df = pd.concat([feature_importance_df, fold_imp], axis=0)

            fold_acc = accuracy_score(y_va, np.argmax(val_p, axis=1))
            sys.stdout.write(f"\r  Seed {seed} Fold {fold+1}/{n_folds} | best_iter={bi} | acc={fold_acc:.4f}   ")
            sys.stdout.flush()

    print("\n[CV] Done.")

    # OOF metrics
    oof_preds = np.argmax(oof_probs_total, axis=1)
    oof_acc = float(accuracy_score(y, oof_preds))
    oof_ll = float(log_loss(y, oof_probs_total, labels=list(range(num_classes))))
    print(f"[OOF] Accuracy={oof_acc:.4f} | LogLoss={oof_ll:.6f}")

    pd.DataFrame([{"oof_accuracy": oof_acc, "oof_logloss": oof_ll}]).to_csv(os.path.join(out_dir, "oof_metrics.csv"), index=False)

    # Plots from CV
    metric_name = str(cfg["lgb_params"].get("metric", "multi_logloss"))
    plot_learning_curves(histories, metric=metric_name, title="Learning Curves (CV)", out_dir=out_dir, cfg=cfg)
    plot_confusion_matrix_heatmap(y, oof_preds, classes, title="Ensembled OOF Confusion Matrix", out_dir=out_dir, cfg=cfg)

    if not feature_importance_df.empty:
        mean_imp = feature_importance_df.groupby("feature")["gain"].mean().reset_index().sort_values("gain", ascending=False)
        mean_imp.to_csv(os.path.join(out_dir, "feature_importance_mean.csv"), index=False)
        plot_feature_importance(mean_imp, title="Average Feature Importance (CV)", out_dir=out_dir, cfg=cfg)

    # Final training (predict test ONCE per seed)
    final_test_probs = None
    if not predict_test_in_cv:
        if not do_final_train:
            print("[Final] Disabled (final.enabled=false). No submission generated.")
            return

        # choose final iters
        iters_policy = str(cfg_get(cfg, "final.iters_policy", "from_cv")).lower().strip()
        iters_scale = float(cfg_get(cfg, "final.iters_scale", 1.05))
        iters_min = int(cfg_get(cfg, "final.iters_min", 500))

        final_num_boost_round = int(cfg["train"]["num_boost_round"])
        if iters_policy == "from_cv" and best_iters_all:
            med = float(np.median(np.array(best_iters_all, dtype=np.float64)))
            final_num_boost_round = max(iters_min, int(round(med * iters_scale)))
        print(f"[Final] num_boost_round={final_num_boost_round} (policy={iters_policy})")

        final_seeds = list(cfg_get(cfg, "final.seeds", seeds))
        final_test_probs = np.zeros((len(X_test), num_classes), dtype=np.float32)

        dfull = lgb.Dataset(X, label=y, categorical_feature=cat_cols, free_raw_data=False)

        for seed in final_seeds:
            params = cfg["lgb_params"].copy()
            params["num_class"] = num_classes
            params["seed"] = int(seed)

            model = lgb.train(
                params,
                dfull,
                num_boost_round=final_num_boost_round,
                valid_sets=[dfull],
                valid_names=["train"],
                callbacks=[lgb.log_evaluation(0)],
            )

            pred = model.predict(X_test, num_iteration=final_num_boost_round).astype(np.float32)
            final_test_probs += pred / float(len(final_seeds))

        test_probs = final_test_probs

    # Submission
    assert test_probs is not None, "Internal error: test probabilities not computed."

    submission = sample.copy()
    submission[TARGET] = le.inverse_transform(np.argmax(test_probs, axis=1))
    sub_path = os.path.join(out_dir, "submission.csv")
    submission.to_csv(sub_path, index=False)
    print(f"[Saved] Submission -> {sub_path}")

    plot_target_distribution(submission[TARGET], classes, "Predicted Test Distribution", out_dir, cfg)

if __name__ == "__main__":
    main()
