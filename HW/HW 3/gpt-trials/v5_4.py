#!/usr/bin/env python3
"""
Rice_Type Kaggle Pipeline — LightGBM ONLY (v5.3.1-lgb)

Why this exists:
- You asked for a "full pipeline but only LGB", keeping:
  - covariate shift correction (importance weighting via adversarial validation)
  - label shift correction (Saerens et al. EM prior correction)
  - 4–5 seeds
  - rich diagnostics (learning curves, confusion matrix, feature importance, shift plots)
- Plots are ALWAYS SAVED to the output folder and DO NOT BLOCK execution.

Key outputs (in outputs/run_YYYYMMDD_HHMMSS/):
- run_log.txt
- config_used.json
- lgb_oof_metrics.csv
- lgb_best_iters.csv
- covshift_stats.csv (+ plots)
- learning_curves_lgb.png
- confusion_matrix_lgb.png
- feature_importance_lgb.png
- predicted_class_distribution_*.csv (+ plot)
- submission_cv.csv / submission_final.csv / submission_blend.csv (depending on config)
- test_proba_cv.npy / test_proba_final.npy / test_proba_blend.npy

Run:
  python rice_lgb_only_v5_3_1.py --config config_lgb_only_v5_3_1.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import shutil
import gc
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Non-blocking plots: force non-interactive backend before importing pyplot.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import lightgbm as lgb

from sklearn.model_selection import StratifiedKFold, GroupKFold, StratifiedShuffleSplit
from sklearn.metrics import (
    accuracy_score, log_loss, confusion_matrix, classification_report, roc_auc_score
)
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


IDCOL = "Id"
TARGET = "Rice_Type"


# -------------------------
# Utilities
# -------------------------

def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    if not isinstance(obj, dict):
        raise ValueError("Config JSON must be a single object/dict.")
    return obj

def ensure_config(config_path: str, template_path: Optional[str] = None) -> dict:
    if os.path.exists(config_path):
        cfg = load_json(config_path)
        print(f"[Config] Loaded: {config_path}")
        return cfg

    if template_path and os.path.exists(template_path):
        os.makedirs(os.path.dirname(config_path) or ".", exist_ok=True)
        shutil.copyfile(template_path, config_path)
        print(f"[Config] Missing. Copied template to: {config_path}")
        print("[STOP] Edit config and re-run.")
        sys.exit(0)

    raise FileNotFoundError(f"Config not found: {config_path}")

def cfg_get(cfg: dict, path: str, default=None):
    cur = cfg
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur

class Tee:
    def __init__(self, *streams):
        self.streams = streams
    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()
    def flush(self):
        for s in self.streams:
            s.flush()

def make_out_dir(base_dir: str = "outputs") -> str:
    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(base_dir, f"run_{run_ts}")
    os.makedirs(out_dir, exist_ok=True)
    return out_dir

def save_json(obj: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)

def save_csv(df: pd.DataFrame, path: str) -> None:
    df.to_csv(path, index=False)

def finalize_plot(out_path: str, title: Optional[str] = None, dpi: int = 140) -> None:
    if title:
        try:
            plt.title(title)
        except Exception:
            pass
    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi)
    plt.close()

def seed_everything(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)

def ensure_proba(P: np.ndarray, K: int, name: str, clip: float = 1e-15) -> np.ndarray:
    P = np.asarray(P, dtype=np.float64)
    if P.ndim != 2 or P.shape[1] != K:
        raise ValueError(f"[{name}] proba shape must be (n,{K}); got {P.shape}")
    if not np.isfinite(P).all():
        raise ValueError(f"[{name}] proba has NaN/Inf")
    # clip small negatives / >1 drift
    P = np.clip(P, clip, 1.0)
    row_sum = P.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0.0] = 1.0
    P = P / row_sum
    return P.astype(np.float32)


# -------------------------
# Feature Engineering
# -------------------------

CONT_COLS = [
    "Elevation", "Aspect", "Slope",
    "Horizontal_Distance_To_Hydrology", "Vertical_Distance_To_Hydrology",
    "Horizontal_Distance_To_Roadways",
    "Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm",
    "Horizontal_Distance_To_Fire_Points",
]

def add_cat_indices_from_onehot(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    wild_cols = [c for c in df.columns if c.startswith("Wilderness_Area")]
    soil_cols = [c for c in df.columns if c.startswith("Soil_Type")]

    if wild_cols:
        w = df[wild_cols].to_numpy(dtype=np.uint8, copy=False)
        # allow NaNs treated as 0
        w = np.nan_to_num(w, nan=0.0).astype(np.uint8)
        s = w.sum(axis=1)
        if not np.all(s == 1):
            # still proceed but warn; Kaggle data should be clean
            bad = int(np.sum(s != 1))
            print(f"[WARN] Wilderness one-hot has {bad} rows with sum!=1 (will argmax anyway).")
        df["Wilderness_Area_Index"] = (np.argmax(w, axis=1) + 1).astype(np.int16)
        df.drop(columns=wild_cols, inplace=True)

    if soil_cols:
        s = df[soil_cols].to_numpy(dtype=np.uint8, copy=False)
        s = np.nan_to_num(s, nan=0.0).astype(np.uint8)
        ss = s.sum(axis=1)
        if not np.all(ss == 1):
            bad = int(np.sum(ss != 1))
            print(f"[WARN] Soil one-hot has {bad} rows with sum!=1 (will argmax anyway).")
        df["Soil_Type_Index"] = (np.argmax(s, axis=1) + 1).astype(np.int16)
        df.drop(columns=soil_cols, inplace=True)

    return df

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Stable float32 conversion for continuous columns
    for c in CONT_COLS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype(np.float32)

    # Geometry
    if ("Horizontal_Distance_To_Hydrology" in df.columns) and ("Vertical_Distance_To_Hydrology" in df.columns):
        df["Hydro_Distance_3D"] = np.sqrt(
            df["Horizontal_Distance_To_Hydrology"].astype(np.float32) ** 2
            + df["Vertical_Distance_To_Hydrology"].astype(np.float32) ** 2
        ).astype(np.float32)

    # Hillshade aggregates
    hs = ["Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm"]
    if all(c in df.columns for c in hs):
        df["Hillshade_Mean"] = df[hs].mean(axis=1).astype(np.float32)
        df["Hillshade_Range"] = (df[hs].max(axis=1) - df[hs].min(axis=1)).astype(np.float32)

    # Cyclical aspect
    if "Aspect" in df.columns:
        rad = np.deg2rad(df["Aspect"].astype(np.float32))
        df["Aspect_sin"] = np.sin(rad).astype(np.float32)
        df["Aspect_cos"] = np.cos(rad).astype(np.float32)

    # log1p on heavy-tailed distance-like cols
    for c in [
        "Horizontal_Distance_To_Roadways",
        "Horizontal_Distance_To_Fire_Points",
        "Horizontal_Distance_To_Hydrology",
    ]:
        if c in df.columns:
            x = pd.to_numeric(df[c], errors="coerce").astype(np.float32)
            df[f"log1p_{c}"] = np.log1p(np.clip(x, 0, None)).astype(np.float32)

    return df

def basic_impute(train: pd.DataFrame, test: pd.DataFrame, cat_cols: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    train = train.copy()
    test = test.copy()

    # numeric columns: median from train
    for c in train.columns:
        if c in (IDCOL, TARGET):
            continue
        if c in cat_cols:
            # categorical columns: fill with mode
            mode = train[c].mode(dropna=True)
            fill = int(mode.iloc[0]) if len(mode) else 0
            train[c] = train[c].fillna(fill).astype(np.int16)
            test[c] = test[c].fillna(fill).astype(np.int16)
        else:
            if pd.api.types.is_numeric_dtype(train[c]):
                med = float(np.nanmedian(train[c].to_numpy(dtype=np.float64)))
                train[c] = train[c].fillna(med).astype(np.float32)
                test[c] = test[c].fillna(med).astype(np.float32)
            else:
                # fallback
                train[c] = train[c].fillna(0)
                test[c] = test[c].fillna(0)
    return train, test


# -------------------------
# Domain Adaptation (deterministic)
# -------------------------

def align_train_to_test(train: pd.DataFrame, test: pd.DataFrame, cfg: dict, out_dir: str) -> pd.DataFrame:
    da = cfg.get("domain_adaptation", {})
    if not bool(da.get("enabled", False)):
        return train

    method = str(da.get("method", "mean")).lower()
    cols = list(da.get("cols", []))
    qclip = da.get("clip_quantiles", None)
    verbose = bool(da.get("verbose", True))

    stats_rows = []
    out = train.copy()

    for col in cols:
        if col not in out.columns or col not in test.columns:
            continue

        tr = out[col].astype(np.float64).to_numpy()
        te = test[col].astype(np.float64).to_numpy()

        tr_mu = float(np.nanmean(tr))
        te_mu = float(np.nanmean(te))
        tr_sd = float(np.nanstd(tr) + 1e-12)
        te_sd = float(np.nanstd(te) + 1e-12)

        x = out[col].astype(np.float64)

        if method == "mean":
            x2 = x + (te_mu - tr_mu)
        elif method in ("mean_std", "zscore", "mean+std"):
            x2 = (x - tr_mu) / tr_sd * te_sd + te_mu
        else:
            raise ValueError(f"Unknown domain_adaptation.method={method}")

        # optional clip to test quantiles
        if qclip and isinstance(qclip, (list, tuple)) and len(qclip) == 2:
            lo_q, hi_q = float(qclip[0]), float(qclip[1])
            lo = float(np.quantile(te[np.isfinite(te)], lo_q))
            hi = float(np.quantile(te[np.isfinite(te)], hi_q))
            x2 = x2.clip(lo, hi)

        out[col] = x2.astype(np.float32)

        tr2 = out[col].astype(np.float64).to_numpy()
        tr2_mu = float(np.nanmean(tr2))
        tr2_sd = float(np.nanstd(tr2) + 1e-12)

        if verbose:
            if method == "mean":
                print(f"[Align] {col}: mean {tr_mu:.2f}->{te_mu:.2f} (shift {te_mu-tr_mu:+.2f})")
            else:
                print(f"[Align] {col}: mean {tr_mu:.2f}->{te_mu:.2f}, std {tr_sd:.2f}->{te_sd:.2f} (mean+std match)")

        stats_rows.append({
            "feature": col,
            "method": method,
            "train_mean_before": tr_mu,
            "train_std_before": tr_sd,
            "test_mean": te_mu,
            "test_std": te_sd,
            "train_mean_after": tr2_mu,
            "train_std_after": tr2_sd,
        })

    if stats_rows:
        df = pd.DataFrame(stats_rows)
        save_csv(df, os.path.join(out_dir, "domain_adaptation_stats.csv"))

    return out


# -------------------------
# Label Shift (EM)
# -------------------------

def estimate_test_prior_em(proba: np.ndarray, pi_train: np.ndarray, max_iter: int, tol: float, clip: float) -> np.ndarray:
    P = np.clip(proba.astype(np.float64), clip, 1.0)
    pi_t = pi_train.astype(np.float64).copy()
    for _ in range(int(max_iter)):
        ratio = pi_t / np.clip(pi_train, clip, None)
        Q = P * ratio[None, :]
        Q_sum = Q.sum(axis=1, keepdims=True)
        Q_sum[Q_sum == 0.0] = 1.0
        Q = Q / Q_sum
        new_pi_t = Q.mean(axis=0)
        if float(np.max(np.abs(new_pi_t - pi_t))) < float(tol):
            pi_t = new_pi_t
            break
        pi_t = new_pi_t
    pi_t = pi_t / np.sum(pi_t)
    return pi_t.astype(np.float32)

def apply_label_shift(proba: np.ndarray, pi_train: np.ndarray, pi_test: np.ndarray, clip: float) -> np.ndarray:
    P = np.clip(proba.astype(np.float64), clip, 1.0)
    ratio = (pi_test / np.clip(pi_train, clip, None)).astype(np.float64)
    adj = P * ratio[None, :]
    adj_sum = adj.sum(axis=1, keepdims=True)
    adj_sum[adj_sum == 0.0] = 1.0
    adj = adj / adj_sum
    return adj.astype(np.float32)

def maybe_label_shift(cfg: dict, proba: np.ndarray, pi_train: np.ndarray, name: str, out_dir: str) -> np.ndarray:
    ls = cfg.get("label_shift", {})
    if not bool(ls.get("enabled", False)):
        return proba

    max_iter = int(ls.get("max_iter", 200))
    tol = float(ls.get("tol", 1e-8))
    clip = float(ls.get("clip", 1e-15))

    pi_test = estimate_test_prior_em(proba, pi_train=pi_train, max_iter=max_iter, tol=tol, clip=clip)
    print(f"[LabelShift] {name}: estimated pi_test={np.round(pi_test, 6)}")

    # Save priors
    df = pd.DataFrame({
        "class": list(range(len(pi_train))),
        "pi_train": pi_train.astype(float),
        "pi_test_est": pi_test.astype(float),
    })
    save_csv(df, os.path.join(out_dir, f"label_shift_priors_{name}.csv"))

    out = apply_label_shift(proba, pi_train=pi_train, pi_test=pi_test, clip=clip)
    return ensure_proba(out, K=len(pi_train), name=f"{name}/label_shift", clip=clip)


# -------------------------
# Covariate Shift weights (adversarial validation)
# -------------------------

def compute_covshift_weights(
    cfg: dict,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    cat_cols: List[str],
    out_dir: str,
) -> Tuple[np.ndarray, Dict[str, float]]:
    cov = cfg.get("covshift", {})
    if not bool(cov.get("enabled", False)):
        return np.ones(len(X_train), dtype=np.float32), {"enabled": 0}

    # Sampling strategy for domain classifier
    sampling = str(cov.get("sampling", "balanced")).lower()
    max_train = cov.get("max_train_rows", None)
    max_test = cov.get("max_test_rows", None)
    seed = int(cov.get("seed", 777))

    rng = np.random.RandomState(seed)

    ntr = len(X_train)
    nte = len(X_test)

    tr_idx = np.arange(ntr)
    te_idx = np.arange(nte)

    if max_train is not None:
        m = min(ntr, int(max_train))
        tr_idx = rng.choice(tr_idx, size=m, replace=False)

    if sampling == "balanced":
        # pick same number of test rows as train sample (or as many as available)
        m = len(tr_idx)
        m2 = min(nte, m) if max_test is None else min(nte, int(max_test), m)
        te_idx = rng.choice(te_idx, size=m2, replace=False)
    else:
        # unbalanced (use max_test if present)
        if max_test is not None:
            m2 = min(nte, int(max_test))
            te_idx = rng.choice(te_idx, size=m2, replace=False)

    Xtr_s = X_train.iloc[tr_idx].copy()
    Xte_s = X_test.iloc[te_idx].copy()

    y_dom = np.concatenate([np.zeros(len(Xtr_s), dtype=np.int32), np.ones(len(Xte_s), dtype=np.int32)])
    X_dom = pd.concat([Xtr_s, Xte_s], axis=0, ignore_index=True)

    # Domain priors factor
    alpha = float(len(Xte_s)) / float(len(Xtr_s) + len(Xte_s))  # P(test) in domain training set
    prior_factor = (1.0 - alpha) / max(alpha, 1e-12)

    # Split domain data
    sss = StratifiedShuffleSplit(n_splits=1, test_size=float(cov.get("val_frac", 0.2)), random_state=seed)
    tr_i, va_i = next(sss.split(np.zeros(len(y_dom)), y_dom))

    params = dict(cov.get("lgb_params", {}))
    params.setdefault("objective", "binary")
    params.setdefault("metric", "auc")
    params.setdefault("verbosity", -1)
    params.setdefault("num_threads", -1)
    params.setdefault("force_row_wise", True)

    # Build datasets
    dtr = lgb.Dataset(
        X_dom.iloc[tr_i],
        label=y_dom[tr_i],
        categorical_feature=cat_cols,
        free_raw_data=False,
    )
    dva = lgb.Dataset(
        X_dom.iloc[va_i],
        label=y_dom[va_i],
        categorical_feature=cat_cols,
        free_raw_data=False,
    )

    evals_result: Dict[str, Dict[str, List[float]]] = {}
    booster = lgb.train(
        params,
        dtr,
        num_boost_round=int(cov.get("num_boost_round", 2500)),
        valid_sets=[dtr, dva],
        valid_names=["train", "valid"],
        callbacks=[
            lgb.early_stopping(int(cov.get("early_stopping_rounds", 150)), verbose=False),
            lgb.log_evaluation(int(cov.get("log_every", 200))),
            lgb.record_evaluation(evals_result),
        ],
    )

    bi = int(booster.best_iteration) if booster.best_iteration else int(cov.get("num_boost_round", 2500))
    p_va = booster.predict(X_dom.iloc[va_i], num_iteration=bi)
    adv_auc = float(roc_auc_score(y_dom[va_i], p_va))
    print(f"[CovShift] adversarial AUC(train vs test)={adv_auc:.6f} | best_iter={bi} | alpha={alpha:.4f} | factor={(prior_factor):.4f}")

    # Compute weights for ALL training rows
    p_tr = booster.predict(X_train, num_iteration=bi)
    eps = 1e-6
    p_tr = np.clip(p_tr, eps, 1 - eps)

    # density ratio p_test/p_train
    w = (prior_factor * (p_tr / (1.0 - p_tr))).astype(np.float64)

    # normalize mean=1, then clip, then (optionally) renormalize again
    w = w / np.mean(w)
    clip_min = float(cov.get("clip_min", 0.2))
    clip_max = float(cov.get("clip_max", 5.0))
    w = np.clip(w, clip_min, clip_max)

    if bool(cov.get("renormalize_after_clip", True)):
        w = w / np.mean(w)

    w = w.astype(np.float32)

    stats = {
        "enabled": 1,
        "adv_auc": adv_auc,
        "best_iter": bi,
        "alpha": alpha,
        "prior_factor": prior_factor,
        "w_mean": float(np.mean(w)),
        "w_std": float(np.std(w)),
        "w_min": float(np.min(w)),
        "w_max": float(np.max(w)),
        "sampling": sampling,
        "n_dom_train": int(len(Xtr_s)),
        "n_dom_test": int(len(Xte_s)),
    }

    save_csv(pd.DataFrame([stats]), os.path.join(out_dir, "covshift_stats.csv"))

    # Plot weight histogram
    if bool(cov.get("plot_hist", True)):
        plt.figure(figsize=(8, 4))
        plt.hist(w, bins=80)
        finalize_plot(os.path.join(out_dir, "covshift_weight_hist.png"), title="CovShift weights histogram", dpi=int(cfg_get(cfg, "plots.dpi", 140)))

        plt.figure(figsize=(8, 4))
        plt.hist(np.log1p(w), bins=80)
        finalize_plot(os.path.join(out_dir, "covshift_weight_hist_log1p.png"), title="CovShift weights histogram (log1p)", dpi=int(cfg_get(cfg, "plots.dpi", 140)))

    # Plot adversarial learning curve if available
    try:
        tr_auc = evals_result.get("train", {}).get("auc", [])
        va_auc = evals_result.get("valid", {}).get("auc", [])
        if tr_auc and va_auc:
            plt.figure(figsize=(9, 5))
            plt.plot(tr_auc, label="train AUC")
            plt.plot(va_auc, label="valid AUC")
            plt.axvline(bi, linestyle="--", linewidth=1, label=f"best_iter={bi}")
            plt.legend()
            plt.grid(True)
            finalize_plot(os.path.join(out_dir, "covshift_adversarial_curve.png"), title="Adversarial training curve (AUC)", dpi=int(cfg_get(cfg, "plots.dpi", 140)))
    except Exception:
        pass

    # Optional feature importance for adversarial model
    if bool(cov.get("plot_feature_importance", True)):
        imp = pd.DataFrame({
            "feature": booster.feature_name(),
            "gain": booster.feature_importance(importance_type="gain"),
        }).sort_values("gain", ascending=False)
        imp.to_csv(os.path.join(out_dir, "covshift_feature_importance.csv"), index=False)

        topn = int(cov.get("fi_topn", 30))
        plt.figure(figsize=(10, max(4, int(topn * 0.22))))
        top = imp.head(topn).iloc[::-1]
        plt.barh(top["feature"], top["gain"])
        finalize_plot(os.path.join(out_dir, "covshift_feature_importance.png"), title="Adversarial feature importance (gain)", dpi=int(cfg_get(cfg, "plots.dpi", 140)))

    # Safety gate (optional): if adversarial AUC is "too perfect", weights may be brittle
    disable_above = cov.get("disable_if_adv_auc_above", None)
    if disable_above is not None and adv_auc >= float(disable_above):
        action = str(cov.get("disable_action", "warn_only")).lower()
        msg = f"[CovShift] WARNING: adv_auc={adv_auc:.6f} >= {float(disable_above):.3f} (very separable)."
        if action == "disable":
            print(msg + " Disabling covshift weights (using all-ones).")
            w = np.ones(len(X_train), dtype=np.float32)
            stats["disabled_due_to_auc"] = 1
            save_csv(pd.DataFrame([stats]), os.path.join(out_dir, "covshift_stats.csv"))
        else:
            print(msg + " Proceeding anyway (warn_only).")

    return w, stats


# -------------------------
# Plot helpers
# -------------------------

def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, out_path: str, title: str, dpi: int):
    cm = confusion_matrix(y_true, y_pred)
    cmn = cm.astype(np.float64) / np.clip(cm.sum(axis=1, keepdims=True), 1, None)

    plt.figure(figsize=(7, 6))
    plt.imshow(cmn, aspect="auto")
    plt.colorbar()
    plt.xticks(range(cmn.shape[1]), [str(i) for i in range(cmn.shape[1])], rotation=45)
    plt.yticks(range(cmn.shape[0]), [str(i) for i in range(cmn.shape[0])])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    for i in range(cmn.shape[0]):
        for j in range(cmn.shape[1]):
            plt.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=8)
    finalize_plot(out_path, title=title, dpi=dpi)

def plot_learning_curves(train_curves: List[List[float]], valid_curves: List[List[float]], best_iters: List[int], out_path: str, title: str, dpi: int):
    if not train_curves or not valid_curves:
        return
    L = max(max(len(x) for x in train_curves), max(len(x) for x in valid_curves))
    def pad(curves):
        M = np.full((len(curves), L), np.nan, dtype=np.float64)
        for i, c in enumerate(curves):
            c = np.asarray(c, dtype=np.float64)
            M[i, :len(c)] = c
        return M
    tr = pad(train_curves)
    va = pad(valid_curves)
    tr_mean = np.nanmean(tr, axis=0)
    va_mean = np.nanmean(va, axis=0)

    plt.figure(figsize=(10, 6))
    # faint individual curves
    for c in train_curves:
        plt.plot(c, alpha=0.08, linewidth=1)
    for c in valid_curves:
        plt.plot(c, alpha=0.08, linewidth=1)

    # bold means
    plt.plot(tr_mean, linewidth=2, label="train mean")
    plt.plot(va_mean, linewidth=2, label="valid mean")
    if best_iters:
        med = int(np.median(best_iters))
        plt.axvline(med, linestyle="--", linewidth=1, label=f"median best_iter={med}")
    plt.yscale("log")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.xlabel("Iteration")
    plt.ylabel("multi_logloss")
    finalize_plot(out_path, title=title, dpi=dpi)

def plot_feature_importance(imp: pd.DataFrame, out_path: str, title: str, dpi: int, topn: int = 30):
    if imp.empty:
        return
    top = imp.sort_values("gain", ascending=False).head(topn).iloc[::-1]
    plt.figure(figsize=(10, max(4, int(topn * 0.22))))
    plt.barh(top["feature"], top["gain"])
    finalize_plot(out_path, title=title, dpi=dpi)

def plot_pred_distribution(pred_labels_1based: np.ndarray, out_csv: str, out_png: str, title: str, dpi: int):
    s = pd.Series(pred_labels_1based).value_counts().sort_index()
    df = pd.DataFrame({"Rice_Type": s.index.astype(int), "count": s.values.astype(int)})
    save_csv(df, out_csv)

    plt.figure(figsize=(8, 4))
    plt.bar(df["Rice_Type"].astype(str), df["count"].values)
    plt.xlabel("Predicted class")
    plt.ylabel("Count")
    finalize_plot(out_png, title=title, dpi=dpi)


# -------------------------
# CV strategy (stratified vs spatial_group)
# -------------------------

def make_splitter(cfg: dict, X: pd.DataFrame, y: np.ndarray) -> Tuple[str, object, Optional[np.ndarray]]:
    strategy = str(cfg_get(cfg, "cv.strategy", "stratified")).lower()
    folds = int(cfg_get(cfg, "cv.folds", 5))

    if strategy == "stratified":
        return "stratified", StratifiedKFold(n_splits=folds, shuffle=True), None

    if strategy != "spatial_group":
        raise ValueError(f"Unknown cv.strategy={strategy}")

    n_clusters = int(cfg_get(cfg, "cv.n_spatial_clusters", 20))
    cols = list(cfg_get(cfg, "cv.spatial_group_cols", []))
    exclude = set(cfg_get(cfg, "cv.spatial_group_exclude_cols", []))
    cols = [c for c in cols if c in X.columns and c not in exclude]

    if not cols:
        raise ValueError("[spatial_group] No valid spatial_group_cols found in X.")

    seed = int(cfg_get(cfg, "cv.spatial_group_seed", 42))

    # Scale for KMeans stability
    scaler = StandardScaler()
    Z = scaler.fit_transform(X[cols].astype(np.float64).to_numpy())
    km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
    groups = km.fit_predict(Z)

    return "spatial_group", GroupKFold(n_splits=folds), groups


# -------------------------
# LightGBM train/predict
# -------------------------

def lgb_train_one_fold(
    params: dict,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
    cat_cols: List[str],
    sample_weight_tr: Optional[np.ndarray],
    num_boost_round: int,
    early_stopping_rounds: int,
    log_every: int,
) -> Tuple[lgb.Booster, int, Dict]:
    dtr = lgb.Dataset(
        X_tr,
        label=y_tr,
        weight=sample_weight_tr,
        categorical_feature=cat_cols,
        free_raw_data=False,
    )
    dva = lgb.Dataset(
        X_va,
        label=y_va,
        categorical_feature=cat_cols,
        free_raw_data=False,
    )

    evals_result = {}
    booster = lgb.train(
        params,
        dtr,
        num_boost_round=num_boost_round,
        valid_sets=[dtr, dva],
        valid_names=["train", "valid"],
        callbacks=[
            lgb.early_stopping(early_stopping_rounds, verbose=False),
            lgb.log_evaluation(log_every),
            lgb.record_evaluation(evals_result),
        ],
    )

    bi = int(booster.best_iteration) if booster.best_iteration else int(num_boost_round)
    return booster, bi, evals_result

def predict_proba_in_chunks(booster: lgb.Booster, X: pd.DataFrame, num_iteration: int, chunk_size: int) -> np.ndarray:
    out = []
    for s in range(0, len(X), chunk_size):
        e = min(len(X), s + chunk_size)
        p = booster.predict(X.iloc[s:e], num_iteration=num_iteration)
        out.append(p.astype(np.float32))
    return np.vstack(out)


# -------------------------
# Main
# -------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_lgb_only_v5_3_1.json")
    args = ap.parse_args()

    cfg = ensure_config(args.config)

    out_dir = make_out_dir(base_dir=str(cfg_get(cfg, "paths.out_dir_base", "outputs")))
    os.makedirs(out_dir, exist_ok=True)

    # Logging tee
    log_path = os.path.join(out_dir, "run_log.txt")
    log_f = open(log_path, "w", encoding="utf-8")
    sys.stdout = Tee(sys.stdout, log_f)
    sys.stderr = Tee(sys.stderr, log_f)

    print(f"[Run] out_dir={out_dir}")
    save_json(cfg, os.path.join(out_dir, "config_used.json"))

    dpi = int(cfg_get(cfg, "plots.dpi", 140))
    chunk_size = int(cfg_get(cfg, "predict.chunk_size", 250000))

    # Load
    train = pd.read_csv(cfg["paths"]["train"])
    test = pd.read_csv(cfg["paths"]["test"])
    sample = pd.read_csv(cfg["paths"]["sample_submission"])

    assert IDCOL in train.columns and TARGET in train.columns
    assert IDCOL in test.columns
    assert list(sample.columns) == [IDCOL, TARGET]
    if len(test) != len(sample):
        raise RuntimeError(f"len(test)={len(test)} != len(sample)={len(sample)}")

    # Target to 0..K-1
    y_raw = pd.to_numeric(train[TARGET], errors="coerce").astype(int)
    # expect 1..K
    K = int(y_raw.nunique())
    y = (y_raw - 1).astype(int).to_numpy()
    pi_train = (np.bincount(y, minlength=K).astype(np.float64) / len(y)).astype(np.float32)

    # Feature prep
    tr0 = add_features(add_cat_indices_from_onehot(train))
    te0 = add_features(add_cat_indices_from_onehot(test))

    cat_cols = [c for c in ["Wilderness_Area_Index", "Soil_Type_Index"] if c in tr0.columns]

    # Domain adaptation before anything else (deterministic)
    tr0 = align_train_to_test(tr0, te0, cfg, out_dir=out_dir)

    # Drop id/target to build X
    feature_cols = [c for c in tr0.columns if c not in (IDCOL, TARGET)]
    X = tr0[feature_cols].copy()
    X_test = te0[feature_cols].copy()

    # Impute
    X, X_test = basic_impute(X, X_test, cat_cols=cat_cols)

    # Cast cat cols to int, keep numeric float32
    for c in cat_cols:
        X[c] = X[c].astype(np.int16)
        X_test[c] = X_test[c].astype(np.int16)

    # Covariate shift weights (for training rows)
    sample_weight, cov_stats = compute_covshift_weights(cfg, X_train=X, X_test=X_test, cat_cols=cat_cols, out_dir=out_dir)
    if int(cov_stats.get("enabled", 0)) == 1:
        print(f"[CovShift] weights: mean={cov_stats['w_mean']:.4f} std={cov_stats['w_std']:.4f} min={cov_stats['w_min']:.4f} max={cov_stats['w_max']:.4f}")

    # -------------------------
    # CV
    # -------------------------
    do_cv = bool(cfg_get(cfg, "run.do_cv", True))
    cv_predict_test = bool(cfg_get(cfg, "cv.predict_test", True))
    oof = np.zeros((len(X), K), dtype=np.float32)
    oof_counts = np.zeros(len(X), dtype=np.int32)
    test_proba_cv = np.zeros((len(X_test), K), dtype=np.float32) if (do_cv and cv_predict_test) else None

    best_iters_all: List[int] = []
    train_curves: List[List[float]] = []
    valid_curves: List[List[float]] = []
    fi_accum = np.zeros(len(feature_cols), dtype=np.float64)

    if do_cv:
        cv_seeds = list(cfg_get(cfg, "cv.seeds", [42]))
        folds = int(cfg_get(cfg, "cv.folds", 5))

        split_name, splitter, groups = make_splitter(cfg, X, y)
        total_splits = len(cv_seeds) * folds
        print(f"[CV] strategy={split_name} | total_splits={total_splits}")

        # params
        params = dict(cfg["lgb"]["params"])
        params["objective"] = "multiclass"
        params["metric"] = "multi_logloss"
        params["num_class"] = K

        num_boost_round = int(cfg_get(cfg, "lgb.cv.num_boost_round", 12000))
        es = int(cfg_get(cfg, "lgb.cv.early_stopping_rounds", 250))
        log_every = int(cfg_get(cfg, "lgb.cv.log_every", 200))

        for seed in cv_seeds:
            seed_everything(int(seed))
            if split_name == "stratified":
                splitter.random_state = int(seed)  # StratifiedKFold has this attr
                fold_iter = splitter.split(np.zeros(len(y)), y)
            else:
                # GroupKFold doesn't use random_state; groups fixed
                fold_iter = splitter.split(X, y, groups)

            for fold, (tr_idx, va_idx) in enumerate(fold_iter):
                X_tr = X.iloc[tr_idx]
                y_tr = y[tr_idx]
                X_va = X.iloc[va_idx]
                y_va = y[va_idx]

                w_tr = sample_weight[tr_idx] if sample_weight is not None else None

                booster, bi, evals_result = lgb_train_one_fold(
                    params=params,
                    X_tr=X_tr, y_tr=y_tr,
                    X_va=X_va, y_va=y_va,
                    cat_cols=cat_cols,
                    sample_weight_tr=w_tr,
                    num_boost_round=num_boost_round,
                    early_stopping_rounds=es,
                    log_every=log_every,
                )
                best_iters_all.append(bi)
                print(f"[CV] lgb seed={seed} fold={fold} best_iter={bi}")

                # curves
                tr_loss = evals_result.get("train", {}).get("multi_logloss", [])
                va_loss = evals_result.get("valid", {}).get("multi_logloss", [])
                if tr_loss and va_loss:
                    train_curves.append(tr_loss)
                    valid_curves.append(va_loss)

                # OOF
                p_va = booster.predict(X_va, num_iteration=bi).astype(np.float32)
                p_va = ensure_proba(p_va, K=K, name="lgb/val")
                oof[va_idx] += p_va
                oof_counts[va_idx] += 1

                # Test (optional)
                if test_proba_cv is not None:
                    p_te = predict_proba_in_chunks(booster, X_test, num_iteration=bi, chunk_size=chunk_size)
                    p_te = ensure_proba(p_te, K=K, name="lgb/test_cv")
                    test_proba_cv += p_te / float(total_splits)

                # Feature importance
                fi_accum += booster.feature_importance(importance_type="gain").astype(np.float64)

                # cleanup
                del booster
                gc.collect()

        # finalize OOF (each row should be predicted once per seed -> counts == n_seeds)
        missing = int(np.sum(oof_counts == 0))
        if missing:
            raise RuntimeError(f"[CV] ERROR: {missing} rows have 0 OOF predictions. Check splitter.")
        oof = oof / oof_counts[:, None].astype(np.float32)
        oof = ensure_proba(oof, K=K, name="lgb/oof")

        # Metrics
        y_pred = oof.argmax(axis=1)
        acc = float(accuracy_score(y, y_pred))
        ll = float(log_loss(y, oof, labels=list(range(K))))
        metrics = pd.DataFrame([{"model": "lgb", "accuracy": acc, "logloss": ll}])
        save_csv(metrics, os.path.join(out_dir, "lgb_oof_metrics.csv"))
        print(f"[OOF] lgb: logloss={ll:.6f} acc={acc:.6f}")

        rep = classification_report(y, y_pred, digits=4)
        with open(os.path.join(out_dir, "lgb_classification_report.txt"), "w", encoding="utf-8") as f:
            f.write(rep)
        print("\n[Report] lgb\n" + rep)

        # Confusion matrix plot
        plot_confusion_matrix(y, y_pred, os.path.join(out_dir, "confusion_matrix_lgb.png"), "LGB Confusion Matrix (row-normalized)", dpi=dpi)

        # Learning curves plot
        plot_learning_curves(train_curves, valid_curves, best_iters_all, os.path.join(out_dir, "learning_curves_lgb.png"), "LGB Learning Curves (CV)", dpi=dpi)

        # best iters table
        save_csv(pd.DataFrame({"best_iter": best_iters_all}), os.path.join(out_dir, "lgb_best_iters.csv"))

        # Feature importance plot
        imp = pd.DataFrame({"feature": feature_cols, "gain": fi_accum / max(1.0, float(len(best_iters_all)))})
        imp = imp.sort_values("gain", ascending=False)
        imp.to_csv(os.path.join(out_dir, "feature_importance_lgb.csv"), index=False)
        plot_feature_importance(imp, os.path.join(out_dir, "feature_importance_lgb.png"), "LGB Feature Importance (avg gain)", dpi=dpi, topn=int(cfg_get(cfg, "plots.fi_topn", 30)))

        # Optionally save CV test proba
        if test_proba_cv is not None:
            np.save(os.path.join(out_dir, "test_proba_cv.npy"), test_proba_cv)

    # -------------------------
    # Final training (full data per seed)
    # -------------------------
    do_final = bool(cfg_get(cfg, "run.do_final", True))
    test_proba_final = None
    final_best = None

    if do_final:
        final_seeds = list(cfg_get(cfg, "final.seeds", [42, 202, 777, 999, 2024]))

        params = dict(cfg["lgb"]["params"])
        params["objective"] = "multiclass"
        params["metric"] = "multi_logloss"
        params["num_class"] = K

        # Determine final rounds
        policy = str(cfg_get(cfg, "final.rounds_policy", "from_cv_median")).lower()
        if policy == "fixed":
            final_rounds = int(cfg_get(cfg, "final.fixed_rounds", 500))
        else:
            # from CV median best_iter
            if best_iters_all:
                med = float(np.median(best_iters_all))
            else:
                med = float(cfg_get(cfg, "final.fallback_rounds", 500))
            scale = float(cfg_get(cfg, "final.scale", 1.05))
            final_rounds = int(round(med * scale))
            final_rounds = max(final_rounds, int(cfg_get(cfg, "final.min_rounds", 50)))
            final_rounds = min(final_rounds, int(cfg_get(cfg, "final.max_rounds", 5000)))

        print(f"[FinalRounds] policy={policy} -> final_rounds={final_rounds}")

        test_proba_final = np.zeros((len(X_test), K), dtype=np.float32)

        # Optional: final diagnostic curves with a holdout (does NOT change final model unless you choose to)
        if bool(cfg_get(cfg, "final.diagnostic.enabled", True)):
            frac = float(cfg_get(cfg, "final.diagnostic.holdout_frac", 0.15))
            diag_seed = int(cfg_get(cfg, "final.diagnostic.seed", 777))
            sss = StratifiedShuffleSplit(n_splits=1, test_size=frac, random_state=diag_seed)
            tr_i, va_i = next(sss.split(np.zeros(len(y)), y))
            booster, bi, evals_result = lgb_train_one_fold(
                params=params,
                X_tr=X.iloc[tr_i], y_tr=y[tr_i],
                X_va=X.iloc[va_i], y_va=y[va_i],
                cat_cols=cat_cols,
                sample_weight_tr=sample_weight[tr_i] if sample_weight is not None else None,
                num_boost_round=int(cfg_get(cfg, "lgb.final.num_boost_round", max(final_rounds, 2000))),
                early_stopping_rounds=int(cfg_get(cfg, "lgb.final.early_stopping_rounds", 250)),
                log_every=int(cfg_get(cfg, "lgb.final.log_every", 200)),
            )
            final_best = bi
            tr_loss = evals_result.get("train", {}).get("multi_logloss", [])
            va_loss = evals_result.get("valid", {}).get("multi_logloss", [])
            if tr_loss and va_loss:
                plt.figure(figsize=(9, 5))
                plt.plot(tr_loss, label="train")
                plt.plot(va_loss, label="valid")
                plt.axvline(bi, linestyle="--", linewidth=1, label=f"best_iter={bi}")
                plt.yscale("log")
                plt.grid(True, alpha=0.3)
                plt.legend()
                finalize_plot(os.path.join(out_dir, "final_diagnostic_curve.png"), title="Final diagnostic learning curve (holdout)", dpi=dpi)
            del booster
            gc.collect()

        # Train full-data models per seed for final_rounds (fixed)
        for seed in final_seeds:
            seed_everything(int(seed))

            dtrain = lgb.Dataset(
                X,
                label=y,
                weight=sample_weight if sample_weight is not None else None,
                categorical_feature=cat_cols,
                free_raw_data=False,
            )

            booster = lgb.train(
                params,
                dtrain,
                num_boost_round=final_rounds,
                valid_sets=[dtrain],
                valid_names=["train"],
                callbacks=[lgb.log_evaluation(int(cfg_get(cfg, "lgb.final.log_every", 200)))],
            )

            p_te = predict_proba_in_chunks(booster, X_test, num_iteration=final_rounds, chunk_size=chunk_size)
            p_te = ensure_proba(p_te, K=K, name="lgb/test_final")
            test_proba_final += p_te / float(len(final_seeds))

            del booster
            gc.collect()

        np.save(os.path.join(out_dir, "test_proba_final.npy"), test_proba_final)

    # -------------------------
    # Build submissions (CV / Final / Blend)
    # -------------------------
    def write_submission(proba: np.ndarray, tag: str):
        proba = ensure_proba(proba, K=K, name=f"sub/{tag}", clip=float(cfg_get(cfg, "label_shift.clip", 1e-15)))
        proba = maybe_label_shift(cfg, proba, pi_train=pi_train, name=tag, out_dir=out_dir)
        pred_1based = proba.argmax(axis=1).astype(int) + 1

        sub = pd.DataFrame({IDCOL: test[IDCOL].values, TARGET: pred_1based})
        out_path = os.path.join(out_dir, f"submission_{tag}.csv")
        sub.to_csv(out_path, index=False)
        print(f"[Saved] {out_path}")

        # dist
        plot_pred_distribution(
            pred_1based,
            out_csv=os.path.join(out_dir, f"predicted_class_distribution_{tag}.csv"),
            out_png=os.path.join(out_dir, f"predicted_class_distribution_{tag}.png"),
            title=f"Predicted class distribution ({tag})",
            dpi=dpi,
        )

    # CV submission
    if test_proba_cv is not None and bool(cfg_get(cfg, "predict.save_cv_submission", True)):
        write_submission(test_proba_cv, "cv")

    # Final submission
    if test_proba_final is not None and bool(cfg_get(cfg, "predict.save_final_submission", True)):
        write_submission(test_proba_final, "final")

    # Blend if both exist
    if (test_proba_cv is not None) and (test_proba_final is not None) and bool(cfg_get(cfg, "predict.save_blend_submission", True)):
        w_final = float(cfg_get(cfg, "predict.blend_weight_final", 0.5))
        w_final = min(max(w_final, 0.0), 1.0)
        proba_blend = (w_final * test_proba_final + (1.0 - w_final) * test_proba_cv).astype(np.float32)
        np.save(os.path.join(out_dir, "test_proba_blend.npy"), proba_blend)
        write_submission(proba_blend, "blend")

    print("[Done]")

if __name__ == "__main__":
    main()
