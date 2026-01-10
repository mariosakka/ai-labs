#!/usr/bin/env python3
"""
Rice_Type pipeline (v5.3)

Fixes requested:
- Plot outputs (EDA, learning curves, confusion matrices) are DISPLAYED via matplotlib (plt.show()).
  (We still save CSV/JSON artifacts in outputs/run_<ts>/ for reproducibility.)
- Fix probability warnings *correctly*:
  - Detect invalid "probabilities" (wrong shape, NaNs/Infs, logits/scores) and convert to valid probs.
  - Validate row-sums; if small numerical drift -> renormalize with a clear log message.
  - If it's clearly not probabilities (values outside [0,1]) -> apply softmax to convert logits->probs.

Other design points:
- Config is JSON-only (no in-code DEFAULT_CFG blob).
- CatBoost categorical crash-proof: CAT/LGB keep pandas DataFrames + categorical dtypes;
  CatBoost uses cat_features by column names.
- FAST vs SLOW modes + covariate-shift weights + label-shift EM remain configurable.

Usage:
  python rice_pipeline_refactored_fast_v5_2.py --config rice_config.json

If --config does not exist, we copy the template JSON next to this script
(rice_config_template_v5_1.json) and exit (edit it, then re-run).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt

import xgboost as xgb
from catboost import CatBoostClassifier, Pool
import lightgbm as lgb

from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit, GroupKFold
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score,
    log_loss,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

# -------------------------
# Config + logging utilities
# -------------------------

def _load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    if not isinstance(obj, dict):
        raise ValueError("Config JSON must be a single top-level object/dict.")
    return obj

def _ensure_config(config_path: str, template_path: str) -> dict:
    if os.path.exists(config_path):
        cfg = _load_json(config_path)
        print(f"[Config] Loaded: {config_path}")
        return cfg

    # No config -> copy template and exit
    if not os.path.exists(template_path):
        raise FileNotFoundError(
            f"Config missing ({config_path}) and template not found ({template_path})."
        )
    os.makedirs(os.path.dirname(config_path) or ".", exist_ok=True)
    shutil.copyfile(template_path, config_path)
    print(f"[Config] Missing config. Copied template to: {config_path}")
    print("[STOP] Edit the config JSON and re-run.")
    sys.exit(0)

def _get(d: dict, path: str):
    cur = d
    for part in path.split("."):
        if part not in cur:
            raise KeyError(f"Missing config key: {path}")
        cur = cur[part]
    return cur

def cfg_get(d: dict, path: str, default=None):
    cur = d
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur

def validate_config(cfg: dict) -> None:
    # Minimal schema checks (fail fast, helpful errors)
    _get(cfg, "modes.cv")
    _get(cfg, "modes.final")
    _get(cfg, "run.do_cv")
    _get(cfg, "run.do_final")
    _get(cfg, "paths.train")
    _get(cfg, "paths.test")
    _get(cfg, "paths.sample_submission")
    _get(cfg, "cv.folds")
    _get(cfg, "cv.seeds")
    _get(cfg, "cv.predict_test")
    _get(cfg, "final.seeds")
    _get(cfg, "final.rounds_policy")
    _get(cfg, "predict.chunk_size")
    _get(cfg, "label_shift.enabled")
    _get(cfg, "covshift.enabled")
    _get(cfg, "hardware.cat_use_gpu")
    _get(cfg, "xgb.common")
    _get(cfg, "xgb.fast")
    _get(cfg, "cat.common")
    _get(cfg, "cat.fast")
    _get(cfg, "lgb.common")
    _get(cfg, "lgb.fast")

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

def make_out_dir() -> str:
    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join("outputs", f"run_{run_ts}")
    os.makedirs(out_dir, exist_ok=True)
    return out_dir

def save_json(obj: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)

def save_csv(df: pd.DataFrame, out_dir: str, name: str) -> str:
    path = os.path.join(out_dir, name)
    df.to_csv(path, index=False)
    print(f"[Saved] {path}")
    return path

# -------------------------
# Plot helpers (DISPLAY)
# -------------------------

def show_plot(title: Optional[str] = None) -> None:
    if title:
        try:
            plt.title(title)
        except Exception:
            pass
    plt.tight_layout()
    plt.show()
    plt.close()

def plot_corr_heatmap(df: pd.DataFrame, title: str) -> None:
    corr = df.corr(numeric_only=True)
    plt.figure(figsize=(10, 8))
    plt.imshow(corr.values, aspect="auto")
    plt.xticks(range(len(corr.columns)), corr.columns, rotation=90)
    plt.yticks(range(len(corr.index)), corr.index)
    plt.colorbar()
    # annotate numbers
    for i in range(corr.shape[0]):
        for j in range(corr.shape[1]):
            plt.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
    show_plot(title)

def plot_confusion(cm: np.ndarray, labels: List[str], title: str) -> None:
    plt.figure(figsize=(7, 6))
    plt.imshow(cm, aspect="auto")
    plt.xticks(range(len(labels)), labels, rotation=45)
    plt.yticks(range(len(labels)), labels)
    plt.colorbar()
    show_plot(title)

def plot_mean_learning_curves(
    model_name: str,
    train_curves: List[List[float]],
    valid_curves: List[List[float]],
    metric_name: str,
    best_iter_line: Optional[int],
) -> None:
    if not train_curves or not valid_curves:
        print(f"[Plots] {model_name}: no learning curves collected.")
        return

    max_len = max(max(len(c) for c in train_curves), max(len(c) for c in valid_curves))
    if max_len <= 2:
        print(f"[Plots] {model_name}: learning curves too short to plot.")
        return

    def pad_to(arr_list: List[List[float]], L: int) -> np.ndarray:
        M = np.full((len(arr_list), L), np.nan, dtype=np.float64)
        for i, c in enumerate(arr_list):
            cc = np.asarray(c, dtype=np.float64)
            M[i, : len(cc)] = cc
        return M

    tr = pad_to(train_curves, max_len)
    va = pad_to(valid_curves, max_len)

    tr_mean = np.nanmean(tr, axis=0)
    va_mean = np.nanmean(va, axis=0)
    it = np.arange(max_len)

    plt.figure(figsize=(9, 5))
    plt.plot(it, tr_mean, label="train (mean)")
    plt.plot(it, va_mean, label="valid (mean)")

    if best_iter_line is not None and best_iter_line >= 0 and best_iter_line < max_len:
        plt.axvline(best_iter_line, linestyle="--", linewidth=1,
                    label=f"median best_iter={best_iter_line}")

    plt.xlabel("Iteration")
    plt.ylabel(metric_name)
    plt.legend()
    plt.grid(True)
    show_plot(f"{model_name} learning curves (CV mean)")

# -------------------------
# Feature engineering helpers
# -------------------------

IDCOL = "Id"
TARGET = "Rice_Type"

CONT_COLS = [
    "Elevation", "Aspect", "Slope",
    "Horizontal_Distance_To_Hydrology", "Vertical_Distance_To_Hydrology",
    "Horizontal_Distance_To_Roadways",
    "Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm",
    "Horizontal_Distance_To_Fire_Points",
]

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["Hydro_Distance_3D"] = np.sqrt(
        df["Horizontal_Distance_To_Hydrology"].astype(np.float32) ** 2
        + df["Vertical_Distance_To_Hydrology"].astype(np.float32) ** 2
    )

    df["Hillshade_Mean"] = (
        df["Hillshade_9am"].astype(np.float32)
        + df["Hillshade_Noon"].astype(np.float32)
        + df["Hillshade_3pm"].astype(np.float32)
    ) / 3.0

    df["Hillshade_Range"] = (
        df[["Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm"]].max(axis=1).astype(np.float32)
        - df[["Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm"]].min(axis=1).astype(np.float32)
    )

    rad = np.deg2rad(df["Aspect"].astype(np.float32))
    df["Aspect_sin"] = np.sin(rad).astype(np.float32)
    df["Aspect_cos"] = np.cos(rad).astype(np.float32)

    for c in [
        "Horizontal_Distance_To_Roadways",
        "Horizontal_Distance_To_Fire_Points",
        "Horizontal_Distance_To_Hydrology",
    ]:
        df[f"log1p_{c}"] = np.log1p(df[c].clip(lower=0).astype(np.float32)).astype(np.float32)

    return df

def add_cat_indices_from_onehot(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert Soil_Type* and Wilderness_Area* one-hot columns into:
      - Soil_Type_Index (1..40)
      - Wilderness_Area_Index (1..4)
    Drop the one-hot columns.
    """
    df = df.copy()
    wild_cols = [c for c in df.columns if c.startswith("Wilderness_Area")]
    soil_cols = [c for c in df.columns if c.startswith("Soil_Type")]

    if wild_cols:
        w = df[wild_cols].to_numpy(dtype=np.uint8, copy=False)
        if not np.all(w.sum(axis=1) == 1):
            raise ValueError("Wilderness one-hot rows are not exactly-one-hot (sum != 1).")
        df["Wilderness_Area_Index"] = (np.argmax(w, axis=1) + 1).astype(np.int16)
        df.drop(columns=wild_cols, inplace=True)

    if soil_cols:
        s = df[soil_cols].to_numpy(dtype=np.uint8, copy=False)
        if not np.all(s.sum(axis=1) == 1):
            raise ValueError("Soil one-hot rows are not exactly-one-hot (sum != 1).")
        df["Soil_Type_Index"] = (np.argmax(s, axis=1) + 1).astype(np.int16)
        df.drop(columns=soil_cols, inplace=True)

    return df

def cast_float32_except(df: pd.DataFrame, exclude_cols: List[str]) -> pd.DataFrame:
    df = df.copy()
    for c in df.columns:
        if c in exclude_cols or c in (IDCOL, TARGET):
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype(np.float32)
    return df


# -------------------------
# Domain adaptation + CV split helpers (optional)
# -------------------------

def align_train_to_test(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cfg: dict,
    *,
    context: str,
) -> pd.DataFrame:
    """
    Deterministic domain adaptation using unlabeled test statistics.

    Config:
      domain_adaptation:
        enabled: bool
        method: "mean" | "mean_std"
        cols: [list of column names]
        clip_quantiles: [q_lo, q_hi]  (optional)
        verbose: bool
    """
    da = cfg_get(cfg, "domain_adaptation", None) or {}
    if not bool(da.get("enabled", False)):
        return train_df

    method = str(da.get("method", "mean")).lower().strip()
    cols = list(da.get("cols", []))
    if not cols:
        return train_df

    clip_q = da.get("clip_quantiles", None)
    verbose = bool(da.get("verbose", True))

    out = train_df.copy()

    for col in cols:
        if col not in out.columns or col not in test_df.columns:
            continue
        if not pd.api.types.is_numeric_dtype(out[col]) or not pd.api.types.is_numeric_dtype(test_df[col]):
            continue

        tr = out[col].astype(np.float64)
        te = test_df[col].astype(np.float64)

        tr_mean = float(tr.mean())
        te_mean = float(te.mean())
        diff = te_mean - tr_mean

        if method in ("mean_std", "zscore", "mean+std"):
            tr_std = float(tr.std(ddof=0))
            te_std = float(te.std(ddof=0))
            if tr_std < 1e-8 or te_std < 1e-8:
                if verbose:
                    print(f"[Align] {context}.{col}: std too small -> mean shift only ({diff:+.4f})")
                out[col] = (out[col].astype(np.float64) + diff).astype(np.float32)
            else:
                if verbose:
                    print(
                        f"[Align] {context}.{col}: mean {tr_mean:.2f}->{te_mean:.2f}, std {tr_std:.2f}->{te_std:.2f} (mean+std match)"
                    )
                z = (out[col].astype(np.float64) - tr_mean) / tr_std
                out[col] = (z * te_std + te_mean).astype(np.float32)
        else:
            if verbose:
                print(f"[Align] {context}.{col}: shifting train by {diff:+.4f} (Train mean {tr_mean:.2f} -> Test mean {te_mean:.2f})")
            out[col] = (out[col].astype(np.float64) + diff).astype(np.float32)

        if clip_q is not None and isinstance(clip_q, (list, tuple)) and len(clip_q) == 2:
            qlo, qhi = float(clip_q[0]), float(clip_q[1])
            if 0.0 <= qlo < qhi <= 1.0:
                lo = float(te.quantile(qlo))
                hi = float(te.quantile(qhi))
                out[col] = out[col].clip(lo, hi).astype(np.float32)

    return out

def make_cv_splits(
    cfg: dict,
    y: np.ndarray,
    X_groups: Optional[pd.DataFrame] = None,
) -> List[Tuple[int, int, np.ndarray, np.ndarray]]:
    """
    Returns a list of splits: (seed, fold, tr_idx, va_idx)

    Config:
      cv:
        strategy: "stratified" | "spatial_group"
        n_spatial_clusters: int
        spatial_group_cols: [list of columns] (optional)
        spatial_group_exclude_cols: [list of columns] (optional)
    """
    folds = int(cfg["cv"]["folds"])
    seeds = list(cfg["cv"]["seeds"])
    strategy = str(cfg_get(cfg, "cv.strategy", "stratified")).lower().strip()

    out: List[Tuple[int, int, np.ndarray, np.ndarray]] = []

    if strategy == "spatial_group":
        if X_groups is None:
            raise ValueError("cv.strategy='spatial_group' requires X_groups (DataFrame) to build KMeans groups.")

        n_clusters = int(cfg_get(cfg, "cv.n_spatial_clusters", 20))
        group_cols = cfg_get(cfg, "cv.spatial_group_cols", None)
        exclude = set(cfg_get(cfg, "cv.spatial_group_exclude_cols", ["Soil_Type_Index", "Wilderness_Area_Index"]) or [])

        for seed in seeds:
            if group_cols:
                cols = [
                    c for c in group_cols
                    if c in X_groups.columns and c not in exclude and pd.api.types.is_numeric_dtype(X_groups[c])
                ]
                Xg = X_groups[cols].copy()
            else:
                Xg = X_groups.select_dtypes(include=[np.number]).copy()
                Xg = Xg.drop(columns=[c for c in Xg.columns if c in exclude], errors="ignore")

            Xmat = Xg.to_numpy(dtype=np.float32, copy=False)
            km = KMeans(n_clusters=n_clusters, random_state=int(seed), n_init=10)
            groups = km.fit_predict(Xmat)

            gkf = GroupKFold(n_splits=folds)
            for fold, (tr_idx, va_idx) in enumerate(gkf.split(np.zeros(len(y)), y, groups)):
                out.append((int(seed), int(fold), tr_idx, va_idx))
        return out

    # default stratified
    for seed in seeds:
        skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=int(seed))
        for fold, (tr_idx, va_idx) in enumerate(skf.split(np.zeros(len(y)), y)):
            out.append((int(seed), int(fold), tr_idx, va_idx))
    return out


# -------------------------
# Probability correctness helpers (FIX, not suppress)
# -------------------------

def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits.astype(np.float64)
    z = z - np.max(z, axis=1, keepdims=True)
    ez = np.exp(z)
    p = ez / np.sum(ez, axis=1, keepdims=True)
    return p.astype(np.float32)

def ensure_proba(P: np.ndarray, K: int, name: str, *, strict: bool = False) -> np.ndarray:
    """
    Ensure P is a valid probability matrix of shape (n, K) with row-sums ~= 1.
    - If values look like logits/scores -> softmax.
    - If small numerical drift -> renormalize.
    """
    P = np.asarray(P)

    if P.ndim != 2:
        raise ValueError(f"[{name}] proba must be 2D (n,K); got shape={P.shape}")

    if P.shape[1] != K:
        raise ValueError(f"[{name}] proba second dim must be K={K}; got shape={P.shape}")

    if not np.isfinite(P).all():
        bad = np.where(~np.isfinite(P))
        raise ValueError(f"[{name}] proba has NaN/Inf at indices like {list(zip(bad[0][:5], bad[1][:5]))}")

    vmin = float(P.min())
    vmax = float(P.max())

    # If clearly not probabilities, treat as logits/scores.
    if vmin < -1e-6 or vmax > 1.0 + 1e-3:
        print(f"[ProbaFix] {name}: values outside [0,1] (min={vmin:.4g}, max={vmax:.4g}) -> applying softmax")
        P = _softmax(P)
        return P

    # Clip tiny negatives / >1 due to float quirks
    if vmin < 0.0 or vmax > 1.0:
        print(f"[ProbaFix] {name}: clipping to [0,1] (min={vmin:.4g}, max={vmax:.4g})")
        P = np.clip(P, 0.0, 1.0)

    row_sum = P.sum(axis=1)
    max_dev = float(np.max(np.abs(row_sum - 1.0)))
    mean_sum = float(np.mean(row_sum))
    min_sum = float(np.min(row_sum))
    max_sum = float(np.max(row_sum))

    # If sums are way off, it's a real bug -> raise in strict mode.
    if max_dev > 1e-2 and strict:
        raise ValueError(
            f"[{name}] proba rows do not sum to 1 (min={min_sum:.6f}, mean={mean_sum:.6f}, max={max_sum:.6f}, max_dev={max_dev:.6f}). "
            "This indicates you're not passing probabilities."
        )

    # Otherwise renormalize (legit fix for small drift or for blends)
    if max_dev > 1e-6:
        print(f"[ProbaFix] {name}: renormalizing row sums (min={min_sum:.6f}, mean={mean_sum:.6f}, max={max_sum:.6f}, max_dev={max_dev:.6f})")
        denom = row_sum[:, None]
        denom[denom == 0.0] = 1.0
        P = (P / denom).astype(np.float32)

    return P.astype(np.float32)

# -------------------------
# Shift handling
# -------------------------

def estimate_test_prior_em(
    proba: np.ndarray,
    pi_train: np.ndarray,
    max_iter: int,
    tol: float,
    clip: float,
) -> np.ndarray:
    P = np.clip(proba.astype(np.float64), clip, 1.0)
    pi_t = pi_train.astype(np.float64).copy()
    for _ in range(max_iter):
        ratio = pi_t / pi_train
        Q = P * ratio[None, :]
        Q /= Q.sum(axis=1, keepdims=True)
        new_pi_t = Q.mean(axis=0)
        if float(np.max(np.abs(new_pi_t - pi_t))) < tol:
            pi_t = new_pi_t
            break
        pi_t = new_pi_t
    pi_t /= pi_t.sum()
    return pi_t.astype(np.float32)

def apply_label_shift(
    proba: np.ndarray,
    pi_train: np.ndarray,
    pi_test: np.ndarray,
    clip: float,
) -> np.ndarray:
    P = np.clip(proba.astype(np.float32), clip, 1.0)
    ratio = (pi_test / pi_train).astype(np.float32)
    adj = P * ratio[None, :]
    adj_sum = adj.sum(axis=1, keepdims=True)
    adj_sum[adj_sum == 0.0] = 1.0
    adj = adj / adj_sum
    return adj.astype(np.float32)

def maybe_label_shift(cfg: dict, name: str, proba: np.ndarray, pi_train: np.ndarray) -> np.ndarray:
    if not bool(cfg["label_shift"]["enabled"]):
        return proba
    pi_test = estimate_test_prior_em(
        proba,
        pi_train=pi_train,
        max_iter=int(cfg["label_shift"]["max_iter"]),
        tol=float(cfg["label_shift"]["tol"]),
        clip=float(cfg["label_shift"]["clip"]),
    )
    print(f"[LabelShift] {name}: estimated pi_test={np.round(pi_test, 6)}")
    out = apply_label_shift(
        proba, pi_train=pi_train, pi_test=pi_test, clip=float(cfg["label_shift"]["clip"])
    )
    # ensure final is proper
    return ensure_proba(out, K=int(cfg["_K"]), name=f"{name}/label_shift", strict=False)

def compute_covshift_weights(
    cfg: dict,
    X_train: np.ndarray,
    X_test: np.ndarray,
    feature_names: List[str],
    seed: int = 777,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Adversarial validation to estimate importance weights:
      w(x) = p(test|x) / p(train|x) = p / (1-p)
    Applied to TRAIN rows only.
    """
    y_dom = np.concatenate(
        [np.zeros(len(X_train), dtype=np.int32), np.ones(len(X_test), dtype=np.int32)]
    )
    X_all = np.vstack([X_train, X_test]).astype(np.float32, copy=False)

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    tr_idx, va_idx = next(sss.split(X_all, y_dom))

    dtr = lgb.Dataset(X_all[tr_idx], label=y_dom[tr_idx], feature_name=feature_names, free_raw_data=False)
    dva = lgb.Dataset(X_all[va_idx], label=y_dom[va_idx], feature_name=feature_names, free_raw_data=False)

    params = dict(cfg["covshift"]["lgb_params"])
    if bool(cfg_get(cfg, "hardware.lgb_use_gpu", False)):
        params["device_type"] = "gpu"

    evals_result = {}
    booster = lgb.train(
        params,
        dtr,
        num_boost_round=int(cfg["covshift"]["num_boost_round"]),
        valid_sets=[dtr, dva],
        valid_names=["train", "valid"],
        callbacks=[
            lgb.early_stopping(int(cfg["covshift"]["early_stopping_rounds"]), verbose=False),
            lgb.log_evaluation(200),
            lgb.record_evaluation(evals_result),
        ],
    )

    bi = int(booster.best_iteration) if booster.best_iteration else int(cfg["covshift"]["num_boost_round"])
    p_valid = booster.predict(X_all[va_idx], num_iteration=bi)
    auc = float(roc_auc_score(y_dom[va_idx], p_valid))
    print(f"[CovShift] adversarial AUC(train vs test)={auc:.6f} | best_iter={bi}")

    p_train = booster.predict(X_train, num_iteration=bi)
    eps = 1e-6
    p_train = np.clip(p_train, eps, 1 - eps)
    w = (p_train / (1 - p_train)).astype(np.float32)

    w /= float(np.mean(w))
    w = np.clip(w, float(cfg["covshift"]["clip_min"]), float(cfg["covshift"]["clip_max"]))

    stats = {
        "adv_auc": auc,
        "best_iter": bi,
        "w_mean": float(np.mean(w)),
        "w_std": float(np.std(w)),
        "w_min": float(np.min(w)),
        "w_max": float(np.max(w)),
    }
    return w, stats

# -------------------------
# Model adapters
# -------------------------

@dataclass
class FitArtifacts:
    best_iter: int
    metric_name: str
    train_curve: Optional[List[float]] = None
    valid_curve: Optional[List[float]] = None

class ModelAdapter:
    name: str
    def fit(
        self,
        X_tr,
        y_tr: np.ndarray,
        X_va,
        y_va: np.ndarray,
        sample_weight_tr: Optional[np.ndarray],
        mode: str,
        seed: int,
        cat_features: Optional[List[str]] = None,
    ) -> Tuple[object, FitArtifacts]:
        raise NotImplementedError
    def predict_proba(self, model, X, K: int) -> np.ndarray:
        raise NotImplementedError

class XGBAdapter(ModelAdapter):
    name = "xgb"
    def fit(self, X_tr, y_tr, X_va, y_va, sample_weight_tr, mode, seed, cat_features=None):
        p = dict(CFG["xgb"]["common"])
        p.update(CFG["xgb"][mode])
        p["num_class"] = int(CFG["_K"])
        p["seed"] = int(seed)
        num_boost_round = int(p.pop("num_boost_round"))
        es = int(p.pop("early_stopping_rounds"))

        dtr = xgb.DMatrix(X_tr, label=y_tr, weight=sample_weight_tr)
        dva = xgb.DMatrix(X_va, label=y_va)

        evals_result = {}
        model = xgb.train(
            p,
            dtr,
            num_boost_round=num_boost_round,
            evals=[(dtr, "train"), (dva, "valid")],
            early_stopping_rounds=es,
            evals_result=evals_result,
            verbose_eval=False,
        )
        bi = int(model.best_iteration)
        tr_curve = evals_result.get("train", {}).get("mlogloss", None)
        va_curve = evals_result.get("valid", {}).get("mlogloss", None)
        art = FitArtifacts(best_iter=bi, metric_name="mlogloss", train_curve=tr_curve, valid_curve=va_curve)
        return model, art

    def predict_proba(self, model, X, K: int) -> np.ndarray:
        pred = model.predict(xgb.DMatrix(X)).astype(np.float32)
        return ensure_proba(pred, K=K, name="xgb/predict", strict=False)

class CATAdapter(ModelAdapter):
    name = "cat"
    def fit(self, X_tr, y_tr, X_va, y_va, sample_weight_tr, mode, seed, cat_features=None):
        p = dict(CFG["cat"]["common"])
        p.update(CFG["cat"][mode])
        if bool(CFG["hardware"]["cat_use_gpu"]):
            p["task_type"] = "GPU"
            p["devices"] = str(CFG["hardware"]["cat_gpu_devices"])
        p["random_seed"] = int(seed)

        tr_pool = Pool(X_tr, label=y_tr, cat_features=cat_features, weight=sample_weight_tr)
        va_pool = Pool(X_va, label=y_va, cat_features=cat_features)

        model = CatBoostClassifier(**p)
        model.fit(tr_pool, eval_set=va_pool, use_best_model=True, verbose=False)

        # Try to extract curves from CatBoost evals result
        tr_curve = None
        va_curve = None
        metric_name = str(p.get("eval_metric", p.get("loss_function", "MultiClass")))
        try:
            er = model.get_evals_result()
            # keys like: {'learn': {'MultiClass': [...]}, 'validation': {'MultiClass': [...]}}
            learn = er.get("learn", {})
            valid = er.get("validation", {}) or er.get("validation_0", {})
            if learn:
                m = next(iter(learn.keys()))
                metric_name = m
                tr_curve = learn[m]
            if valid:
                m2 = next(iter(valid.keys()))
                metric_name = m2
                va_curve = valid[m2]
        except Exception:
            pass

        try:
            bi = int(model.get_best_iteration())
        except Exception:
            bi = 0

        art = FitArtifacts(best_iter=bi, metric_name=metric_name, train_curve=tr_curve, valid_curve=va_curve)
        return model, art

    def predict_proba(self, model, X, K: int) -> np.ndarray:
        pred = model.predict_proba(X).astype(np.float32)
        return ensure_proba(pred, K=K, name="cat/predict", strict=False)

class LGBAdapter(ModelAdapter):
    name = "lgb"
    def fit(self, X_tr, y_tr, X_va, y_va, sample_weight_tr, mode, seed, cat_features=None):
        p = dict(CFG["lgb"]["common"])
        p.update(CFG["lgb"][mode])

        # Enforce correct multiclass setup (fixes "not probabilities" bugs).
        obj = str(p.get("objective", ""))
        if obj not in ("multiclass", "multiclassova"):
            raise ValueError(f"[LGB] objective must be multiclass/multiclassova, got: {obj!r}")

        p["num_class"] = int(CFG["_K"])
        if bool(cfg_get(CFG, "hardware.lgb_use_gpu", False)):
            p["device_type"] = "gpu"
        p["seed"] = int(seed)

        num_boost_round = int(p.pop("num_boost_round"))
        es = int(p.pop("early_stopping_rounds"))

        dtr = lgb.Dataset(
            X_tr,
            label=y_tr,
            weight=sample_weight_tr,
            categorical_feature=cat_features or "auto",
            free_raw_data=False,
        )
        dva = lgb.Dataset(
            X_va,
            label=y_va,
            categorical_feature=cat_features or "auto",
            free_raw_data=False,
        )

        evals_result = {}
        booster = lgb.train(
            p,
            dtr,
            num_boost_round=num_boost_round,
            valid_sets=[dtr, dva],
            valid_names=["train", "valid"],
            callbacks=[
                lgb.early_stopping(es, verbose=False),
                lgb.record_evaluation(evals_result),
            ],
        )

        bi = int(booster.best_iteration) if booster.best_iteration else 0
        # metric key might be 'multi_logloss' depending on params
        tr = evals_result.get("train", {})
        va = evals_result.get("valid", {})
        metric_name = next(iter(tr.keys()), next(iter(va.keys()), "multi_logloss"))
        tr_curve = tr.get(metric_name, None)
        va_curve = va.get(metric_name, None)
        art = FitArtifacts(best_iter=bi, metric_name=metric_name, train_curve=tr_curve, valid_curve=va_curve)
        return booster, art

    def predict_proba(self, model, X, K: int) -> np.ndarray:
        bi = int(model.best_iteration) if getattr(model, "best_iteration", None) else None
        pred = model.predict(X, num_iteration=bi)
        pred = np.asarray(pred, dtype=np.float32)
        # Some LightGBM versions return flat array for multiclass; reshape if needed.
        if pred.ndim == 1 and pred.size == len(X) * K:
            pred = pred.reshape(len(X), K)
        if pred.ndim != 2:
            raise ValueError(f"[LGB] predict output shape unexpected: {pred.shape}")
        return ensure_proba(pred, K=K, name="lgb/predict", strict=False)

# -------------------------
# Training loops
# -------------------------

def evaluate_oof(y_true: np.ndarray, proba: np.ndarray, K: int, name: str, out_dir: str) -> Dict[str, float]:
    # Strict check for OOF: if it's not probs, we want to KNOW and fix cause.
    proba = ensure_proba(proba, K=K, name=f"{name}/oof", strict=True)

    y_pred = proba.argmax(axis=1)
    acc = float(accuracy_score(y_true, y_pred))
    ll = float(log_loss(y_true, proba, labels=list(range(K))))
    res = {"model": name, "accuracy": acc, "logloss": ll}
    save_csv(pd.DataFrame([res]), out_dir, f"{name}_oof_metrics.csv")
    print(f"[OOF] {name}: logloss={ll:.6f} acc={acc:.6f}")

    # Confusion matrices (DISPLAY)
    labels = [str(i + 1) for i in range(K)]
    cm = confusion_matrix(y_true, y_pred, labels=list(range(K)))
    plot_confusion(cm, labels, f"{name} confusion matrix (raw)")

    cmn = cm.astype(np.float64)
    row_sum = cmn.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0.0] = 1.0
    cmn = cmn / row_sum
    plot_confusion(cmn, labels, f"{name} confusion matrix (row-normalized)")

    # Print a compact classification report
    print(f"\n[Report] {name}\n{classification_report(y_true, y_pred, digits=4, zero_division=0)}")

    return res

def _predict_in_chunks(predict_fn, X, chunk_size: int) -> np.ndarray:
    n = len(X)
    out = []
    for s in range(0, n, chunk_size):
        e = min(n, s + chunk_size)
        out.append(predict_fn(X.iloc[s:e] if hasattr(X, "iloc") else X[s:e]))
    return np.vstack(out)

def run_cv_one_model(
    cfg: dict,
    adapter: ModelAdapter,
    X,
    y: np.ndarray,
    X_test,
    cat_features: Optional[List[str]],
    sample_weight_train: Optional[np.ndarray],
    out_dir: str,
    cv_splits: Optional[List[Tuple[int, int, np.ndarray, np.ndarray]]] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], List[int], List[List[float]], List[List[float]], str]:
    folds = int(cfg["cv"]["folds"])
    seeds = list(cfg["cv"]["seeds"])
    predict_test_flag = cfg["cv"]["predict_test"]
    if predict_test_flag == "auto":
        predict_test_flag = not bool(cfg["run"]["do_final"])

    K = int(cfg["_K"])
    oof = np.zeros((len(y), K), dtype=np.float32)
    test_pred = np.zeros((len(X_test), K), dtype=np.float32) if predict_test_flag else None
    best_iters: List[int] = []

    train_curves: List[List[float]] = []
    valid_curves: List[List[float]] = []
    metric_name: str = "logloss"

    # If provided, use precomputed splits (seed, fold, tr_idx, va_idx).
    # Otherwise fall back to the original stratified CV behavior.
    split_iter = cv_splits
    if split_iter is None:
        split_iter = []
        for seed in seeds:
            skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=int(seed))
            for fold, (tr_idx, va_idx) in enumerate(skf.split(np.zeros(len(y)), y)):
                split_iter.append((int(seed), int(fold), tr_idx, va_idx))

    for seed, fold, tr_idx, va_idx in split_iter:
            if hasattr(X, "iloc"):
                X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
            else:
                X_tr, X_va = X[tr_idx], X[va_idx]
            y_tr, y_va = y[tr_idx], y[va_idx]

            sw_tr = sample_weight_train[tr_idx] if sample_weight_train is not None else None

            model, art = adapter.fit(
                X_tr, y_tr, X_va, y_va,
                sample_weight_tr=sw_tr,
                mode=str(cfg["modes"]["cv"]),
                seed=int(seed),
                cat_features=cat_features,
            )
            metric_name = art.metric_name or metric_name
            if art.train_curve is not None and art.valid_curve is not None:
                train_curves.append(list(art.train_curve))
                valid_curves.append(list(art.valid_curve))

            proba_va = adapter.predict_proba(model, X_va, K=K)
            # each row appears once per seed; average across seeds
            oof[va_idx] += proba_va / float(len(seeds))

            bi = int(art.best_iter)
            best_iters.append(bi)
            print(f"[CV] {adapter.name} seed={seed} fold={fold} best_iter={bi}")

            if predict_test_flag:
                chunk = int(cfg["predict"]["chunk_size"])
                proba_te = _predict_in_chunks(lambda xx: adapter.predict_proba(model, xx, K=K), X_test, chunk)
                # average over seed*fold models
                test_pred += proba_te / float(len(seeds) * folds)

            del model
            gc.collect()

    # Plot mean learning curves (DISPLAY)
    if train_curves and valid_curves:
        med_best = int(np.median(np.array([b for b in best_iters if b is not None], dtype=np.int64)))
        plot_mean_learning_curves(adapter.name, train_curves, valid_curves, metric_name, med_best)

    return oof, test_pred, best_iters, train_curves, valid_curves, metric_name

def choose_blend_weights(oof_by_model: Dict[str, np.ndarray], y: np.ndarray, K: int, step: float) -> Tuple[Dict[str, float], float]:
    names = [n for n in ["xgb", "cat", "lgb"] if n in oof_by_model]
    if len(names) == 1:
        p = ensure_proba(oof_by_model[names[0]], K, f"blend/{names[0]}", strict=False)
        return {names[0]: 1.0}, float(log_loss(y, p, labels=list(range(K))))

    best_ll = 1e9
    best_w = None

    if len(names) == 2:
        a, b = names
        for wa in np.arange(0.0, 1.0 + 1e-9, step):
            wb = 1.0 - wa
            p = wa * oof_by_model[a] + wb * oof_by_model[b]
            p = ensure_proba(p, K, "blend/2", strict=False)
            ll = float(log_loss(y, p, labels=list(range(K))))
            if ll < best_ll:
                best_ll, best_w = ll, {a: float(wa), b: float(wb)}
    else:
        a, b, c = names
        grid = np.arange(0.0, 1.0 + 1e-9, step)
        for wa in grid:
            for wb in grid:
                wc = 1.0 - wa - wb
                if wc < -1e-9:
                    continue
                wc = max(0.0, wc)
                s = wa + wb + wc
                if s <= 0:
                    continue
                wa2, wb2, wc2 = wa/s, wb/s, wc/s
                p = wa2*oof_by_model[a] + wb2*oof_by_model[b] + wc2*oof_by_model[c]
                p = ensure_proba(p, K, "blend/3", strict=False)
                ll = float(log_loss(y, p, labels=list(range(K))))
                if ll < best_ll:
                    best_ll = ll
                    best_w = {a: float(wa2), b: float(wb2), c: float(wc2)}

    assert best_w is not None
    return best_w, best_ll

def final_train_and_predict(
    cfg: dict,
    adapter: ModelAdapter,
    X,
    y: np.ndarray,
    X_test,
    cat_features: Optional[List[str]],
    best_iters_cv: Optional[List[int]],
    out_dir: str,
) -> Tuple[np.ndarray, List[int]]:
    seeds = list(cfg["final"]["seeds"])
    K = int(cfg["_K"])
    chunk = int(cfg["predict"]["chunk_size"])

    rounds_policy = str(cfg["final"]["rounds_policy"])
    mode = str(cfg["modes"]["final"])

    override_iters = None
    if rounds_policy == "from_fast_cv" and best_iters_cv:
        med = float(np.median(np.array(best_iters_cv, dtype=np.float64)))
        scale = float(cfg[adapter.name]["final_scale"])
        minv = int(cfg[adapter.name]["final_min"])
        override_iters = max(minv, int(round(med * scale)))
        print(f"[FinalRounds] {adapter.name}: median_cv_best={med:.1f} -> final_iters={override_iters}")

    per_seed_iters: List[int] = []
    proba_sum = np.zeros((len(X_test), K), dtype=np.float32)

    test_pool = None
    if adapter.name == "cat":
        test_pool = Pool(X_test, cat_features=cat_features)

    for seed in seeds:
        if adapter.name == "xgb":
            p = dict(cfg["xgb"]["common"])
            p.update(cfg["xgb"][mode])
            p["num_class"] = int(cfg["_K"])
            p["seed"] = int(seed)
            num_boost_round = int(p.pop("num_boost_round"))
            # For full train final we disable early-stopping; scale by override if provided.
            _ = p.pop("early_stopping_rounds", None)
            if override_iters is not None:
                num_boost_round = int(override_iters)

            dtr = xgb.DMatrix(X, label=y)
            model = xgb.train(p, dtr, num_boost_round=num_boost_round, evals=[(dtr, "train")], verbose_eval=False)
            per_seed_iters.append(int(num_boost_round))

            pred = _predict_in_chunks(lambda xx: model.predict(xgb.DMatrix(xx)), X_test, chunk)
            pred = ensure_proba(pred, K, "xgb/final_predict", strict=False)
            proba_sum += pred / float(len(seeds))
            del model

        elif adapter.name == "cat":
            p = dict(cfg["cat"]["common"])
            p.update(cfg["cat"][mode])
            if bool(cfg["hardware"]["cat_use_gpu"]):
                p["task_type"] = "GPU"
                p["devices"] = str(cfg["hardware"]["cat_gpu_devices"])
            p["random_seed"] = int(seed)
            if override_iters is not None:
                p["iterations"] = int(override_iters)

            tr_pool = Pool(X, label=y, cat_features=cat_features)
            model = CatBoostClassifier(**p)
            model.fit(tr_pool, use_best_model=False, verbose=False)
            per_seed_iters.append(int(p.get("iterations", 0)))

            pred = model.predict_proba(test_pool)
            pred = ensure_proba(pred, K, "cat/final_predict", strict=False)
            proba_sum += pred / float(len(seeds))
            del model

        elif adapter.name == "lgb":
            p = dict(cfg["lgb"]["common"])
            p.update(cfg["lgb"][mode])
            obj = str(p.get("objective", ""))
            if obj not in ("multiclass", "multiclassova"):
                raise ValueError(f"[LGB] objective must be multiclass/multiclassova, got: {obj!r}")
            p["num_class"] = int(cfg["_K"])
            if bool(cfg_get(cfg, "hardware.lgb_use_gpu", False)):
                p["device_type"] = "gpu"
            p["seed"] = int(seed)

            num_boost_round = int(p.pop("num_boost_round"))
            _ = p.pop("early_stopping_rounds", None)
            if override_iters is not None:
                num_boost_round = int(override_iters)

            dtr = lgb.Dataset(X, label=y, categorical_feature=cat_features or "auto", free_raw_data=False)
            booster = lgb.train(p, dtr, num_boost_round=num_boost_round, valid_sets=[dtr], valid_names=["train"])
            per_seed_iters.append(int(num_boost_round))

            pred = _predict_in_chunks(lambda xx: booster.predict(xx, num_iteration=num_boost_round), X_test, chunk)
            pred = ensure_proba(pred, K, "lgb/final_predict", strict=False)
            proba_sum += pred / float(len(seeds))
            del booster

        else:
            raise ValueError(f"Unknown adapter: {adapter.name}")

        gc.collect()

    return proba_sum.astype(np.float32), per_seed_iters

# -------------------------
# Main
# -------------------------

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default=os.environ.get("RICE_CFG", "rice_config.json"))
    args = ap.parse_args()

    CFG = _ensure_config(
        config_path=args.config,
        template_path=os.path.join(os.path.dirname(__file__), "rice_config_template_v5_1.json"),
    )
    validate_config(CFG)

    out_dir = make_out_dir()
    log_path = os.path.join(out_dir, "run_log.txt")
    with open(log_path, "w", encoding="utf-8") as log_f:
        sys.stdout = Tee(sys.stdout, log_f)
        sys.stderr = Tee(sys.stderr, log_f)

        print(f"[Run] out_dir={out_dir}")
        save_json(CFG, os.path.join(out_dir, "config_used.json"))

        # -------------------------
        # Load data
        # -------------------------
        train = pd.read_csv(CFG["paths"]["train"])
        test = pd.read_csv(CFG["paths"]["test"])
        sample = pd.read_csv(CFG["paths"]["sample_submission"])

        assert IDCOL in train.columns and TARGET in train.columns
        assert IDCOL in test.columns
        assert list(sample.columns) == [IDCOL, TARGET]
        if len(test) != len(sample):
            raise RuntimeError(f"len(test)={len(test)} != len(sample)={len(sample)}")

        # Feature groups
        feature_cols = [c for c in train.columns if c not in (IDCOL, TARGET)]
        soil_cols = [c for c in feature_cols if c.startswith("Soil_Type")]
        wild_cols = [c for c in feature_cols if c.startswith("Wilderness_Area")]

        # Fill missing
        for c in soil_cols + wild_cols:
            train[c] = train[c].fillna(0)
            test[c] = test[c].fillna(0)
        for c in CONT_COLS:
            if c in train.columns:
                med = float(train[c].median())
                train[c] = train[c].fillna(med)
                test[c] = test[c].fillna(med)

        # Drop columns constant in BOTH train and test
        const_both = [c for c in feature_cols if train[c].nunique() == 1 and test[c].nunique() == 1]
        if const_both:
            train.drop(columns=const_both, inplace=True)
            test.drop(columns=const_both, inplace=True)
            feature_cols = [c for c in feature_cols if c not in const_both]

        # -------------------------
        # EDA plots (DISPLAY)
        # -------------------------
        y_raw = train[TARGET].astype(int)
        balance = y_raw.value_counts().sort_index()
        plt.figure(figsize=(8, 4))
        plt.bar(balance.index.astype(str), balance.values)
        plt.xlabel("Rice_Type")
        plt.ylabel("Count")
        show_plot("Class balance (train)")

        cont_present = [c for c in CONT_COLS if c in train.columns]
        if cont_present:
            plot_corr_heatmap(train[cont_present], "Correlation heatmap (continuous, train)")

        # -------------------------
        # Target prep
        # -------------------------
        K = int(y_raw.nunique())
        y = (y_raw - 1).astype(int).to_numpy()
        CFG["_K"] = K  # stash for adapters
        pi_train = (np.bincount(y, minlength=K).astype(np.float64) / len(y)).astype(np.float32)

        # -------------------------
        # Feature engineering datasets
        # -------------------------
        train_xgb = cast_float32_except(add_features(train), exclude_cols=[])
        test_xgb = cast_float32_except(add_features(test), exclude_cols=[])

        train_catlgb = cast_float32_except(
            add_features(add_cat_indices_from_onehot(train)),
            exclude_cols=["Wilderness_Area_Index", "Soil_Type_Index"],
        )
        test_catlgb = cast_float32_except(
            add_features(add_cat_indices_from_onehot(test)),
            exclude_cols=["Wilderness_Area_Index", "Soil_Type_Index"],
        )

        # -------------------------
        # Optional deterministic domain adaptation (train -> test)
        # -------------------------
        train_xgb = align_train_to_test(train_xgb, test_xgb, CFG, context="xgb")
        train_catlgb = align_train_to_test(train_catlgb, test_catlgb, CFG, context="catlgb")

        cat_cols = [c for c in ["Wilderness_Area_Index", "Soil_Type_Index"] if c in train_catlgb.columns]
        for c in cat_cols:
            train_catlgb[c] = train_catlgb[c].astype("category")
            test_catlgb[c] = test_catlgb[c].astype("category")

        X_xgb = train_xgb[[c for c in train_xgb.columns if c not in (IDCOL, TARGET)]].to_numpy(dtype=np.float32, copy=False)
        X_xgb_test = test_xgb[[c for c in test_xgb.columns if c != IDCOL]].to_numpy(dtype=np.float32, copy=False)

        X_catlgb = train_catlgb[[c for c in train_catlgb.columns if c not in (IDCOL, TARGET)]]
        X_catlgb_test = test_catlgb[[c for c in test_catlgb.columns if c != IDCOL]]

        # -------------------------
        # CV splits (shared across models)
        # -------------------------
        cv_splits = make_cv_splits(CFG, y, X_groups=X_catlgb)
        print(f"[CV] strategy={cfg_get(CFG, 'cv.strategy', 'stratified')} | total_splits={len(cv_splits)}")

        # -------------------------
        # Covariate shift weights (train rows only)
        # -------------------------
        sw_train = None
        if bool(CFG["covshift"]["enabled"]):
            sw_train, stats = compute_covshift_weights(
                CFG,
                X_train=X_xgb,
                X_test=X_xgb_test,
                feature_names=[f"f{i}" for i in range(X_xgb.shape[1])],
            )
            save_csv(pd.DataFrame([stats]), out_dir, "covshift_stats.csv")
            print(
                f"[CovShift] weights: mean={stats['w_mean']:.4f} std={stats['w_std']:.4f} "
                f"min={stats['w_min']:.4f} max={stats['w_max']:.4f}"
            )

        # -------------------------
        # CV (FAST mode)
        # -------------------------
        oof_by_model: Dict[str, np.ndarray] = {}
        cv_best_iters: Dict[str, List[int]] = {}

        if bool(CFG["run"]["do_cv"]):
            if bool(CFG["run"].get("do_xgb", True)):
                oof, _, best, *_ = run_cv_one_model(CFG, XGBAdapter(), X_xgb, y, X_xgb_test, None, sw_train, out_dir, cv_splits=cv_splits)
                oof_by_model["xgb"] = oof
                cv_best_iters["xgb"] = best
                evaluate_oof(y, oof, K, "xgb", out_dir)

            if bool(CFG["run"].get("do_cat", True)):
                oof, _, best, *_ = run_cv_one_model(CFG, CATAdapter(), X_catlgb, y, X_catlgb_test, cat_cols, sw_train, out_dir, cv_splits=cv_splits)
                oof_by_model["cat"] = oof
                cv_best_iters["cat"] = best
                evaluate_oof(y, oof, K, "cat", out_dir)

            if bool(CFG["run"].get("do_lgb", True)):
                oof, _, best, *_ = run_cv_one_model(CFG, LGBAdapter(), X_catlgb, y, X_catlgb_test, cat_cols, sw_train, out_dir, cv_splits=cv_splits)
                oof_by_model["lgb"] = oof
                cv_best_iters["lgb"] = best
                evaluate_oof(y, oof, K, "lgb", out_dir)

        # -------------------------
        # Blend weights from OOF (uses valid probabilities)
        # -------------------------
        blend_w = None
        if bool(CFG["run"].get("do_blend", False)) and oof_by_model:
            step = float(cfg_get(CFG, "blend.weight_step", 0.05))
            blend_w, blend_ll = choose_blend_weights(oof_by_model, y, K, step)
            print(f"[Blend] best weights={blend_w} | oof_logloss={blend_ll:.6f}")
            save_json({"weights": blend_w, "oof_logloss": blend_ll}, os.path.join(out_dir, "blend_weights.json"))

        # -------------------------
        # Final training (SLOW mode) - predict test once per seed/model
        # -------------------------
        if bool(CFG["run"]["do_final"]):
            test_proba_by_model: Dict[str, np.ndarray] = {}

            if bool(CFG["run"].get("do_xgb", True)):
                proba, per_seed = final_train_and_predict(
                    CFG, XGBAdapter(),
                    X=X_xgb, y=y,
                    X_test=X_xgb_test,
                    cat_features=None,
                    best_iters_cv=cv_best_iters.get("xgb"),
                    out_dir=out_dir,
                )
                test_proba_by_model["xgb"] = proba

            if bool(CFG["run"].get("do_cat", True)):
                proba, per_seed = final_train_and_predict(
                    CFG, CATAdapter(),
                    X=X_catlgb, y=y,
                    X_test=X_catlgb_test,
                    cat_features=cat_cols,
                    best_iters_cv=cv_best_iters.get("cat"),
                    out_dir=out_dir,
                )
                test_proba_by_model["cat"] = proba

            if bool(CFG["run"].get("do_lgb", True)):
                proba, per_seed = final_train_and_predict(
                    CFG, LGBAdapter(),
                    X=X_catlgb, y=y,
                    X_test=X_catlgb_test,
                    cat_features=cat_cols,
                    best_iters_cv=cv_best_iters.get("lgb"),
                    out_dir=out_dir,
                )
                test_proba_by_model["lgb"] = proba

            # Blend final probabilities (and enforce valid probs)
            if blend_w and bool(CFG["run"].get("do_blend", False)):
                proba_final = np.zeros((len(test), K), dtype=np.float32)
                for name, w in blend_w.items():
                    if name in test_proba_by_model:
                        proba_final += float(w) * test_proba_by_model[name]
                proba_final = ensure_proba(proba_final, K, "final/blend", strict=False)
                print("[Blend] applied weights to final test proba")
            else:
                first = next(iter(test_proba_by_model))
                proba_final = ensure_proba(test_proba_by_model[first], K, f"final/{first}", strict=False)
                print(f"[Blend] disabled -> using {first} final proba")

            # Optional label shift EM on final proba
            proba_final = maybe_label_shift(CFG, "final", proba_final, pi_train)

            # Save proba for debugging/blending later
            np.save(os.path.join(out_dir, "test_proba_final.npy"), proba_final)

            # Submit labels (competition expects Rice_Type integer)
            pred_label = (proba_final.argmax(axis=1) + 1).astype(int)
            sub = sample.copy()
            sub[TARGET] = pred_label
            sub_path = os.path.join(out_dir, "submission.csv")
            sub.to_csv(sub_path, index=False)
            print(f"[Saved] {sub_path}")

            # Sanity: predicted class distribution
            dist = pd.Series(pred_label).value_counts().sort_index()
            dist_df = dist.reset_index()
            dist_df.columns = ["Rice_Type", "count"]
            save_csv(dist_df, out_dir, "predicted_class_distribution.csv")

            plt.figure(figsize=(8, 4))
            plt.bar(dist_df["Rice_Type"].astype(str), dist_df["count"].values)
            plt.xlabel("Rice_Type")
            plt.ylabel("Count")
            show_plot("Predicted class distribution (test)")

            print("[Done]")
