#!/usr/bin/env python3
# ============================================================
# Rice_Type Kaggle Pipeline — Refactored v4 (faster + reusable)
# ============================================================
# Key changes vs your earlier script:
# - Removes duplicate CV loops via reusable "ModelAdapter" interfaces
# - BIG speed-up: if final training is enabled, CV no longer predicts the *test* set per fold
#   (that work was redundant because final overwrote test_proba_* anyway)
# - Optional covariate-shift sample-weighting (adversarial validation) toggle
# - Correlation heatmap annotates each cell with the numeric correlation
# - Auto final rounds/iters computed from FAST CV best_iteration/best_iter
# - Learning-curve plots saved for:
#     (1) mean CV curves (with dashed vertical line at median best-iter)
#     (2) a single "final diagnostic" run with early stopping (so you can see the stopping point)
# - GPU toggles (CatBoost GPU is easy; LightGBM GPU depends on your installed build)
#
# NOTE:
# - You can keep using exactly the same train.csv/test.csv structure.
# - This script still writes everything into outputs/run_<timestamp>/.
# ============================================================

import os, sys, gc, json, math
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.metrics import accuracy_score, log_loss, confusion_matrix, classification_report, precision_recall_fscore_support, roc_auc_score

import xgboost as xgb
from catboost import CatBoostClassifier, Pool
import lightgbm as lgb


# ============================================================
# 0) CONFIG (edit only this section)
# ============================================================
CFG = {
    "modes": {"cv": "fast", "final": "slow"},

    "run": {
        "do_cv": True,
        "do_final": True,
        "do_xgb": True,
        "do_cat": True,
        "do_lgb": True,
        "do_blend": True,
    },

    "paths": {
        "train": "train.csv",
        "test": "test.csv",
        "sample_submission": "sample_submission.csv",
    },

    "eda": {
        "show_plots": True,
        "run_basic_eda": True,
        "plot_outliers": False,
        "max_boxplots": 10,

        # Correlation heatmap annotation
        "corr_annotate": True,
        "corr_fmt": "{:.2f}",
        "corr_figsize": (9, 7),
    },

    "overfit": {
        "enabled": True,
        "plot_mean_learning_curves": True,     # CV mean curves
        "save_mean_learning_curves_csv": True,
        "plot_final_diagnostic_curves": True,  # one early-stopping run per model in final mode
        "final_diag_valid_frac": 0.15,         # holdout split size for diagnostics
        "final_diag_seed": 777,
    },

    "cv": {
        "folds": 5,
        "seeds": [42],

        # BIG SPEED SWITCH:
        # If True, CV will predict the (huge) test set for every fold model.
        # If False, CV only computes OOF and metrics (fast), and final stage handles test predictions.
        # "auto" => False when do_final=True, else True.
        "predict_test": "auto",
    },

    "final": {
        "seeds": [42, 202, 999, 1337, 2024],
        # How to set the number of rounds/iters for full-data final training:
        # "from_fast_cv" => median best_iter from FAST CV * scale
        "rounds_policy": "from_fast_cv",
    },

    "predict": {"chunk_size": 250_000},

    # Label shift correction (Saerens et al. EM)
    "label_shift": {
        "enabled": False,
        "max_iter": 200,
        "tol": 1e-8,
        "clip": 1e-15,
    },

    # Covariate-shift weighting (adversarial validation -> importance weighting)
    "covshift": {
        "enabled": True,
        # weight = p(test|x)/p(train|x) (scaled to mean=1), then clipped
        "clip_min": 0.2,
        "clip_max": 5.0,
        # adversarial model params
        "lgb_params": {
            "objective": "binary",
            "metric": "auc",
            "learning_rate": 0.05,
            "num_leaves": 127,
            "min_data_in_leaf": 200,
            "feature_fraction": 0.9,
            "bagging_fraction": 0.9,
            "bagging_freq": 1,
            "lambda_l2": 2.0,
            "verbosity": -1,
            "num_threads": -1,
            "force_row_wise": True,
        },
        "num_boost_round": 2500,
        "early_stopping_rounds": 150,
    },

    # Hardware toggles (helpful if you run on the RTX 3060 machine)
    "hardware": {
        "cat_use_gpu": False,
        "cat_gpu_devices": "0",
        # LightGBM GPU works only if your LightGBM build supports it.
        "lgb_use_gpu": False,
    },

    # ---- XGBoost hyperparams ----
    "xgb": {
        "common": {
            "objective": "multi:softprob",
            "eval_metric": "mlogloss",
            "lambda": 2.0,
            "min_child_weight": 1.0,
            "verbosity": 0,
            "nthread": -1,
            "tree_method": "hist",
        },
        "fast": {
            "max_depth": 8,
            "eta": 0.06,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "num_boost_round": 4000,
            "early_stopping_rounds": 120,
        },
        "slow": {
            "max_depth": 9,
            "eta": 0.04,
            "subsample": 0.90,
            "colsample_bytree": 0.90,
            "num_boost_round": 9000,
            "early_stopping_rounds": 200,
        },
        "final_scale": 1.10,
        "final_min": 200,
    },

    # ---- CatBoost hyperparams ----
    "cat": {
        "common": {
            "loss_function": "MultiClass",
            "eval_metric": "MultiClass",
            "verbose": False,
            "thread_count": -1,
            "boosting_type": "Plain",
            "allow_writing_files": False,
        },
        "fast": {
            "iterations": 6000,
            "learning_rate": 0.07,
            "depth": 8,
            "l2_leaf_reg": 4.0,
            "od_type": "Iter",
            "od_wait": 200,
        },
        "slow": {
            "iterations": 12000,
            "learning_rate": 0.04,
            "depth": 9,
            "l2_leaf_reg": 4.0,
            "od_type": "Iter",
            "od_wait": 300,
        },
        "final_scale": 1.10,
        "final_min": 500,
    },

    # ---- LightGBM hyperparams ----
    "lgb": {
        "common": {
            "objective": "multiclass",
            "metric": "multi_logloss",
            "verbosity": -1,
            "num_threads": -1,
            "force_row_wise": True,
        },
        "fast": {
            "learning_rate": 0.05,
            "num_leaves": 127,
            "max_depth": -1,
            "min_data_in_leaf": 30,
            "feature_fraction": 0.85,
            "bagging_fraction": 0.85,
            "bagging_freq": 1,
            "lambda_l2": 2.0,
            "num_boost_round": 6000,
            "early_stopping_rounds": 150,
        },
        "slow": {
            "learning_rate": 0.03,
            "num_leaves": 255,
            "max_depth": -1,
            "min_data_in_leaf": 20,
            "feature_fraction": 0.90,
            "bagging_fraction": 0.90,
            "bagging_freq": 1,
            "lambda_l2": 2.0,
            "num_boost_round": 12000,
            "early_stopping_rounds": 250,
        },
        "final_scale": 1.10,
        "final_min": 300,
    },

    "blend": {"weight_step": 0.05},
}


# ============================================================
# 1) Run folder + logging (tee)
# ============================================================
RUN_TS = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT_DIR = os.path.join("outputs", f"run_{RUN_TS}")
os.makedirs(OUT_DIR, exist_ok=True)

LOG_PATH = os.path.join(OUT_DIR, "run_log.txt")
ORIG_STDOUT, ORIG_STDERR = sys.stdout, sys.stderr
log_f = open(LOG_PATH, "w", encoding="utf-8")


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


sys.stdout = Tee(ORIG_STDOUT, log_f)
sys.stderr = Tee(ORIG_STDERR, log_f)


def close_logger():
    try:
        log_f.flush()
    except Exception:
        pass
    try:
        log_f.close()
    except Exception:
        pass
    sys.stdout = ORIG_STDOUT
    sys.stderr = ORIG_STDERR


def save_csv(df: pd.DataFrame, name: str) -> str:
    path = os.path.join(OUT_DIR, name)
    df.to_csv(path, index=False)
    print(f"[Saved CSV] {path}")
    return path


def print_df(df: pd.DataFrame, title: str, head: int = 20):
    print(f"\n===== {title} | shape={df.shape} =====")
    if len(df) <= head:
        print(df.to_string(index=False))
    else:
        print(df.head(head).to_string(index=False))
        print(f"... ({len(df) - head} more rows)")


def show_plot():
    if CFG["eda"]["show_plots"]:
        plt.tight_layout()
        plt.show()
    plt.close()


print("============================================================")
print("RUN DIR:", OUT_DIR)
print("LOG    :", LOG_PATH)
print("XGB    :", xgb.__version__)
print("LGB    :", lgb.__version__)
print("CV MODE   :", CFG["modes"]["cv"], "| CV SEEDS:", CFG["cv"]["seeds"], "| folds:", CFG["cv"]["folds"])
print("FINAL MODE:", CFG["modes"]["final"], "| FINAL SEEDS:", CFG["final"]["seeds"])
print("============================================================")

with open(os.path.join(OUT_DIR, "config.json"), "w", encoding="utf-8") as f:
    json.dump(CFG, f, indent=2)
print("[Saved] config.json")


# ============================================================
# 2) Load data
# ============================================================
train = pd.read_csv(CFG["paths"]["train"])
test = pd.read_csv(CFG["paths"]["test"])
sample = pd.read_csv(CFG["paths"]["sample_submission"])

IDCOL = "Id"
TARGET = "Rice_Type"

assert IDCOL in train.columns and TARGET in train.columns
assert IDCOL in test.columns
assert list(sample.columns) == [IDCOL, TARGET]
if len(test) != len(sample):
    raise RuntimeError(f"[STOP] len(test)={len(test)} != len(sample)={len(sample)}")

print_df(train, "train head", head=10)
print_df(test, "test head", head=10)

# ============================================================
# 3) Feature groups + missing/constant columns
# ============================================================
feature_cols = [c for c in train.columns if c not in [IDCOL, TARGET]]
soil_cols = [c for c in feature_cols if c.startswith("Soil_Type")]
wild_cols = [c for c in feature_cols if c.startswith("Wilderness_Area")]
cont_cols = [
    "Elevation", "Aspect", "Slope",
    "Horizontal_Distance_To_Hydrology", "Vertical_Distance_To_Hydrology",
    "Horizontal_Distance_To_Roadways",
    "Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm",
    "Horizontal_Distance_To_Fire_Points",
]

print("\n===== FEATURE GROUPS =====")
print("Total features:", len(feature_cols))
print("Continuous    :", len(cont_cols))
print("Soil one-hot  :", len(soil_cols))
print("Wild one-hot  :", len(wild_cols))

print("\n===== MISSING VALUES =====")
print("train missing:", int(train.isna().sum().sum()))
print("test missing :", int(test.isna().sum().sum()))

# Fill one-hots with 0; continuous with train median (safe)
for c in soil_cols + wild_cols:
    train[c] = train[c].fillna(0)
    test[c] = test[c].fillna(0)
for c in cont_cols:
    med = float(train[c].median())
    train[c] = train[c].fillna(med)
    test[c] = test[c].fillna(med)

# Drop columns constant in BOTH train & test
const_both = [c for c in feature_cols if (train[c].nunique() == 1 and test[c].nunique() == 1)]
print("\nColumns constant in BOTH train and test:", const_both)
save_csv(pd.DataFrame({"constant_both_train_test": const_both}), "constant_columns_both.csv")

if const_both:
    train.drop(columns=const_both, inplace=True)
    test.drop(columns=const_both, inplace=True)
    feature_cols = [c for c in feature_cols if c not in const_both]
    soil_cols = [c for c in soil_cols if c not in const_both]
    wild_cols = [c for c in wild_cols if c not in const_both]

# One-hot integrity check (should be exactly 1)
if soil_cols:
    soil_sum_train = train[soil_cols].sum(axis=1)
    soil_sum_test = test[soil_cols].sum(axis=1)
    print("\nSoil one-hot row sum counts (train):")
    print(soil_sum_train.value_counts().head(10).to_string())
    print("\nSoil one-hot row sum counts (test):")
    print(soil_sum_test.value_counts().head(10).to_string())

if wild_cols:
    wild_sum_train = train[wild_cols].sum(axis=1)
    wild_sum_test = test[wild_cols].sum(axis=1)
    print("\nWilderness one-hot row sum counts (train):")
    print(wild_sum_train.value_counts().head(10).to_string())
    print("\nWilderness one-hot row sum counts (test):")
    print(wild_sum_test.value_counts().head(10).to_string())

# ============================================================
# 4) Target prep + class balance plots
# ============================================================
y_raw = train[TARGET].astype(int)
K = int(y_raw.nunique())
y = (y_raw - 1).astype(int)  # 0..K-1

pi_train = (np.bincount(y.values, minlength=K).astype(np.float64) / len(y)).astype(np.float32)

balance = y_raw.value_counts().sort_index().reset_index()
balance.columns = [TARGET, "count"]
print_df(balance, "Class balance (train)", head=50)
save_csv(balance, "target_distribution.csv")

if CFG["eda"]["show_plots"]:
    plt.figure()
    plt.bar(balance[TARGET].astype(str), balance["count"].values)
    plt.title("Class Balance (train)")
    plt.xlabel("Class")
    plt.ylabel("Count")
    show_plot()


# ============================================================
# 5) Basic EDA (optional) — correlation heatmap with numbers
# ============================================================
def plot_corr_heatmap(corr: pd.DataFrame, title: str):
    plt.figure(figsize=tuple(CFG["eda"]["corr_figsize"]))
    plt.imshow(corr.values, aspect="auto")
    plt.xticks(range(len(corr.columns)), corr.columns, rotation=90)
    plt.yticks(range(len(corr.index)), corr.index)
    plt.colorbar()
    plt.title(title)

    if CFG["eda"]["corr_annotate"]:
        fmt = CFG["eda"]["corr_fmt"]
        for i in range(corr.shape[0]):
            for j in range(corr.shape[1]):
                v = corr.values[i, j]
                plt.text(j, i, fmt.format(v), ha="center", va="center", fontsize=7)

    show_plot()


if CFG["eda"]["run_basic_eda"]:
    cont_stats = train[cont_cols].describe().T.reset_index().rename(columns={"index": "feature"})
    print_df(cont_stats, "Continuous stats (train)", head=30)
    save_csv(cont_stats, "continuous_stats_train.csv")

    corr = train[cont_cols].corr()
    save_csv(corr.reset_index().rename(columns={"index": "feature"}), "correlation_continuous_train.csv")

    if CFG["eda"]["show_plots"]:
        plot_corr_heatmap(corr, "Correlation Heatmap (Continuous)")

# ============================================================
# 6) Feature engineering
# ============================================================
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["Hydro_Distance_3D"] = np.sqrt(
        df["Horizontal_Distance_To_Hydrology"] ** 2 + df["Vertical_Distance_To_Hydrology"] ** 2
    )

    df["Hillshade_Mean"] = (df["Hillshade_9am"] + df["Hillshade_Noon"] + df["Hillshade_3pm"]) / 3.0
    df["Hillshade_Range"] = (
        df[["Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm"]].max(axis=1)
        - df[["Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm"]].min(axis=1)
    )

    rad = np.deg2rad(df["Aspect"].astype(np.float32))
    df["Aspect_sin"] = np.sin(rad)
    df["Aspect_cos"] = np.cos(rad)

    for c in [
        "Horizontal_Distance_To_Roadways",
        "Horizontal_Distance_To_Fire_Points",
        "Horizontal_Distance_To_Hydrology",
    ]:
        df[f"log1p_{c}"] = np.log1p(df[c].clip(lower=0))

    return df


def add_cat_indices_from_onehot(df: pd.DataFrame) -> pd.DataFrame:
    """
    Converts Soil_Type* and Wilderness_Area* one-hot columns to:
      - Soil_Type_Index in 1..40
      - Wilderness_Area_Index in 1..4
    Drops one-hot cols afterwards.
    Requires each row sums to exactly 1 for those groups.
    """
    df = df.copy()
    wild_cols_local = [c for c in df.columns if c.startswith("Wilderness_Area")]
    soil_cols_local = [c for c in df.columns if c.startswith("Soil_Type")]

    if wild_cols_local:
        w = df[wild_cols_local].to_numpy(dtype=np.uint8, copy=False)
        if not np.all(w.sum(axis=1) == 1):
            raise ValueError("Wilderness one-hot rows are not exactly-one-hot (sum != 1).")
        df["Wilderness_Area_Index"] = (np.argmax(w, axis=1) + 1).astype(np.int16)
        df.drop(columns=wild_cols_local, inplace=True)

    if soil_cols_local:
        s = df[soil_cols_local].to_numpy(dtype=np.uint8, copy=False)
        if not np.all(s.sum(axis=1) == 1):
            raise ValueError("Soil one-hot rows are not exactly-one-hot (sum != 1).")
        df["Soil_Type_Index"] = (np.argmax(s, axis=1) + 1).astype(np.int16)
        df.drop(columns=soil_cols_local, inplace=True)

    return df


def cast_float32_except(df: pd.DataFrame, exclude_cols: List[str]) -> pd.DataFrame:
    df = df.copy()
    for c in df.columns:
        if c in exclude_cols or c in [IDCOL, TARGET]:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype(np.float32)
    return df


# XGB data: keep one-hots
train_xgb = cast_float32_except(add_features(train), exclude_cols=[])
test_xgb = cast_float32_except(add_features(test), exclude_cols=[])

# CAT/LGB data: use categorical indices instead of one-hots
train_catlgb = add_features(add_cat_indices_from_onehot(train))
test_catlgb = add_features(add_cat_indices_from_onehot(test))

cat_cols = [c for c in ["Wilderness_Area_Index", "Soil_Type_Index"] if c in train_catlgb.columns]
train_catlgb = cast_float32_except(train_catlgb, exclude_cols=cat_cols)
test_catlgb = cast_float32_except(test_catlgb, exclude_cols=cat_cols)

fe_cols_xgb = [c for c in train_xgb.columns if c not in [IDCOL, TARGET]]
fe_cols_catlgb = [c for c in train_catlgb.columns if c not in [IDCOL, TARGET]]

print("\n===== FEATURE COUNT AFTER FE =====")
print("XGB     :", len(fe_cols_xgb))
print("CAT/LGB :", len(fe_cols_catlgb))
print("CAT/LGB categorical cols:", cat_cols)


# ============================================================
# 7) Label shift correction (EM)
# ============================================================
def estimate_test_prior_em(proba: np.ndarray, pi_train_: np.ndarray, max_iter: int, tol: float, clip: float) -> np.ndarray:
    P = np.clip(proba.astype(np.float64), clip, 1.0)
    pi_t = pi_train_.astype(np.float64).copy()
    for _ in range(max_iter):
        ratio = pi_t / pi_train_
        Q = P * ratio[None, :]
        Q /= Q.sum(axis=1, keepdims=True)
        new_pi_t = Q.mean(axis=0)
        if np.max(np.abs(new_pi_t - pi_t)) < tol:
            pi_t = new_pi_t
            break
        pi_t = new_pi_t
    pi_t /= pi_t.sum()
    return pi_t.astype(np.float32)


def apply_label_shift(proba: np.ndarray, pi_train_: np.ndarray, pi_test: np.ndarray, clip: float) -> np.ndarray:
    P = np.clip(proba.astype(np.float32), clip, 1.0)
    ratio = (pi_test / pi_train_).astype(np.float32)
    adj = P * ratio[None, :]
    adj /= adj.sum(axis=1, keepdims=True)
    return adj


def maybe_label_shift(name: str, proba: np.ndarray, pi_train_: np.ndarray) -> np.ndarray:
    if not CFG["label_shift"]["enabled"]:
        return proba
    pi_test = estimate_test_prior_em(
        proba,
        pi_train_=pi_train_,
        max_iter=int(CFG["label_shift"]["max_iter"]),
        tol=float(CFG["label_shift"]["tol"]),
        clip=float(CFG["label_shift"]["clip"]),
    )
    print(f"[LabelShift] {name}: estimated pi_test = {np.round(pi_test, 6)}")
    return apply_label_shift(proba, pi_train_=pi_train_, pi_test=pi_test, clip=float(CFG["label_shift"]["clip"]))


# ============================================================
# 8) Covariate shift weights (adversarial validation)
# ============================================================
def compute_covshift_weights(
    X_train: np.ndarray,
    X_test: np.ndarray,
    feature_names: List[str],
    seed: int = 777,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Train a classifier to separate train vs test.
    If it can separate them, we use p(test|x)/p(train|x) as a weight.
    """
    y_dom = np.concatenate([np.zeros(len(X_train), dtype=np.int32), np.ones(len(X_test), dtype=np.int32)])
    X_all = np.vstack([X_train, X_test]).astype(np.float32, copy=False)

    # Stratified split for adversarial validation
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    tr_idx, va_idx = next(sss.split(X_all, y_dom))

    dtr = lgb.Dataset(X_all[tr_idx], label=y_dom[tr_idx], feature_name=feature_names, free_raw_data=False)
    dva = lgb.Dataset(X_all[va_idx], label=y_dom[va_idx], feature_name=feature_names, free_raw_data=False)

    params = dict(CFG["covshift"]["lgb_params"])
    if CFG["hardware"]["lgb_use_gpu"]:
        params["device_type"] = "gpu"

    evals_result = {}
    booster = lgb.train(
        params,
        dtr,
        num_boost_round=int(CFG["covshift"]["num_boost_round"]),
        valid_sets=[dtr, dva],
        valid_names=["train", "valid"],
        callbacks=[
            lgb.early_stopping(int(CFG["covshift"]["early_stopping_rounds"]), verbose=False),
            lgb.log_evaluation(200),
            lgb.record_evaluation(evals_result),
        ],
    )

    bi = int(booster.best_iteration) if booster.best_iteration else int(CFG["covshift"]["num_boost_round"])
    p_valid = booster.predict(X_all[va_idx], num_iteration=bi)
    auc = float(roc_auc_score(y_dom[va_idx], p_valid))
    print(f"[CovShift] adversarial AUC(train vs test) = {auc:.6f} | best_iter={bi}")

    # Predict p(test|x) on TRAIN rows, then compute weight = p/(1-p)
    p_train = booster.predict(X_train, num_iteration=bi)
    eps = 1e-6
    p_train = np.clip(p_train, eps, 1 - eps)
    w = (p_train / (1 - p_train)).astype(np.float32)

    # Scale weights to mean 1 and clip
    w /= float(np.mean(w))
    w = np.clip(w, float(CFG["covshift"]["clip_min"]), float(CFG["covshift"]["clip_max"]))

    stats = {
        "adv_auc": auc,
        "best_iter": bi,
        "w_mean": float(np.mean(w)),
        "w_std": float(np.std(w)),
        "w_min": float(np.min(w)),
        "w_max": float(np.max(w)),
    }
    return w, stats


# ============================================================
# 9) Learning curve helpers (mean across folds)
# ============================================================
def curves_mean_std(curves_list: List[List[float]]):
    if not curves_list:
        return None
    min_len = min(len(c) for c in curves_list if c is not None and len(c) > 0)
    if min_len <= 0:
        return None
    mat = np.array([c[:min_len] for c in curves_list], dtype=np.float64)
    mean = mat.mean(axis=0)
    std = mat.std(axis=0)
    it = np.arange(min_len, dtype=np.int32)
    return it, mean, std


def plot_mean_learning_curves(model_name: str, train_curves, valid_curves, ylabel: str, best_iter_line: Optional[int]):
    if not (CFG["overfit"]["enabled"] and CFG["overfit"]["plot_mean_learning_curves"] and CFG["eda"]["show_plots"]):
        return
    out_tr = curves_mean_std(train_curves)
    out_va = curves_mean_std(valid_curves)
    if out_tr is None or out_va is None:
        print(f"[WARN] No learning curves to plot for {model_name}.")
        return

    it_tr, tr_mean, tr_std = out_tr
    it_va, va_mean, va_std = out_va
    L = min(len(it_tr), len(it_va))
    it = it_tr[:L]
    tr_mean, tr_std = tr_mean[:L], tr_std[:L]
    va_mean, va_std = va_mean[:L], va_std[:L]

    plt.figure(figsize=(9, 5))
    plt.plot(it, tr_mean, label="train (mean)")
    plt.plot(it, va_mean, label="valid (mean)")
    if best_iter_line is not None and best_iter_line >= 0:
        plt.axvline(best_iter_line, linestyle="--", linewidth=1, label=f"best_iter≈{best_iter_line}")
    plt.title(f"{model_name} Learning Curves (CV mean)")
    plt.xlabel("Iteration")
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True)
    show_plot()


def save_mean_learning_curves_csv(model_name: str, train_curves, valid_curves, train_col: str, valid_col: str):
    if not (CFG["overfit"]["enabled"] and CFG["overfit"]["save_mean_learning_curves_csv"]):
        return
    out_tr = curves_mean_std(train_curves)
    out_va = curves_mean_std(valid_curves)
    if out_tr is None or out_va is None:
        return
    it_tr, tr_mean, tr_std = out_tr
    it_va, va_mean, va_std = out_va
    L = min(len(it_tr), len(it_va))
    df = pd.DataFrame({
        "iter": it_tr[:L],
        f"{train_col}_mean": tr_mean[:L],
        f"{train_col}_std": tr_std[:L],
        f"{valid_col}_mean": va_mean[:L],
        f"{valid_col}_std": va_std[:L],
    })
    save_csv(df, f"{model_name}_learning_curves_mean.csv")


def plot_single_curve(model_name: str, train_curve: List[float], valid_curve: List[float], ylabel: str, best_iter: Optional[int]):
    if not (CFG["overfit"]["enabled"] and CFG["overfit"]["plot_final_diagnostic_curves"] and CFG["eda"]["show_plots"]):
        return
    L = min(len(train_curve), len(valid_curve))
    it = np.arange(L, dtype=np.int32)

    plt.figure(figsize=(9, 5))
    plt.plot(it, train_curve[:L], label="train")
    plt.plot(it, valid_curve[:L], label="valid")
    if best_iter is not None and best_iter >= 0:
        plt.axvline(best_iter, linestyle="--", linewidth=1, label=f"early_stop@{best_iter}")
    plt.title(f"{model_name} Final Diagnostic Learning Curve")
    plt.xlabel("Iteration")
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True)
    show_plot()


# ============================================================
# 10) Evaluation reporting
# ============================================================
def evaluate_oof(y_true: np.ndarray, proba: np.ndarray, name: str):
    y_pred = proba.argmax(axis=1)
    acc = accuracy_score(y_true, y_pred)
    ll = log_loss(y_true, proba, labels=list(range(K)))

    pr_m, rc_m, f1_m, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    pr_w, rc_w, f1_w, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)

    summary = pd.DataFrame([{
        "model": name,
        "accuracy": acc,
        "logloss": ll,
        "precision_macro": pr_m,
        "recall_macro": rc_m,
        "f1_macro": f1_m,
        "precision_weighted": pr_w,
        "recall_weighted": rc_w,
        "f1_weighted": f1_w,
    }])
    print_df(summary, f"{name} OOF summary", head=10)
    save_csv(summary, f"{name}_metrics_summary.csv")

    rep = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    rep_df = pd.DataFrame(rep).T.reset_index().rename(columns={"index": "class"})
    save_csv(rep_df, f"{name}_classification_report.csv")

    cm = confusion_matrix(y_true, y_pred, labels=list(range(K)))
    cm_df = pd.DataFrame(cm, columns=[f"pred_{i + 1}" for i in range(K)])
    cm_df.insert(0, "true_class", [i + 1 for i in range(K)])
    save_csv(cm_df, f"{name}_confusion_matrix_raw.csv")

    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    cmn_df = pd.DataFrame(cm_norm, columns=[f"pred_{i + 1}" for i in range(K)])
    cmn_df.insert(0, "true_class", [i + 1 for i in range(K)])
    save_csv(cmn_df, f"{name}_confusion_matrix_norm.csv")

    if CFG["eda"]["show_plots"]:
        plt.figure(figsize=(7, 6))
        plt.imshow(cm, aspect="auto")
        plt.title(f"{name} Confusion Matrix (raw)")
        plt.xticks(range(K), [str(i + 1) for i in range(K)])
        plt.yticks(range(K), [str(i + 1) for i in range(K)])
        plt.colorbar()
        show_plot()

        plt.figure(figsize=(7, 6))
        plt.imshow(cm_norm, aspect="auto")
        plt.title(f"{name} Confusion Matrix (row-normalized)")
        plt.xticks(range(K), [str(i + 1) for i in range(K)])
        plt.yticks(range(K), [str(i + 1) for i in range(K)])
        plt.colorbar()
        show_plot()

    return summary


# ============================================================
# 11) Model adapters (CV + Final share the same fit/predict)
# ============================================================
@dataclass
class FitArtifacts:
    best_iter: int
    train_curve: Optional[List[float]] = None
    valid_curve: Optional[List[float]] = None


class ModelAdapter:
    name: str

    def fit(
        self,
        X_tr,
        y_tr,
        X_va,
        y_va,
        sample_weight_tr: Optional[np.ndarray],
        sample_weight_va: Optional[np.ndarray],
        mode: str,
        seed: int,
    ):
        raise NotImplementedError

    def predict_proba(self, model, X) -> np.ndarray:
        raise NotImplementedError

    def get_fit_artifacts(self, model, evals_result) -> FitArtifacts:
        raise NotImplementedError


class XGBAdapter(ModelAdapter):
    name = "xgb"

    def _params(self, mode: str, seed: int) -> Tuple[Dict, int, int]:
        p = dict(CFG["xgb"]["common"])
        p.update(CFG["xgb"][mode])
        p["num_class"] = K
        p["seed"] = seed
        num_boost_round = int(p.pop("num_boost_round"))
        es = int(p.pop("early_stopping_rounds"))
        return p, num_boost_round, es

    def fit(self, X_tr, y_tr, X_va, y_va, sample_weight_tr, sample_weight_va, mode, seed):
        params, num_boost_round, es = self._params(mode, seed)
        dtr = xgb.DMatrix(X_tr, label=y_tr, weight=sample_weight_tr)
        dva = xgb.DMatrix(X_va, label=y_va, weight=sample_weight_va)
        evals_result = {}
        model = xgb.train(
            params,
            dtr,
            num_boost_round=num_boost_round,
            evals=[(dtr, "train"), (dva, "valid")],
            early_stopping_rounds=es,
            evals_result=evals_result,
            verbose_eval=False,
        )
        return model, evals_result

    def predict_proba(self, model, X) -> np.ndarray:
        return model.predict(xgb.DMatrix(X)).astype(np.float32)

    def get_fit_artifacts(self, model, evals_result) -> FitArtifacts:
        bi = int(model.best_iteration)
        tr_curve = evals_result.get("train", {}).get("mlogloss", [])
        va_curve = evals_result.get("valid", {}).get("mlogloss", [])
        return FitArtifacts(best_iter=bi, train_curve=tr_curve, valid_curve=va_curve)


class CatAdapter(ModelAdapter):
    name = "cat"

    def _params(self, mode: str, seed: int, for_cv: bool) -> Dict:
        p = dict(CFG["cat"]["common"])
        p.update(CFG["cat"][mode])
        p["random_seed"] = seed
        if CFG["hardware"]["cat_use_gpu"]:
            p["task_type"] = "GPU"
            p["devices"] = CFG["hardware"]["cat_gpu_devices"]
        else:
            p["task_type"] = "CPU"

        if for_cv:
            p["use_best_model"] = True
        else:
            # for full training no eval_set; remove OD params
            p.pop("od_type", None)
            p.pop("od_wait", None)
        return p

    def fit(self, X_tr, y_tr, X_va, y_va, sample_weight_tr, sample_weight_va, mode, seed):
        params = self._params(mode, seed, for_cv=True)
        tr_pool = Pool(X_tr, y_tr, cat_features=CAT_FEATURE_IDXS, weight=sample_weight_tr)
        va_pool = Pool(X_va, y_va, cat_features=CAT_FEATURE_IDXS, weight=sample_weight_va)
        model = CatBoostClassifier(**params)
        model.fit(tr_pool, eval_set=va_pool)
        evals = model.get_evals_result()
        return model, evals

    def predict_proba(self, model, X) -> np.ndarray:
        pool = Pool(X, cat_features=CAT_FEATURE_IDXS)
        return model.predict_proba(pool).astype(np.float32)

    def get_fit_artifacts(self, model, evals_result) -> FitArtifacts:
        bi = int(model.get_best_iteration())
        learn = evals_result.get("learn", {}).get("MultiClass", [])
        valid = evals_result.get("validation", {}).get("MultiClass", [])
        return FitArtifacts(best_iter=bi, train_curve=learn, valid_curve=valid)


class LGBAdapter(ModelAdapter):
    name = "lgb"

    def _params(self, mode: str, seed: int) -> Tuple[Dict, int, int]:
        p = dict(CFG["lgb"]["common"])
        p.update(CFG["lgb"][mode])
        p["num_class"] = K
        p["seed"] = seed
        p["feature_fraction_seed"] = seed
        p["bagging_seed"] = seed
        p["data_random_seed"] = seed
        if CFG["hardware"]["lgb_use_gpu"]:
            p["device_type"] = "gpu"
        num_boost_round = int(p.pop("num_boost_round"))
        es = int(p.pop("early_stopping_rounds"))
        return p, num_boost_round, es

    def fit(self, X_tr, y_tr, X_va, y_va, sample_weight_tr, sample_weight_va, mode, seed):
        params, num_boost_round, es = self._params(mode, seed)
        dtr = lgb.Dataset(X_tr, label=y_tr, weight=sample_weight_tr, categorical_feature=CAT_FEATURE_IDXS, free_raw_data=False)
        dva = lgb.Dataset(X_va, label=y_va, weight=sample_weight_va, categorical_feature=CAT_FEATURE_IDXS, free_raw_data=False)
        evals_result = {}
        booster = lgb.train(
            params,
            dtr,
            num_boost_round=num_boost_round,
            valid_sets=[dtr, dva],
            valid_names=["train", "valid"],
            callbacks=[
                lgb.early_stopping(es, verbose=False),
                lgb.log_evaluation(200),
                lgb.record_evaluation(evals_result),
            ],
        )
        return booster, evals_result

    def predict_proba(self, model, X) -> np.ndarray:
        bi = int(model.best_iteration) if model.best_iteration else None
        if bi is None:
            return model.predict(X).astype(np.float32)
        return model.predict(X, num_iteration=bi).astype(np.float32)

    def get_fit_artifacts(self, model, evals_result) -> FitArtifacts:
        bi = int(model.best_iteration) if model.best_iteration else 0
        tr_curve = evals_result.get("train", {}).get("multi_logloss", [])
        va_curve = evals_result.get("valid", {}).get("multi_logloss", [])
        # LGB best_iteration is 1-based; for plotting we use 0-based x axis
        return FitArtifacts(best_iter=max(0, bi - 1), train_curve=tr_curve, valid_curve=va_curve)


# ============================================================
# 12) CV runner (shared)
# ============================================================
def resolve_cv_predict_test_flag() -> bool:
    v = CFG["cv"]["predict_test"]
    if isinstance(v, bool):
        return v
    # auto
    return not bool(CFG["run"]["do_final"])


def run_cv(
    adapter: ModelAdapter,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: Optional[np.ndarray],
    sample_weight: Optional[np.ndarray],
    mode: str,
) -> Tuple[np.ndarray, Optional[np.ndarray], pd.DataFrame, List[List[float]], List[List[float]], List[int]]:
    folds = int(CFG["cv"]["folds"])
    seeds = list(CFG["cv"]["seeds"])
    do_test_pred = resolve_cv_predict_test_flag() and (X_test is not None)

    oof = np.zeros((len(X_train), K), dtype=np.float32)
    test_pred = np.zeros((len(X_test), K), dtype=np.float32) if do_test_pred else None

    fold_rows = []
    train_curves, valid_curves = [], []
    best_iters = []

    total_models = folds * len(seeds)

    for seed in seeds:
        skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        for fold, (tr_idx, va_idx) in enumerate(skf.split(X_train, y_train), 1):
            X_tr, X_va = X_train[tr_idx], X_train[va_idx]
            y_tr, y_va = y_train[tr_idx], y_train[va_idx]

            sw_tr = sample_weight[tr_idx] if sample_weight is not None else None
            sw_va = sample_weight[va_idx] if sample_weight is not None else None

            model, evals_result = adapter.fit(X_tr, y_tr, X_va, y_va, sw_tr, sw_va, mode=mode, seed=seed)
            arts = adapter.get_fit_artifacts(model, evals_result)

            va_proba = adapter.predict_proba(model, X_va)
            oof[va_idx] += va_proba / len(seeds)

            if do_test_pred:
                # Predict test in chunks to keep memory stable
                chunk = int(CFG["predict"]["chunk_size"])
                parts = []
                for i in range(0, len(X_test), chunk):
                    parts.append(adapter.predict_proba(model, X_test[i:i + chunk]))
                fold_test = np.vstack(parts).astype(np.float32)
                test_pred += fold_test / total_models

            acc = accuracy_score(y_va, va_proba.argmax(axis=1))
            ll = log_loss(y_va, va_proba, labels=list(range(K)))

            fold_rows.append({"seed": seed, "fold": fold, "best_iter": int(arts.best_iter), "acc": acc, "logloss": ll})
            best_iters.append(int(arts.best_iter))

            if CFG["overfit"]["enabled"] and arts.train_curve and arts.valid_curve:
                train_curves.append(list(arts.train_curve))
                valid_curves.append(list(arts.valid_curve))

            print(f"[{adapter.name.upper()} CV | mode={mode} | seed={seed} | fold={fold}] acc={acc:.5f} logloss={ll:.5f} best_iter={int(arts.best_iter)}")

            del model, evals_result, va_proba
            gc.collect()

    folds_df = pd.DataFrame(fold_rows)
    return oof, test_pred, folds_df, train_curves, valid_curves, best_iters


# ============================================================
# 13) Final rounds/iters from FAST CV
# ============================================================
def compute_final_rounds_from_fast(best_iters: List[int], model_key: str) -> int:
    if not best_iters:
        raise RuntimeError(f"No best_iters for {model_key}; cannot compute final rounds.")
    med = int(np.median(best_iters))
    if model_key == "xgb":
        return int(max(CFG["xgb"]["final_min"], med * CFG["xgb"]["final_scale"]))
    if model_key == "cat":
        return int(max(CFG["cat"]["final_min"], med * CFG["cat"]["final_scale"]))
    if model_key == "lgb":
        return int(max(CFG["lgb"]["final_min"], med * CFG["lgb"]["final_scale"]))
    raise ValueError(model_key)


# ============================================================
# 14) Final training (full-data) + optional diagnostic learning curve
# ============================================================
def final_train_predict_xgb(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, sample_weight: Optional[np.ndarray], rounds: int, mode: str) -> np.ndarray:
    params = dict(CFG["xgb"]["common"])
    params.update(CFG["xgb"][mode])
    params["num_class"] = K

    # remove early-stopping keys (we're using fixed rounds here)
    params.pop("num_boost_round", None)
    params.pop("early_stopping_rounds", None)

    dtr = xgb.DMatrix(Xtr, label=ytr, weight=sample_weight)
    preds = np.zeros((len(Xte), K), dtype=np.float32)

    for seed in CFG["final"]["seeds"]:
        params_seed = dict(params)
        params_seed["seed"] = int(seed)
        model = xgb.train(params_seed, dtr, num_boost_round=int(rounds), verbose_eval=False)

        # chunked predict
        chunk = int(CFG["predict"]["chunk_size"])
        parts = []
        for i in range(0, len(Xte), chunk):
            parts.append(model.predict(xgb.DMatrix(Xte[i:i + chunk])))
        preds += np.vstack(parts).astype(np.float32) / len(CFG["final"]["seeds"])

        print(f"[XGB FINAL | seed={seed}] done")
        del model
        gc.collect()

    return preds


def final_train_predict_cat(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, sample_weight: Optional[np.ndarray], iters: int, mode: str) -> np.ndarray:
    params = dict(CFG["cat"]["common"])
    params.update(CFG["cat"][mode])
    params["iterations"] = int(iters)
    params["random_seed"] = 0  # overwritten per-seed

    # remove OD params for full training (no eval_set)
    params.pop("od_type", None)
    params.pop("od_wait", None)

    if CFG["hardware"]["cat_use_gpu"]:
        params["task_type"] = "GPU"
        params["devices"] = CFG["hardware"]["cat_gpu_devices"]
    else:
        params["task_type"] = "CPU"

    tr_pool = Pool(Xtr, ytr, cat_features=CAT_FEATURE_IDXS, weight=sample_weight)

    preds = np.zeros((len(Xte), K), dtype=np.float32)
    chunk = int(CFG["predict"]["chunk_size"])

    for seed in CFG["final"]["seeds"]:
        params_seed = dict(params)
        params_seed["random_seed"] = int(seed)
        model = CatBoostClassifier(**params_seed)
        model.fit(tr_pool)

        parts = []
        for i in range(0, len(Xte), chunk):
            pool = Pool(Xte[i:i + chunk], cat_features=CAT_FEATURE_IDXS)
            parts.append(model.predict_proba(pool))
        preds += np.vstack(parts).astype(np.float32) / len(CFG["final"]["seeds"])

        print(f"[CAT FINAL | seed={seed}] done")
        del model
        gc.collect()

    return preds


def final_train_predict_lgb(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, sample_weight: Optional[np.ndarray], rounds: int, mode: str) -> np.ndarray:
    params = dict(CFG["lgb"]["common"])
    params.update(CFG["lgb"][mode])
    params["num_class"] = K

    # remove early-stopping keys
    params.pop("num_boost_round", None)
    params.pop("early_stopping_rounds", None)

    if CFG["hardware"]["lgb_use_gpu"]:
        params["device_type"] = "gpu"

    preds = np.zeros((len(Xte), K), dtype=np.float32)

    for seed in CFG["final"]["seeds"]:
        params_seed = dict(params)
        params_seed["seed"] = int(seed)
        params_seed["feature_fraction_seed"] = int(seed)
        params_seed["bagging_seed"] = int(seed)
        params_seed["data_random_seed"] = int(seed)

        dtrain = lgb.Dataset(Xtr, label=ytr, weight=sample_weight, categorical_feature=CAT_FEATURE_IDXS, free_raw_data=False)
        booster = lgb.train(params_seed, dtrain, num_boost_round=int(rounds))

        chunk = int(CFG["predict"]["chunk_size"])
        out = np.zeros((len(Xte), K), dtype=np.float32)
        for i in range(0, len(Xte), chunk):
            out[i:i + chunk] = booster.predict(Xte[i:i + chunk], num_iteration=int(rounds)).astype(np.float32)
        preds += out / len(CFG["final"]["seeds"])

        print(f"[LGB FINAL | seed={seed}] done")
        del booster, dtrain
        gc.collect()

    return preds


def final_diagnostic_curve(adapter: ModelAdapter, X: np.ndarray, y_: np.ndarray, sample_weight: Optional[np.ndarray], mode: str, title: str, ylabel: str):
    if not (CFG["overfit"]["enabled"] and CFG["overfit"]["plot_final_diagnostic_curves"]):
        return

    frac = float(CFG["overfit"]["final_diag_valid_frac"])
    seed = int(CFG["overfit"]["final_diag_seed"])
    sss = StratifiedShuffleSplit(n_splits=1, test_size=frac, random_state=seed)
    tr_idx, va_idx = next(sss.split(X, y_))

    X_tr, X_va = X[tr_idx], X[va_idx]
    y_tr, y_va = y_[tr_idx], y_[va_idx]
    sw_tr = sample_weight[tr_idx] if sample_weight is not None else None
    sw_va = sample_weight[va_idx] if sample_weight is not None else None

    model, evals_result = adapter.fit(X_tr, y_tr, X_va, y_va, sw_tr, sw_va, mode=mode, seed=seed)
    arts = adapter.get_fit_artifacts(model, evals_result)

    if arts.train_curve and arts.valid_curve:
        plot_single_curve(title, arts.train_curve, arts.valid_curve, ylabel=ylabel, best_iter=int(arts.best_iter))

    del model, evals_result
    gc.collect()


# ============================================================
# 15) Prepare matrices (numpy) for speed
# ============================================================
X_xgb = train_xgb[fe_cols_xgb].to_numpy(dtype=np.float32, copy=False)
Xte_xgb = test_xgb[fe_cols_xgb].to_numpy(dtype=np.float32, copy=False)

X_cat = train_catlgb[fe_cols_catlgb].to_numpy(copy=False)
Xte_cat = test_catlgb[fe_cols_catlgb].to_numpy(copy=False)

# CAT_FEATURE_IDXS: positions in fe_cols_catlgb that are categorical
CAT_FEATURE_IDXS = [fe_cols_catlgb.index(c) for c in cat_cols] if cat_cols else []
y_np = y.values.astype(np.int32)

# ============================================================
# 16) Covariate shift weights (optional)
# ============================================================
sample_weight = None
cov_stats = None
if CFG["covshift"]["enabled"]:
    # Use CAT/LGB feature space for covshift (fewer cols and explicit categorical indices)
    X_train_for_w = X_cat.astype(np.float32, copy=False)
    X_test_for_w = Xte_cat.astype(np.float32, copy=False)
    sample_weight, cov_stats = compute_covshift_weights(X_train_for_w, X_test_for_w, feature_names=fe_cols_catlgb, seed=777)

    save_csv(pd.DataFrame([cov_stats]), "covshift_weight_stats.csv")
    # Save weight distribution
    w_df = pd.DataFrame({"weight": sample_weight})
    save_csv(w_df.describe().T.reset_index().rename(columns={"index": "stat"}), "covshift_weight_describe.csv")

    if CFG["eda"]["show_plots"]:
        plt.figure()
        plt.hist(sample_weight, bins=50)
        plt.title("Covariate-Shift Weights Distribution")
        plt.xlabel("weight")
        plt.ylabel("count")
        show_plot()

# ============================================================
# 17) CV
# ============================================================
cv_mode = CFG["modes"]["cv"]
final_mode = CFG["modes"]["final"]

oof_xgb = oof_cat = oof_lgb = None
test_proba_xgb = test_proba_cat = test_proba_lgb = None

summaries = []
best_iters_fast = {}

if CFG["run"]["do_cv"]:
    if CFG["run"]["do_xgb"]:
        xgb_ad = XGBAdapter()
        oof_xgb, cv_test_xgb, folds_df, tr_curves, va_curves, best_iters = run_cv(
            xgb_ad, X_xgb, y_np, Xte_xgb, sample_weight, mode=cv_mode
        )
        save_csv(folds_df, "xgb_cv_folds.csv")
        best_iters_fast["xgb"] = best_iters
        save_mean_learning_curves_csv("xgb", tr_curves, va_curves, "train_mlogloss", "valid_mlogloss")
        plot_mean_learning_curves("XGB", tr_curves, va_curves, ylabel="mlogloss", best_iter_line=int(np.median(best_iters)) if best_iters else None)
        summaries.append(evaluate_oof(y_np, oof_xgb, "xgb"))
        if cv_test_xgb is not None:
            test_proba_xgb = cv_test_xgb  # only if predict_test=True/auto

    if CFG["run"]["do_cat"]:
        cat_ad = CatAdapter()
        oof_cat, cv_test_cat, folds_df, tr_curves, va_curves, best_iters = run_cv(
            cat_ad, X_cat, y_np, Xte_cat, sample_weight, mode=cv_mode
        )
        save_csv(folds_df, "cat_cv_folds.csv")
        best_iters_fast["cat"] = best_iters
        save_mean_learning_curves_csv("cat", tr_curves, va_curves, "train_multiclass", "valid_multiclass")
        plot_mean_learning_curves("CAT", tr_curves, va_curves, ylabel="MultiClass", best_iter_line=int(np.median(best_iters)) if best_iters else None)
        summaries.append(evaluate_oof(y_np, oof_cat, "cat"))
        if cv_test_cat is not None:
            test_proba_cat = cv_test_cat

    if CFG["run"]["do_lgb"]:
        lgb_ad = LGBAdapter()
        oof_lgb, cv_test_lgb, folds_df, tr_curves, va_curves, best_iters = run_cv(
            lgb_ad, X_cat.astype(np.float32, copy=False), y_np, Xte_cat.astype(np.float32, copy=False), sample_weight, mode=cv_mode
        )
        save_csv(folds_df, "lgb_cv_folds.csv")
        best_iters_fast["lgb"] = best_iters
        save_mean_learning_curves_csv("lgb", tr_curves, va_curves, "train_multi_logloss", "valid_multi_logloss")
        plot_mean_learning_curves("LGB", tr_curves, va_curves, ylabel="multi_logloss", best_iter_line=int(np.median(best_iters)) if best_iters else None)
        summaries.append(evaluate_oof(y_np, oof_lgb, "lgb"))
        if cv_test_lgb is not None:
            test_proba_lgb = cv_test_lgb

    if summaries:
        all_sum = pd.concat(summaries, axis=0, ignore_index=True)
        print_df(all_sum, "OOF Summary (All Models)", head=10)
        save_csv(all_sum, "metrics_summary_all_models.csv")

# ============================================================
# 18) Final training (full data)
# ============================================================
if CFG["run"]["do_final"]:
    # Compute rounds/iters from FAST CV if available
    final_rounds = {}
    if CFG["final"]["rounds_policy"] == "from_fast_cv":
        for k in ["xgb", "cat", "lgb"]:
            if k in best_iters_fast and best_iters_fast[k]:
                final_rounds[k] = compute_final_rounds_from_fast(best_iters_fast[k], k)
    print("[Final] computed rounds/iters:", final_rounds)

    # Optional diagnostic curves (one early-stopping run per model) in FINAL mode
    if CFG["overfit"]["plot_final_diagnostic_curves"]:
        if CFG["run"]["do_xgb"]:
            final_diagnostic_curve(XGBAdapter(), X_xgb, y_np, sample_weight, mode=final_mode, title="XGB", ylabel="mlogloss")
        if CFG["run"]["do_cat"]:
            final_diagnostic_curve(CatAdapter(), X_cat, y_np, sample_weight, mode=final_mode, title="CAT", ylabel="MultiClass")
        if CFG["run"]["do_lgb"]:
            final_diagnostic_curve(LGBAdapter(), X_cat.astype(np.float32, copy=False), y_np, sample_weight, mode=final_mode, title="LGB", ylabel="multi_logloss")

    if CFG["run"]["do_xgb"]:
        rounds = int(final_rounds.get("xgb", 1200))
        print(f"\n[XGB FINAL] mode={final_mode} | rounds={rounds} (policy={CFG['final']['rounds_policy']})")
        test_proba_xgb = final_train_predict_xgb(X_xgb, y_np, Xte_xgb, sample_weight, rounds=rounds, mode=final_mode)

    if CFG["run"]["do_cat"]:
        iters = int(final_rounds.get("cat", 4000))
        print(f"\n[CAT FINAL] mode={final_mode} | iters={iters} (policy={CFG['final']['rounds_policy']})")
        test_proba_cat = final_train_predict_cat(X_cat, y_np, Xte_cat, sample_weight, iters=iters, mode=final_mode)

    if CFG["run"]["do_lgb"]:
        rounds = int(final_rounds.get("lgb", 2000))
        print(f"\n[LGB FINAL] mode={final_mode} | rounds={rounds} (policy={CFG['final']['rounds_policy']})")
        test_proba_lgb = final_train_predict_lgb(X_cat.astype(np.float32, copy=False), y_np, Xte_cat.astype(np.float32, copy=False), sample_weight, rounds=rounds, mode=final_mode)

# ============================================================
# 19) Submissions
# ============================================================
def make_submission(test_ids, proba, out_name, label_shift_name):
    proba_adj = maybe_label_shift(label_shift_name, proba, pi_train_=pi_train)
    pred_label = proba_adj.argmax(axis=1) + 1
    sub = pd.DataFrame({IDCOL: test_ids, TARGET: pred_label.astype(int)})
    out_path = os.path.join(OUT_DIR, out_name)
    sub.to_csv(out_path, index=False)
    print(f"[Saved SUB] {out_path}")
    print_df(sub.head(10), f"Preview: {out_name}", head=10)
    return sub, out_path


def save_pred_distribution(sub_df, name):
    dist = sub_df[TARGET].value_counts(normalize=True).sort_index().reset_index()
    dist.columns = [TARGET, "pct"]
    print_df(dist, f"Predicted class distribution: {name}", head=50)
    save_csv(dist, f"pred_distribution_{name}.csv")


test_ids = test[IDCOL].values
subs_written = []

if test_proba_xgb is not None:
    sub, _ = make_submission(test_ids, test_proba_xgb, "submission_xgb.csv", "xgb")
    subs_written.append("submission_xgb.csv")
    save_pred_distribution(sub, "xgb")

if test_proba_cat is not None:
    sub, _ = make_submission(test_ids, test_proba_cat, "submission_cat.csv", "cat")
    subs_written.append("submission_cat.csv")
    save_pred_distribution(sub, "cat")

if test_proba_lgb is not None:
    sub, _ = make_submission(test_ids, test_proba_lgb, "submission_lgb.csv", "lgb")
    subs_written.append("submission_lgb.csv")
    save_pred_distribution(sub, "lgb")

if CFG["run"]["do_blend"]:
    if (test_proba_xgb is not None) and (test_proba_cat is not None):
        blend = 0.5 * test_proba_xgb + 0.5 * test_proba_cat
        sub, _ = make_submission(test_ids, blend, "submission_blend_xgb_cat_50.csv", "blend_xgb_cat_50")
        subs_written.append("submission_blend_xgb_cat_50.csv")
        save_pred_distribution(sub, "blend_xgb_cat_50")

    if (test_proba_xgb is not None) and (test_proba_cat is not None) and (test_proba_lgb is not None):
        blend3 = (test_proba_xgb + test_proba_cat + test_proba_lgb) / 3.0
        sub, _ = make_submission(test_ids, blend3, "submission_blend3_equal.csv", "blend3_equal")
        subs_written.append("submission_blend3_equal.csv")
        save_pred_distribution(sub, "blend3_equal")

manifest = pd.DataFrame([{
    "run_dir": OUT_DIR,
    "log_file": LOG_PATH,
    "cv_mode": cv_mode,
    "final_mode": final_mode,
    "cv_seeds": str(CFG["cv"]["seeds"]),
    "final_seeds": str(CFG["final"]["seeds"]),
    "label_shift_enabled": str(CFG["label_shift"]["enabled"]),
    "covshift_enabled": str(CFG["covshift"]["enabled"]),
    "cv_predict_test": str(CFG["cv"]["predict_test"]),
    "submissions": "; ".join(subs_written),
}])
save_csv(manifest, "manifest.csv")

print("\nDONE.")
print("Run folder:", OUT_DIR)
print("Submissions created:", subs_written)

close_logger()
