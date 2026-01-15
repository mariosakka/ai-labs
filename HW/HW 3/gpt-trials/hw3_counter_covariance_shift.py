# ============================================================
# Rice_Type Kaggle Pipeline — CLEAN + PARAMETRIZED + EDA + PLOTS
# ============================================================
# What this does:
# 1) Loads train/test/sample_submission
# 2) EDA (optional): class balance, missing, correlation heatmap, boxplots/hists, outlier summary
# 3) Feature engineering
# 4) CV (OOF) for XGB + CAT + LGB (optional)
#    - Overfitting checks: train vs valid learning curves (MEAN across folds & seeds)
#    - Gap at best iteration (valid - train) per fold + aggregate
# 5) Final training (optional) with FINAL_SEEDS
# 6) Label-shift prior correction (EM) applied to ALL outputs (xgb/cat/lgb/blends)
# 7) Creates submissions + saves artifacts to outputs/run_<timestamp>/
#
# IMPORTANT:
# - XGB uses one-hot Soil/Wilderness (as in your original)
# - CAT + LGB use categorical indices Soil_Type_Index / Wilderness_Area_Index
#   (converted from one-hot)
#
# ADDED (as requested):
# - Covariate-shift importance weighting (train-vs-test detector) with a switch
#   CFG["covariate_shift"]["enabled"] = True/False
# - Everything else unchanged
# ============================================================

# --- (optional Colab installs) ---
# !pip -q install -U xgboost catboost lightgbm packaging matplotlib

import os, sys, gc, json, shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from datetime import datetime
from packaging import version

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (
    accuracy_score, log_loss, confusion_matrix,
    classification_report, precision_recall_fscore_support,
    roc_auc_score
)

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
        # --- CHANGE THESE ---
        "train": "train.csv",
        "test": "test.csv",
        "sample_submission": "sample_submission.csv",
    },

    "eda": {
        "show_plots": True,          # show plots inline
        "run_basic_eda": True,       # stats + corr heatmap
        "plot_outliers": True,       # boxplots & hist (can be many)
        "max_boxplots": 10,          # safety cap for boxplots/hists
    },

    "overfit": {
        "enabled": True,
        "plot_mean_learning_curves": True,   # mean across folds+seeds
        "save_mean_learning_curves_csv": True,
    },

    "cv": {"folds": 5, "seeds": [42]},
    "final": {"seeds": [42, 202, 999, 1337, 2024]},

    "predict": {"chunk_size": 200_000},

    # Label shift correction (Saerens et al. EM)
    "label_shift": {
        "enabled": False,
        "max_iter": 200,
        "tol": 1e-8,
        "clip": 1e-15,
    },

    # ----------------------------
    # NEW: Covariate shift weighting (train-vs-test detector)
    # ----------------------------
    "covariate_shift": {
        "enabled": False,          # <--- SWITCH: True/False
        "max_test_rows": None,     # None = use ALL test rows; or set e.g. 200_000 for speed
        "seed": 42,
        "val_size": 0.2,
        "num_boost_round": 5000,
        "early_stopping_rounds": 200,

        # soften / safety
        "power": 1.0,              # 1.0 = full strength; try 0.5 to soften
        "clip_min": 0.05,
        "clip_max": 20.0,

        # whether to weight validation sets during CV (affects early stopping)
        "weight_valid_in_cv": True,

        "detector_params": {
            "objective": "binary",
            "metric": "auc",
            "learning_rate": 0.05,
            "num_leaves": 128,
            "min_data_in_leaf": 200,
            "feature_fraction": 0.9,
            "bagging_fraction": 0.9,
            "bagging_freq": 1,
            "verbosity": -1,
            "force_row_wise": True,
        },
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
            # CPU-safe default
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
        "final_rounds_policy": "fixed",  # from_cv or fixed
        "xgb_final_rounds_fixed": 1200,
        "final_rounds_scale": 1.10,
        "final_rounds_min": 200,
    },

    # ---- CatBoost hyperparams ----
    "cat": {
        "common": {
            "loss_function": "MultiClass",
            "eval_metric": "MultiClass",
            "task_type": "CPU",          # set "GPU" if you want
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
        "final_iters_policy": "fixed",  # from_cv or fixed
        "cat_final_iters_fixed": 4000,
        "final_iters_scale": 1.10,
        "final_iters_min": 500,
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
        "final_rounds_policy": "fixed",  # from_cv or fixed
        "lgb_final_rounds_fixed": 2000,
        "final_rounds_scale": 1.10,
        "final_rounds_min": 300,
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
    try: log_f.flush()
    except: pass
    try: log_f.close()
    except: pass
    sys.stdout = ORIG_STDOUT
    sys.stderr = ORIG_STDERR

def save_csv(df: pd.DataFrame, name: str):
    path = os.path.join(OUT_DIR, name)
    df.to_csv(path, index=False)
    print(f"[Saved CSV] {path}")
    return path

def print_df(df, title, head=20):
    print(f"\n===== {title} | shape={df.shape} =====")
    if len(df) <= head:
        print(df.to_string(index=False))
    else:
        print(df.head(head).to_string(index=False))
        print(f"... ({len(df)-head} more rows)")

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
print("CV MODE   :", CFG["modes"]["cv"], " | CV SEEDS:", CFG["cv"]["seeds"], " | folds:", CFG["cv"]["folds"])
print("FINAL MODE:", CFG["modes"]["final"], " | FINAL SEEDS:", CFG["final"]["seeds"])
print("COVSHIFT  :", CFG.get("covariate_shift", {}).get("enabled", False))
print("============================================================")

with open(os.path.join(OUT_DIR, "config.json"), "w", encoding="utf-8") as f:
    json.dump(CFG, f, indent=2)
print("[Saved] config.json")

# ============================================================
# 2) Load data
# ============================================================
train = pd.read_csv(CFG["paths"]["train"])
test  = pd.read_csv(CFG["paths"]["test"])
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
print_df(sample, "sample_submission head", head=10)

# ============================================================
# 3) Feature groups + missing/constant columns
# ============================================================
feature_cols = [c for c in train.columns if c not in [IDCOL, TARGET]]
soil_cols = [c for c in feature_cols if c.startswith("Soil_Type")]
wild_cols = [c for c in feature_cols if c.startswith("Wilderness_Area")]
cont_cols = [
    "Elevation","Aspect","Slope",
    "Horizontal_Distance_To_Hydrology","Vertical_Distance_To_Hydrology",
    "Horizontal_Distance_To_Roadways",
    "Hillshade_9am","Hillshade_Noon","Hillshade_3pm",
    "Horizontal_Distance_To_Fire_Points"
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
    test[c]  = test[c].fillna(0)

for c in cont_cols:
    med = train[c].median()
    train[c] = train[c].fillna(med)
    test[c]  = test[c].fillna(med)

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
    soil_sum_test  = test[soil_cols].sum(axis=1)
    print("\nSoil one-hot row sum counts (train):")
    print(soil_sum_train.value_counts().head(10).to_string())
    print("\nSoil one-hot row sum counts (test):")
    print(soil_sum_test.value_counts().head(10).to_string())

if wild_cols:
    wild_sum_train = train[wild_cols].sum(axis=1)
    wild_sum_test  = test[wild_cols].sum(axis=1)
    print("\nWilderness one-hot row sum counts (train):")
    print(wild_sum_train.value_counts().head(10).to_string())
    print("\nWilderness one-hot row sum counts (test):")
    print(wild_sum_test.value_counts().head(10).to_string())

# ============================================================
# 4) Target prep + class balance plots
# ============================================================
y_raw = train[TARGET].astype(int)
n_classes = int(y_raw.nunique())
y = (y_raw - 1).astype(int)  # 0..K-1
K = n_classes

pi_train = (np.bincount(y.values, minlength=K).astype(np.float64) / len(y)).astype(np.float32)

balance = y_raw.value_counts().sort_index().reset_index()
balance.columns = [TARGET, "count"]
print_df(balance, "Class balance (train)", head=10)
save_csv(balance, "target_distribution.csv")

if CFG["eda"]["show_plots"]:
    plt.figure()
    plt.bar(balance[TARGET].astype(str), balance["count"].values)
    plt.title("Class Balance (train)")
    plt.xlabel("Class")
    plt.ylabel("Count")
    show_plot()

# ============================================================
# 5) Basic EDA (optional)
# ============================================================
if CFG["eda"]["run_basic_eda"]:
    cont_stats = train[cont_cols].describe().T.reset_index().rename(columns={"index":"feature"})
    print_df(cont_stats, "Continuous stats (train)", head=30)
    save_csv(cont_stats, "continuous_stats_train.csv")

    corr = train[cont_cols].corr()
    save_csv(corr.reset_index().rename(columns={"index":"feature"}), "correlation_continuous_train.csv")

    if CFG["eda"]["show_plots"]:
        plt.figure(figsize=(8, 6))
        plt.imshow(corr.values, aspect="auto")
        plt.xticks(range(len(cont_cols)), cont_cols, rotation=90)
        plt.yticks(range(len(cont_cols)), cont_cols)
        plt.colorbar()
        plt.title("Correlation Heatmap (Continuous)")
        show_plot()

    if CFG["eda"]["plot_outliers"]:
        outlier_rows = []
        max_plots = int(CFG["eda"]["max_boxplots"])
        plotted = 0
        for c in cont_cols:
            q1 = train[c].quantile(0.25)
            q3 = train[c].quantile(0.75)
            iqr = q3 - q1
            lo = q1 - 1.5 * iqr
            hi = q3 + 1.5 * iqr
            out_cnt = int(((train[c] < lo) | (train[c] > hi)).sum())
            outlier_rows.append({
                "feature": c, "q1": q1, "q3": q3, "iqr": iqr,
                "lower": lo, "upper": hi,
                "outliers_count": out_cnt,
                "outliers_pct": out_cnt / len(train)
            })

            if CFG["eda"]["show_plots"] and plotted < max_plots:
                plotted += 1
                plt.figure()
                plt.boxplot(train[c].values, vert=True)
                plt.title(f"Boxplot: {c}")
                show_plot()

                plt.figure()
                vals = train[c].values
                lo_clip, hi_clip = np.quantile(vals, [0.01, 0.99])
                vals_clip = np.clip(vals, lo_clip, hi_clip)
                plt.hist(vals_clip, bins=50)
                plt.title(f"Histogram (1%-99% clipped): {c}")
                show_plot()

        outliers_df = pd.DataFrame(outlier_rows).sort_values("outliers_pct", ascending=False)
        print_df(outliers_df, "Outlier summary (IQR rule)", head=30)
        save_csv(outliers_df, "outlier_summary_iqr.csv")

# ============================================================
# 6) Feature engineering
# ============================================================
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["Hydro_Distance_3D"] = np.sqrt(
        df["Horizontal_Distance_To_Hydrology"]**2 + df["Vertical_Distance_To_Hydrology"]**2
    )

    df["Hillshade_Mean"] = (df["Hillshade_9am"] + df["Hillshade_Noon"] + df["Hillshade_3pm"]) / 3.0
    df["Hillshade_Range"] = (
        df[["Hillshade_9am","Hillshade_Noon","Hillshade_3pm"]].max(axis=1) -
        df[["Hillshade_9am","Hillshade_Noon","Hillshade_3pm"]].min(axis=1)
    )

    rad = np.deg2rad(df["Aspect"].astype(np.float32))
    df["Aspect_sin"] = np.sin(rad)
    df["Aspect_cos"] = np.cos(rad)

    for c in ["Horizontal_Distance_To_Roadways", "Horizontal_Distance_To_Fire_Points", "Horizontal_Distance_To_Hydrology"]:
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

def cast_float32_except(df: pd.DataFrame, exclude_cols: list) -> pd.DataFrame:
    df = df.copy()
    for c in df.columns:
        if c in exclude_cols or c in [IDCOL, TARGET]:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype(np.float32)
    return df

# XGB data: keep one-hots
train_xgb = cast_float32_except(add_features(train), exclude_cols=[])
test_xgb  = cast_float32_except(add_features(test),  exclude_cols=[])

# CAT/LGB data: use categorical indices instead of one-hots
train_catlgb = add_cat_indices_from_onehot(train)
test_catlgb  = add_cat_indices_from_onehot(test)
train_catlgb = add_features(train_catlgb)
test_catlgb  = add_features(test_catlgb)

cat_cols = [c for c in ["Wilderness_Area_Index", "Soil_Type_Index"] if c in train_catlgb.columns]
train_catlgb = cast_float32_except(train_catlgb, exclude_cols=cat_cols)
test_catlgb  = cast_float32_except(test_catlgb,  exclude_cols=cat_cols)

fe_cols_xgb = [c for c in train_xgb.columns if c not in [IDCOL, TARGET]]
fe_cols_catlgb = [c for c in train_catlgb.columns if c not in [IDCOL, TARGET]]

print("\n===== FEATURE COUNT AFTER FE =====")
print("XGB     :", len(fe_cols_xgb))
print("CAT/LGB :", len(fe_cols_catlgb))
print("CAT/LGB categorical cols:", cat_cols)

# ============================================================
# 6.5) NEW: Covariate-shift importance weights (optional)
# ============================================================
def compute_covariate_shift_weights_lgb(
    X_train_df: pd.DataFrame,
    X_test_df: pd.DataFrame,
    cfg: dict,
    out_dir: str
) -> np.ndarray:
    """
    Train a train-vs-test detector and compute importance weights:
      w(x) = p_test(x) / p_train(x)

    Using:
      q(x)=P(s=1|x) where s=1 means "test", s=0 means "train"
      pi1 = P(s=1) = n_test/(n_train+n_test)
      w(x) = (q/(1-q)) * ((1-pi1)/pi1)

    Returns:
      weights for TRAIN rows, shape (n_train,)
    """
    seed = int(cfg["seed"])
    max_test = cfg.get("max_test_rows", None)
    val_size = float(cfg["val_size"])

    Xte = X_test_df
    if (max_test is not None) and (len(Xte) > int(max_test)):
        Xte = Xte.sample(n=int(max_test), random_state=seed)
        print(f"[CovShift] Using test sample: {len(Xte):,} / {len(X_test_df):,}")

    Xtr = X_train_df
    n0 = len(Xtr)
    n1 = len(Xte)

    X_all = pd.concat([Xtr, Xte], axis=0, ignore_index=True)
    y_all = np.concatenate([np.zeros(n0, dtype=np.int8), np.ones(n1, dtype=np.int8)])

    # balance objective contributions (test is huge)
    w0 = n1 / max(1, n0)
    sample_w = np.concatenate([
        np.full(n0, w0, dtype=np.float32),
        np.ones(n1, dtype=np.float32),
    ])

    X_a, X_b, y_a, y_b, w_a, w_b = train_test_split(
        X_all, y_all, sample_w,
        test_size=val_size,
        random_state=seed,
        stratify=y_all
    )

    params = dict(cfg["detector_params"])
    params["seed"] = seed

    dtrain = lgb.Dataset(X_a, label=y_a, weight=w_a, free_raw_data=False)
    dvalid = lgb.Dataset(X_b, label=y_b, weight=w_b, free_raw_data=False)

    model = lgb.train(
        params,
        dtrain,
        num_boost_round=int(cfg["num_boost_round"]),
        valid_sets=[dvalid],
        callbacks=[lgb.early_stopping(int(cfg["early_stopping_rounds"]), verbose=False)]
    )

    pred_valid = model.predict(X_b, num_iteration=model.best_iteration)
    auc = roc_auc_score(y_b, pred_valid, sample_weight=w_b)
    print(f"[CovShift] Detector AUC (train vs test) = {auc:.6f} | best_iter={model.best_iteration}")

    # q(x)=P(test|x) for TRAIN
    q_train = model.predict(Xtr, num_iteration=model.best_iteration).astype(np.float64)
    q_train = np.clip(q_train, 1e-6, 1 - 1e-6)

    pi1 = n1 / (n0 + n1)
    ratio = (q_train / (1.0 - q_train)) * ((1.0 - pi1) / pi1)

    power = float(cfg.get("power", 1.0))
    if power != 1.0:
        ratio = ratio ** power

    clip_min = float(cfg.get("clip_min", 0.05))
    clip_max = float(cfg.get("clip_max", 20.0))
    ratio = np.clip(ratio, clip_min, clip_max).astype(np.float32)

    # Save diagnostics
    diag = pd.DataFrame({"w": ratio, "q_test_given_x": q_train.astype(np.float32)})
    diag_path = os.path.join(out_dir, "covshift_train_weights.csv")
    diag.to_csv(diag_path, index=False)
    print(f"[CovShift] Saved train weights: {diag_path}")

    imp = pd.DataFrame({
        "feature": Xtr.columns,
        "importance_gain": model.feature_importance(importance_type="gain"),
        "importance_split": model.feature_importance(importance_type="split"),
    }).sort_values("importance_gain", ascending=False)
    imp_path = os.path.join(out_dir, "covshift_detector_feature_importance.csv")
    imp.to_csv(imp_path, index=False)
    print(f"[CovShift] Saved detector feature importance: {imp_path}")

    qs = np.quantile(ratio, [0.0, 0.01, 0.05, 0.5, 0.95, 0.99, 1.0])
    print(f"[CovShift] weight quantiles: min={qs[0]:.4f} p01={qs[1]:.4f} p05={qs[2]:.4f} "
          f"p50={qs[3]:.4f} p95={qs[4]:.4f} p99={qs[5]:.4f} max={qs[6]:.4f}")

    return ratio

USE_COVSHIFT = bool(CFG.get("covariate_shift", {}).get("enabled", False))
WEIGHT_VALID_IN_CV = bool(CFG.get("covariate_shift", {}).get("weight_valid_in_cv", True)) if USE_COVSHIFT else False

train_weights = np.ones(len(train_xgb), dtype=np.float32)
if USE_COVSHIFT:
    print("\n[CovShift] Enabled: computing importance weights...")
    Xtr_w = train_xgb[fe_cols_xgb]
    Xte_w = test_xgb[fe_cols_xgb]
    train_weights = compute_covariate_shift_weights_lgb(
        X_train_df=Xtr_w,
        X_test_df=Xte_w,
        cfg=CFG["covariate_shift"],
        out_dir=OUT_DIR
    )
else:
    print("\n[CovShift] Disabled: using uniform weights (=1).")

# ============================================================
# 7) Label shift correction (EM) helpers
# ============================================================
def estimate_test_prior_em(proba: np.ndarray, pi_train: np.ndarray,
                           max_iter: int = 200, tol: float = 1e-8, clip: float = 1e-15) -> np.ndarray:
    P = np.clip(proba.astype(np.float64), clip, 1.0)
    pi_t = pi_train.astype(np.float64).copy()
    for _ in range(max_iter):
        ratio = pi_t / pi_train
        Q = P * ratio[None, :]
        Q /= Q.sum(axis=1, keepdims=True)
        new_pi_t = Q.mean(axis=0)
        if np.max(np.abs(new_pi_t - pi_t)) < tol:
            pi_t = new_pi_t
            break
        pi_t = new_pi_t
    pi_t /= pi_t.sum()
    return pi_t.astype(np.float32)

def apply_label_shift(proba: np.ndarray, pi_train: np.ndarray, pi_test: np.ndarray, clip: float = 1e-15) -> np.ndarray:
    P = np.clip(proba.astype(np.float32), clip, 1.0)
    ratio = (pi_test / pi_train).astype(np.float32)
    adj = P * ratio[None, :]
    adj /= adj.sum(axis=1, keepdims=True)
    return adj

def maybe_label_shift(name: str, proba: np.ndarray, pi_train: np.ndarray) -> np.ndarray:
    if not CFG["label_shift"]["enabled"]:
        return proba
    pi_test = estimate_test_prior_em(
        proba,
        pi_train=pi_train,
        max_iter=int(CFG["label_shift"]["max_iter"]),
        tol=float(CFG["label_shift"]["tol"]),
        clip=float(CFG["label_shift"]["clip"]),
    )
    print(f"[LabelShift] {name}: estimated pi_test = {np.round(pi_test, 6)}")
    return apply_label_shift(proba, pi_train=pi_train, pi_test=pi_test, clip=float(CFG["label_shift"]["clip"]))

# ============================================================
# 8) Overfitting curve utilities (mean across folds)
# ============================================================
def curves_mean_std(curves_list):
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

def plot_mean_learning_curves(model_name: str, train_curves, valid_curves, ylabel: str):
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
    plt.title(f"{model_name} Learning Curves (mean across folds & seeds)")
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

# ============================================================
# 9) Model param helpers
# ============================================================
def get_xgb_params(mode: str, seed: int):
    p = dict(CFG["xgb"]["common"])
    p.update(CFG["xgb"][mode])
    p["num_class"] = K
    p["seed"] = seed
    num_boost_round = int(p.pop("num_boost_round"))
    es = int(p.pop("early_stopping_rounds"))
    return p, num_boost_round, es

def get_cat_params(mode: str, seed: int, for_cv: bool):
    p = dict(CFG["cat"]["common"])
    p.update(CFG["cat"][mode])
    p["random_seed"] = seed
    if for_cv:
        p["use_best_model"] = True
    else:
        p.pop("od_type", None)
        p.pop("od_wait", None)
    return p

def get_lgb_params(mode: str, seed: int):
    p = dict(CFG["lgb"]["common"])
    p.update(CFG["lgb"][mode])
    p["num_class"] = K
    p["seed"] = seed
    p["feature_fraction_seed"] = seed
    p["bagging_seed"] = seed
    p["data_random_seed"] = seed
    num_boost_round = int(p.pop("num_boost_round"))
    es = int(p.pop("early_stopping_rounds"))
    return p, num_boost_round, es

# ============================================================
# 10) Metrics reporting (prints + CSVs like before)
# ============================================================
def evaluate_oof(y_true: np.ndarray, proba: np.ndarray, name: str):
    y_pred = proba.argmax(axis=1)
    acc = accuracy_score(y_true, y_pred)
    ll  = log_loss(y_true, proba, labels=list(range(K)))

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
    rep_df = pd.DataFrame(rep).T.reset_index().rename(columns={"index":"class"})
    save_csv(rep_df, f"{name}_classification_report.csv")

    cm = confusion_matrix(y_true, y_pred, labels=list(range(K)))
    cm_df = pd.DataFrame(cm, columns=[f"pred_{i+1}" for i in range(K)])
    cm_df.insert(0, "true_class", [i+1 for i in range(K)])
    save_csv(cm_df, f"{name}_confusion_matrix_raw.csv")

    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    cmn_df = pd.DataFrame(cm_norm, columns=[f"pred_{i+1}" for i in range(K)])
    cmn_df.insert(0, "true_class", [i+1 for i in range(K)])
    save_csv(cmn_df, f"{name}_confusion_matrix_norm.csv")

    if CFG["eda"]["show_plots"]:
        plt.figure(figsize=(7, 6))
        plt.imshow(cm, aspect="auto")
        plt.title(f"{name} Confusion Matrix (raw)")
        plt.xticks(range(K), [str(i+1) for i in range(K)])
        plt.yticks(range(K), [str(i+1) for i in range(K)])
        plt.colorbar()
        show_plot()

        plt.figure(figsize=(7, 6))
        plt.imshow(cm_norm, aspect="auto")
        plt.title(f"{name} Confusion Matrix (row-normalized)")
        plt.xticks(range(K), [str(i+1) for i in range(K)])
        plt.yticks(range(K), [str(i+1) for i in range(K)])
        plt.colorbar()
        show_plot()

    return summary

# ============================================================
# 11) Chunked prediction helpers
# ============================================================
def predict_xgb_chunks(model, Xnp: np.ndarray, chunk_size: int):
    parts = []
    for i in range(0, len(Xnp), chunk_size):
        parts.append(model.predict(xgb.DMatrix(Xnp[i:i+chunk_size])))
    return np.vstack(parts).astype(np.float32)

def predict_cat_chunks(model, Xdf: pd.DataFrame, cat_features, chunk_size: int):
    parts = []
    for i in range(0, len(Xdf), chunk_size):
        pool = Pool(Xdf.iloc[i:i+chunk_size], cat_features=cat_features)
        parts.append(model.predict_proba(pool))
    return np.vstack(parts).astype(np.float32)

def predict_lgb_chunks(booster, Xdf: pd.DataFrame, num_iter: int, chunk_size: int):
    out = np.zeros((len(Xdf), K), dtype=np.float32)
    for i in range(0, len(Xdf), chunk_size):
        out[i:i+chunk_size] = booster.predict(Xdf.iloc[i:i+chunk_size], num_iteration=num_iter)
    return out

# ============================================================
# 12) CV (OOF) + mean learning curves + overfit diagnostics
# ============================================================
def cv_xgb_oof(mode: str):
    X = train_xgb[fe_cols_xgb].to_numpy(dtype=np.float32, copy=False)
    Xte = test_xgb[fe_cols_xgb].to_numpy(dtype=np.float32, copy=False)

    oof = np.zeros((len(train_xgb), K), dtype=np.float32)
    test_proba = np.zeros((len(test_xgb), K), dtype=np.float32)

    rows = []
    diag_rows = []

    train_curves = []
    valid_curves = []

    folds = CFG["cv"]["folds"]
    seeds = CFG["cv"]["seeds"]
    total_models = folds * len(seeds)
    chunk = int(CFG["predict"]["chunk_size"])

    for seed in seeds:
        skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), 1):
            # NEW: weights
            dtr = xgb.DMatrix(X[tr_idx], label=y.iloc[tr_idx].values, weight=train_weights[tr_idx])
            if WEIGHT_VALID_IN_CV:
                dva = xgb.DMatrix(X[va_idx], label=y.iloc[va_idx].values, weight=train_weights[va_idx])
            else:
                dva = xgb.DMatrix(X[va_idx], label=y.iloc[va_idx].values)

            params, num_boost_round, es = get_xgb_params(mode, seed)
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

            bi = int(model.best_iteration)

            va_proba = model.predict(dva)
            oof[va_idx] += va_proba / len(seeds)

            fold_test = predict_xgb_chunks(model, Xte, chunk_size=chunk)
            test_proba += fold_test / total_models

            acc = accuracy_score(y.iloc[va_idx].values, va_proba.argmax(axis=1))
            ll  = log_loss(y.iloc[va_idx].values, va_proba, labels=list(range(K)))
            rows.append({"seed": seed, "fold": fold, "best_iter": bi, "acc": acc, "logloss": ll})

            if CFG["overfit"]["enabled"]:
                tr_curve = evals_result.get("train", {}).get("mlogloss", [])
                va_curve = evals_result.get("valid", {}).get("mlogloss", [])
                if len(tr_curve) and len(va_curve):
                    train_curves.append(tr_curve)
                    valid_curves.append(va_curve)
                    idx = min(bi, len(tr_curve)-1, len(va_curve)-1)
                    train_best = float(tr_curve[idx])
                    valid_best = float(va_curve[idx])
                    gap = valid_best - train_best
                else:
                    train_best, valid_best, gap = np.nan, np.nan, np.nan

                diag_rows.append({
                    "seed": seed,
                    "fold": fold,
                    "best_iter": bi,
                    "train_loss_at_best": train_best,
                    "valid_loss_at_best": valid_best,
                    "overfit_gap_loss_at_best": gap,
                })

            print(f"[XGB CV | mode={mode} | seed={seed} | fold={fold}] acc={acc:.5f} logloss={ll:.5f} best_iter={bi}")

            del model, dtr, dva, va_proba, fold_test
            gc.collect()

    folds_df = pd.DataFrame(rows)
    save_csv(folds_df, "xgb_cv_folds.csv")

    if CFG["overfit"]["enabled"]:
        diag_df = pd.DataFrame(diag_rows)
        save_csv(diag_df, "xgb_overfit_diagnostics.csv")

        if len(diag_df):
            agg = diag_df.agg({
                "overfit_gap_loss_at_best": ["mean","std","min","max"],
                "valid_loss_at_best": ["mean","std","min","max"],
                "train_loss_at_best": ["mean","std","min","max"],
                "best_iter": ["mean","std","min","max"],
            }).reset_index()
            agg.columns = ["metric", "mean", "std", "min", "max"]
            save_csv(agg, "xgb_overfit_diagnostics_aggregate.csv")

        save_mean_learning_curves_csv("xgb", train_curves, valid_curves, "train_mlogloss", "valid_mlogloss")
        plot_mean_learning_curves("XGB", train_curves, valid_curves, ylabel="mlogloss")

    return oof, test_proba

def cv_cat_oof(mode: str):
    X = train_catlgb[fe_cols_catlgb]
    Xte = test_catlgb[fe_cols_catlgb]

    oof = np.zeros((len(X), K), dtype=np.float32)
    test_proba = np.zeros((len(Xte), K), dtype=np.float32)

    rows = []
    diag_rows = []

    train_curves = []
    valid_curves = []

    folds = CFG["cv"]["folds"]
    seeds = CFG["cv"]["seeds"]
    total_models = folds * len(seeds)
    chunk = int(CFG["predict"]["chunk_size"])

    for seed in seeds:
        skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), 1):
            # NEW: weights
            tr_pool = Pool(
                X.iloc[tr_idx], y.iloc[tr_idx].values,
                cat_features=cat_cols,
                weight=train_weights[tr_idx]
            )
            if WEIGHT_VALID_IN_CV:
                va_pool = Pool(
                    X.iloc[va_idx], y.iloc[va_idx].values,
                    cat_features=cat_cols,
                    weight=train_weights[va_idx]
                )
            else:
                va_pool = Pool(
                    X.iloc[va_idx], y.iloc[va_idx].values,
                    cat_features=cat_cols
                )

            params = get_cat_params(mode, seed, for_cv=True)
            model = CatBoostClassifier(**params)
            model.fit(tr_pool, eval_set=va_pool)

            va_proba = model.predict_proba(va_pool)
            oof[va_idx] += va_proba / len(seeds)

            fold_test = predict_cat_chunks(model, Xte, cat_features=cat_cols, chunk_size=chunk)
            test_proba += fold_test / total_models

            acc = accuracy_score(y.iloc[va_idx].values, va_proba.argmax(axis=1))
            ll  = log_loss(y.iloc[va_idx].values, va_proba, labels=list(range(K)))

            bi = int(model.get_best_iteration())
            rows.append({"seed": seed, "fold": fold, "best_iter": bi, "acc": acc, "logloss": ll})

            if CFG["overfit"]["enabled"]:
                evals = model.get_evals_result()
                learn = evals.get("learn", {}).get("MultiClass", [])
                valid = evals.get("validation", {}).get("MultiClass", [])
                if len(learn) and len(valid):
                    train_curves.append(learn)
                    valid_curves.append(valid)
                    idx = min(bi, len(learn)-1, len(valid)-1)
                    train_best = float(learn[idx])
                    valid_best = float(valid[idx])
                    gap = valid_best - train_best
                else:
                    train_best, valid_best, gap = np.nan, np.nan, np.nan

                diag_rows.append({
                    "seed": seed,
                    "fold": fold,
                    "best_iter": bi,
                    "train_loss_at_best": train_best,
                    "valid_loss_at_best": valid_best,
                    "overfit_gap_loss_at_best": gap,
                })

            print(f"[CAT CV | mode={mode} | seed={seed} | fold={fold}] acc={acc:.5f} logloss={ll:.5f} best_iter={bi}")

            del model, tr_pool, va_pool, va_proba, fold_test
            gc.collect()

    folds_df = pd.DataFrame(rows)
    save_csv(folds_df, "cat_cv_folds.csv")

    if CFG["overfit"]["enabled"]:
        diag_df = pd.DataFrame(diag_rows)
        save_csv(diag_df, "cat_overfit_diagnostics.csv")

        if len(diag_df):
            agg = diag_df.agg({
                "overfit_gap_loss_at_best": ["mean","std","min","max"],
                "valid_loss_at_best": ["mean","std","min","max"],
                "train_loss_at_best": ["mean","std","min","max"],
                "best_iter": ["mean","std","min","max"],
            }).reset_index()
            agg.columns = ["metric", "mean", "std", "min", "max"]
            save_csv(agg, "cat_overfit_diagnostics_aggregate.csv")

        save_mean_learning_curves_csv("cat", train_curves, valid_curves, "train_multiclass", "valid_multiclass")
        plot_mean_learning_curves("CAT", train_curves, valid_curves, ylabel="MultiClass")

    return oof, test_proba

def cv_lgb_oof(mode: str):
    X = train_catlgb[fe_cols_catlgb]
    Xte = test_catlgb[fe_cols_catlgb]

    oof = np.zeros((len(X), K), dtype=np.float32)
    test_proba = np.zeros((len(Xte), K), dtype=np.float32)

    rows = []
    diag_rows = []
    train_curves = []
    valid_curves = []

    folds = CFG["cv"]["folds"]
    seeds = CFG["cv"]["seeds"]
    total_models = folds * len(seeds)
    chunk = int(CFG["predict"]["chunk_size"])

    for seed in seeds:
        skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), 1):
            params, num_boost_round, es = get_lgb_params(mode, seed)

            # NEW: weights
            dtrain = lgb.Dataset(
                X.iloc[tr_idx],
                label=y.iloc[tr_idx].values,
                weight=train_weights[tr_idx],
                categorical_feature=cat_cols if cat_cols else "auto",
                free_raw_data=False
            )
            dvalid = lgb.Dataset(
                X.iloc[va_idx],
                label=y.iloc[va_idx].values,
                weight=(train_weights[va_idx] if WEIGHT_VALID_IN_CV else None),
                categorical_feature=cat_cols if cat_cols else "auto",
                free_raw_data=False
            )

            evals_result = {}
            booster = lgb.train(
                params,
                dtrain,
                num_boost_round=num_boost_round,
                valid_sets=[dtrain, dvalid],
                valid_names=["train", "valid"],
                callbacks=[
                    lgb.early_stopping(es, verbose=False),
                    lgb.log_evaluation(200),
                    lgb.record_evaluation(evals_result),
                ]
            )

            bi = int(booster.best_iteration) if booster.best_iteration else num_boost_round

            va_proba = booster.predict(X.iloc[va_idx], num_iteration=bi)
            oof[va_idx] += va_proba.astype(np.float32) / len(seeds)

            fold_test = predict_lgb_chunks(booster, Xte, num_iter=bi, chunk_size=chunk)
            test_proba += fold_test / total_models

            acc = accuracy_score(y.iloc[va_idx].values, va_proba.argmax(axis=1))
            ll  = log_loss(y.iloc[va_idx].values, va_proba, labels=list(range(K)))
            rows.append({"seed": seed, "fold": fold, "best_iter": bi, "acc": acc, "logloss": ll})

            if CFG["overfit"]["enabled"]:
                tr_curve = evals_result.get("train", {}).get("multi_logloss", [])
                va_curve = evals_result.get("valid", {}).get("multi_logloss", [])
                if len(tr_curve) and len(va_curve):
                    train_curves.append(tr_curve)
                    valid_curves.append(va_curve)
                    idx = max(0, min(bi - 1, len(tr_curve)-1, len(va_curve)-1))
                    train_best = float(tr_curve[idx])
                    valid_best = float(va_curve[idx])
                    gap = valid_best - train_best
                else:
                    train_best, valid_best, gap = np.nan, np.nan, np.nan

                diag_rows.append({
                    "seed": seed,
                    "fold": fold,
                    "best_iter": bi,
                    "train_loss_at_best": train_best,
                    "valid_loss_at_best": valid_best,
                    "overfit_gap_loss_at_best": gap,
                })

            print(f"[LGB CV | mode={mode} | seed={seed} | fold={fold}] acc={acc:.5f} logloss={ll:.5f} best_iter={bi}")

            del booster, dtrain, dvalid, va_proba, fold_test
            gc.collect()

    folds_df = pd.DataFrame(rows)
    save_csv(folds_df, "lgb_cv_folds.csv")

    if CFG["overfit"]["enabled"]:
        diag_df = pd.DataFrame(diag_rows)
        save_csv(diag_df, "lgb_overfit_diagnostics.csv")

        if len(diag_df):
            agg = diag_df.agg({
                "overfit_gap_loss_at_best": ["mean","std","min","max"],
                "valid_loss_at_best": ["mean","std","min","max"],
                "train_loss_at_best": ["mean","std","min","max"],
                "best_iter": ["mean","std","min","max"],
            }).reset_index()
            agg.columns = ["metric", "mean", "std", "min", "max"]
            save_csv(agg, "lgb_overfit_diagnostics_aggregate.csv")

        save_mean_learning_curves_csv("lgb", train_curves, valid_curves, "train_multi_logloss", "valid_multi_logloss")
        plot_mean_learning_curves("LGB", train_curves, valid_curves, ylabel="multi_logloss")

    return oof, test_proba

# ============================================================
# 13) FINAL training + predict (optional)
# ============================================================
def choose_final_xgb_rounds(cv_best_iters, cv_mode, final_mode):
    policy = CFG["xgb"]["final_rounds_policy"]
    if policy == "from_cv" and (cv_best_iters is not None) and len(cv_best_iters) and (cv_mode == final_mode):
        base = int(np.median(cv_best_iters))
        rounds = int(max(CFG["xgb"]["final_rounds_min"], base * CFG["xgb"]["final_rounds_scale"]))
        return rounds, "from_cv"
    return int(CFG["xgb"]["xgb_final_rounds_fixed"]), "fixed"

def choose_final_cat_iters(cv_best_iters, cv_mode, final_mode):
    policy = CFG["cat"]["final_iters_policy"]
    if policy == "from_cv" and (cv_best_iters is not None) and len(cv_best_iters) and (cv_mode == final_mode):
        base = int(np.median(cv_best_iters))
        iters = int(max(CFG["cat"]["final_iters_min"], base * CFG["cat"]["final_iters_scale"]))
        return iters, "from_cv"
    return int(CFG["cat"]["cat_final_iters_fixed"]), "fixed"

def choose_final_lgb_rounds(cv_best_iters, cv_mode, final_mode):
    policy = CFG["lgb"]["final_rounds_policy"]
    if policy == "from_cv" and (cv_best_iters is not None) and len(cv_best_iters) and (cv_mode == final_mode):
        base = int(np.median(cv_best_iters))
        rounds = int(max(CFG["lgb"]["final_rounds_min"], base * CFG["lgb"]["final_rounds_scale"]))
        return rounds, "from_cv"
    return int(CFG["lgb"]["lgb_final_rounds_fixed"]), "fixed"

def predict_xgb_final(final_mode, final_rounds):
    Xtr = train_xgb[fe_cols_xgb].to_numpy(dtype=np.float32, copy=False)
    Xte = test_xgb[fe_cols_xgb].to_numpy(dtype=np.float32, copy=False)

    # NEW: weights
    dtr = xgb.DMatrix(Xtr, label=y.values, weight=train_weights)

    preds = np.zeros((len(test_xgb), K), dtype=np.float32)
    chunk = int(CFG["predict"]["chunk_size"])

    for seed in CFG["final"]["seeds"]:
        params, _, _ = get_xgb_params(final_mode, seed)
        model = xgb.train(params, dtr, num_boost_round=final_rounds, verbose_eval=False)
        preds += predict_xgb_chunks(model, Xte, chunk_size=chunk) / len(CFG["final"]["seeds"])
        print(f"[XGB FINAL | seed={seed}] done")
        del model
        gc.collect()

    return preds

def predict_cat_final(final_mode, final_iters):
    Xtr = train_catlgb[fe_cols_catlgb]
    Xte = test_catlgb[fe_cols_catlgb]

    # NEW: weights
    tr_pool = Pool(Xtr, y.values, cat_features=cat_cols, weight=train_weights)

    preds = np.zeros((len(Xte), K), dtype=np.float32)
    chunk = int(CFG["predict"]["chunk_size"])

    for seed in CFG["final"]["seeds"]:
        params = get_cat_params(final_mode, seed, for_cv=False)
        params["iterations"] = int(final_iters)
        model = CatBoostClassifier(**params)
        model.fit(tr_pool)
        preds += predict_cat_chunks(model, Xte, cat_features=cat_cols, chunk_size=chunk) / len(CFG["final"]["seeds"])
        print(f"[CAT FINAL | seed={seed}] done")
        del model
        gc.collect()

    return preds

def predict_lgb_final(final_mode, final_rounds):
    Xtr = train_catlgb[fe_cols_catlgb]
    Xte = test_catlgb[fe_cols_catlgb]
    ytr = y.values

    preds = np.zeros((len(Xte), K), dtype=np.float32)

    for seed in CFG["final"]["seeds"]:
        params, _, _ = get_lgb_params(final_mode, seed)

        # NEW: weights
        dtrain = lgb.Dataset(
            Xtr,
            label=ytr,
            weight=train_weights,
            categorical_feature=cat_cols if cat_cols else "auto",
            free_raw_data=False
        )
        booster = lgb.train(params, dtrain, num_boost_round=int(final_rounds))
        preds += booster.predict(Xte, num_iteration=int(final_rounds)).astype(np.float32) / len(CFG["final"]["seeds"])
        print(f"[LGB FINAL | seed={seed}] done")
        del booster, dtrain
        gc.collect()

    return preds

# ============================================================
# 14) Submissions (+ label shift on each output)
# ============================================================
def make_submission(test_ids, proba, out_name, label_shift_name):
    proba_adj = maybe_label_shift(label_shift_name, proba, pi_train=pi_train)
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
    print_df(dist, f"Predicted class distribution: {name}", head=20)
    save_csv(dist, f"pred_distribution_{name}.csv")

# ============================================================
# 15) Execute pipeline
# ============================================================
cv_mode = CFG["modes"]["cv"]
final_mode = CFG["modes"]["final"]

oof_xgb = oof_cat = oof_lgb = None
test_proba_xgb = test_proba_cat = test_proba_lgb = None
summaries = []
subs_written = []

# CV
if CFG["run"]["do_cv"]:
    if CFG["run"]["do_xgb"]:
        oof_xgb, test_proba_xgb = cv_xgb_oof(cv_mode)
        summaries.append(evaluate_oof(y.values, oof_xgb, "xgb"))

    if CFG["run"]["do_cat"]:
        oof_cat, test_proba_cat = cv_cat_oof(cv_mode)
        summaries.append(evaluate_oof(y.values, oof_cat, "cat"))

    if CFG["run"]["do_lgb"]:
        oof_lgb, test_proba_lgb = cv_lgb_oof(cv_mode)
        summaries.append(evaluate_oof(y.values, oof_lgb, "lgb"))

    if summaries:
        all_sum = pd.concat(summaries, axis=0, ignore_index=True)
        print_df(all_sum, "OOF Summary (All Models)", head=10)
        save_csv(all_sum, "metrics_summary_all_models.csv")

# Final (overwrites test_proba_* if enabled; you can comment out to keep CV-ensemble test probs)
if CFG["run"]["do_final"]:
    if CFG["run"]["do_xgb"]:
        rounds, src = choose_final_xgb_rounds(None, cv_mode, final_mode)
        print(f"\n[XGB FINAL] mode={final_mode} | rounds={rounds} | policy={src}")
        test_proba_xgb = predict_xgb_final(final_mode, rounds)

    if CFG["run"]["do_cat"]:
        iters, src = choose_final_cat_iters(None, cv_mode, final_mode)
        print(f"\n[CAT FINAL] mode={final_mode} | iters={iters} | policy={src}")
        test_proba_cat = predict_cat_final(final_mode, iters)

    if CFG["run"]["do_lgb"]:
        rounds, src = choose_final_lgb_rounds(None, cv_mode, final_mode)
        print(f"\n[LGB FINAL] mode={final_mode} | rounds={rounds} | policy={src}")
        test_proba_lgb = predict_lgb_final(final_mode, rounds)

# Write submissions
test_ids = test[IDCOL].values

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

# Blends (apply label-shift on blend probabilities too)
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

# Manifest
manifest = pd.DataFrame([{
    "run_dir": OUT_DIR,
    "log_file": LOG_PATH,
    "cv_mode": cv_mode,
    "final_mode": final_mode,
    "cv_seeds": str(CFG["cv"]["seeds"]),
    "final_seeds": str(CFG["final"]["seeds"]),
    "label_shift_enabled": str(CFG["label_shift"]["enabled"]),
    "covariate_shift_enabled": str(CFG.get("covariate_shift", {}).get("enabled", False)),
    "submissions": "; ".join(subs_written),
}])
save_csv(manifest, "manifest.csv")

print("\nDONE.")
print("Run folder:", OUT_DIR)
print("Submissions created:", subs_written)

# close logger (optional)
close_logger()
