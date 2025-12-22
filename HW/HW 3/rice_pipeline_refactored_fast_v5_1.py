#!/usr/bin/env python3
"""
Rice_Type pipeline (v5.1)

Goals:
- No in-code DEFAULT_CFG blob (config lives in JSON).
- CatBoost categorical crash-proof: keep CAT/LGB matrices as pandas DataFrames + categorical dtypes,
  and pass cat_features by *column names*.
- FAST vs SLOW modes (CV vs final training) and shift toggles remain switchable via config.

Usage:
  python rice_pipeline_refactored_fast_v5_1.py --config rice_config.json

If --config does not exist, we copy the provided template JSON next to this script
(rice_config_template_v5_1.json) and exit.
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

import xgboost as xgb
from catboost import CatBoostClassifier, Pool
import lightgbm as lgb

from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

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
    adj /= adj.sum(axis=1, keepdims=True)
    return adj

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
    return apply_label_shift(
        proba, pi_train=pi_train, pi_test=pi_test, clip=float(cfg["label_shift"]["clip"])
    )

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
    Applied to TRAIN rows only (per your rules).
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
    if bool(cfg["hardware"]["lgb_use_gpu"]):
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
    ):
        raise NotImplementedError
    def predict_proba(self, model, X) -> np.ndarray:
        raise NotImplementedError
    def get_best_iter(self, model) -> int:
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

        model = xgb.train(
            p,
            dtr,
            num_boost_round=num_boost_round,
            evals=[(dtr, "train"), (dva, "valid")],
            early_stopping_rounds=es,
            verbose_eval=False,
        )
        return model
    def predict_proba(self, model, X) -> np.ndarray:
        return model.predict(xgb.DMatrix(X)).astype(np.float32)
    def get_best_iter(self, model) -> int:
        return int(model.best_iteration)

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
        model.fit(tr_pool, eval_set=va_pool, use_best_model=True)
        return model
    def predict_proba(self, model, X) -> np.ndarray:
        return model.predict_proba(X).astype(np.float32)
    def get_best_iter(self, model) -> int:
        # CatBoost stores best iteration after early stopping
        try:
            return int(model.get_best_iteration())
        except Exception:
            return int(getattr(model, "best_iteration_", 0) or 0)

class LGBAdapter(ModelAdapter):
    name = "lgb"
    def fit(self, X_tr, y_tr, X_va, y_va, sample_weight_tr, mode, seed, cat_features=None):
        p = dict(CFG["lgb"]["common"])
        p.update(CFG["lgb"][mode])
        p["num_class"] = int(CFG["_K"])
        if bool(CFG["hardware"]["lgb_use_gpu"]):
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

        booster = lgb.train(
            p,
            dtr,
            num_boost_round=num_boost_round,
            valid_sets=[dtr, dva],
            valid_names=["train", "valid"],
            callbacks=[lgb.early_stopping(es, verbose=False)],
        )
        return booster
    def predict_proba(self, model, X) -> np.ndarray:
        bi = int(model.best_iteration) if model.best_iteration else None
        pred = model.predict(X, num_iteration=bi)
        return pred.astype(np.float32)
    def get_best_iter(self, model) -> int:
        return int(model.best_iteration) if model.best_iteration else 0

# -------------------------
# Training loops
# -------------------------

def evaluate_oof(y_true: np.ndarray, proba: np.ndarray, K: int, name: str, out_dir: str) -> Dict[str, float]:
    y_pred = proba.argmax(axis=1)
    acc = float(accuracy_score(y_true, y_pred))
    ll = float(log_loss(y_true, proba, labels=list(range(K))))
    res = {"model": name, "accuracy": acc, "logloss": ll}
    save_csv(pd.DataFrame([res]), out_dir, f"{name}_oof_metrics.csv")
    print(f"[OOF] {name}: logloss={ll:.6f} acc={acc:.6f}")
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
) -> Tuple[np.ndarray, Optional[np.ndarray], List[int]]:
    folds = int(cfg["cv"]["folds"])
    seeds = list(cfg["cv"]["seeds"])
    predict_test_flag = cfg["cv"]["predict_test"]
    if predict_test_flag == "auto":
        predict_test_flag = not bool(cfg["run"]["do_final"])

    K = int(cfg["_K"])
    oof = np.zeros((len(y), K), dtype=np.float32)
    test_pred = np.zeros((len(X_test), K), dtype=np.float32) if predict_test_flag else None
    best_iters: List[int] = []

    for seed in seeds:
        skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=int(seed))
        for fold, (tr_idx, va_idx) in enumerate(skf.split(np.zeros(len(y)), y)):
            if hasattr(X, "iloc"):
                X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
            else:
                X_tr, X_va = X[tr_idx], X[va_idx]
            y_tr, y_va = y[tr_idx], y[va_idx]

            sw_tr = sample_weight_train[tr_idx] if sample_weight_train is not None else None

            model = adapter.fit(
                X_tr, y_tr, X_va, y_va,
                sample_weight_tr=sw_tr,
                mode=str(cfg["modes"]["cv"]),
                seed=int(seed),
                cat_features=cat_features,
            )
            proba_va = adapter.predict_proba(model, X_va)
            oof[va_idx] += proba_va.astype(np.float32) / float(len(seeds))

            bi = adapter.get_best_iter(model)
            best_iters.append(int(bi))
            print(f"[CV] {adapter.name} seed={seed} fold={fold} best_iter={bi}")

            if predict_test_flag:
                # Predict test once per fold model (only when final training is OFF)
                chunk = int(cfg["predict"]["chunk_size"])
                proba_te = _predict_in_chunks(lambda xx: adapter.predict_proba(model, xx), X_test, chunk)
                test_pred += proba_te.astype(np.float32) / float(len(seeds) * folds)

            del model
            gc.collect()

    return oof, test_pred, best_iters

def choose_blend_weights(oof_by_model: Dict[str, np.ndarray], y: np.ndarray, K: int, step: float) -> Tuple[Dict[str, float], float]:
    names = [n for n in ["xgb", "cat", "lgb"] if n in oof_by_model]
    if len(names) == 1:
        return {names[0]: 1.0}, float(log_loss(y, oof_by_model[names[0]], labels=list(range(K))))

    # Simple grid for 2 or 3 models
    best_ll = 1e9
    best_w = None

    if len(names) == 2:
        a, b = names
        for wa in np.arange(0.0, 1.0 + 1e-9, step):
            wb = 1.0 - wa
            p = wa * oof_by_model[a] + wb * oof_by_model[b]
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
                if wc < 0:
                    wc = 0.0
                s = wa + wb + wc
                if s <= 0:
                    continue
                wa2, wb2, wc2 = wa/s, wb/s, wc/s
                p = wa2*oof_by_model[a] + wb2*oof_by_model[b] + wc2*oof_by_model[c]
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

    # Derive "final" rounds from FAST CV if requested
    override_iters = None
    if rounds_policy == "from_fast_cv" and best_iters_cv:
        med = float(np.median(np.array(best_iters_cv, dtype=np.float64)))
        scale = float(cfg[adapter.name]["final_scale"])
        minv = int(cfg[adapter.name]["final_min"])
        override_iters = max(minv, int(round(med * scale)))
        print(f"[FinalRounds] {adapter.name}: median_cv_best={med:.1f} -> final_iters={override_iters}")

    # For CatBoost/LGB we override iterations/num_boost_round by patching cfg temporarily
    per_seed_best: List[int] = []
    proba_sum = np.zeros((len(X_test), K), dtype=np.float32)

    # Reuse CatBoost Pool for test
    test_pool = None
    if adapter.name == "cat":
        test_pool = Pool(X_test, cat_features=cat_features)

    for seed in seeds:
        if adapter.name == "xgb":
            # XGB: pass override by setting num_boost_round and disabling early stopping
            p = dict(cfg["xgb"]["common"])
            p.update(cfg["xgb"][mode])
            p["num_class"] = int(cfg["_K"])
            p["seed"] = int(seed)
            num_boost_round = int(p.pop("num_boost_round"))
            if override_iters is not None:
                num_boost_round = int(override_iters)
            dtr = xgb.DMatrix(X, label=y)
            model = xgb.train(p, dtr, num_boost_round=num_boost_round, evals=[(dtr, "train")], verbose_eval=False)
            per_seed_best.append(int(num_boost_round))

            pred = _predict_in_chunks(lambda xx: model.predict(xgb.DMatrix(xx)), X_test, chunk).astype(np.float32)
            proba_sum += pred / float(len(seeds))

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
            model.fit(tr_pool, use_best_model=False)
            per_seed_best.append(int(p["iterations"]))

            pred = model.predict_proba(test_pool).astype(np.float32)
            proba_sum += pred / float(len(seeds))

        elif adapter.name == "lgb":
            p = dict(cfg["lgb"]["common"])
            p.update(cfg["lgb"][mode])
            p["num_class"] = int(cfg["_K"])
            if bool(cfg["hardware"]["lgb_use_gpu"]):
                p["device_type"] = "gpu"
            p["seed"] = int(seed)

            num_boost_round = int(p.pop("num_boost_round"))
            _ = p.pop("early_stopping_rounds")  # no early stopping on full train
            if override_iters is not None:
                num_boost_round = int(override_iters)

            dtr = lgb.Dataset(X, label=y, categorical_feature=cat_features or "auto", free_raw_data=False)
            booster = lgb.train(p, dtr, num_boost_round=num_boost_round, valid_sets=[dtr], valid_names=["train"])
            per_seed_best.append(int(num_boost_round))

            pred = _predict_in_chunks(lambda xx: booster.predict(xx, num_iteration=num_boost_round), X_test, chunk).astype(np.float32)
            proba_sum += pred / float(len(seeds))

        else:
            raise ValueError(f"Unknown adapter: {adapter.name}")

        # free per-seed model objects
        if adapter.name in ("xgb", "cat"):
            try:
                del model
            except NameError:
                pass
        elif adapter.name == "lgb":
            try:
                del booster
            except NameError:
                pass
        gc.collect()
        gc.collect()

    return proba_sum, per_seed_best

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

        # Load data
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
            med = float(train[c].median())
            train[c] = train[c].fillna(med)
            test[c] = test[c].fillna(med)

        # Drop columns constant in BOTH train and test
        const_both = [c for c in feature_cols if train[c].nunique() == 1 and test[c].nunique() == 1]
        if const_both:
            train.drop(columns=const_both, inplace=True)
            test.drop(columns=const_both, inplace=True)
            feature_cols = [c for c in feature_cols if c not in const_both]

        # Target
        y_raw = train[TARGET].astype(int)
        K = int(y_raw.nunique())
        y = (y_raw - 1).astype(int).to_numpy()
        CFG["_K"] = K  # stash for adapters
        pi_train = (np.bincount(y, minlength=K).astype(np.float64) / len(y)).astype(np.float32)

        # Feature engineering datasets
        train_xgb = cast_float32_except(add_features(train), exclude_cols=[])
        test_xgb = cast_float32_except(add_features(test), exclude_cols=[])

        train_catlgb = cast_float32_except(add_features(add_cat_indices_from_onehot(train)), exclude_cols=["Wilderness_Area_Index", "Soil_Type_Index"])
        test_catlgb = cast_float32_except(add_features(add_cat_indices_from_onehot(test)), exclude_cols=["Wilderness_Area_Index", "Soil_Type_Index"])

        cat_cols = [c for c in ["Wilderness_Area_Index", "Soil_Type_Index"] if c in train_catlgb.columns]
        for c in cat_cols:
            train_catlgb[c] = train_catlgb[c].astype("category")
            test_catlgb[c] = test_catlgb[c].astype("category")

        X_xgb = train_xgb[[c for c in train_xgb.columns if c not in (IDCOL, TARGET)]].to_numpy(dtype=np.float32, copy=False)
        X_xgb_test = test_xgb[[c for c in test_xgb.columns if c != IDCOL]].to_numpy(dtype=np.float32, copy=False)

        X_catlgb = train_catlgb[[c for c in train_catlgb.columns if c not in (IDCOL, TARGET)]]
        X_catlgb_test = test_catlgb[[c for c in test_catlgb.columns if c != IDCOL]]

        # Covariate shift weights (train rows only)
        sw_train = None
        if bool(CFG["covshift"]["enabled"]):
            sw_train, stats = compute_covshift_weights(
                CFG,
                X_train=X_xgb,
                X_test=X_xgb_test,
                feature_names=[f"f{i}" for i in range(X_xgb.shape[1])],
            )
            save_csv(pd.DataFrame([stats]), out_dir, "covshift_stats.csv")
            print(f"[CovShift] weights: mean={stats['w_mean']:.4f} std={stats['w_std']:.4f} min={stats['w_min']:.4f} max={stats['w_max']:.4f}")

        # CV (FAST mode)
        oof_by_model: Dict[str, np.ndarray] = {}
        cv_best_iters: Dict[str, List[int]] = {}

        if bool(CFG["run"]["do_cv"]):
            if bool(CFG["run"].get("do_xgb", True)):
                oof, _, best = run_cv_one_model(CFG, XGBAdapter(), X_xgb, y, X_xgb_test, None, sw_train, out_dir)
                oof_by_model["xgb"] = oof
                cv_best_iters["xgb"] = best
                evaluate_oof(y, oof, K, "xgb", out_dir)

            if bool(CFG["run"].get("do_cat", True)):
                oof, _, best = run_cv_one_model(CFG, CATAdapter(), X_catlgb, y, X_catlgb_test, cat_cols, sw_train, out_dir)
                oof_by_model["cat"] = oof
                cv_best_iters["cat"] = best
                evaluate_oof(y, oof, K, "cat", out_dir)

            if bool(CFG["run"].get("do_lgb", True)):
                oof, _, best = run_cv_one_model(CFG, LGBAdapter(), X_catlgb, y, X_catlgb_test, cat_cols, sw_train, out_dir)
                oof_by_model["lgb"] = oof
                cv_best_iters["lgb"] = best
                evaluate_oof(y, oof, K, "lgb", out_dir)

        # Blend weights from OOF
        blend_w = None
        if bool(CFG["run"]["do_blend"]) and oof_by_model:
            step = float(CFG["blend"]["weight_step"])
            blend_w, blend_ll = choose_blend_weights(oof_by_model, y, K, step)
            print(f"[Blend] best weights={blend_w} | oof_logloss={blend_ll:.6f}")
            save_json({"weights": blend_w, "oof_logloss": blend_ll}, os.path.join(out_dir, "blend_weights.json"))

        # Final training (SLOW mode) - predict test once per seed/model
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

            # Blend final probabilities
            if blend_w and bool(CFG["run"]["do_blend"]):
                proba_final = np.zeros((len(test), K), dtype=np.float32)
                for name, w in blend_w.items():
                    if name in test_proba_by_model:
                        proba_final += float(w) * test_proba_by_model[name]
                print("[Blend] applied weights to final test proba")
            else:
                # fallback: first model
                first = next(iter(test_proba_by_model))
                proba_final = test_proba_by_model[first]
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

            # Sanity: class distribution
            dist = pd.Series(pred_label).value_counts().sort_index()
            dist_df = dist.reset_index()
            dist_df.columns = ["Rice_Type", "count"]
            save_csv(dist_df, out_dir, "predicted_class_distribution.csv")
            print("[Done]")