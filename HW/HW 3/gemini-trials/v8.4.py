#!/usr/bin/env python3
"""
Rice_Type Robust Pipeline (v8.4)
Features:
- LEARNING CURVES: Plots Train vs Valid loss.
- LEAK PROTECTION: Aggressive Blurring + Option to DROP Soil_Type.
- Multi-Seed CV-Bagging.
"""

import argparse
import json
import os
import sys
import shutil
import warnings
import random
from datetime import datetime
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import lightgbm as lgb

from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.preprocessing import LabelEncoder
from sklearn.cluster import KMeans

warnings.filterwarnings("ignore")

# -------------------------
# Configuration
# -------------------------

def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def ensure_config(config_path: str, template_path: str = None) -> dict:
    if not os.path.exists(config_path):
        if template_path and os.path.exists(template_path):
            shutil.copyfile(template_path, config_path)
            print(f"[Config] Copied template to {config_path}. Edit and re-run.")
            sys.exit(0)
        else:
            raise FileNotFoundError(f"Config {config_path} not found.")
    return load_config(config_path)

def make_out_dir() -> str:
    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join("outputs", f"run_{run_ts}")
    os.makedirs(out_dir, exist_ok=True)
    return out_dir

# -------------------------
# Plotting Helpers
# -------------------------

def plot_learning_curves(histories: List[dict], metric: str = 'multi_logloss', title: str = "Learning Curves"):
    plt.figure(figsize=(12, 7))
    
    # Track the best iteration for the vertical line
    best_iters = []
    
    # 1. Plot individual folds (faint)
    for i, h in enumerate(histories):
        tr_loss = h['train'].get(metric, [])
        va_loss = h['valid'].get(metric, [])
        plt.plot(tr_loss, color='blue', alpha=0.1, linewidth=1)
        plt.plot(va_loss, color='orange', alpha=0.1, linewidth=1)
        
        # Approximate best iter (min valid loss)
        if len(va_loss) > 0:
            best_iters.append(np.argmin(va_loss))

    # 2. Add Legend
    plt.plot([], [], color='blue', label='Train Loss')
    plt.plot([], [], color='orange', label='Valid Loss')
    
    # 3. Plot Average Early Stopping Line
    if best_iters:
        avg_best = int(np.mean(best_iters))
        plt.axvline(avg_best, color='red', linestyle='--', alpha=0.7, label=f'Avg Stop ({avg_best})')

    plt.title(title)
    plt.xlabel("Boosting Round")
    plt.ylabel(metric)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    plt.tight_layout()
    plt.show()

def plot_feature_importance(importances: pd.DataFrame, title: str = "Feature Importance"):
    plt.figure(figsize=(10, 6))
    sns.barplot(data=importances.head(20), x="gain", y="feature", hue="feature", palette="viridis", legend=False)
    plt.title(title)
    plt.tight_layout()
    plt.show()

def plot_confusion_matrix_heatmap(y_true, y_pred, classes, title="Confusion Matrix"):
    cm = confusion_matrix(y_true, y_pred)
    cmn = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    plt.figure(figsize=(8, 6))
    sns.heatmap(cmn, annot=True, fmt='.2f', xticklabels=classes, yticklabels=classes, cmap="Blues")
    plt.title(title)
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.show()

def plot_target_distribution(y, classes, title="Target Distribution"):
    counts = pd.Series(y).value_counts().sort_index()
    plt.figure(figsize=(8, 4))
    sns.barplot(x=classes, y=counts.values, hue=classes, palette="pastel", legend=False)
    plt.title(title)
    plt.show()

# -------------------------
# Feature Engineering & Leak Protection
# -------------------------

def apply_leakage_protection(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    df = df.copy()
    
    # 1. Sabotage Elevation
    if "Elevation" in df.columns:
        blur_m = cfg['leak_protection']['elevation_blur_meters']
        noise_std = cfg['leak_protection']['elevation_noise_std']
        
        if blur_m > 0:
            # e.g. 2453 -> 2450
            df["Elevation"] = (df["Elevation"] / blur_m).round() * blur_m
            
        if noise_std > 0:
            noise = np.random.normal(0, noise_std, len(df))
            df["Elevation"] += noise
            df["Elevation"] = df["Elevation"].astype(np.float32)

    # 2. Sabotage Soil Type
    if "Soil_Type_Index" in df.columns:
        # Option A: Drop it entirely if config says so
        if cfg['leak_protection'].get('drop_soil_type', False):
            print("  -> Dropping Soil_Type_Index entirely (Nuclear Option)")
            df.drop(columns=["Soil_Type_Index"], inplace=True)
        else:
            # Option B: Random Swaps
            swap_prob = cfg['leak_protection']['soil_type_noise_prob']
            if swap_prob > 0:
                mask = np.random.rand(len(df)) < swap_prob
                min_s, max_s = df["Soil_Type_Index"].min(), df["Soil_Type_Index"].max()
                random_soils = np.random.randint(min_s, max_s + 1, size=mask.sum())
                df.loc[mask, "Soil_Type_Index"] = random_soils
            
    return df

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Hydro_Dist_3D"] = np.sqrt(
        df["Horizontal_Distance_To_Hydrology"]**2 + 
        df["Vertical_Distance_To_Hydrology"]**2
    ).astype(np.float32)

    df["Hillshade_Mean"] = df[["Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm"]].mean(axis=1).astype(np.float32)
    return df

def process_data(df: pd.DataFrame) -> pd.DataFrame:
    wild_cols = [c for c in df.columns if c.startswith("Wilderness_Area")]
    soil_cols = [c for c in df.columns if c.startswith("Soil_Type")]
    
    if wild_cols:
        df["Wilderness_Area_Index"] = np.argmax(df[wild_cols].values, axis=1) + 1
        df.drop(columns=wild_cols, inplace=True)
        
    if soil_cols:
        df["Soil_Type_Index"] = np.argmax(df[soil_cols].values, axis=1) + 1
        df.drop(columns=soil_cols, inplace=True)
        
    fcols = df.select_dtypes(include=[float]).columns
    df[fcols] = df[fcols].astype(np.float32)
    
    cat_cols = ["Wilderness_Area_Index", "Soil_Type_Index"]
    for c in cat_cols:
        if c in df.columns:
            df[c] = df[c].astype(int)
    return df

# -------------------------
# Leak Check (Adversarial)
# -------------------------

def check_adversarial_leakage(train_df, test_df, drop_cols):
    print("\n[Adversarial Check] Hunting for leaks...")
    tr = train_df.drop(columns=drop_cols, errors='ignore').copy()
    te = test_df.drop(columns=drop_cols, errors='ignore').copy()
    tr['is_test'] = 0; te['is_test'] = 1
    
    combined = pd.concat([tr, te], axis=0).sample(frac=1.0, random_state=42).reset_index(drop=True)
    X = combined.drop(columns=['is_test'])
    y = combined['is_test']
    
    cats = [c for c in X.columns if 'Index' in c]
    # Filter cats that might have been dropped
    cats = [c for c in cats if c in X.columns]

    dtrain = lgb.Dataset(X, label=y, categorical_feature=cats)
    
    params = {'objective': 'binary', 'metric': 'auc', 'verbosity': -1, 'seed': 42, 'num_leaves': 10}
    model = lgb.train(params, dtrain, num_boost_round=50)
    
    auc = roc_auc_score(y, model.predict(X))
    print(f"[Adversarial Check] AUC: {auc:.4f}")
    
    imp = pd.DataFrame({'feature': model.feature_name(), 'gain': model.feature_importance('gain')})
    imp = imp.sort_values(by='gain', ascending=False).head(5)
    
    if auc > 0.70: # Slightly relaxed threshold
        print("[WARNING] LEAKAGE DETECTED. The model can distinguish Train vs Test.")
        print(f"Top Culprits:\n{imp}")
        plot_feature_importance(imp, title="Top Leaking Features")
    else:
        print("[Check] Data looks safe (AUC < 0.70).")

# -------------------------
# Main Pipeline
# -------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="rice_config_nuclear.json")
    args = parser.parse_args()
    cfg = ensure_config(args.config)
    
    out_dir = make_out_dir()
    print(f"[Run] Output directory: {out_dir}")
    with open(os.path.join(out_dir, "config_used.json"), "w") as f:
        json.dump(cfg, f, indent=4)
    
    print("[Load] Loading Data...")
    train = pd.read_csv(cfg['paths']['train'])
    test = pd.read_csv(cfg['paths']['test'])
    sample = pd.read_csv(cfg['paths']['sample_submission'])
    
    le = LabelEncoder()
    y_raw = le.fit_transform(train["Rice_Type"])
    classes = le.classes_
    num_classes = len(classes)
    
    # 1. Base Features
    train_eng = process_data(add_features(train))
    test_eng = process_data(add_features(test))
    
    # 2. Protection (Blurring / Dropping)
    print("[Protect] Applying Leakage Protection...")
    train_eng = apply_leakage_protection(train_eng, cfg)
    test_eng = apply_leakage_protection(test_eng, cfg)
    
    feature_cols = [c for c in train_eng.columns if c not in ["Rice_Type", "Id"]]
    cat_cols = [c for c in feature_cols if "Index" in c]
    
    X = train_eng[feature_cols]
    y = y_raw
    X_test = test_eng[feature_cols]

    # 3. Check Leak (AFTER protection)
    if cfg['checks']['check_leakage']:
        check_adversarial_leakage(train_eng, test_eng, ["Rice_Type", "Id"])

    seeds = cfg['cv']['seeds']
    n_folds = cfg['cv']['folds']
    
    final_test_probs = np.zeros((len(X_test), num_classes))
    oof_probs_total = np.zeros((len(X), num_classes))
    feature_importance_df = pd.DataFrame()
    all_histories = []
    
    print(f"\n[Training] Starting Multi-Seed CV ({len(seeds)} seeds x {n_folds} folds)...")
    
    for seed in seeds:
        print(f"\n--- Seed {seed} ---")
        
        # Split Strategy
        if cfg['cv']['strategy'] == "spatial_group":
            kmeans = KMeans(n_clusters=cfg['cv']['n_spatial_clusters'], random_state=seed, n_init=10)
            groups = kmeans.fit_predict(X.select_dtypes(exclude=['object', 'category']))
            kf = GroupKFold(n_splits=n_folds)
            splitter = kf.split(X, y, groups)
        else:
            kf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
            splitter = kf.split(X, y)
            
        seed_oof = np.zeros((len(X), num_classes))
        
        for fold, (tr_idx, va_idx) in enumerate(splitter):
            X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
            y_tr, y_va = y[tr_idx], y[va_idx]
            
            dtr = lgb.Dataset(X_tr, label=y_tr, categorical_feature=cat_cols)
            dva = lgb.Dataset(X_va, label=y_va, categorical_feature=cat_cols, reference=dtr)
            
            params = cfg['lgb_params'].copy()
            params['num_class'] = num_classes
            params['seed'] = seed
            
            # Use record_evaluation callback
            evals_result = {}
            callbacks = [
                lgb.early_stopping(cfg['train']['early_stopping_rounds'], verbose=False),
                lgb.log_evaluation(0),
                lgb.record_evaluation(evals_result)
            ]
            
            model = lgb.train(
                params, dtr, 
                num_boost_round=cfg['train']['num_boost_round'],
                valid_sets=[dtr, dva],
                valid_names=['train', 'valid'],
                callbacks=callbacks
            )
            
            all_histories.append(evals_result)
            
            val_p = model.predict(X_va)
            seed_oof[va_idx] = val_p
            final_test_probs += model.predict(X_test)
            
            fold_imp = pd.DataFrame({'feature': model.feature_name(), 'gain': model.feature_importance('gain')})
            feature_importance_df = pd.concat([feature_importance_df, fold_imp], axis=0)
            
            sys.stdout.write(f"\r  Fold {fold+1}/{n_folds} | Acc: {accuracy_score(y_va, np.argmax(val_p, axis=1)):.4f}")
            sys.stdout.flush()
        
        oof_probs_total += seed_oof

    # Results
    final_test_probs /= (len(seeds) * n_folds)
    oof_probs_total /= len(seeds)
    oof_preds = np.argmax(oof_probs_total, axis=1)
    
    acc = accuracy_score(y, oof_preds)
    print(f"\n\n[Final Ensembled CV] Accuracy: {acc:.4f}")
    
    plot_learning_curves(all_histories, metric=cfg['lgb_params']['metric'])
    plot_confusion_matrix_heatmap(y, oof_preds, classes, title="Ensembled OOF Confusion Matrix")
    mean_imp = feature_importance_df.groupby("feature").mean().reset_index().sort_values("gain", ascending=False)
    plot_feature_importance(mean_imp, title="Average Feature Importance")

    submission = sample.copy()
    submission["Rice_Type"] = le.inverse_transform(np.argmax(final_test_probs, axis=1))
    sub_path = os.path.join(out_dir, "submission.csv")
    submission.to_csv(sub_path, index=False)
    print(f"[Saved] Submission -> {sub_path}")
    plot_target_distribution(submission["Rice_Type"], classes, "Predicted Test Distribution")

if __name__ == "__main__":
    main()