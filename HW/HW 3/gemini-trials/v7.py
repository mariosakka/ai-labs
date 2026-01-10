#!/usr/bin/env python3
"""
Rice_Type Robust Pipeline (v7.0)
Features:
- Multi-Seed CV-Bagging (Ensemble of all folds across all seeds)
- Spatial/Cluster-based Validation support
- In-memory plotting (No junk files)
- Adversarial Leak Detection
"""

import argparse
import json
import os
import sys
import shutil
import warnings
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import lightgbm as lgb

from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score
from sklearn.preprocessing import LabelEncoder
from sklearn.cluster import KMeans

# Suppress warnings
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

# -------------------------
# Plotting Helpers (Display Only)
# -------------------------

def plot_feature_importance(importances: pd.DataFrame, title: str = "Feature Importance"):
    plt.figure(figsize=(10, 6))
    sns.barplot(data=importances.head(20), x="gain", y="feature", hue="feature", palette="viridis", legend=False)
    plt.title(title)
    plt.xlabel("Gain")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.show()

def plot_confusion_matrix_heatmap(y_true, y_pred, classes, title="Confusion Matrix"):
    cm = confusion_matrix(y_true, y_pred)
    # Normalize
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
    plt.ylabel("Count")
    plt.show()

# -------------------------
# Feature Engineering
# -------------------------

def add_features(df: pd.DataFrame, blur_granularity: float = 0.0) -> pd.DataFrame:
    df = df.copy()
    
    # Geometry
    df["Hydro_Dist_3D"] = np.sqrt(
        df["Horizontal_Distance_To_Hydrology"]**2 + 
        df["Vertical_Distance_To_Hydrology"]**2
    ).astype(np.float32)

    df["Hillshade_Mean"] = df[["Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm"]].mean(axis=1).astype(np.float32)
    
    # Blurring (Anti-Overfitting)
    if blur_granularity > 0:
        blur_cols = [
            "Elevation", "Aspect", "Slope", 
            "Horizontal_Distance_To_Hydrology", "Horizontal_Distance_To_Roadways", 
            "Horizontal_Distance_To_Fire_Points"
        ]
        for col in blur_cols:
            if col in df.columns:
                df[col] = (df[col] / blur_granularity).round() * blur_granularity
                
    return df

def process_data(df: pd.DataFrame) -> pd.DataFrame:
    # Encode Categoricals (Wilderness/Soil) to Indices
    wild_cols = [c for c in df.columns if c.startswith("Wilderness_Area")]
    soil_cols = [c for c in df.columns if c.startswith("Soil_Type")]
    
    if wild_cols:
        df["Wilderness_Area_Index"] = np.argmax(df[wild_cols].values, axis=1) + 1
        df.drop(columns=wild_cols, inplace=True)
        
    if soil_cols:
        df["Soil_Type_Index"] = np.argmax(df[soil_cols].values, axis=1) + 1
        df.drop(columns=soil_cols, inplace=True)
        
    # Float32 optimization
    fcols = df.select_dtypes(include=[float]).columns
    df[fcols] = df[fcols].astype(np.float32)
    
    # Int casting for indices
    cat_cols = ["Wilderness_Area_Index", "Soil_Type_Index"]
    for c in cat_cols:
        if c in df.columns:
            df[c] = df[c].astype(int)

    return df

# -------------------------
# Leak Check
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
    dtrain = lgb.Dataset(X, label=y, categorical_feature=cats)
    
    params = {'objective': 'binary', 'metric': 'auc', 'verbosity': -1, 'seed': 42, 'num_leaves': 15}
    model = lgb.train(params, dtrain, num_boost_round=50)
    
    auc = roc_auc_score(y, model.predict(X))
    print(f"[Adversarial Check] AUC: {auc:.4f}")
    
    # Plot top leaking features
    imp = pd.DataFrame({'feature': model.feature_name(), 'gain': model.feature_importance('gain')})
    imp = imp.sort_values(by='gain', ascending=False).head(5)
    
    if auc > 0.70:
        print("[WARNING] High leakage detected! Top leaking features:")
        print(imp)
        plot_feature_importance(imp, title="Top Leaking Features (Adversarial)")
    else:
        print("[Check] Data looks safe.")

# -------------------------
# Main
# -------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.json")
    args = parser.parse_args()
    cfg = ensure_config(args.config)
    
    # 1. Load & Encode
    print("[Load] Loading Data...")
    train = pd.read_csv(cfg['paths']['train'])
    test = pd.read_csv(cfg['paths']['test'])
    sample = pd.read_csv(cfg['paths']['sample_submission'])
    
    le = LabelEncoder()
    y_raw = le.fit_transform(train["Rice_Type"])
    classes = le.classes_
    num_classes = len(classes)
    print(f"[Target] Classes: {classes}")
    
    # Plot Initial Distribution
    plot_target_distribution(train["Rice_Type"], classes, "Train Class Distribution")

    # 2. Process
    blur = cfg['features']['blur_granularity']
    train_eng = process_data(add_features(train, blur))
    test_eng = process_data(add_features(test, blur))
    
    feature_cols = [c for c in train_eng.columns if c not in ["Rice_Type", "Id"]]
    cat_cols = [c for c in feature_cols if "Index" in c]
    
    X = train_eng[feature_cols]
    y = y_raw
    X_test = test_eng[feature_cols]

    # 3. Leak Check
    if cfg['checks']['check_leakage']:
        check_adversarial_leakage(train_eng, test_eng, ["Rice_Type", "Id"])

    # 4. Multi-Seed CV Bagging
    seeds = cfg['cv']['seeds']
    n_folds = cfg['cv']['folds']
    
    # Accumulators
    final_test_probs = np.zeros((len(X_test), num_classes))
    oof_probs_total = np.zeros((len(X), num_classes)) # To avg OOF across seeds
    feature_importance_df = pd.DataFrame()
    
    print(f"\n[Training] Starting Multi-Seed CV ({len(seeds)} seeds x {n_folds} folds)...")
    
    for seed_i, seed in enumerate(seeds):
        print(f"\n--- Seed {seed} ({seed_i + 1}/{len(seeds)}) ---")
        
        # Split Strategy
        if cfg['cv']['strategy'] == "spatial_group":
            # Spatial Clustering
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
            
            model = lgb.train(
                params, dtr, 
                num_boost_round=cfg['train']['num_boost_round'],
                valid_sets=[dva], valid_names=['valid'],
                callbacks=[lgb.early_stopping(cfg['train']['early_stopping_rounds'], verbose=False), lgb.log_evaluation(0)]
            )
            
            # Predict Valid
            val_p = model.predict(X_va)
            seed_oof[va_idx] = val_p
            
            # Predict Test (Accumulate)
            test_p = model.predict(X_test)
            final_test_probs += test_p
            
            # Feature Importance Accumulation
            fold_imp = pd.DataFrame({'feature': model.feature_name(), 'gain': model.feature_importance('gain')})
            feature_importance_df = pd.concat([feature_importance_df, fold_imp], axis=0)
            
            sys.stdout.write(f"\r  Fold {fold+1}/{n_folds} | Acc: {accuracy_score(y_va, np.argmax(val_p, axis=1)):.4f}")
            sys.stdout.flush()
        
        # Accumulate OOF for final stats
        oof_probs_total += seed_oof
        print(f"\n  Seed {seed} Completed.")

    # 5. Averaging & Results
    # Average Test Probs
    final_test_probs /= (len(seeds) * n_folds)
    
    # Average OOF Probs (for display only)
    oof_probs_total /= len(seeds)
    oof_preds = np.argmax(oof_probs_total, axis=1)
    
    acc = accuracy_score(y, oof_preds)
    print(f"\n[Final Ensembled CV] Accuracy: {acc:.4f}")
    
    # 6. Final Plots
    # Confusion Matrix
    plot_confusion_matrix_heatmap(y, oof_preds, classes, title="Ensembled OOF Confusion Matrix")
    
    # Feature Importance (Averaged)
    mean_imp = feature_importance_df.groupby("feature").mean().reset_index().sort_values("gain", ascending=False)
    plot_feature_importance(mean_imp, title="Average Feature Importance")

    # 7. Submission
    submission = sample.copy()
    final_labels = le.inverse_transform(np.argmax(final_test_probs, axis=1))
    submission["Rice_Type"] = final_labels
    
    # Save only submission
    sub_path = "submission.csv"
    submission.to_csv(sub_path, index=False)
    print(f"[Saved] Submission -> {sub_path}")
    
    # Plot predicted distribution
    plot_target_distribution(final_labels, classes, "Predicted Test Distribution")

if __name__ == "__main__":
    main()