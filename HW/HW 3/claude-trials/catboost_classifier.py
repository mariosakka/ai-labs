#!/usr/bin/env python3
"""
CatBoost Rice Classifier with Covariate Shift Handling
=======================================================

Inspired by GPT's hw3_counter_covariance_shift.py but CatBoost-only.

Key features:
- Covariate shift importance weighting (safe, doesn't modify features)
- CatBoost with categorical features
- Multiple seed ensemble
- Learning curve tracking
- Clean, focused implementation
"""

import os
import sys
import json
import argparse
from datetime import datetime
from typing import List, Tuple, Dict, Any, Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score, log_loss, classification_report, confusion_matrix, roc_auc_score

import lightgbm as lgb
from catboost import CatBoostClassifier, Pool

# Constants
ID_COL = "Id"
TARGET = "Rice_Type"


# ============================================================================
# UTILITIES
# ============================================================================

class Tee:
    """Duplicate output to both stdout and file."""
    def __init__(self, *streams):
        self.streams = streams
    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()
    def flush(self):
        for s in self.streams:
            s.flush()


def make_output_dir(base_dir: str = "outputs") -> str:
    """Create timestamped output directory."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(base_dir, f"run_{timestamp}")
    os.makedirs(out_dir, exist_ok=True)
    return out_dir


def save_json(obj: dict, path: str):
    """Save dictionary as JSON."""
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2)


# ============================================================================
# LABEL SHIFT CORRECTION (EM Algorithm - Saerens et al.)
# ============================================================================

def estimate_test_prior_em(
    proba: np.ndarray,
    pi_train: np.ndarray,
    max_iter: int = 200,
    tol: float = 1e-8,
    clip: float = 1e-15
) -> np.ndarray:
    """
    Estimate test set class prior using EM algorithm.

    This estimates what the class distribution in the test set should be
    based on the predictions made by a model trained on the training set.
    """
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


def apply_label_shift_correction(
    proba: np.ndarray,
    pi_train: np.ndarray,
    pi_test: np.ndarray,
    clip: float = 1e-15
) -> np.ndarray:
    """
    Apply label shift correction to predictions.

    Adjusts predictions based on the difference between training and
    estimated test class distributions.
    """
    P = np.clip(proba.astype(np.float32), clip, 1.0)
    ratio = (pi_test / pi_train).astype(np.float32)
    adj = P * ratio[None, :]
    adj /= adj.sum(axis=1, keepdims=True)
    return adj


def save_csv(df: pd.DataFrame, path: str):
    """Save DataFrame as CSV."""
    df.to_csv(path, index=False)
    print(f"[Saved] {path}")


def print_section(title: str, width: int = 60):
    """Print formatted section header."""
    print(f"\n{'='*width}")
    print(title)
    print(f"{'='*width}\n")


# ============================================================================
# FEATURE ENGINEERING
# ============================================================================

def convert_onehot_to_indices(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert one-hot Soil_Type and Wilderness_Area to categorical indices.

    This is required for CatBoost categorical features.
    """
    df = df.copy()

    # Wilderness Area
    wild_cols = [c for c in df.columns if c.startswith("Wilderness_Area")]
    if wild_cols:
        w = df[wild_cols].to_numpy(dtype=np.uint8)
        if not np.all(w.sum(axis=1) == 1):
            raise ValueError("Wilderness one-hot rows don't sum to 1")
        df["Wilderness_Index"] = (np.argmax(w, axis=1) + 1).astype(np.int16)
        df.drop(columns=wild_cols, inplace=True)

    # Soil Type
    soil_cols = [c for c in df.columns if c.startswith("Soil_Type")]
    if soil_cols:
        s = df[soil_cols].to_numpy(dtype=np.uint8)
        if not np.all(s.sum(axis=1) == 1):
            raise ValueError("Soil one-hot rows don't sum to 1")
        df["Soil_Index"] = (np.argmax(s, axis=1) + 1).astype(np.int16)
        df.drop(columns=soil_cols, inplace=True)

    return df


def create_features(df: pd.DataFrame, config: Dict[str, Any]) -> pd.DataFrame:
    """Create engineered features."""
    df = df.copy()

    features = config.get('features', {})

    # 3D hydrology distance
    if features.get('create_3d_hydrology_distance', True):
        df["Distance_To_Hydrology_3D"] = np.sqrt(
            df["Horizontal_Distance_To_Hydrology"]**2 +
            df["Vertical_Distance_To_Hydrology"]**2
        ).astype(np.float32)

    # Hillshade aggregates
    if features.get('create_hillshade_features', True):
        hillshade_cols = ["Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm"]
        df["Hillshade_Mean"] = df[hillshade_cols].mean(axis=1).astype(np.float32)
        df["Hillshade_Range"] = (
            df[hillshade_cols].max(axis=1) - df[hillshade_cols].min(axis=1)
        ).astype(np.float32)
        df["Hillshade_Var"] = df[hillshade_cols].var(axis=1).astype(np.float32)

    # Circular aspect encoding
    if features.get('create_aspect_circular', True):
        rad = np.deg2rad(df["Aspect"].astype(np.float32))
        df["Aspect_Sin"] = np.sin(rad).astype(np.float32)
        df["Aspect_Cos"] = np.cos(rad).astype(np.float32)

    # Log1p distances
    if features.get('create_log_distances', True):
        for col in ["Horizontal_Distance_To_Roadways",
                    "Horizontal_Distance_To_Fire_Points",
                    "Horizontal_Distance_To_Hydrology"]:
            df[f"{col}_Log1p"] = np.log1p(df[col].clip(lower=0)).astype(np.float32)

    # Elevation-Slope interaction
    if features.get('create_elevation_slope_interaction', True):
        df["Elevation_x_Slope"] = (df["Elevation"] * df["Slope"]).astype(np.float32)
        # Elevation per unit slope (how elevation changes with terrain steepness)
        df["Elevation_per_Slope"] = (df["Elevation"] / (df["Slope"] + 1)).astype(np.float32)

    # Distance ratios (relative positions)
    if features.get('create_distance_ratios', True):
        # Ratio of horizontal to vertical hydrology distance
        df["Hydrology_HV_Ratio"] = (
            df["Horizontal_Distance_To_Hydrology"] /
            (np.abs(df["Vertical_Distance_To_Hydrology"]) + 1)
        ).astype(np.float32)

        # Ratio of roadway to fire point distance
        df["Road_Fire_Ratio"] = (
            df["Horizontal_Distance_To_Roadways"] /
            (df["Horizontal_Distance_To_Fire_Points"] + 1)
        ).astype(np.float32)

        # Ratio of roadway to hydrology distance
        df["Road_Hydro_Ratio"] = (
            df["Horizontal_Distance_To_Roadways"] /
            (df["Horizontal_Distance_To_Hydrology"] + 1)
        ).astype(np.float32)

    # Combined distance features
    if features.get('create_combined_distances', True):
        # Total horizontal distance to infrastructure
        df["Total_Horiz_Distance"] = (
            df["Horizontal_Distance_To_Roadways"] +
            df["Horizontal_Distance_To_Fire_Points"] +
            df["Horizontal_Distance_To_Hydrology"]
        ).astype(np.float32)

        # Mean horizontal distance
        df["Mean_Horiz_Distance"] = (df["Total_Horiz_Distance"] / 3).astype(np.float32)

    # Elevation per distance (terrain accessibility)
    if features.get('create_elevation_distance_features', True):
        df["Elevation_per_Road"] = (
            df["Elevation"] / (df["Horizontal_Distance_To_Roadways"] + 1)
        ).astype(np.float32)
        df["Elevation_per_Hydro"] = (
            df["Elevation"] / (df["Horizontal_Distance_To_Hydrology"] + 1)
        ).astype(np.float32)

    # Hillshade-Slope interaction
    if features.get('create_hillshade_slope_interaction', True):
        df["Hillshade_Mean_x_Slope"] = (df["Hillshade_Mean"] * df["Slope"]).astype(np.float32)

    # Cast to float32 (except categorical indices)
    cat_indices = ["Wilderness_Index", "Soil_Index"]
    for col in df.select_dtypes(include=[np.number]).columns:
        if col not in cat_indices and col not in [ID_COL, TARGET]:
            df[col] = df[col].astype(np.float32)

    return df


# ============================================================================
# COVARIATE SHIFT WEIGHTING
# ============================================================================

def compute_covariate_shift_weights(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    config: Dict[str, Any],
    out_dir: str
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Compute importance weights using adversarial validation.

    Trains a binary classifier to distinguish train from test samples.
    Returns weights: w(x) = P(test|x) / P(train|x)

    This upweights training samples that look like test data.
    """
    cs_config = config.get('covariate_shift', {})
    if not cs_config.get('enabled', False):
        return np.ones(len(X_train), dtype=np.float32), {}

    print("\n[Covariate Shift] Computing importance weights...")

    n_train = len(X_train)
    n_test = len(X_test)

    # Sample test if too large
    max_test = cs_config.get('max_test_rows', None)
    if max_test and n_test > max_test:
        X_test_sample = X_test.sample(n=max_test, random_state=42)
        print(f"  Using {max_test:,} / {n_test:,} test samples")
    else:
        X_test_sample = X_test

    # Create binary labels: 0=train, 1=test
    X_combined = pd.concat([X_train, X_test_sample], axis=0, ignore_index=True)
    y_combined = np.concatenate([
        np.zeros(n_train, dtype=np.int8),
        np.ones(len(X_test_sample), dtype=np.int8)
    ])

    # Balance training (test set is much larger)
    weight_train = len(X_test_sample) / max(1, n_train)
    sample_weights = np.concatenate([
        np.full(n_train, weight_train, dtype=np.float32),
        np.ones(len(X_test_sample), dtype=np.float32)
    ])

    # Train/valid split
    X_tr, X_val, y_tr, y_val, w_tr, w_val = train_test_split(
        X_combined, y_combined, sample_weights,
        test_size=0.2,
        random_state=42,
        stratify=y_combined
    )

    # Train LightGBM detector
    params = cs_config.get('detector_params', {
        'objective': 'binary',
        'metric': 'auc',
        'learning_rate': 0.05,
        'num_leaves': 127,
        'min_data_in_leaf': 200,
        'feature_fraction': 0.9,
        'bagging_fraction': 0.9,
        'bagging_freq': 1,
        'lambda_l2': 2.0,
        'verbosity': -1,
        'force_row_wise': True,
        'seed': 42
    })

    dtrain = lgb.Dataset(X_tr, label=y_tr, weight=w_tr, free_raw_data=False)
    dvalid = lgb.Dataset(X_val, label=y_val, weight=w_val, free_raw_data=False)

    model = lgb.train(
        params,
        dtrain,
        num_boost_round=cs_config.get('num_boost_round', 2500),
        valid_sets=[dvalid],
        callbacks=[lgb.early_stopping(cs_config.get('early_stopping_rounds', 150), verbose=False)]
    )

    # Evaluate
    best_iter = model.best_iteration
    pred_valid = model.predict(X_val, num_iteration=best_iter)
    auc = roc_auc_score(y_val, pred_valid, sample_weight=w_val)
    print(f"  Adversarial AUC: {auc:.4f} (iter={best_iter})")
    print(f"  AUC > 0.5 means distribution shift (higher = more shift)")

    # Compute weights for training samples
    q_train = model.predict(X_train, num_iteration=best_iter).astype(np.float64)
    q_train = np.clip(q_train, 1e-6, 1 - 1e-6)

    # w(x) = [P(test|x) / P(train|x)] * [P(train) / P(test)]
    pi_test = len(X_test_sample) / (n_train + len(X_test_sample))
    weights = (q_train / (1.0 - q_train)) * ((1.0 - pi_test) / pi_test)

    # Apply power (soften if needed)
    power = cs_config.get('power', 1.0)
    if power != 1.0:
        weights = weights ** power

    # Clip to avoid extreme weights
    clip_min = cs_config.get('clip_min', 0.1)
    clip_max = cs_config.get('clip_max', 10.0)
    weights = np.clip(weights, clip_min, clip_max).astype(np.float32)

    # CRITICAL: Normalize weights to mean=1 to preserve effective sample size
    weights = weights / np.mean(weights)

    stats = {
        'adv_auc': auc,
        'best_iter': best_iter,
        'w_mean': float(np.mean(weights)),
        'w_std': float(np.std(weights)),
        'w_min': float(np.min(weights)),
        'w_max': float(np.max(weights)),
        'w_median': float(np.median(weights))
    }

    print(f"  Weights: mean={stats['w_mean']:.3f}, std={stats['w_std']:.3f}, "
          f"min={stats['w_min']:.3f}, max={stats['w_max']:.3f}")

    # Save diagnostics
    pd.DataFrame([stats]).to_csv(os.path.join(out_dir, 'covariate_shift_stats.csv'), index=False)

    return weights, stats


# ============================================================================
# CATBOOST TRAINING
# ============================================================================

def train_catboost_cv(
    X: pd.DataFrame,
    y: np.ndarray,
    config: Dict[str, Any],
    sample_weights: np.ndarray,
    categorical_features: List[str],
    out_dir: str
) -> Tuple[np.ndarray, pd.DataFrame]:
    """
    Train CatBoost with cross-validation.

    Returns:
        oof_predictions: Out-of-fold predictions (n_samples, n_classes)
        fold_metrics: DataFrame with per-fold metrics
    """
    cv_config = config['cv']
    cat_config = config['catboost']

    n_folds = cv_config['n_folds']
    seeds = cv_config['seeds']
    n_classes = len(np.unique(y))

    oof_preds = np.zeros((len(X), n_classes), dtype=np.float32)
    fold_rows = []

    total_folds = n_folds * len(seeds)
    print_section(f"CatBoost {len(seeds)}-seed {n_folds}-fold Cross-Validation\nTotal: {total_folds} folds")

    for seed_idx, seed in enumerate(seeds):
        print(f"\n--- Seed {seed_idx + 1}/{len(seeds)} (seed={seed}) ---")

        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

        for fold_idx, (train_idx, valid_idx) in enumerate(skf.split(X, y), 1):
            # Prepare data
            train_pool = Pool(
                X.iloc[train_idx],
                label=y[train_idx],
                cat_features=categorical_features,
                weight=sample_weights[train_idx]
            )

            valid_pool = Pool(
                X.iloc[valid_idx],
                label=y[valid_idx],
                cat_features=categorical_features
            )

            # CatBoost parameters
            params = {
                **cat_config['common'],
                'random_seed': seed,
                'iterations': cat_config['iterations'],
                'learning_rate': cat_config['learning_rate'],
                'depth': cat_config['depth'],
                'l2_leaf_reg': cat_config['l2_leaf_reg'],
                'od_type': 'Iter',
                'od_wait': cat_config['early_stopping_rounds'],
                'use_best_model': True
            }

            # Train
            model = CatBoostClassifier(**params)
            model.fit(train_pool, eval_set=valid_pool)

            # Predict
            valid_preds = model.predict_proba(valid_pool)
            oof_preds[valid_idx] += valid_preds / len(seeds)

            # Metrics
            valid_acc = accuracy_score(y[valid_idx], np.argmax(valid_preds, axis=1))
            valid_loss = log_loss(y[valid_idx], valid_preds)

            best_iter = model.get_best_iteration()

            # Get learning curves
            evals = model.get_evals_result()
            train_curve = evals.get('learn', {}).get('MultiClass', [])
            valid_curve = evals.get('validation', {}).get('MultiClass', [])

            train_loss = train_curve[best_iter] if best_iter < len(train_curve) else np.nan
            valid_loss_at_best = valid_curve[best_iter] if best_iter < len(valid_curve) else np.nan
            gap = valid_loss_at_best - train_loss if not np.isnan(train_loss) else np.nan

            fold_rows.append({
                'seed': seed,
                'fold': fold_idx,
                'best_iter': best_iter,
                'valid_acc': valid_acc,
                'valid_loss': valid_loss,
                'train_loss_at_best': train_loss,
                'valid_loss_at_best': valid_loss_at_best,
                'overfit_gap': gap
            })

            print(f"  Fold {fold_idx}/{n_folds}: iter={best_iter:4d} | acc={valid_acc:.4f} | "
                  f"loss={valid_loss:.4f} | gap={gap:+.4f}")

    fold_metrics = pd.DataFrame(fold_rows)
    save_csv(fold_metrics, os.path.join(out_dir, 'cv_fold_metrics.csv'))

    return oof_preds, fold_metrics


def compute_final_iterations(fold_metrics: pd.DataFrame, config: Dict[str, Any]) -> int:
    """
    Compute optimal iterations for final training based on CV results.

    Uses median of CV best iterations, scaled by a factor.
    """
    final_config = config.get('final', {})
    cat_config = config['catboost']

    policy = final_config.get('iterations_policy', 'from_cv')

    if policy == 'fixed':
        return cat_config['iterations']

    # Use CV-based iterations
    cv_iters = fold_metrics['best_iter'].values
    median_iter = int(np.median(cv_iters))

    scale = final_config.get('iterations_scale', 1.1)
    min_iter = final_config.get('iterations_min', 500)
    max_iter = final_config.get('iterations_max', cat_config['iterations'])

    final_iter = int(median_iter * scale)
    final_iter = max(min_iter, min(max_iter, final_iter))

    return final_iter


def train_catboost_final(
    X: pd.DataFrame,
    y: np.ndarray,
    X_test: pd.DataFrame,
    config: Dict[str, Any],
    sample_weights: np.ndarray,
    categorical_features: List[str],
    iterations: int
) -> np.ndarray:
    """
    Train final CatBoost models on full training data.

    Args:
        iterations: Number of iterations (computed from CV)

    Returns:
        test_predictions: Test predictions (n_test, n_classes)
    """
    final_config = config['final']
    cat_config = config['catboost']
    seeds = final_config['seeds']

    n_classes = len(np.unique(y))
    test_preds = np.zeros((len(X_test), n_classes), dtype=np.float32)

    print_section(f"Training Final CatBoost Models\nSeeds: {len(seeds)} | Iterations: {iterations}")

    train_pool = Pool(
        X,
        label=y,
        cat_features=categorical_features,
        weight=sample_weights
    )

    for idx, seed in enumerate(seeds, 1):
        params = {
            **cat_config['common'],
            'random_seed': seed,
            'iterations': iterations,
            'learning_rate': cat_config['learning_rate'],
            'depth': cat_config['depth'],
            'l2_leaf_reg': cat_config['l2_leaf_reg']
        }

        model = CatBoostClassifier(**params)
        model.fit(train_pool)

        test_preds += model.predict_proba(X_test) / len(seeds)
        print(f"  Completed: {idx}/{len(seeds)}")

    return test_preds


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="CatBoost Rice Classifier with Covariate Shift")
    parser.add_argument("--config", default="catboost_config.json", help="Configuration file")
    args = parser.parse_args()

    # Setup output directory
    out_dir = make_output_dir()
    log_file = open(os.path.join(out_dir, 'run_log.txt'), 'w', encoding='utf-8')
    sys.stdout = Tee(sys.stdout, log_file)
    sys.stderr = Tee(sys.stderr, log_file)

    try:
        # Load config
        print_section("CATBOOST RICE CLASSIFIER WITH COVARIATE SHIFT")

        with open(args.config, 'r') as f:
            config = json.load(f)

        print(f"Config: {args.config}")
        print(f"Output: {out_dir}")

        save_json(config, os.path.join(out_dir, 'config_used.json'))

        # Load data
        print("\nLoading data...")
        paths = config['paths']
        train_df = pd.read_csv(paths['train'])
        test_df = pd.read_csv(paths['test'])
        sample_sub = pd.read_csv(paths['sample_submission'])

        print(f"Train: {train_df.shape}")
        print(f"Test: {test_df.shape}")
        print(f"Classes: {sorted(train_df[TARGET].unique())}")

        # Feature engineering
        print("\nCreating features...")
        train_fe = convert_onehot_to_indices(train_df)
        train_fe = create_features(train_fe, config)

        test_fe = convert_onehot_to_indices(test_df)
        test_fe = create_features(test_fe, config)

        # Feature columns
        feature_cols = [c for c in train_fe.columns if c not in [ID_COL, TARGET]]
        categorical_cols = [c for c in feature_cols if c in ["Wilderness_Index", "Soil_Index"]]

        print(f"Features: {len(feature_cols)} ({len(categorical_cols)} categorical)")

        X = train_fe[feature_cols]
        y = (train_fe[TARGET].values - 1).astype(np.int32)  # 0-indexed
        X_test = test_fe[feature_cols]

        # Covariate shift weights
        sample_weights, cs_stats = compute_covariate_shift_weights(
            X, X_test, config, out_dir
        )

        # Cross-validation
        oof_preds, fold_metrics = train_catboost_cv(
            X, y, config, sample_weights, categorical_cols, out_dir
        )

        # OOF metrics
        oof_labels = np.argmax(oof_preds, axis=1)
        oof_acc = accuracy_score(y, oof_labels)
        oof_loss = log_loss(y, oof_preds)

        print_section(f"OUT-OF-FOLD RESULTS\nAccuracy: {oof_acc:.4f}\nLog Loss: {oof_loss:.6f}")

        # Classification report
        print(classification_report(y, oof_labels))

        # Save OOF
        pd.DataFrame([{'oof_accuracy': oof_acc, 'oof_logloss': oof_loss}]).to_csv(
            os.path.join(out_dir, 'oof_metrics.csv'), index=False
        )

        # Compute final iterations based on CV
        final_iterations = compute_final_iterations(fold_metrics, config)
        cv_median = int(np.median(fold_metrics['best_iter'].values))
        print(f"\nCV median iterations: {cv_median}")
        print(f"Final training iterations: {final_iterations} (scaled by {config.get('final', {}).get('iterations_scale', 1.1)}x)")

        # Final training
        test_preds = train_catboost_final(
            X, y, X_test, config, sample_weights, categorical_cols, final_iterations
        )

        # Apply label shift correction if enabled
        label_shift_config = config.get('label_shift', {})
        if label_shift_config.get('enabled', False):
            print_section("Applying Label Shift Correction")

            # Compute training class prior
            n_classes = len(np.unique(y))
            pi_train = np.bincount(y, minlength=n_classes).astype(np.float64) / len(y)
            print(f"Training prior: {np.round(pi_train, 4)}")

            # Estimate test prior using EM
            pi_test = estimate_test_prior_em(
                test_preds,
                pi_train,
                max_iter=label_shift_config.get('max_iter', 200),
                tol=label_shift_config.get('tol', 1e-8)
            )
            print(f"Estimated test prior: {np.round(pi_test, 4)}")

            # Apply correction
            test_preds_corrected = apply_label_shift_correction(test_preds, pi_train, pi_test)

            # Save both versions
            final_preds = test_preds_corrected
            print("Label shift correction applied!")
        else:
            final_preds = test_preds

        # Create submission
        print_section("Creating Submission")

        submission = pd.DataFrame({
            ID_COL: test_df[ID_COL],
            TARGET: np.argmax(final_preds, axis=1) + 1  # 1-indexed
        })

        submission_path = os.path.join(out_dir, 'submission.csv')
        submission.to_csv(submission_path, index=False)
        print(f"[Saved] {submission_path}")

        # Prediction distribution
        dist = submission[TARGET].value_counts(normalize=True).sort_index()
        print("\nPredicted class distribution:")
        for cls, pct in dist.items():
            count = int((submission[TARGET] == cls).sum())
            print(f"  Class {cls}: {count:6d} ({pct*100:5.2f}%)")

        print(f"\n{'='*60}")
        print(f"Done! All outputs saved to: {out_dir}")
        print(f"{'='*60}")

    finally:
        log_file.close()


if __name__ == "__main__":
    main()
