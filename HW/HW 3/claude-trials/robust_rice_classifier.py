#!/usr/bin/env python3
"""
Robust Rice Type Classifier - Claude's Approach (Refactored)
============================================================

Refactored version with:
- Removed code duplication
- Better helper functions
- Cleaner structure
- Improved config integration

Key Philosophy: SIMPLICITY + STRONG REGULARIZATION > COMPLEX TRICKS
"""

import argparse
import json
import os
from datetime import datetime
from typing import List, Tuple, Optional, Dict, Any

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import lightgbm as lgb

from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.metrics import accuracy_score, log_loss, classification_report, confusion_matrix, roc_auc_score

# Constants
ID_COL = "Id"
TARGET = "Rice_Type"


# ============================================================================
# CONFIGURATION & I/O
# ============================================================================

def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from JSON file."""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = json.load(f)
    return config


def save_config(config: Dict[str, Any], out_dir: str):
    """Save configuration to output directory."""
    config_path = os.path.join(out_dir, 'config_used.json')
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2)
    print(f"Configuration saved to: {config_path}")


def make_output_dir() -> str:
    """Create timestamped output directory."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join("outputs", f"run_{timestamp}")
    os.makedirs(out_dir, exist_ok=True)
    return out_dir


class Tee:
    """Write to both file and stdout simultaneously."""
    def __init__(self, *files):
        self.files = files

    def write(self, obj):
        for f in self.files:
            f.write(obj)
            f.flush()

    def flush(self):
        for f in self.files:
            f.flush()


# ============================================================================
# HELPER FUNCTIONS (De-duplicated)
# ============================================================================

def generate_seeds(base_seed: int, n_seeds: int) -> List[int]:
    """Generate multiple diverse random seeds from a base seed.

    Uses prime number gaps to maximize seed diversity and independence.
    """
    # Prime gaps for maximum diversity: 0, 1009, 2003, 5003, 10007, 20011, 30011, 40009
    prime_offsets = [0, 1009, 2003, 5003, 10007, 20011, 30011, 40009, 50021, 60013]
    return [base_seed + prime_offsets[i] for i in range(min(n_seeds, len(prime_offsets)))]


def create_lgb_dataset(
    X: pd.DataFrame,
    y: np.ndarray,
    categorical_features: Optional[List[str]] = None,
    reference: Optional[lgb.Dataset] = None,
    weight: Optional[np.ndarray] = None
) -> lgb.Dataset:
    """Create LightGBM dataset with categorical features and optional sample weights."""
    return lgb.Dataset(
        X,
        label=y,
        categorical_feature=categorical_features,
        reference=reference,
        weight=weight,
        free_raw_data=False
    )


def clean_lgb_params(params: dict) -> dict:
    """Remove non-LightGBM parameters (keys starting with _)."""
    return {k: v for k, v in params.items() if not k.startswith('_')}


def get_lgb_params_with_seed(params: dict, seed: int) -> dict:
    """Return a copy of params with updated seed."""
    new_params = clean_lgb_params(params)
    new_params['seed'] = seed
    return new_params


def print_section_header(title: str, width: int = 60):
    """Print a formatted section header."""
    print(f"\n{'='*width}")
    print(f"{title}")
    print(f"{'='*width}\n")


# ============================================================================
# DOMAIN ADAPTATION & COVARIATE SHIFT
# ============================================================================

def apply_domain_adaptation(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    config: Dict[str, Any]
) -> pd.DataFrame:
    """
    Apply domain adaptation by matching train distribution to test distribution.

    Uses mean+std matching to align training data statistics with test data.
    This addresses covariate shift between train and test sets.

    Args:
        train_df: Training dataframe
        test_df: Test dataframe
        config: Configuration dict with 'domain_adaptation' settings

    Returns:
        Modified training dataframe with adapted features
    """
    da_config = config.get('domain_adaptation', {})
    if not da_config.get('enabled', False):
        return train_df

    method = da_config.get('method', 'mean_std')
    cols_to_adapt = da_config.get('cols', [])
    verbose = da_config.get('verbose', True)
    clip_quantiles = da_config.get('clip_quantiles', None)

    if not cols_to_adapt:
        return train_df

    if verbose:
        print("\n[Domain Adaptation] Matching train to test distribution:")

    adapted_df = train_df.copy()

    for col in cols_to_adapt:
        if col not in train_df.columns or col not in test_df.columns:
            continue

        if not pd.api.types.is_numeric_dtype(train_df[col]):
            continue

        train_vals = adapted_df[col].astype(np.float64)
        test_vals = test_df[col].astype(np.float64)

        train_mean = float(train_vals.mean())
        test_mean = float(test_vals.mean())

        if method == 'mean_std':
            train_std = float(train_vals.std())
            test_std = float(test_vals.std())

            if train_std < 1e-8 or test_std < 1e-8:
                # Fall back to mean shift only
                adapted_df[col] = (train_vals + (test_mean - train_mean)).astype(np.float32)
                if verbose:
                    print(f"  {col}: mean shift only ({test_mean - train_mean:+.2f})")
            else:
                # Z-score normalization then denormalize to test distribution
                z_scores = (train_vals - train_mean) / train_std
                adapted_df[col] = (z_scores * test_std + test_mean).astype(np.float32)
                if verbose:
                    print(f"  {col}: mean {train_mean:.2f}→{test_mean:.2f}, std {train_std:.2f}→{test_std:.2f}")
        else:
            # Mean shift only
            adapted_df[col] = (train_vals + (test_mean - train_mean)).astype(np.float32)
            if verbose:
                print(f"  {col}: mean shift {train_mean:.2f}→{test_mean:.2f} ({test_mean - train_mean:+.2f})")

        # Clip to test distribution quantiles if specified
        if clip_quantiles and len(clip_quantiles) == 2:
            q_low, q_high = clip_quantiles
            low_val = test_vals.quantile(q_low)
            high_val = test_vals.quantile(q_high)
            adapted_df[col] = adapted_df[col].clip(low_val, high_val).astype(np.float32)

    return adapted_df


def compute_covariate_shift_weights(
    X_train: np.ndarray,
    X_test: np.ndarray,
    config: Dict[str, Any]
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Compute importance weights to handle covariate shift using adversarial validation.

    Trains a binary classifier to distinguish train from test samples.
    The predicted probability p(test|x) is used to compute importance weights:
        w(x) = p(test|x) / p(train|x) = p / (1-p)

    Args:
        X_train: Training features (numpy array)
        X_test: Test features (numpy array)
        config: Configuration dict with 'covariate_shift' settings

    Returns:
        weights: Importance weights for training samples (normalized and clipped)
        stats: Dictionary with statistics about the weights and adversarial AUC
    """
    cs_config = config.get('covariate_shift', {})
    if not cs_config.get('enabled', False):
        return np.ones(len(X_train), dtype=np.float32), {}

    print("\n[Covariate Shift] Computing importance weights via adversarial validation...")

    # Create binary labels: 0=train, 1=test
    y_domain = np.concatenate([
        np.zeros(len(X_train), dtype=np.int32),
        np.ones(len(X_test), dtype=np.int32)
    ])
    X_combined = np.vstack([X_train, X_test]).astype(np.float32)

    # Split for validation
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=777)
    train_idx, valid_idx = next(splitter.split(X_combined, y_domain))

    # Create LightGBM datasets
    feature_names = [f"f{i}" for i in range(X_train.shape[1])]
    dtrain = lgb.Dataset(X_combined[train_idx], label=y_domain[train_idx],
                        feature_name=feature_names, free_raw_data=False)
    dvalid = lgb.Dataset(X_combined[valid_idx], label=y_domain[valid_idx],
                        feature_name=feature_names, free_raw_data=False)

    # LightGBM parameters for adversarial validation
    params = cs_config.get('lgb_params', {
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
        'num_threads': -1,
        'force_row_wise': True
    })

    # Train adversarial model
    evals_result = {}
    model = lgb.train(
        params,
        dtrain,
        num_boost_round=cs_config.get('num_boost_round', 2500),
        valid_sets=[dtrain, dvalid],
        valid_names=['train', 'valid'],
        callbacks=[
            lgb.early_stopping(cs_config.get('early_stopping_rounds', 150), verbose=False),
            lgb.log_evaluation(500),
            lgb.record_evaluation(evals_result)
        ]
    )

    best_iter = model.best_iteration if model.best_iteration else cs_config.get('num_boost_round', 2500)

    # Evaluate adversarial AUC
    p_valid = model.predict(X_combined[valid_idx], num_iteration=best_iter)
    auc = float(roc_auc_score(y_domain[valid_idx], p_valid))
    print(f"[Covariate Shift] Adversarial AUC: {auc:.4f} (best_iter={best_iter})")
    print(f"  AUC > 0.5 indicates distribution shift (higher = more shift)")

    # Compute importance weights for train samples
    p_train = model.predict(X_train, num_iteration=best_iter)
    eps = 1e-6
    p_train = np.clip(p_train, eps, 1 - eps)

    # w(x) = p(test|x) / p(train|x) = p / (1-p)
    weights = (p_train / (1 - p_train)).astype(np.float32)

    # Normalize to mean=1
    weights = weights / float(np.mean(weights))

    # Clip to avoid extreme weights
    clip_min = cs_config.get('clip_min', 0.3)
    clip_max = cs_config.get('clip_max', 3.0)
    weights = np.clip(weights, clip_min, clip_max)

    stats = {
        'adv_auc': auc,
        'best_iter': best_iter,
        'w_mean': float(np.mean(weights)),
        'w_std': float(np.std(weights)),
        'w_min': float(np.min(weights)),
        'w_max': float(np.max(weights)),
        'w_median': float(np.median(weights))
    }

    print(f"[Covariate Shift] Weights: mean={stats['w_mean']:.3f}, std={stats['w_std']:.3f}, "
          f"min={stats['w_min']:.3f}, max={stats['w_max']:.3f}")

    return weights, stats


# ============================================================================
# FEATURE ENGINEERING
# ============================================================================

def create_features(df: pd.DataFrame, config: Dict[str, Any]) -> pd.DataFrame:
    """
    Feature engineering - simple and interpretable.

    Philosophy: Create features that make sense for rice cultivation:
    - Water access (hydrology distances)
    - Terrain characteristics (slope, aspect, hillshade)
    - Location (elevation, wilderness, soil)
    """
    df = df.copy()
    feature_config = config.get('features', {})

    # 1. Convert one-hot encodings to indices (reduce from 44 cols to 2)
    wilderness_cols = [c for c in df.columns if c.startswith("Wilderness_Area")]
    soil_cols = [c for c in df.columns if c.startswith("Soil_Type")]

    if wilderness_cols:
        df["Wilderness_Index"] = np.argmax(df[wilderness_cols].values, axis=1).astype(np.int16)
        df = df.drop(columns=wilderness_cols)

    if soil_cols:
        df["Soil_Index"] = np.argmax(df[soil_cols].values, axis=1).astype(np.int16)
        df = df.drop(columns=soil_cols)

    # 2. 3D distance to water (Pythagorean theorem)
    if feature_config.get('create_3d_hydrology_distance', True):
        if "Horizontal_Distance_To_Hydrology" in df.columns and "Vertical_Distance_To_Hydrology" in df.columns:
            df["Distance_To_Hydrology_3D"] = np.sqrt(
                df["Horizontal_Distance_To_Hydrology"].astype(np.float32) ** 2 +
                df["Vertical_Distance_To_Hydrology"].astype(np.float32) ** 2
            ).astype(np.float32)

    # 3. Hillshade features (sun exposure affects rice growth)
    if feature_config.get('create_hillshade_features', True):
        hillshade_cols = ["Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm"]
        if all(c in df.columns for c in hillshade_cols):
            df["Hillshade_Mean"] = df[hillshade_cols].mean(axis=1).astype(np.float32)
            df["Hillshade_Range"] = (df[hillshade_cols].max(axis=1) - df[hillshade_cols].min(axis=1)).astype(np.float32)

    # 4. Aspect as circular feature (0° and 360° are the same direction)
    if feature_config.get('create_aspect_circular', True):
        if "Aspect" in df.columns:
            rad = np.deg2rad(df["Aspect"].astype(np.float32))
            df["Aspect_Sin"] = np.sin(rad).astype(np.float32)
            df["Aspect_Cos"] = np.cos(rad).astype(np.float32)

    # 5. Log transform for heavy-tailed distance features
    if feature_config.get('create_log_distances', True):
        distance_cols = [
            "Horizontal_Distance_To_Roadways",
            "Horizontal_Distance_To_Fire_Points",
            "Horizontal_Distance_To_Hydrology"
        ]
        for col in distance_cols:
            if col in df.columns:
                df[f"{col}_Log1p"] = np.log1p(df[col].clip(lower=0).astype(np.float32)).astype(np.float32)

    # 6. Elevation zones (binning for robustness)
    if feature_config.get('create_elevation_zones', True):
        if "Elevation" in df.columns:
            df["Elevation_Zone"] = pd.cut(
                df["Elevation"],
                bins=feature_config.get('elevation_bins', 5),
                labels=False,
                duplicates='drop'
            ).fillna(0).astype(np.int16)  # Use 0 instead of -1 for LightGBM categorical

    # 7. Slope steepness categories
    if feature_config.get('create_slope_categories', True):
        if "Slope" in df.columns:
            slope_bins = feature_config.get('slope_bins', [0, 5, 15, 25, 100])
            df["Slope_Category"] = pd.cut(
                df["Slope"],
                bins=slope_bins,
                labels=False,
                duplicates='drop'
            ).fillna(0).astype(np.int16)  # Use 0 instead of -1 for LightGBM categorical

    # Ensure all numeric columns are float32 (memory efficient)
    for col in df.select_dtypes(include=[float]).columns:
        df[col] = df[col].astype(np.float32)

    return df


def get_feature_columns(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """Get feature columns and categorical columns."""
    exclude = {ID_COL, TARGET}
    feature_cols = [c for c in df.columns if c not in exclude]

    # Categorical features for LightGBM
    categorical_cols = [
        c for c in feature_cols
        if c in ["Wilderness_Index", "Soil_Index", "Elevation_Zone", "Slope_Category"]
    ]

    return feature_cols, categorical_cols


# ============================================================================
# PLOTTING & DIAGNOSTICS
# ============================================================================

def plot_learning_curves(histories: List[dict], out_dir: str, config: Dict[str, Any]):
    """Plot training and validation learning curves."""
    plots_config = config.get('plots', {})
    dpi = plots_config.get('dpi', 150)

    fig, ax = plt.subplots(figsize=(10, 6))

    for i, hist in enumerate(histories):
        train_loss = hist['train']['multi_logloss']
        valid_loss = hist['valid']['multi_logloss']
        ax.plot(train_loss, alpha=0.3, color='blue', linewidth=0.5)
        ax.plot(valid_loss, alpha=0.3, color='red', linewidth=0.5)

    ax.set_xlabel('Iteration')
    ax.set_ylabel('Log Loss')
    ax.set_title('Learning Curves (All Folds)')
    ax.legend(['Train', 'Valid'])
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'learning_curves.png'), dpi=dpi, bbox_inches='tight')
    plt.close()


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, out_dir: str, config: Dict[str, Any]):
    """Plot confusion matrix."""
    plots_config = config.get('plots', {})
    dpi = plots_config.get('dpi', 150)

    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True)
    plt.title('Confusion Matrix (Out-of-Fold Predictions)')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'confusion_matrix.png'), dpi=dpi, bbox_inches='tight')
    plt.close()


def plot_feature_importance(importance_df: pd.DataFrame, out_dir: str, config: Dict[str, Any]):
    """Plot feature importance."""
    plots_config = config.get('plots', {})
    top_n = plots_config.get('feature_importance_top_n', 25)
    dpi = plots_config.get('dpi', 150)

    top_features = importance_df.head(top_n)

    plt.figure(figsize=(10, max(6, top_n * 0.3)))
    plt.barh(range(len(top_features)), top_features['importance'].values)
    plt.yticks(range(len(top_features)), top_features['feature'].values)
    plt.xlabel('Importance (Gain)')
    plt.title(f'Top {top_n} Feature Importance')
    plt.gca().invert_yaxis()
    plt.grid(True, alpha=0.3, axis='x')

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'feature_importance.png'), dpi=dpi, bbox_inches='tight')
    plt.close()


# ============================================================================
# MODEL TRAINING
# ============================================================================

def train_lgb_cv(
    X: pd.DataFrame,
    y: np.ndarray,
    params: dict,
    config: Dict[str, Any],
    categorical_features: Optional[List[str]] = None,
    sample_weights: Optional[np.ndarray] = None,
    out_dir: Optional[str] = None
) -> Tuple[np.ndarray, List[dict], pd.DataFrame]:
    """
    Train LightGBM with robust cross-validation.

    Args:
        sample_weights: Optional importance weights for training samples (from covariate shift)

    Returns:
        oof_predictions: Out-of-fold predictions
        histories: Training histories for plotting
        importance_df: Feature importance
    """
    # Clean params (remove keys starting with _)
    params = clean_lgb_params(params)

    cv_config = config['cv']
    n_folds = cv_config['n_folds']
    n_seeds = cv_config['n_seeds']
    random_state = config.get('random_state', 42)

    num_classes = len(np.unique(y))
    oof_preds = np.zeros((len(X), num_classes), dtype=np.float32)
    histories = []
    feature_importance = np.zeros(X.shape[1], dtype=np.float64)

    seeds = generate_seeds(random_state, n_seeds)
    total_folds = n_folds * n_seeds

    print_section_header(f"Starting {n_seeds}-seed {n_folds}-fold Cross-Validation\nTotal: {total_folds} folds")

    fold_metrics = []

    for seed_idx, seed in enumerate(seeds):
        print(f"\n--- Seed {seed_idx + 1}/{n_seeds} (seed={seed}) ---")

        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

        for fold_idx, (train_idx, valid_idx) in enumerate(skf.split(X, y)):
            X_train, X_valid = X.iloc[train_idx], X.iloc[valid_idx]
            y_train, y_valid = y[train_idx], y[valid_idx]

            # Get weights for this fold if provided
            w_train = sample_weights[train_idx] if sample_weights is not None else None

            # Create LightGBM datasets
            train_data = create_lgb_dataset(X_train, y_train, categorical_features, weight=w_train)
            valid_data = create_lgb_dataset(X_valid, y_valid, categorical_features, reference=train_data)

            # Train
            evals_result = {}
            model = lgb.train(
                params,
                train_data,
                num_boost_round=params.get('num_boost_round', 5000),
                valid_sets=[train_data, valid_data],
                valid_names=['train', 'valid'],
                callbacks=[
                    lgb.early_stopping(
                        stopping_rounds=params.get('early_stopping_rounds', 200),
                        verbose=False
                    ),
                    lgb.log_evaluation(period=0),  # Silent
                    lgb.record_evaluation(evals_result)
                ]
            )

            # Predict on validation set
            valid_preds = model.predict(X_valid, num_iteration=model.best_iteration)
            oof_preds[valid_idx] += valid_preds / n_seeds  # Average across seeds

            # Metrics
            valid_acc = accuracy_score(y_valid, np.argmax(valid_preds, axis=1))
            valid_loss = log_loss(y_valid, valid_preds)

            train_loss_final = evals_result['train']['multi_logloss'][-1]
            valid_loss_final = evals_result['valid']['multi_logloss'][-1]
            overfitting_gap = valid_loss_final - train_loss_final

            fold_metrics.append({
                'seed': seed,
                'fold': fold_idx + 1,
                'best_iteration': model.best_iteration,
                'valid_acc': valid_acc,
                'valid_loss': valid_loss,
                'train_loss': train_loss_final,
                'overfit_gap': overfitting_gap
            })

            print(f"  Fold {fold_idx + 1}/{n_folds}: "
                  f"iter={model.best_iteration:4d} | "
                  f"acc={valid_acc:.4f} | "
                  f"loss={valid_loss:.4f} | "
                  f"gap={overfitting_gap:+.4f}")

            # Accumulate feature importance
            feature_importance += model.feature_importance(importance_type='gain')

            # Store history
            histories.append(evals_result)

    # Average feature importance
    feature_importance /= total_folds
    importance_df = pd.DataFrame({
        'feature': X.columns,
        'importance': feature_importance
    }).sort_values('importance', ascending=False)

    # Save fold metrics
    if out_dir:
        fold_metrics_df = pd.DataFrame(fold_metrics)
        fold_metrics_df.to_csv(os.path.join(out_dir, 'cv_fold_metrics.csv'), index=False)

    return oof_preds, histories, importance_df


def train_final_models(
    X: pd.DataFrame,
    y: np.ndarray,
    X_test: pd.DataFrame,
    params: dict,
    config: Dict[str, Any],
    num_iterations: int,
    categorical_features: Optional[List[str]] = None
) -> np.ndarray:
    """Train final models on full training data with multiple seeds."""
    final_config = config['final']
    n_seeds = final_config['n_seeds']
    random_state = config.get('random_state', 42)

    num_classes = len(np.unique(y))
    test_preds = np.zeros((len(X_test), num_classes), dtype=np.float32)

    seeds = generate_seeds(random_state, n_seeds)

    print_section_header(f"Training Final Models on Full Data\nSeeds: {n_seeds} | Iterations: {num_iterations}")

    for seed_idx, seed in enumerate(seeds):
        print(f"Training final model {seed_idx + 1}/{n_seeds} (seed={seed})...")

        # Create dataset
        train_data = create_lgb_dataset(X, y, categorical_features)

        # Update params with seed
        final_params = get_lgb_params_with_seed(params, seed)

        # Train
        model = lgb.train(
            final_params,
            train_data,
            num_boost_round=num_iterations,
            valid_sets=[train_data],
            valid_names=['train'],
            callbacks=[lgb.log_evaluation(period=0)]
        )

        # Predict on test
        preds = model.predict(X_test, num_iteration=num_iterations)
        test_preds += preds / n_seeds

        print(f"  Completed: {seed_idx + 1}/{n_seeds}")

    return test_preds


# ============================================================================
# MAIN PIPELINE
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Robust Rice Type Classifier")
    parser.add_argument("--config", default="config.json", help="Configuration file path")
    args = parser.parse_args()

    # Create output directory first
    out_dir = make_output_dir()

    # Set up logging to file and console
    log_file = open(os.path.join(out_dir, 'run_log.txt'), 'w', encoding='utf-8')
    import sys
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    sys.stdout = Tee(sys.stdout, log_file)
    sys.stderr = Tee(sys.stderr, log_file)

    try:
        # Load configuration
        print_section_header("ROBUST RICE TYPE CLASSIFIER")

        config = load_config(args.config)
        print(f"Loaded configuration from: {args.config}")

        # Extract settings
        paths = config['paths']
        lgb_params = config['lgb_params'].copy()
        plots_config = config.get('plots', {})

        print(f"Output directory: {out_dir}")
        print(f"Log file: {os.path.join(out_dir, 'run_log.txt')}")

        # Save configuration used
        save_config(config, out_dir)

        # Load data
        print("\nLoading data...")
        train_df = pd.read_csv(paths['train'])
        test_df = pd.read_csv(paths['test'])
        sample_sub = pd.read_csv(paths['sample_submission'])

        print(f"Train shape: {train_df.shape}")
        print(f"Test shape: {test_df.shape}")
        print(f"Classes: {sorted(train_df[TARGET].unique())}")

        # Feature engineering
        print("\nCreating features...")
        train_fe = create_features(train_df, config)
        test_fe = create_features(test_df, config)

        # Apply domain adaptation (match train to test distribution)
        train_fe = apply_domain_adaptation(train_fe, test_fe, config)

        feature_cols, categorical_cols = get_feature_columns(train_fe)
        print(f"Features: {len(feature_cols)} ({len(categorical_cols)} categorical)")

        # Save feature list
        pd.DataFrame({'feature': feature_cols}).to_csv(
            os.path.join(out_dir, 'feature_list.csv'), index=False
        )

        X = train_fe[feature_cols]
        y = train_fe[TARGET].values - 1  # Convert to 0-indexed
        X_test = test_fe[feature_cols]

        # Compute covariate shift weights
        sample_weights, cs_stats = compute_covariate_shift_weights(
            X.values, X_test.values, config
        )

        # Save covariate shift stats
        if cs_stats:
            pd.DataFrame([cs_stats]).to_csv(
                os.path.join(out_dir, 'covariate_shift_stats.csv'), index=False
            )

        # Update LightGBM parameters
        lgb_params['seed'] = config.get('random_state', 42)

        print("\nLightGBM Parameters:")
        for k, v in lgb_params.items():
            if k not in ['num_boost_round', 'early_stopping_rounds']:
                print(f"  {k}: {v}")

        # Cross-validation
        oof_preds, histories, importance_df = train_lgb_cv(
            X, y, lgb_params,
            config=config,
            categorical_features=categorical_cols,
            sample_weights=sample_weights,
            out_dir=out_dir
        )

        # OOF Metrics
        oof_labels = np.argmax(oof_preds, axis=1)
        oof_acc = accuracy_score(y, oof_labels)
        oof_loss = log_loss(y, oof_preds)

        print_section_header(f"OUT-OF-FOLD RESULTS\nAccuracy: {oof_acc:.4f}\nLog Loss: {oof_loss:.6f}")

        # Save OOF metrics
        oof_metrics = pd.DataFrame([{
            'oof_accuracy': oof_acc,
            'oof_logloss': oof_loss
        }])
        oof_metrics.to_csv(os.path.join(out_dir, 'oof_metrics.csv'), index=False)

        # Save OOF predictions
        oof_df = pd.DataFrame(oof_preds, columns=[f'class_{i+1}' for i in range(7)])
        oof_df['true_label'] = y + 1  # Convert back to 1-indexed
        oof_df['predicted_label'] = oof_labels + 1
        oof_df.to_csv(os.path.join(out_dir, 'oof_predictions.csv'), index=False)

        # Classification report
        report = classification_report(y, oof_labels, digits=4)
        print("Classification Report:")
        print(report)
        with open(os.path.join(out_dir, 'classification_report.txt'), 'w') as f:
            f.write(report)

        # Plots
        print("\nGenerating diagnostic plots...")
        if plots_config.get('save_learning_curves', True):
            plot_learning_curves(histories, out_dir, config)
        if plots_config.get('save_confusion_matrix', True):
            plot_confusion_matrix(y, oof_labels, out_dir, config)
        if plots_config.get('save_feature_importance', True):
            plot_feature_importance(importance_df, out_dir, config)

        # Save feature importance
        importance_df.to_csv(os.path.join(out_dir, 'feature_importance.csv'), index=False)
        print(f"\nTop 10 Features:")
        for idx, row in importance_df.head(10).iterrows():
            print(f"  {row['feature']:40s}: {row['importance']:10.1f}")

        # Determine final training iterations (median of best iterations)
        final_config = config['final']
        fold_metrics = pd.read_csv(os.path.join(out_dir, 'cv_fold_metrics.csv'))
        median_iter = int(fold_metrics['best_iteration'].median())
        final_iters = int(median_iter * final_config['iterations_scale'])
        final_iters = min(final_iters, final_config['iterations_max'])
        final_iters = max(final_iters, final_config['iterations_min'])

        print(f"\nFinal training iterations: {final_iters} (median CV: {median_iter})")

        # Save final training info
        final_info = pd.DataFrame([{
            'median_cv_iterations': median_iter,
            'final_iterations': final_iters,
            'scale': final_config['iterations_scale']
        }])
        final_info.to_csv(os.path.join(out_dir, 'final_training_info.csv'), index=False)

        # Train final models
        test_preds = train_final_models(
            X, y, X_test,
            params=lgb_params,
            config=config,
            num_iterations=final_iters,
            categorical_features=categorical_cols
        )

        # Save test predictions (probabilities)
        test_probs_df = pd.DataFrame(test_preds, columns=[f'class_{i+1}' for i in range(7)])
        test_probs_df['Id'] = test_df[ID_COL].values
        test_probs_df.to_csv(os.path.join(out_dir, 'test_predictions_proba.csv'), index=False)

        # Create submission
        submission = sample_sub.copy()
        submission[TARGET] = np.argmax(test_preds, axis=1) + 1  # Convert back to 1-indexed

        sub_path = os.path.join(out_dir, 'submission.csv')
        submission.to_csv(sub_path, index=False)

        print_section_header(f"Submission saved: {sub_path}")

        # Prediction distribution
        pred_dist = submission[TARGET].value_counts().sort_index()
        print("Predicted class distribution:")
        for class_id, count in pred_dist.items():
            pct = 100 * count / len(submission)
            print(f"  Class {class_id}: {count:6d} ({pct:5.2f}%)")

        # Save prediction distribution
        pred_dist_df = pd.DataFrame({
            'class': pred_dist.index,
            'count': pred_dist.values,
            'percentage': (pred_dist.values / len(submission) * 100).round(2)
        })
        pred_dist_df.to_csv(os.path.join(out_dir, 'prediction_distribution.csv'), index=False)

        # Create summary report
        summary = {
            'run_timestamp': os.path.basename(out_dir).replace('run_', ''),
            'train_samples': len(train_df),
            'test_samples': len(test_df),
            'n_features': len(feature_cols),
            'n_categorical': len(categorical_cols),
            'cv_folds': config['cv']['n_folds'],
            'cv_seeds': config['cv']['n_seeds'],
            'final_seeds': config['final']['n_seeds'],
            'oof_accuracy': oof_acc,
            'oof_logloss': oof_loss,
            'median_cv_iterations': median_iter,
            'final_iterations': final_iters
        }

        with open(os.path.join(out_dir, 'run_summary.txt'), 'w') as f:
            f.write("="*60 + "\n")
            f.write("RUN SUMMARY\n")
            f.write("="*60 + "\n\n")
            for key, value in summary.items():
                f.write(f"{key:25s}: {value}\n")
            f.write("\n" + "="*60 + "\n")

        print(f"\nAll outputs saved to: {out_dir}")
        print("  - run_log.txt (console output)")
        print("  - config_used.json (configuration)")
        print("  - oof_metrics.csv (CV metrics)")
        print("  - oof_predictions.csv (OOF predictions)")
        print("  - cv_fold_metrics.csv (per-fold stats)")
        print("  - feature_importance.csv (feature rankings)")
        print("  - feature_list.csv (all features)")
        print("  - classification_report.txt (detailed metrics)")
        print("  - learning_curves.png (overfitting check)")
        print("  - confusion_matrix.png (error analysis)")
        print("  - feature_importance.png (top features)")
        print("  - test_predictions_proba.csv (test probabilities)")
        print("  - prediction_distribution.csv (class distribution)")
        print("  - submission.csv (final submission)")
        print("  - run_summary.txt (overall summary)")
        print("\nDone!")

    finally:
        # Restore original stdout/stderr and close log file
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        log_file.close()


if __name__ == "__main__":
    main()
