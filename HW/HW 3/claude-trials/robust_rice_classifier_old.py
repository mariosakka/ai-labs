#!/usr/bin/env python3
"""
Robust Rice Type Classifier - Claude's Approach
================================================

Strategy for preventing overfitting and achieving high generalization:

1. CONSERVATIVE REGULARIZATION
   - Strong L2 regularization
   - Small learning rate
   - Limited tree depth and leaves
   - High min_child_samples
   - Feature/data subsampling

2. ROBUST FEATURES
   - Convert one-hot to indices (reduce dimensionality)
   - Create meaningful engineered features
   - NO data corruption/noise (keeps signal clean)
   - Simple, interpretable transformations

3. RELIABLE CROSS-VALIDATION
   - Stratified K-Fold (preserves class distribution)
   - Multiple random seeds for stability
   - Early stopping on validation set

4. ENSEMBLE FOR STABILITY
   - Multiple seeds in CV
   - Multiple seeds in final training
   - Average predictions for smoothness

5. DIAGNOSTIC MONITORING
   - Track train/valid gap to detect overfitting
   - Plot learning curves
   - Monitor class-wise performance
   - Check for distribution shifts

Key Philosophy: SIMPLICITY + STRONG REGULARIZATION > COMPLEX TRICKS
"""

import argparse
import json
import os
import shutil
from datetime import datetime
from typing import List, Tuple, Optional, Dict, Any

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import lightgbm as lgb

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, log_loss, classification_report, confusion_matrix

# Constants
ID_COL = "Id"
TARGET = "Rice_Type"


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
                bins=5,
                labels=False,
                duplicates='drop'
            ).fillna(-1).astype(np.int16)

    # 7. Slope steepness categories
    if feature_config.get('create_slope_categories', True):
        if "Slope" in df.columns:
            df["Slope_Category"] = pd.cut(
                df["Slope"],
                bins=[0, 5, 15, 25, 100],
                labels=False,
                duplicates='drop'
            ).fillna(-1).astype(np.int16)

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


def plot_learning_curves(
    histories: List[dict],
    out_dir: str,
    metric: str = "multi_logloss"
):
    """Plot learning curves to diagnose overfitting."""
    if not histories:
        return

    plt.figure(figsize=(12, 7))

    train_losses = []
    valid_losses = []

    for hist in histories:
        if "train" in hist and "valid" in hist:
            train_loss = hist["train"].get(metric, [])
            valid_loss = hist["valid"].get(metric, [])
            if train_loss and valid_loss:
                train_losses.append(train_loss)
                valid_losses.append(valid_loss)
                # Plot individual curves (faint)
                plt.plot(train_loss, color='blue', alpha=0.1, linewidth=1)
                plt.plot(valid_loss, color='orange', alpha=0.1, linewidth=1)

    # Plot mean curves (bold)
    if train_losses and valid_losses:
        max_len = max(len(t) for t in train_losses + valid_losses)

        # Pad and average
        train_matrix = np.full((len(train_losses), max_len), np.nan)
        valid_matrix = np.full((len(valid_losses), max_len), np.nan)

        for i, t in enumerate(train_losses):
            train_matrix[i, :len(t)] = t
        for i, v in enumerate(valid_losses):
            valid_matrix[i, :len(v)] = v

        train_mean = np.nanmean(train_matrix, axis=0)
        valid_mean = np.nanmean(valid_matrix, axis=0)

        plt.plot(train_mean, color='blue', linewidth=2.5, label='Train (mean)')
        plt.plot(valid_mean, color='orange', linewidth=2.5, label='Valid (mean)')

    plt.xlabel('Iteration')
    plt.ylabel(metric)
    plt.title('Learning Curves - Monitoring Overfitting')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'learning_curves.png'), dpi=150)
    plt.close()


def plot_confusion_matrix(y_true, y_pred, out_dir: str):
    """Plot confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype('float') / cm.sum(axis=1, keepdims=True)

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_norm, annot=True, fmt='.3f', cmap='Blues',
                xticklabels=range(1, 8), yticklabels=range(1, 8))
    plt.title('Confusion Matrix (Normalized)')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'confusion_matrix.png'), dpi=150)
    plt.close()


def plot_feature_importance(importance_df: pd.DataFrame, out_dir: str, top_n: int = 25):
    """Plot feature importance."""
    top_features = importance_df.head(top_n).iloc[::-1]  # Reverse for better visualization

    plt.figure(figsize=(10, max(6, top_n * 0.3)))
    plt.barh(range(len(top_features)), top_features['importance'])
    plt.yticks(range(len(top_features)), top_features['feature'])
    plt.xlabel('Importance (Gain)')
    plt.title(f'Top {top_n} Feature Importance')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'feature_importance.png'), dpi=150)
    plt.close()


def train_lgb_cv(
    X: pd.DataFrame,
    y: np.ndarray,
    params: dict,
    n_folds: int = 5,
    n_seeds: int = 3,
    categorical_features: Optional[List[str]] = None,
    out_dir: Optional[str] = None,
    random_state: int = 42
) -> Tuple[np.ndarray, List[dict], pd.DataFrame]:
    """
    Train LightGBM with robust cross-validation.

    Returns:
        oof_predictions: Out-of-fold predictions
        histories: Training histories for plotting
        importance_df: Feature importance
    """
    num_classes = len(np.unique(y))
    oof_preds = np.zeros((len(X), num_classes), dtype=np.float32)
    histories = []
    feature_importance = np.zeros(X.shape[1], dtype=np.float64)

    seeds = [random_state + i * 100 for i in range(n_seeds)]
    total_folds = n_folds * n_seeds

    print(f"\n{'='*60}")
    print(f"Starting {n_seeds}-seed {n_folds}-fold Cross-Validation")
    print(f"Total: {total_folds} folds")
    print(f"{'='*60}\n")

    fold_metrics = []

    for seed_idx, seed in enumerate(seeds):
        print(f"\n--- Seed {seed_idx + 1}/{n_seeds} (seed={seed}) ---")

        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

        for fold_idx, (train_idx, valid_idx) in enumerate(skf.split(X, y)):
            X_train, X_valid = X.iloc[train_idx], X.iloc[valid_idx]
            y_train, y_valid = y[train_idx], y[valid_idx]

            # Create LightGBM datasets
            train_data = lgb.Dataset(
                X_train,
                label=y_train,
                categorical_feature=categorical_features,
                free_raw_data=False
            )
            valid_data = lgb.Dataset(
                X_valid,
                label=y_valid,
                categorical_feature=categorical_features,
                reference=train_data,
                free_raw_data=False
            )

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
    n_seeds: int,
    num_iterations: int,
    categorical_features: Optional[List[str]] = None,
    out_dir: Optional[str] = None,
    random_state: int = 42
) -> np.ndarray:
    """Train final models on full training data with multiple seeds."""
    num_classes = len(np.unique(y))
    test_preds = np.zeros((len(X_test), num_classes), dtype=np.float32)

    seeds = [random_state + i * 100 for i in range(n_seeds)]

    print(f"\n{'='*60}")
    print(f"Training Final Models on Full Data")
    print(f"Seeds: {n_seeds} | Iterations: {num_iterations}")
    print(f"{'='*60}\n")

    for seed_idx, seed in enumerate(seeds):
        print(f"Training final model {seed_idx + 1}/{n_seeds} (seed={seed})...")

        # Create dataset
        train_data = lgb.Dataset(
            X,
            label=y,
            categorical_feature=categorical_features,
            free_raw_data=False
        )

        # Update params with seed
        final_params = params.copy()
        final_params['seed'] = seed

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
        print("="*60)
        print("ROBUST RICE TYPE CLASSIFIER")
        print("="*60)

        config = load_config(args.config)
        print(f"\nLoaded configuration from: {args.config}")

        # Extract settings
        paths = config['paths']
        cv_config = config['cv']
        final_config = config['final']
        lgb_params = config['lgb_params'].copy()
        plots_config = config.get('plots', {})
        random_state = config.get('random_state', 42)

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

        feature_cols, categorical_cols = get_feature_columns(train_fe)
        print(f"Features: {len(feature_cols)} ({len(categorical_cols)} categorical)")

        # Save feature list
        pd.DataFrame({'feature': feature_cols}).to_csv(
            os.path.join(out_dir, 'feature_list.csv'), index=False
        )

        X = train_fe[feature_cols]
        y = train_fe[TARGET].values - 1  # Convert to 0-indexed
        X_test = test_fe[feature_cols]

        # Update LightGBM parameters
        lgb_params['seed'] = random_state

        print("\nLightGBM Parameters:")
        for k, v in lgb_params.items():
            if k not in ['num_boost_round', 'early_stopping_rounds']:
                print(f"  {k}: {v}")

        # Cross-validation
        oof_preds, histories, importance_df = train_lgb_cv(
            X, y, lgb_params,
            n_folds=cv_config['n_folds'],
            n_seeds=cv_config['n_seeds'],
            categorical_features=categorical_cols,
            out_dir=out_dir,
            random_state=random_state
        )

        # OOF Metrics
        oof_labels = np.argmax(oof_preds, axis=1)
        oof_acc = accuracy_score(y, oof_labels)
        oof_loss = log_loss(y, oof_preds)

        print(f"\n{'='*60}")
        print(f"OUT-OF-FOLD RESULTS")
        print(f"{'='*60}")
        print(f"Accuracy: {oof_acc:.4f}")
        print(f"Log Loss: {oof_loss:.6f}")
        print(f"{'='*60}\n")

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
            plot_learning_curves(histories, out_dir)
        if plots_config.get('save_confusion_matrix', True):
            plot_confusion_matrix(y, oof_labels, out_dir)
        if plots_config.get('save_feature_importance', True):
            plot_feature_importance(importance_df, out_dir,
                                  top_n=plots_config.get('feature_importance_top_n', 25))

        # Save feature importance
        importance_df.to_csv(os.path.join(out_dir, 'feature_importance.csv'), index=False)
        print(f"\nTop 10 Features:")
        for idx, row in importance_df.head(10).iterrows():
            print(f"  {row['feature']:40s}: {row['importance']:10.1f}")

        # Determine final training iterations (median of best iterations)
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
            n_seeds=final_config['n_seeds'],
            num_iterations=final_iters,
            categorical_features=categorical_cols,
            out_dir=out_dir,
            random_state=random_state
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

        print(f"\n{'='*60}")
        print(f"Submission saved: {sub_path}")
        print(f"{'='*60}")

        # Prediction distribution
        pred_dist = submission[TARGET].value_counts().sort_index()
        print("\nPredicted class distribution:")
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
            'cv_folds': cv_config['n_folds'],
            'cv_seeds': cv_config['n_seeds'],
            'final_seeds': final_config['n_seeds'],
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
