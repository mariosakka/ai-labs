# Robust Rice Type Classifier

A simple, highly-regularized approach to rice type classification that prioritizes **generalization over complexity**.

## Quick Start

```bash
# Run the classifier
conda run -n ai_labs_env python robust_rice_classifier.py --config config.json

# All outputs saved to: outputs/run_YYYYMMDD_HHMMSS/
```

## What Makes This Different?

**Philosophy**: With only 15K training samples vs 566K test samples, **strong regularization beats complex tricks**.

### Core Differences from GPT/Gemini Trials:

1. **8x Smaller Trees**: 31 leaves instead of 255
2. **Stronger Regularization**: L2=5.0 + L1=0.5 (vs L2=3.0)
3. **No Domain Adaptation**: Trust regularization instead
4. **No Data Corruption**: Keep signal clean
5. **Simple Pipeline**: Easy to understand and debug

## Files Overview

| File | Purpose |
|------|---------|
| `robust_rice_classifier.py` | Main implementation |
| `config.json` | All hyperparameters (edit this!) |
| `APPROACH.md` | Detailed methodology explanation |
| `DIFFERENCES.md` | Comparison vs GPT/Gemini trials |
| `QUICK_COMPARISON.txt` | Visual comparison summary |
| `README.md` | This file |

## Configuration

Edit `config.json` to adjust:

```json
{
  "cv": {
    "n_folds": 5,      // Cross-validation folds
    "n_seeds": 3       // Seeds for CV (more = more stable)
  },
  "final": {
    "n_seeds": 5       // Seeds for final training
  },
  "lgb_params": {
    "learning_rate": 0.02,    // Lower = slower but safer
    "num_leaves": 31,         // Smaller = less overfitting
    "lambda_l2": 5.0          // Higher = more regularization
  }
}
```

## Outputs (Auto-saved to timestamped folder)

Every run creates: `outputs/run_YYYYMMDD_HHMMSS/`

### Core Outputs
- `submission.csv` - Final predictions for Kaggle
- `oof_metrics.csv` - Cross-validation performance
- `run_log.txt` - Complete console output

### Diagnostic Files
- `learning_curves.png` - Check for overfitting
- `confusion_matrix.png` - Error pattern analysis
- `feature_importance.png` - Top features visualization
- `classification_report.txt` - Per-class metrics

### Detailed Data
- `oof_predictions.csv` - Out-of-fold predictions
- `test_predictions_proba.csv` - Test probabilities
- `cv_fold_metrics.csv` - Per-fold statistics
- `feature_importance.csv` - All features ranked
- `config_used.json` - Exact configuration

## Expected Performance

**Target Metrics:**
- OOF Accuracy: ≥ 85%
- OOF Log Loss: ≤ 0.40
- Train/Valid Gap: ≤ 0.05 (overfitting check)

**Comparison to Previous Trials:**
- GPT v5.4: 87.1% accuracy, 0.343 logloss
- Gemini v8.7: ~85-87% accuracy
- Claude (This): **TBD - Run it to find out!**

## How It Works

### 1. Feature Engineering (Simple)
- Convert 44 one-hot columns → 2 categorical indices
- Create domain-meaningful features:
  - 3D distance to water
  - Hillshade statistics
  - Circular aspect encoding
  - Log-transformed distances
  - Elevation/slope binning

### 2. Cross-Validation (Robust)
- Stratified 5-Fold × 3 Seeds = 15 models
- Early stopping on validation set
- Track train/valid gap to detect overfitting

### 3. Final Training (Ensemble)
- 5 seeds on full training data
- Use median CV iterations × 1.1
- Average all predictions

### 4. Regularization (Strong!)
```
Small trees (31 leaves)
+ Limited depth (6)
+ High min samples (50)
+ Strong L2 penalty (5.0)
+ L1 penalty (0.5)
+ Feature subsampling (80%)
+ Data subsampling (80%)
= Robust generalization!
```

## Tuning Guide

### If OOF Score Too Low
```json
"num_leaves": 63,           // 31 → 63 (larger trees)
"learning_rate": 0.03,      // 0.02 → 0.03 (faster)
"lambda_l2": 3.0,           // 5.0 → 3.0 (less penalty)
"min_child_samples": 30     // 50 → 30 (more flexible)
```

### If Overfitting (Large Train/Valid Gap)
```json
"num_leaves": 15,           // 31 → 15 (smaller trees)
"learning_rate": 0.01,      // 0.02 → 0.01 (slower)
"lambda_l2": 10.0,          // 5.0 → 10.0 (more penalty)
"min_child_samples": 100    // 50 → 100 (more conservative)
```

## Debugging

1. **Check Learning Curves** (`learning_curves.png`)
   - Train/valid should be close (gap < 0.05)
   - Both should decrease smoothly
   - If valid increases early → too complex

2. **Check Confusion Matrix** (`confusion_matrix.png`)
   - Should be mostly diagonal
   - Off-diagonal errors → which classes confused?

3. **Check Feature Importance** (`feature_importance.csv`)
   - Top features should make agricultural sense
   - If weird features top → potential leakage

4. **Check Fold Variance** (`cv_fold_metrics.csv`)
   - All folds should give similar scores
   - High variance → unstable model

## Key Advantages

✅ **Simple**: No complex domain adaptation
✅ **Robust**: Strong regularization prevents overfitting
✅ **Debuggable**: Clear diagnostics (learning curves)
✅ **Reproducible**: Everything logged and saved
✅ **Fast**: Smaller trees train faster
✅ **Stable**: Multiple seeds ensure consistency

## When This Approach Works Best

- Small training set (this problem!)
- Large test set with potential distribution shift
- Need for interpretability and debugging
- Limited time for hyperparameter tuning
- Want a solid baseline before trying complex methods

## Credits

Developed by analyzing GPT and Gemini trial implementations and distilling to essential components that matter most for generalization.

**Core Insight**: In ML, when train << test, **simplicity + regularization > complexity**.

---

**Ready to run?**

```bash
cd claude-trials
conda run -n ai_labs_env python robust_rice_classifier.py --config config.json
```

Check outputs in `outputs/run_YYYYMMDD_HHMMSS/` ✨
