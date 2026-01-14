# Robust Rice Type Classifier - Claude's Approach

## Executive Summary

After analyzing the GPT and Gemini trial approaches, I've developed a **simpler, more robust solution** that focuses on **preventing overfitting** rather than complex domain adaptation tricks. The key insight: with only 15K training samples vs 566K test samples, **aggressive regularization** is more important than sophisticated feature engineering.

## Problem Analysis

### Dataset Characteristics
- **Train**: 15,120 samples
- **Test**: 565,892 samples (37x larger!)
- **Classes**: 7 rice types (perfectly balanced in train)
- **Features**: 54 raw features (10 continuous + 4 wilderness one-hot + 40 soil type one-hot)

### Key Challenges Identified

1. **Severe Overfitting Risk**: Tiny train set compared to huge test set
2. **Distribution Shift**: GPT/Gemini trials showed train/test distributions differ (especially Elevation)
3. **High Dimensionality**: 44 one-hot columns for just 2 categorical variables
4. **Class Imbalance in Test**: Unknown test distribution (likely differs from balanced train)

### What Previous Approaches Tried

**GPT Trials (v5.4):**
- Covariate shift correction (adversarial validation weights)
- Domain adaptation (mean+std matching on Elevation)
- Label shift correction (EM algorithm)
- Complex pipeline with many hyperparameters
- Result: ~87% OOF accuracy, 0.34 logloss

**Gemini Trials (v8.6-8.7):**
- Mean matching for Elevation
- Leak protection (adding noise to train data)
- Spatial group cross-validation
- Adversarial leakage checks
- Simpler than GPT but still added complexity

## My Approach: Simplicity + Strong Regularization

### Core Philosophy

**"The best defense against overfitting is not complexity, but conservative regularization."**

Instead of:
- Adding noise to corrupt the training signal
- Complex covariate shift correction
- Sophisticated domain adaptation

I focus on:
- **Strong L2/L1 regularization**
- **Small trees with limited depth**
- **High min_child_samples**
- **Feature/data subsampling**
- **Multiple seeds for stability**

### Key Design Decisions

#### 1. Feature Engineering (Simple & Interpretable)

**Dimensionality Reduction:**
- Convert 4 wilderness one-hot → 1 index (75% reduction)
- Convert 40 soil type one-hot → 1 index (97.5% reduction)
- Result: 54 features → ~20 features

**Domain-Meaningful Features:**
- 3D distance to water (Pythagorean theorem)
- Hillshade statistics (mean, range)
- Circular encoding of Aspect (sin/cos)
- Log-transform heavy-tailed distances
- Elevation/Slope binning (categorical robustness)

**Why This Works:**
- Reduces model complexity
- Each feature has clear agricultural meaning
- No data corruption (preserves signal)

#### 2. Conservative LightGBM Parameters

```python
learning_rate: 0.02          # Slow learning (vs 0.03-0.05 in others)
num_leaves: 31               # Small trees (vs 127-255)
max_depth: 6                 # Limit depth (vs unlimited)
min_child_samples: 50        # High minimum (vs 20-40)
feature_fraction: 0.8        # Random 80% features
bagging_fraction: 0.8        # Random 80% data
lambda_l2: 5.0               # Strong L2 penalty
lambda_l1: 0.5               # Light L1 penalty
early_stopping: 250 rounds  # Generous patience
```

**Rationale:**
- Small trees → less capacity to overfit
- High min_child_samples → smooth decision boundaries
- Strong regularization → penalize complex models
- Subsampling → decorrelate trees

#### 3. Robust Cross-Validation

**Stratified K-Fold (5 folds, 3 seeds):**
- Preserves class distribution in each fold
- Multiple seeds → stability check
- Early stopping on validation → prevent overfitting
- Track train/valid gap → detect overfitting

**Why Not Spatial Grouping?**
- Adds complexity without clear benefit
- Stratified CV directly addresses class imbalance
- Simpler is better for generalization

#### 4. Ensemble Strategy

**CV Ensemble:**
- 3 seeds × 5 folds = 15 models
- Average predictions → smoothness
- OOF predictions → unbiased performance estimate

**Final Ensemble:**
- 5 seeds on full training data
- Use median CV iterations × 1.1
- Average final predictions

#### 5. Comprehensive Diagnostics

**Every run saves:**
- `run_log.txt` - Complete console output
- `config_used.json` - Exact configuration
- `learning_curves.png` - Overfitting diagnosis
- `confusion_matrix.png` - Error pattern analysis
- `feature_importance.csv` - Feature rankings
- `oof_metrics.csv` - CV performance
- `cv_fold_metrics.csv` - Per-fold statistics
- `submission.csv` - Final predictions
- `run_summary.txt` - Quick overview

## Comparison to Previous Approaches

| Aspect | GPT v5.4 | Gemini v8.7 | Claude (This) |
|--------|----------|-------------|---------------|
| **Complexity** | High | Medium | Low |
| **Covariate Shift** | Adversarial weights | None | None |
| **Domain Adaptation** | Mean+Std | Mean only | None |
| **Label Shift** | EM algorithm | None | None |
| **Data Corruption** | None | Noise injection | None |
| **Regularization** | Medium | Medium | **Strong** |
| **Tree Size** | Large (255 leaves) | Large (255 leaves) | **Small (31 leaves)** |
| **Learning Rate** | 0.03 | 0.02-0.05 | 0.02 |
| **Philosophy** | Fix distribution shift | Prevent leakage | **Prevent overfitting** |

## Expected Advantages

1. **Robustness**: Strong regularization → better generalization
2. **Stability**: Multiple seeds → consistent predictions
3. **Interpretability**: Simple features → understand what works
4. **Reliability**: Early stopping → automatic capacity control
5. **Debuggability**: Comprehensive outputs → diagnose issues

## Potential Risks

1. **Underfitting**: May be too conservative (monitor learning curves)
2. **Missed Signal**: Not adapting to distribution shift
3. **Lower OOF**: Simpler model may score lower on CV

## How to Validate

1. **Check Learning Curves**: Train/valid should be close (not too much gap)
2. **OOF Performance**: Should be competitive with GPT/Gemini (~85-87%)
3. **Feature Importance**: Should align with domain knowledge
4. **Confusion Matrix**: Check if errors make agricultural sense
5. **Test Distribution**: Should look reasonable (not all one class)

## Running the Code

```bash
conda run -n ai_labs_env python robust_rice_classifier.py --config config.json
```

## Configuration Tuning Guide

If OOF is lower than expected:
- Increase `num_leaves` (31 → 63)
- Increase `learning_rate` (0.02 → 0.03)
- Decrease `min_child_samples` (50 → 30)
- Decrease `lambda_l2` (5.0 → 3.0)

If overfitting (large train/valid gap):
- Decrease `num_leaves` (31 → 15)
- Decrease `learning_rate` (0.02 → 0.01)
- Increase `min_child_samples` (50 → 100)
- Increase `lambda_l2` (5.0 → 10.0)

## Success Criteria

- **OOF Accuracy**: ≥ 85%
- **OOF LogLoss**: ≤ 0.40
- **Train/Valid Gap**: ≤ 0.05
- **Stable Across Seeds**: Std < 0.01
- **Reasonable Test Distribution**: Not concentrated in 1-2 classes

---

**Key Takeaway**: In machine learning, when train << test, **simplicity and regularization beat complexity every time.**
