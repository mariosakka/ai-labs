# Rice Crops Kaggle Competition — Full Conversation Summary (for handoff / new chat / custom GPT)

> Date context: conversation occurred on **2025-12-22** (Europe/Bucharest timezone).

This document summarizes **everything** discussed: dataset understanding, shift concepts, your pipeline design, diagnostics, ensembling, label-shift EM, covariate-shift weighting, speed/performance optimizations, GPU considerations, bugs encountered, and refactor directions.

---

## 1) Competition & dataset basics

- **Task:** multi-class classification. Predict `Rice_Type` from environmental features.
- **Files:** `train.csv`, `test.csv`, `sample_submission.csv`.
- **Submission format:** columns `Id` and `Rice_Type` (predicted class).
- **Important Kaggle note:** public leaderboard uses ~20% of test; private leaderboard (final grade) can shift rankings.
- **Baseline to beat:** 0.65 (score unspecified in chat, but you treat it as a threshold).
- **Practical constraints:** 5 submissions/day.

**Dataset shapes observed (from your shift audit run):**
- Train: `(15120, 56)` — includes `Id`, `Rice_Type`, plus features.
- Test: `(565892, 55)` — includes `Id` plus features (no target).
- Feature structure:
  - ~54 features total (excluding Id and target)
  - Soil one-hot: 40 columns `Soil_Type*`
  - Wilderness one-hot: 4 columns `Wilderness_Area*`
  - Continuous features (examples): Elevation, Aspect, Slope, distances, hillshades, etc.

You also stated that **the columns of train/test won’t change** across runs.

---

## 2) Your original pipeline (high-level)

You shared a complete end-to-end pipeline that:
1. Loads train/test/sample.
2. EDA (optional):
   - missing values
   - class balance plot
   - correlation heatmap
   - optional outliers
3. Feature engineering:
   - `Hydro_Distance_3D`
   - hillshade mean/range
   - aspect sin/cos
   - log1p on distance features
4. Trains three model families with cross-validation (OOF):
   - **XGBoost** using one-hot features.
   - **CatBoost** using categorical indices created from one-hot.
   - **LightGBM** using categorical indices created from one-hot.
5. Produces OOF metrics:
   - accuracy, logloss, macro/weighted precision/recall/F1
   - classification report, confusion matrix (raw + normalized)
6. (Optional) Final training on full data with multiple seeds.
7. Applies **label shift correction (EM)** to predicted probabilities (optional switch).
8. Writes submissions for each model and blends.
9. Saves artifacts and logs to `outputs/run_<timestamp>/`.

---

## 3) Core ML concepts discussed (simple explanations)

### 3.1 Blending (ensembling)
- **What it is:** combine probabilities from multiple models (e.g., XGB + Cat) with weights and average them.
- **Why it helps:** different models make different errors; averaging probabilities often reduces variance and improves generalization.
- You observed blending helped both **pre-EM** and **post-EM** outputs.
- You also observed that **logloss-centered tuning** tended to score better than optimizing accuracy-based outputs.

### 3.2 Label shift vs covariate shift
- **Label shift:** the **distribution of labels** differs between train and test (e.g., some rice types appear more often in test).
- **Covariate shift:** the **distribution of features X** differs between train and test (e.g., Elevation or Soil_Type frequencies differ).
- You asked whether label shift could exist only in the Kaggle test subset used for public LB, and whether private could match train:
  - Yes, it's *possible* for different subsets (public/private) to have different label distributions, but we can't directly observe test labels.

### 3.3 How we can detect shifts without test labels
- Label shift can’t be proven without test labels. Instead we look for **signs**:
  - Unusual predicted class distributions
  - EM prior correction improving leaderboard scores
  - Model calibration clues (indirect)
- Covariate shift can be measured directly from X:
  - One-hot frequency drift
  - PSI (Population Stability Index)
  - Adversarial validation (train vs test classifier)

---

## 4) Your “full test” shift audit results (interpretation)

You ran shift diagnostics on ALL rows and obtained:

### 4.1 One-hot drift
- Big shifts in soil and wilderness one-hot frequencies.
- Example: `Wilderness_Area1` increased by ~+0.2166 in test; `Wilderness_Area4` decreased ~-0.2521.
- Several `Soil_Type` columns had large positive/negative drift (e.g., Soil_Type29 +0.116, Soil_Type10 -0.088).

**Interpretation:** categorical region/soil composition is substantially different between train and test.

### 4.2 PSI drift (continuous)
Top PSI features included:
- **Elevation PSI ~0.84** (very large)
- Roadways distance PSI ~0.219
- Fire points distance PSI ~0.178
- Slope PSI ~0.103
…and others.

**Interpretation:** continuous feature distributions differ substantially, especially Elevation. This is strong evidence of covariate shift.

### 4.3 Adversarial validation
- LightGBM train-vs-test classifier AUC ≈ **0.784**.

**Interpretation:** train and test are distinguishable based on X alone (AUC > 0.5 strongly). This is another strong indicator of covariate shift.

---

## 5) What your pipeline was (and wasn’t) correcting

### 5.1 Label shift correction (EM)
- Your pipeline includes optional label shift correction using Saerens et al. EM:
  - estimate test label priors from predicted probabilities + train priors
  - reweight class probabilities accordingly
- When **enabled**, this affects final predicted probabilities (per model and blended outputs).
- In one later code snapshot, you had `label_shift.enabled = False` (meaning EM was off).

### 5.2 Covariate shift correction
- Initially, you were not explicitly correcting covariate shift (training treated all samples equally).
- You then asked to add **automatic weighting** with a switch:
  - the concept used: train a **train-vs-test** classifier and derive **sample weights** so training focuses more on “train rows that look like test rows”.

### 5.3 Important conceptual point
- **Chunk size** does not change training; it only splits **prediction** into manageable parts to avoid memory spikes.

---

## 6) Early stopping and “fixed iterations” clarified

### 6.1 Early stopping in CV
- **XGB CV:** uses `early_stopping_rounds`.
- **LGB CV:** uses `lgb.early_stopping(...)`.
- **Cat CV:** uses `od_type` / `od_wait` and `use_best_model=True`.

### 6.2 Final training behavior
- Final training is typically done with a **fixed number** of rounds/iters and **no early stopping** (unless explicitly changed).
- You asked whether fixed rounds were computed from FAST runs:
  - In your original config, final policies were `"fixed"` (e.g., XGB 1200, Cat 4000, LGB 2000) so they were NOT derived from CV.
  - You later asked to make final rounds/iters computed from the FAST CV best iterations (and automatically passed into final training).

### 6.3 Multiple seeds training
- Yes: each seed trains a model from scratch and predicted probabilities are averaged:
  - CV: average OOF across seeds; test probabilities also averaged across fold models.
  - Final: train full-data model per seed and average predictions.

---

## 7) Visualization / diagnostics improvements requested and implemented

You requested:
1. Correlation heatmap to show **numbers in each cell**.
2. Final rounds/iters computed from FAST runs automatically.
3. Learning curves for final training too, with dashed vertical line for early stopping.

These were incorporated in later script versions (v2+).

---

## 8) Speed/performance discussions (key takeaways)

### 8.1 Why runtime was high
- Main bottleneck: **CatBoost + LightGBM**, especially on large test set.
- Biggest hidden multiplier: predicting the full ~565k-row test set inside every CV fold model.

### 8.2 Major workflow optimization
- If `do_final=True`, then CV test predictions are **wasted**, because final training overwrites them anyway.
- So the best speedup is: **skip predicting the external test set during CV** when final training will run.

### 8.3 Additional speed techniques discussed/added
- CatBoost: reuse a single `Pool(test)` (avoid rebuilding pools in chunks repeatedly).
- LightGBM: predict full matrix in one call (avoid Python chunk loop) when safe.
- Provide a “laptop” speed preset:
  - fewer Cat/LGB iterations in fast/slow modes
  - fewer final seeds (runtime scales roughly linearly with #seeds)
- Turn off heavy plotting for speed:
  - `eda.show_plots=False`
  - disable outlier plots unless needed

### 8.4 Script vs notebook efficiency
- For long runs, a `.py` script is typically smoother/faster:
  - less UI overhead
  - more predictable memory
- Notebooks are best for EDA/debugging.

---

## 9) GPU acceleration discussion

You asked about running on a gaming laptop (RTX 3060 6GB, i5 11th gen, 16GB RAM).

- **CatBoost GPU**: recommended, usually big speedup.
  - Requires switching `task_type="GPU"` and device selection.
- **LightGBM GPU**: optional; depends on whether your LightGBM build supports GPU.
- XGBoost could use GPU too (`gpu_hist`) but focus remained on Cat/LGB since they were slowest.

Default behavior in the shared scripts: **CPU unless explicitly enabled** via config.

---

## 10) The CatBoost crash and root cause

You ran a refactored script and got:

```
CatBoostError: data is numpy array of floating point numerical type,
it means no categorical features, but cat_features parameter specifies nonzero number
```

**Cause:** the refactor passed `numpy float arrays` into CatBoost while also setting `cat_features`.  
CatBoost expects categorical columns to be present (or provided as categorical dtype / DataFrame), not flattened into numeric arrays.

**Fix direction (implemented in later refactor):**
- Keep CatBoost inputs as a **pandas DataFrame** where categorical columns remain categorical/identified.
- Only use numpy arrays for XGB (where it helps).

---

## 11) File/config organization request

You requested separating config JSON from the python file to reduce length.

A later response indicated delivering:
- a refactored pipeline file (`rice_pipeline_refactored_fast_v5.py`)
- a separate config (`rice_config_v5.json`)
and a run pattern like `RICE_CFG_PATH=... python script.py`.

(If you’re rebuilding this elsewhere: the core idea is to load CFG from a JSON and keep the python file lean.)

---

## 12) Practical Q&A outcomes

### 12.1 “predict.chunk_size” meaning
- Only affects prediction chunking (inference), not training.
- Models still run over the **entire** test set; chunking just splits work to control memory.

### 12.2 Covshift enabled + chunking
- Covshift affects **training row weights** only.
- Chunk size doesn’t change covshift computation; it only affects prediction loops.

### 12.3 Covshift weighting vs label shift in private split
- Covshift weights are computed from **X distributions** (train vs provided test).
- Label shift affects **y distribution**; it doesn’t directly alter covshift weights.
- But if public/private test differ in feature distribution, covshift weights might help less or differently on private.

---

## 13) Scripts mentioned during the chat (artifact trail)

Multiple iterations were produced during the chat:
- `rice_pipeline_with_covshift_weights.py` (initial weighted version)
- `rice_pipeline_with_covshift_weights_v2.py` (heatmap numbers + fast→final iters + final curves + vertical ES line)
- `rice_pipeline_with_covshift_weights_v3_faster.py` (speed preset + reuse pools + faster prediction)
- `rice_pipeline_refactored_fast_v4.py` (refactor; skip CV test prediction when final runs)
- `rice_pipeline_refactored_fast_v5.py` + `rice_config_v5.json` (fix CatBoost categorical handling + external config)

You also generated/used diagnostic outputs:
- `onehot_frequency_drift.csv`
- `psi_continuous_features.csv`
- `adversarial_feature_importance.csv`

---

## 14) Recommended “best practice” workflow (based on the discussion)

1. **Iterate quickly** on CPU:
   - disable extra plots
   - 1 seed, maybe fewer folds
   - skip CV test predictions if final training is enabled
2. Once stable:
   - run CV for evaluation + best-iter estimates
   - compute final rounds/iters from CV
3. For strong submissions:
   - enable blending (probability averaging)
   - optionally enable EM label shift (if it improves LB)
   - test covshift weights ON vs OFF (keep switch)
4. Use GPU laptop:
   - enable CatBoost GPU first (likely biggest speedup)
   - try LGB GPU only if build supports it

---

## 15) Your last known metrics (from logs shown)
- XGB OOF summary (example):
  - Accuracy ≈ **0.8636**
  - Logloss ≈ **0.3674**

Then CatBoost crashed due to categorical input handling (see section 10).

---

## 16) Key “go/no-go” checks you emphasized

- Don’t over-trust public leaderboard due to 20% split.
- Submissions are limited (5/day): use local CV/logloss to decide.
- Track predicted class distribution to avoid unrealistic predictions.
- Keep code + the two final submissions uploaded for grading.

---

## 17) Glossary (short)

- **OOF:** out-of-fold predictions from CV (each training row predicted by a model that didn’t train on it).
- **Logloss:** rewards well-calibrated probabilities, penalizes overconfident wrong predictions.
- **Blending:** weighted average of model probabilities.
- **Label shift:** test label proportions differ from train.
- **Covariate shift:** feature distribution differs between train and test.
- **Adversarial validation:** train a classifier to distinguish train vs test; high AUC indicates covariate shift.
- **Sample weighting (covshift):** weight training rows based on similarity to test distribution.
- **Early stopping:** stop training when validation metric stops improving.

---

_End of summary._
