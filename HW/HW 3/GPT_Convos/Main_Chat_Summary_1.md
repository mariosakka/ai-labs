# Rice_Type Kaggle Competition — Work Summary (What we built + why)

> **Purpose:** Multi-class classification. Predict `Rice_Type` (7 classes) from environmental features (soil one-hots, wilderness one-hots, and 10 continuous terrain/visibility/distance features).  
> **Target goal:** strong private leaderboard performance (avoid overfitting to public LB), produce reproducible runs + clean outputs + Kaggle-ready submissions.

---

## 1) Dataset understanding (from your run logs)

### Files and shapes
- `train.csv`: **15,120 rows**, **56 columns** (includes `Rice_Type`)
- `test.csv`: **565,892 rows**, **55 columns** (no target)
- `sample_submission.csv`: **565,892 rows**, columns: `Id,Rice_Type`

✅ We verified the **test length matches sample_submission** and the **Id range/order matches** (important so Kaggle accepts the submission).

### Feature groups
- **Continuous (10):** elevation, aspect, slope, hydrology distances, road/fire distances, hillshades.
- **Wilderness one-hot (4)**
- **Soil one-hot (40)**  
Total raw features ≈ **54** (excluding `Id`, `Rice_Type`).

### Class balance
Train is **perfectly balanced**:
- Each class (1..7): **2,160** samples  
So there’s **no class imbalance problem** and **no need** for class weights or resampling.

### Missing values / integrity
- In your latest run: **train missing = 0**, **test missing = 0**.
- We added **robust fill** anyway:
  - one-hot columns fill `NaN -> 0`
  - continuous columns fill `NaN -> train median`

### Constant columns
Earlier you noticed constant columns in train (e.g., `Soil_Type7`, `Soil_Type15`).  
We changed the rule to **only drop columns constant in BOTH train and test** (dropping train-only constants can be harmful if test varies).

### Outliers & EDA
We computed:
- continuous stats table (`describe`)
- correlation matrix of continuous features
- IQR-based outlier summary per continuous feature  
We displayed plots inline (boxplots, clipped histograms, correlation heatmap) and saved the numeric tables to CSV.

---

## 2) Key modeling decisions

### Why not PCA
We dropped PCA because:
- Tree models (XGBoost/CatBoost) are strong **directly on original features**
- PCA can destroy interpretability and one-hot structure
- Gains are unlikely vs. good boosted trees + light feature engineering

### Evaluation metric
We used:
- **Accuracy** (easy sanity check)
- **LogLoss / Multi-class cross entropy** (more informative; Kaggle often uses logloss in these tasks)

We also produced:
- per-model **classification report**
- **confusion matrices** (raw + row-normalized)
- macro/weighted **precision/recall/F1**

---

## 3) Fixes for earlier issues (the “observations” you pasted)

### (A) XGBoost GPU was not actually working earlier
You had an error like “`gpu_hist` invalid / cpu build” previously.  
We added a **CUDA smoke-test** and updated XGBoost GPU config for modern versions:

- For XGBoost ≥ 2.0:
  - `tree_method="hist"`
  - `device="cuda"`
- For older builds:
  - `tree_method="gpu_hist"`

Now your log showed:
- **`[OK] XGBoost CUDA training works.`**

### (B) CatBoost crash: “numpy float -> no categorical features”
This happened because CatBoost got a NumPy float matrix while you still passed `cat_features`.  
Fix: build CatBoost training data as a **pandas DataFrame** with real integer categorical columns.

### (C) Soil/Wilderness one-hot compression bugs (NaNs / invalid sums)
We:
- filled NaNs in one-hots with 0
- compressed one-hot groups to categorical indices safely using `nan_to_num`

We also printed an **integrity report**:
- min/max row sum
- % rows where sum == 1  
Your latest run showed **100% valid** for both train/test.

### (D) Runtime optimization
Main speed wins:
- keep CV light (few seeds)
- early stopping
- run test prediction only in final step
- chunked test inference (565k rows) to avoid spikes

Your improved run went from **~1h20** to **~10 min** in FAST mode.

---

## 4) Feature engineering we used (safe, tree-friendly)

We added:
- `Hydro_Distance_3D = sqrt(HorizHydro^2 + VertHydro^2)`
- hillshade aggregates:
  - `Hillshade_Mean`
  - `Hillshade_Range`
- cyclical encoding for aspect:
  - `Aspect_sin`, `Aspect_cos`
- log transforms:
  - `log1p_(distance features)` for heavy-tailed distance columns

These are low-risk and often help generalization.

---

## 5) Training flow (why it “trains twice”)

### CV phase (fold training) — *evaluation only*
- Uses StratifiedKFold on train
- Produces **OOF** predictions (Out-Of-Fold)
- Outputs fold tables, metrics, confusion matrices, blend weight search

### Final phase (full training) — *submission*
- Trains on **100% of train.csv**
- Predicts **test.csv**
- Writes Kaggle submission files

So yes: **CV trains models** and then **final training trains again**, on full data.  
That’s normal: CV is for validation signal; final training is for best test predictions.

---

## 6) What “OOF” means (short definition)

**OOF = Out-Of-Fold predictions**  
Each training row is predicted by a model that **did not train on that row** (the fold where it was held out).  
OOF metrics are your best “honest” estimate of generalization **without leaking training labels**.

---

## 7) Why Kaggle score can be lower than your Colab CV accuracy

You saw roughly:
- Colab OOF accuracy ≈ **0.85**
- Kaggle LB score ≈ **0.76**

Common reasons:
1. **Different metric**: Kaggle may score **logloss** while you’re looking at **accuracy**.
2. **Distribution shift** between train and test (Kaggle split is not guaranteed IID).
3. **CV optimism**: even stratified CV can be slightly optimistic if there are hidden clusters/duplicates/region patterns.
4. **Public LB uses only ~20%** → higher variance. Private LB can shift.
5. **Harder test set**: Kaggle test often includes cases that are systematically harder.

Takeaway: trust **logloss + stability across seeds**, and don’t chase public LB too aggressively.

---

## 8) Why CatBoost uses more VRAM and can be slower than XGBoost (even with similar accuracy)

Typical reasons:
- CatBoost GPU uses different internal representations (especially for categorical handling / CTR-like logic).
- It can allocate larger GPU buffers for:
  - ordered boosting machinery
  - feature statistics
  - GPU hist / permutations
- XGBoost GPU implementation is often more “lean” on memory for purely numeric matrices.

Also:
- CatBoost often has more CPU↔GPU coordination overhead, so it can be **CPU-bound** on Colab even when using GPU.

Net: CatBoost can use more VRAM and still be slower, while accuracy may be similar.

---

## 9) Submissions we produced (what to upload)

The script writes multiple files:
- `submission_xgb.csv`
- `submission_cat.csv`
- `submission_blend_50.csv`
- `submission_blend_acc.csv`
- `submission_blend_logloss.csv`

Recommended upload order (given 5/day limit):
1. **`submission_blend_acc.csv`** (blend weight picked from OOF search)
2. `submission_xgb.csv`
3. `submission_blend_50.csv`  
(then optionally try the other blends)

---

## 10) Outputs and reproducibility

Each run creates a timestamped folder:
- `outputs/run_YYYYMMDD_HHMMSS/`

It saves:
- run log: `run_log.txt` (terminal output captured)
- CSV diagnostics (class balance, correlations, outlier summary, fold results, metrics, confusion matrices)
- submissions (CSV ready for Kaggle)

Plots:
- **displayed inline only**, not saved (as requested)

We also added a **zipping + download snippet** for Colab to download the full run folder.

---

## 11) Key parameters (how we structured control)

We structured the code so you can control at the top:
- `FAST_MODE` (fast vs slow)
- `CV_FOLDS`
- `CV_SEEDS`
- `FINAL_SEEDS`
- GPU use for XGBoost (CUDA test + config)
- CatBoost GPU training with categorical compression

So it’s clear whether you are:
- doing fast CV, slow final
- how many seeds will actually run

---

## 12) Final model performance snapshot (from your last provided output)

- **XGBoost OOF accuracy:** ~0.866  
- **CatBoost OOF accuracy:** ~0.865  
- Similar logloss and similar macro/weighted F1.

This is a strong baseline over the 0.65 requirement and a solid foundation for leaderboard climbing with:
- more seeds (final)
- slow-mode tuning
- careful blend weight selection
- possibly mild hyperparameter search (Bayesian/Optuna) if time allows

---

## 13) What to upload for grading (class requirement reminder)

Before the deadline, upload:
1. Your **code** (the script / notebook)
2. The **two final submission CSVs** you want graded (likely your best two from Kaggle submissions)

---

### Quick glossary
- **LB**: Leaderboard (public vs private evaluation split).
- **OOF**: out-of-fold predictions for honest CV metrics.
- **LogLoss**: probability-based loss (penalizes overconfident wrong predictions).
- **Blend**: weighted average of model probabilities before choosing the final class.

---

If you want to continue later: copy this summary + your script into a new chat, and share:
- your best Kaggle public score(s)
- which submission file produced which score
- whether Kaggle is scoring **accuracy** or **logloss** (competition “Evaluation” tab)
