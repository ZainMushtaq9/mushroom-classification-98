# Mushroom Classification — Edible or Poisonous?

## Complete Report — Repo 05 of the GitHub 200-Notebooks Project

**Notebook:** `mushroom-classification-98.ipynb` (50 cells, executed end-to-end, no errors)
**Date of this report:** 29 November 2026
**Seed used everywhere:** 0 (see the note in Section 1 — the source itself uses
`random_state=0`, not 42, so the rebuild keeps 0 to reproduce the baseline exactly)

**Notebook format (new user rule, 29 November 2026):** the notebook contains
**code cells only — 0 markdown cells**. There are no markdown headings and no
explanation text inside the notebook; each cell identifies itself with a short
`print()` line (for example `EDA 16 - Poison rate by cap-shape`). All
explanation, graphs and tables live in this report and in `README.md`, as before.

**What changed in this rebuild:** training and results are identical to the
checked baseline — same split (80/20, stratified, seed 0), same preprocessing
(leak-feature drop, bias-category merge, fixed-label missing fills, one-hot
encoding, Box-Cox, correlation feature selection) and the same XGBoost model
with the source's exact hyperparameters. Only the variable names were renamed
consistently throughout the notebook, the 30 EDA cells were rebuilt as code
cells, and validation (5-fold CV, train/test confusion matrices and ROC,
classification reports, feature importance) was added. No new model was added
and nothing in the training pipeline was changed.

---

## 1. Source

| Item | Detail |
|---|---|
| Source notebook | https://www.kaggle.com/code/vishalpnaik/mushroom-classification |
| Source file (audit only, not in this folder) | Moved to `../_source-archive/05-mushroom/mushroom-classification.ipynb` (87 KB, as downloaded) |
| Author | Naik Vishal (Kaggle username `vishalpnaik`) |
| Published | 2024-03-28 |
| License | Apache 2.0 (stated on the Kaggle notebook page) |
| Dataset used by the source | Mushroom Classification: Edible or Poisonous? (`mushroom.csv`, 61,069 rows) |
| Model in the source | XGBoost only (`XGBClassifier`, tuned hyperparameters, see Section 4) |

**Attribution:** This repo is a reproduction and extension of the Kaggle notebook above.
The original work is by Naik Vishal, licensed under Apache 2.0. The new notebook,
the 30-cell EDA, the validation tables and this report are new work built on it.
The source notebook is kept unchanged in `_source-archive/05-mushroom/` for audit
only; it is not part of this repo folder.

**Seed note.** The task template says "seed 42", but the source notebook uses
`random_state=0` for both the train/test split and the XGBoost model. The rebuild
keeps `random_state=0` (recorded as `SEED_VALUE = 0` in the notebook) because the
overriding rule is that the training pipeline and results stay identical to the
source baseline. Using 42 would have produced a different split and slightly
different numbers for no reason.

**Important note on the source file:** The downloaded source `.ipynb` contains
**110 cells (53 code, 57 markdown) and 0 stored outputs** (all execution counts
are empty). That means **no accuracy or other result can be read from the file's
outputs** — there is no computed number in the file to copy. The source claim
does exist, however, written as text in the file's markdown inference cell
(cell 104, Section 7.1): test **Accuracy 97.72%**, Precision **99.79%**
(the same bullet also writes 99.71% — the file contradicts itself),
Recall **96.09%**, F1-score **97.9%**, AUC **99.95%**. The same cell says the
train and test metrics are "close together", but it gives no separate train
numbers. Section 5 therefore compares the file's written test claim with the
numbers produced by re-running the code, and lists the train claim as "not
separately recorded in the file".

What the source code does (by cell number in the downloaded file):

- **Cells 3, 5–7:** imports; lists `/kaggle/input`; loads
  `/kaggle/input/mushroom-classification-edible-or-poisonous/mushroom.csv`.
- **Cells 10–17:** dataset overview — `info()`, numeric `describe()`,
  categorical `describe()`.
- **Cells 20–28:** univariate analysis — numeric histograms, categorical bar charts.
- **Cells 32–39:** class labels `p`→1 / `e`→0; numeric vs class (bar + KDE);
  categorical vs class (stacked bars).
- **Cells 45–50:** drops `spore-print-color`, `stem-root`, `stem-surface`,
  `veil-color` (leakage); merges biased categories `ring-type` z/m→o and
  `stem-color` f/b→o.
- **Cells 52–70:** missing-value fills (`cap-surface`, `gill-attachment`,
  `gill-spacing`→u; `veil-type`→p; `ring-type`→u); IQR outlier counts.
- **Cells 77–82:** one-hot encoding (`get_dummies`, `drop_first=True`);
  class-balance bar chart.
- **Cells 85–86:** stratified 80/20 split, `random_state=0` → X_train
  (48855, 82), X_test (12214, 82).
- **Cells 89–90:** +0.001 to `stem-height`/`stem-width`, Box-Cox on the 3
  numeric features (lambda fitted on train, reused on test).
- **Cells 93–96:** Pearson correlation > 0.7 feature selection (drops 4 columns).
- **Cells 99–103:** XGBoost with fixed hyperparameters; train/test
  classification reports, confusion matrix, ROC curve, metrics table.
- **Cell 106:** XGBoost feature importance bar chart.

Two environment fixes were needed to re-run this 2024 code on the current
stack (both are recorded here, neither changes the pipeline):

1. **pandas 3:** `df["class"].replace({"p": 1, "e": 0})` no longer casts to
   `int` — it stays `object` dtype, and sklearn metrics then refuse it
   ("mix of unknown and binary targets"). The rebuild adds `.astype(int)`.
   Same values, correct dtype.
2. **scikit-learn 1.9:** `RocCurveDisplay.from_estimator(..., color=...)`
   no longer accepts `color`. The rebuild plots ROC curves manually with
   `roc_curve` + `ax.plot`. Same curves, same AUCs.

`n_jobs=-1` on the XGBoost model only parallelises the fit; it does not
change the model, the hyperparameters or (beyond floating-point noise) the
results. It did not even speed the fit up much on this VM (see Section 8).

---

## 2. Dataset

| Item | Detail |
|---|---|
| Dataset | Mushroom Classification: Edible or Poisonous? |
| Kaggle dataset used for this reproduction | `vishalpnaik/mushroom-classification-edible-or-poisonous` (Kaggle CLI download, license CC0-1.0) — the exact dataset the source kernel uses as its input |
| Local copy in this repo | `data/mushroom.csv` (61,069 rows, 2.9 MB) |
| Wrong-dataset note | A first download of `uciml/mushroom-classification` returned the OLD UCI mushroom file (`mushrooms.csv`, 8,124 rows, 23 all-categorical columns) — that is a different dataset and was deleted, not used. The correct file is the author's own upload above, verified by shape (61,069 × 21) and column names. |
| Rows | **61,069** |
| Columns | **21** — `class` (target) + 3 numeric + 17 categorical |
| Numeric features | `cap-diameter` (cm), `stem-height` (cm), `stem-width` (mm) |
| Categorical features | `cap-shape`, `cap-surface`, `cap-color`, `does-bruise-or-bleed`, `gill-attachment`, `gill-spacing`, `gill-color`, `stem-root`, `stem-surface`, `stem-color`, `veil-type`, `veil-color`, `has-ring`, `ring-type`, `spore-print-color`, `habitat`, `season` |
| Target | `class`: `p` = poisonous, `e` = edible → encoded 1 / 0 |
| Target distribution | `p`: **33,888 (55.49%)**; `e`: **27,181 (44.51%)**. Mildly imbalanced toward poisonous. |
| Duplicated rows | 0 |
| Train / test split | 80/20, stratified, seed 0 → train **48,855** (27,110 poisonous, 21,745 edible), test **12,214** (6,778 poisonous, 5,436 edible) |

### Missing values

Nine columns have missing values. The worst are `veil-type` (94.8% missing),
`spore-print-color` (89.6%), `veil-color` (87.9%), `stem-root` (84.4%) and
`stem-surface` (62.4%). Full table: `outputs/tables/missing_values.csv`.

| Column | Missing (count) | Missing (%) |
|---|---|---|
| veil-type | 57,892 | 94.80 |
| spore-print-color | 54,715 | 89.60 |
| veil-color | 53,656 | 87.86 |
| stem-root | 51,538 | 84.39 |
| stem-surface | 38,124 | 62.43 |
| gill-spacing | 25,063 | 41.04 |
| cap-surface | 14,120 | 23.12 |
| gill-attachment | 9,884 | 16.18 |
| ring-type | 2,471 | 4.05 |
| all other columns | 0 | 0.00 |

Handling (exactly as in the source): the four most-missing leaky columns are
dropped outright (Section 4); the rest are filled with fixed labels —
`cap-surface`, `gill-attachment`, `gill-spacing` → `u` (unknown);
`veil-type` → `p` (partial, the source's own guess that NaN means a data-entry
mistake for partial); `ring-type` → `u`. After these steps the frame has
**0 missing values**. No numeric column has any missing value.

Descriptive statistics, numeric features (full table:
`outputs/tables/dataset_summary_numeric.csv`):

| Column | Mean | Std | Min | 25% | Median | 75% | Max |
|---|---|---|---|---|---|---|---|
| cap-diameter | 6.73 | 5.26 | 0.38 | 3.48 | 5.86 | 8.54 | 62.34 |
| stem-height | 6.58 | 3.37 | 0.00 | 4.64 | 5.95 | 7.74 | 33.92 |
| stem-width | 12.15 | 10.04 | 0.00 | 5.21 | 10.19 | 16.57 | 103.91 |

All three numeric features are right-skewed with long upper tails — that is why
the source applies a Box-Cox transform (Section 4).

---

## 3. EDA summary — 30 cells

The notebook contains **exactly 30 EDA code cells** (no markdown cells anywhere
in the notebook). Every cell produces a real output (table or chart). All EDA
cells work on a copy of the data (`eda_df`, with a helper `poison_flag` column
added to the copy only), so they cannot change the training data or the results.

| # | EDA cell | What it shows | Key finding |
|---|---|---|---|
| 1 | Dataset shape, columns and data types | Shape, columns, dtypes | 61,069 rows × 21 columns; 3 numeric, 17 text, target `class` |
| 2 | First 10 rows | `head(10)` | Real mushroom records; single-letter codes everywhere |
| 3 | Last 5 rows | `tail(5)` | Nothing unusual at the end of the file |
| 4 | Descriptive statistics, numeric | `describe()` | Mean cap-diameter 6.73 cm, stem-height 6.58 cm, stem-width 12.15 mm |
| 5 | Descriptive statistics, categorical | `describe(include=...)` | Most common: cap-shape x (26,934), cap-color n (24,218), habitat d (44,209) |
| 6 | Target balance | Counts, % and bar chart | Poisonous 33,888 (55.49%) vs edible 27,181 (44.51%) |
| 7 | Missing values | NaN counts and % per column | veil-type 94.8% missing; 9 of 21 columns have NaNs |
| 8 | Duplicates and unique values | Duplicates, unique counts | 0 duplicates; `veil-type` has only 2 distinct values |
| 9 | Histograms of numeric features | 3 histograms | All three right-skewed; stem-height/width have a spike at 0 |
| 10 | Boxplots and IQR outliers | IQR outlier counts + 3 boxplots | cap-diameter 2,400; stem-height 3,169; stem-width 1,967 outliers |
| 11 | Value counts: cap-shape, cap-surface | Counts + % | cap-shape x 44.1%; cap-surface t 17.5% (of non-missing) |
| 12 | Value counts: cap-color, bruise/bleed | Counts + % | cap-color n 39.7%; 82.7% do not bruise or bleed |
| 13 | Value counts: gill features | Counts + % | gill-spacing c 68.6% (of non-missing); gill-color w 30.3% |
| 14 | Value counts: stem + veil features | Counts + % | stem-color w 75.1% (of non-missing); veil-type u is nearly all non-missing rows |
| 15 | Value counts: ring, spore, habitat, season | Counts + % | has-ring f 75.1%; habitat d 72.4%; season a 49.4% |
| 16 | Poison rate by cap-shape | Rate table + bar chart | Bell (b) 0.779, others (o) 0.762; spherical (p) lowest 0.397 |
| 17 | Poison rate by cap-color | Rate table + bar chart | Green (r) 0.889, red (e) 0.782; buff (b) lowest 0.208 |
| 18 | Poison rate by cap-surface | Rate table + bar chart | Silky (k) 0.921, fibrous (i) 0.834; smooth (s) lowest 0.430 |
| 19 | Poison rate by gill-attachment, gill-color | Rate tables + chart | Pores (p) attachment 0.294 (lowest); gill-color e 0.738, b 0.256 |
| 20 | Poison rate by has-ring, ring-type | Rate tables + chart | ring-type z 1.000 (n=2,118), m 0.000 (n=353) — merged before modelling |
| 21 | Poison rate by habitat, season | Rate tables + chart | Habitat paths (p) 1.000 (n=360); urban (u) and waste (w) 0.000 |
| 22 | Poison rate by the leaky features | Rate tables + chart | spore-print-color n/r/u 1.000, g 0.000; veil-color y 0.000 — dropped |
| 23 | Poison rate by bruise/bleed, gill-spacing, veil-type | Rate tables + chart | Bruise/bleed almost no signal (0.533 vs 0.559); spacing d 0.409 |
| 24 | Numeric means by class | Group means + bar chart | Edible mushrooms are bigger: cap-diameter 7.80 vs 5.88 cm |
| 25 | Numeric distributions by class | KDE plots by class | Poisonous peak at small cap-diameter / thin stems |
| 26 | Numeric boxplots by class | Boxplots by class | Same story as EDA 24–25, with overlap |
| 27 | Correlation matrix, numeric (numbers) | Correlation table | cap-diameter–stem-width 0.70; target correlations −0.12 to −0.20 |
| 28 | Correlation heatmap, numeric | Heatmap | Same matrix as EDA 27, visual |
| 29 | Poison-rate summary, all categorical features | Range table, ranked | 5 features have a category at exactly 0.000 or 1.000 (leakage) |
| 30 | Missing values split by class | NaN counts × class | Missingness is spread across both classes, not a class signal by itself |

**Main EDA conclusions:** the target is nearly balanced (55.5% poisonous).
Five features contain categories that are perfectly tied to the target
(ring-type z/m, stem-color f/b, spore-print-color, stem-root, stem-surface,
veil-color, habitat p/u/w) — the source drops four whole features and merges
the biased categories of the other two, and the rebuild does the same.
Missingness is extreme (veil-type 94.8% missing) but spread across both
classes. Edible mushrooms are on average larger (cap-diameter 7.80 vs 5.88 cm,
stem-width 14.36 vs 10.38 mm). No single numeric feature separates the classes
(all |r| with the target ≤ 0.20); the signal lives in the categorical features.

**Correction to a source number:** the source's markdown cell 74 claims
**31,690** IQR outliers for `stem-height`. Recomputed from the data, the count
is **3,169** (bounds −0.01 to 12.39 cm). The source figure looks like a typo
(an extra zero); 31,690 would be 52% of all rows, which is impossible for an
IQR outlier rule. The rebuild reports the recomputed 3,169.

---

## 4. Models

One model, exactly as in the source (cells 99–103). No other model was added.

| Model | Settings | Features |
|---|---|---|
| XGBoost | `max_depth=6`, `learning_rate=0.05`, `n_estimators=200`, `min_child_weight=2`, `scale_pos_weight=0.5`, `subsample=0.9`, `colsample_bytree=0.5`, `colsample_bylevel=0.8`, `reg_alpha=0.05`, `reg_lambda=0.1`, `max_delta_step=2`, `gamma=0.1`, `random_state=0` | 78 after selection (see below) |

### Preprocessing (source sections 6.1–6.9, same order)

1. Target `class`: `p`→1 (poisonous), `e`→0 (edible).
2. Drop 4 leaky features: `spore-print-color`, `stem-root`, `stem-surface`,
   `veil-color`.
3. Merge biased categories: `ring-type` z/m→o; `stem-color` f/b→o.
4. Missing fills: `cap-surface`, `gill-attachment`, `gill-spacing`→u;
   `veil-type`→p; `ring-type`→u. Missing left: 0.
5. One-hot encode the remaining 13 categorical features
   (`get_dummies`, `drop_first=True`, int) → encoded shape **(61,069, 83)**.
6. Stratified 80/20 split, seed 0 → X_train **(48,855, 82)**, X_test
   **(12,214, 82)** — exactly the shapes the task log quoted.
7. Box-Cox on the 3 numeric features (lambda fitted on train, reused on
   test): cap-diameter λ=0.1938, stem-height λ=0.5551, stem-width λ=0.3888.
   `stem-height`/`stem-width` get +0.001 first so zero values stay positive.
8. Drop features with Pearson |r| > 0.7 on the train set: `gill-color_f`,
   `gill-spacing_f`, `ring-type_f`, `stem-width` (4 columns) → final
   **78 features** for both train and test.

No hyperparameter tuning was done — the source ships fixed hyperparameters
and the rebuild keeps them. There is no tuning grid to report.

---

## 5. Results — claimed vs reproduced accuracy

The source file has no stored outputs, so the "Claimed" column below is the
claim **written as text** in the file's markdown inference cell (cell 104),
not a computed output. The "Reproduced" column is what this project measured
by running the code (train n=48,855, test n=12,214, seed 0). Metrics are for
class 1 (poisonous) as the positive class, as in the source.

| Set | Claimed accuracy (source file, written text) | Reproduced accuracy (this run) | Reproduced precision | Reproduced recall | Reproduced F1 | Reproduced ROC-AUC |
|---|---|---|---|---|---|---|
| Train | — not separately recorded in the file ("close to test") | **0.9811** | 0.9990 | 0.9669 | 0.9827 | 0.9996 |
| Test | **0.9772** ("about 98%") | **0.9811** | 0.9985 | 0.9674 | 0.9827 | 0.9995 |

Full table: `outputs/tables/model_comparison.csv`.

**What this means:** the source claim is **verified**. Test accuracy
reproduces at 0.9811 against a claimed 0.9772 (+0.39 percentage points);
precision 0.9985 vs claimed 0.9979, recall 0.9674 vs claimed 0.9609, F1 0.9827
vs claimed 0.979, ROC-AUC 0.9995 vs claimed 0.9995. Train accuracy (0.9811)
matches test accuracy (0.9811) to four decimals, so the source's "not
overfitting, metrics close together" statement holds too. The small gaps are
consistent with the library versions having moved on since March 2024
(xgboost 3.4.1 here vs the 2024 Kaggle image) and with run-to-run variation
(see the note below).

**Run-to-run variation (honest note).** An independent repeat run of the same
pipeline on this VM gave train 0.9769 / test 0.9780 — about 0.3–0.4 points
lower than the notebook run. XGBoost's multithreaded histogram building is
not bit-identical from run to run here, so repeated fits land within roughly
±0.4 points of each other. The numbers in this report are the ones from the
executed notebook itself, not the repeat run. The source claim (≈98%) sits
inside that band either way.

**Best test accuracy: 0.9811** (the only model). **Best ROC-AUC: 0.9995** (test).
**Best F1: 0.9827** (test, poisonous class).


## 6. Model validation

### 6.1 5-fold cross-validation (training set, n=48,855)

StratifiedKFold, 5 splits, shuffle, seed 0. Accuracy and F1 scored in a single
`cross_validate` pass. Full table: `outputs/tables/cv_table.csv`.

| Fold | CV Accuracy | CV F1 |
|---|---|---|
| 1 | 0.9751 | 0.9771 |
| 2 | 0.9739 | 0.9760 |
| 3 | 0.9764 | 0.9782 |
| 4 | 0.9808 | 0.9824 |
| 5 | 0.9755 | 0.9775 |
| **Mean** | **0.9763** | **0.9782** |
| **Std** | **0.0024** | **0.0022** |

**Reading:** CV accuracy (0.9763) is a little below the single test accuracy
(0.9811), and the folds are tight (std 0.0024) — the model is stable, and the
test split was slightly favourable rather than the model being unstable. The
honest generalisation estimate is the CV mean, ≈0.976, not the 0.981 test point.

### 6.2 Confusion matrices (rows = true, columns = predicted)

| Set | [[TN, FP], [FN, TP]] |
|---|---|
| Train (n=48,855) | [[21718, 27], [898, 26212]] |
| Test (n=12,214) | [[5426, 10], [221, 6557]] |

Chart: `outputs/figures/confusion_matrices.png`.
The dangerous error is the false negative — a poisonous mushroom called
edible. There are **221 of them in the test set** (3.3% of all poisonous
mushrooms) and 898 in train. False positives are rare (10 in test): the model
almost never calls an edible mushroom poisonous, but it does miss about 1 in
30 poisonous ones.

### 6.3 ROC-AUC

| Set | ROC-AUC |
|---|---|
| Train | 0.9996 |
| Test | **0.9995** |

Chart: `outputs/figures/roc_curves.png`. Discrimination is near-perfect on
both sets — but ROC-AUC hides the false-negative problem, because at the 0.5
threshold the model still misses 221 poisonous mushrooms. AUC is not the
safety metric here; recall on the poisonous class is.

### 6.4 Classification report (train and test)

Full table: `outputs/tables/classification_report.csv`.

| Set | Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|---|
| Train | Edible (0) | 0.9603 | 0.9988 | 0.9791 | 21,745 |
| Train | Poisonous (1) | 0.9990 | 0.9669 | 0.9827 | 27,110 |
| Test | Edible (0) | 0.9609 | 0.9982 | 0.9792 | 5,436 |
| Test | Poisonous (1) | 0.9985 | 0.9674 | 0.9827 | 6,778 |

**Key weakness:** recall for the poisonous class is 0.967 — the model misses
3.3% of poisonous mushrooms. For a food-safety decision that is the number
that matters most, and 221 missed poisonous mushrooms in a 12,214 test set is
not good enough to trust with real eating decisions (see Section 8).

### 6.5 Feature importance (XGBoost)

Full table: `outputs/tables/feature_importance.csv`. Chart:
`outputs/figures/feature_importance.png`.

| Rank | Feature | Importance |
|---|---|---|
| 1 | veil-type_u | 0.0255 |
| 2 | stem-color_w | 0.0253 |
| 3 | cap-color_r | 0.0251 |
| 4 | gill-attachment_p | 0.0234 |
| 5 | gill-color_y | 0.0228 |
| 6 | cap-color_e | 0.0228 |
| 7 | gill-attachment_f | 0.0225 |
| 8 | gill-color_w | 0.0224 |
| 9 | ring-type_o | 0.0221 |
| 10 | cap-surface_k | 0.0220 |

Importance is very flat across the 78 features (top value 0.0255, and the
20th is still 0.0160) — there is no dominant feature. That matches the source's
inference only loosely: the source names stem color (red/orange), cap surface
(fibrous), cap color (yellow), gill attachment (none) and ring presence as the
most important. The rebuild agrees that stem-color, cap-color, gill-attachment
and cap-surface rank near the top, but `veil-type_u` — a dummy for the
veil-type column that is 94.8% missing and was filled with `p` — ranks first,
which is a warning that the fill, not the biology, may be doing work there.

---

## 7. Graphs and tables

All files are generated by running the notebook. Figures are PNG (150 dpi);
tables are CSV.

### Figures — `outputs/figures/` (19 files)

| File | Content |
|---|---|
| `eda06_target_balance.png` | Target bar chart (33,888 poisonous vs 27,181 edible) |
| `eda09_numeric_histograms.png` | Histograms of cap-diameter, stem-height, stem-width |
| `eda10_numeric_boxplots.png` | Boxplots of the 3 numeric features |
| `eda16_poison_rate_cap_shape.png` | Poison rate by cap-shape |
| `eda17_poison_rate_cap_color.png` | Poison rate by cap-color |
| `eda18_poison_rate_cap_surface.png` | Poison rate by cap-surface |
| `eda19_poison_rate_gill_color.png` | Poison rate by gill-color |
| `eda20_poison_rate_ring_type.png` | Poison rate by ring-type |
| `eda21_poison_rate_habitat.png` | Poison rate by habitat |
| `eda22_poison_rate_spore_print.png` | Poison rate by spore-print-color (leaky feature) |
| `eda23_poison_rate_gill_spacing.png` | Poison rate by gill-spacing |
| `eda24_numeric_means_by_class.png` | Mean numeric value by class |
| `eda25_numeric_by_class.png` | KDE distributions by class (3 numeric features) |
| `eda26_numeric_box_by_class.png` | Boxplots by class (3 numeric features) |
| `eda28_numeric_corr_heatmap.png` | Correlation heatmap (numeric + target) |
| `boxcox_distributions.png` | Before/after Box-Cox histograms (train set) |
| `confusion_matrices.png` | Confusion matrices, train and test |
| `roc_curves.png` | ROC curves, train and test |
| `feature_importance.png` | XGBoost feature importance, top 20 |

### Tables — `outputs/tables/` (28 files)

| File | Content |
|---|---|
| `dataset_summary_numeric.csv` | Descriptive statistics (`describe()`, numeric) |
| `target_distribution.csv` | Target counts and percentages |
| `missing_values.csv` | NaN counts and % per column |
| `outliers_iqr.csv` | IQR outlier counts per numeric feature |
| `eda11_value_counts_cap.csv` | Value counts: cap-shape, cap-surface |
| `eda12_value_counts_cap_color_bruise.csv` | Value counts: cap-color, does-bruise-or-bleed |
| `eda13_value_counts_gill.csv` | Value counts: gill-attachment, gill-spacing, gill-color |
| `eda14_value_counts_stem_veil.csv` | Value counts: stem-root, stem-surface, stem-color, veil-type, veil-color |
| `eda15_value_counts_rest.csv` | Value counts: has-ring, ring-type, spore-print-color, habitat, season |
| `eda16_poison_rate_cap_shape.csv` | Counts and poison rate by cap-shape |
| `eda17_poison_rate_cap_color.csv` | Counts and poison rate by cap-color |
| `eda18_poison_rate_cap_surface.csv` | Counts and poison rate by cap-surface |
| `eda19_poison_rate_gill.csv` | Counts and poison rate by gill-attachment and gill-color |
| `eda20_poison_rate_ring.csv` | Counts and poison rate by has-ring and ring-type |
| `eda21_poison_rate_habitat_season.csv` | Counts and poison rate by habitat and season |
| `eda22_poison_rate_leaky.csv` | Counts and poison rate by the 4 dropped leaky features |
| `eda23_poison_rate_bruise_spacing_veil.csv` | Counts and poison rate by bruise/bleed, gill-spacing, veil-type |
| `eda29_poison_rate_summary.csv` | Poison-rate range per categorical feature, ranked |
| `eda30_missing_by_class.csv` | Missing counts per column, split by class |
| `group_means_by_class.csv` | Mean numeric value by class, with difference |
| `correlation_numeric.csv` | Correlation matrix (numeric features + target) |
| `split_shapes.csv` | Train/test sizes and class counts |
| `boxcox_lambdas.csv` | Box-Cox lambda per numeric feature |
| `dropped_features.csv` | Features dropped by the >0.7 correlation rule |
| `model_comparison.csv` | Accuracy, precision, recall, F1, ROC-AUC — train and test |
| `cv_table.csv` | 5-fold CV accuracy and F1 per fold, mean, std |
| `classification_report.csv` | Precision, recall, F1 per class, train and test |
| `feature_importance.csv` | XGBoost feature importance, all 78 features |

### Other files in this folder

| File | Content |
|---|---|
| `mushroom-classification-98.ipynb` | **The new notebook** — 50 cells (0 markdown, 50 code, 30 EDA code cells), executed, no errors |
| `mushroom-classification.ipynb` | **Not in this folder** — the original Kaggle notebook was moved to `../_source-archive/05-mushroom/` for audit only |
| `data/mushroom.csv` | The dataset (61,069 rows) |
| `REPORT.md` | This report |
| `README.md` | Short README with graphs, results table and how to run |

---

## 8. Limitations

1. **Hypothetical data, not real mushrooms.** The dataset describes
   hypothetical samples for 173 species, drawn from a 1981 field guide. A
   model that scores 98% here has never seen a real mushroom in the field.
2. **Not safe to eat by.** The test set still contains **221 false negatives**
   — poisonous mushrooms the model calls edible. Nobody should use this
   notebook to decide whether a real mushroom is safe to eat.
3. **Leakage was patched, not eliminated.** Four perfectly-predictive features
   were dropped and two biased categories merged, exactly as the source does.
   But near-leaky structure remains (habitat paths is 100% poisonous on
   n=360; the merged `ring-type_o` still contains the always-poisonous z
   category), so the 98% is partly a property of the dataset's construction.
4. **Extreme missingness, filled by guessing.** `veil-type` is 94.8% missing
   and was filled with `p` on the source's assumption that NaN means a
   data-entry mistake. The top feature importance (`veil-type_u`, 0.0255)
   may be an artefact of that fill rather than a real signal.
5. **Single test split, and run-to-run wobble.** The test set is one split of
   12,214 rows, and repeated XGBoost fits on this VM vary by ~0.3–0.4 points
   (Section 5). The 5-fold CV mean (0.9763) is the more honest estimate.
6. **No threshold tuning, no calibration, no external test set.** The 0.5
   decision threshold was not tuned — and for this problem the threshold
   should be tuned to push poisonous recall up, at the cost of precision.
   No separate population was used to check the model.
7. **Slow to re-run.** One XGBoost fit takes ~6 minutes on this VM and the
   full notebook (1 fit + 5 CV folds) took ~44 minutes. `n_jobs=-1` did not
   help much: the VM's shared CPU is the bottleneck.
8. **Source claim is text, not output.** The downloaded source file has no
   stored outputs, so the claimed numbers come from the author's written
   inference cell, which even contradicts itself on precision (99.79% vs
   99.71% in one bullet). The reproduction agrees with the claim within
   0.4 points on every metric, but it is a comparison against prose, not
   against a recorded run.

---

## 9. How to run

```bash
# 1. Go to this folder
cd 05-mushroom-classification-98

# 2. Use the project Python environment (xgboost, sklearn, pandas, matplotlib, seaborn, nbconvert)
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
  mushroom-classification-98.ipynb \
  --output mushroom-classification-98.ipynb \
  --ExecutePreprocessor.timeout=3600
```

The notebook reads `data/mushroom.csv` if present; if the file is missing it
downloads the dataset with the Kaggle CLI
(`vishalpnaik/mushroom-classification-edible-or-poisonous`). Running it
regenerates all files under `outputs/figures/` and `outputs/tables/`.
Runtime is about **45 minutes** on this VM (one XGBoost fit ≈ 6 minutes,
plus 5 cross-validation folds).

---

## 10. License / attribution

- **Source notebook** (Naik Vishal / vishalpnaik, Kaggle, published 2024-03-28):
  Apache License 2.0. Source: https://www.kaggle.com/code/vishalpnaik/mushroom-classification
- **Dataset:** Mushroom Classification: Edible or Poisonous?
  (`vishalpnaik/mushroom-classification-edible-or-poisonous`, Kaggle,
  CC0-1.0), originally the UCI secondary mushroom dataset.
- **This reproduction, EDA, validation and report:** new work for the
  GitHub 200-notebooks project, released under the same Apache 2.0 terms as
  the source. If you reuse this notebook, please credit the original Kaggle
  author (Naik Vishal) and link the source notebook above. This is a learning
  notebook — it must never be used to decide whether a real mushroom is safe
  to eat.
