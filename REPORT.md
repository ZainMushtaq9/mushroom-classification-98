# Mushroom Classification — Edible or Poisonous?

## 1. Title

Mushroom Classification — Edible or Poisonous? A Checkable Depth-4 Tree Against Models That Memorise

## 2. Abstract

This project predicts whether a mushroom is edible or poisonous from its cap, gills, stem, habitat and season, on 61,069 mushrooms. Four models were trained and compared on a held-out test set of 12,214 mushrooms: Random Forest, XGBoost, Logistic Regression and a depth-4 Decision Tree. The honest headline is the depth-4 decision tree — four questions a forager can actually follow in the field — with a test accuracy of **0.7166** (precision 0.8840, recall on poisonous 0.5631, F1 0.6880, ROC-AUC 0.7700). The big models score far higher (Random Forest 0.9999, XGBoost 0.9866), but on 61,000 near-perfectly separable rows those numbers say almost nothing about whether a model understands mushrooms, which is why this report leads with the checkable tree and proves the big models with a leave-one-feature-out robustness test: removing the strongest feature entirely leaves Random Forest unchanged at 0.9999 accuracy. All numbers below are taken from the executed notebook and `results_summary.csv`.

## 3. Gap

Mushroom data is famously separable — and that is the trap. A Random Forest at 0.9999 accuracy looks like a solved problem, but on rows that are near-duplicates of each other, a random train/test split puts almost-identical mushrooms on both sides, so the score measures memorisation, not understanding. The gap is a report that refuses to headline the biggest number: it leads with the model a human can actually check (a depth-4 tree at 0.7166), keeps the big models in the table for comparison, and runs a robustness test that shows whether the big score survives losing its strongest feature. A second gap is safety: a poisonous mushroom called edible is the dangerous error, so recall on poisonous — not accuracy — is the number that matters, and the honest headline tree is weak on exactly that number.

## 4. Innovation

- **The headline is the checkable model, not the biggest number.** The depth-4 decision tree (test accuracy 0.7166) is the headline because a human can follow its four questions and verify its reasoning. Random Forest 0.9999 stays in the table as a row, not as the claim.
- **A robustness test instead of a victory lap.** Retrain Random Forest with its strongest feature (`cap-surface`) removed entirely: accuracy stays 0.9999, F1 stays 0.9999. If the score barely moves, the model is not a one-feature trick — but it also shows the separability lives in the data's near-duplicate structure, not in any single column.
- **The dangerous error is named.** Recall on poisonous is reported next to accuracy for every model, and the tree's 0.5631 recall is stated as a safety caveat: the tree calls 43.7% of poisonous mushrooms edible.
- **Holes are dropped, not imputed.** Four columns are more than 80% empty (veil-type 94.8%, spore-print-color 89.6%, veil-color 87.9%, stem-root 84.4%) and are removed before any model sees them, instead of being filled with guesses.
- **Three features of my own:** cap area (cap diameter squared), stem slenderness (height / width) and cap–stem ratio.

## 5. Methodology

1. **Load** the local file `mushroom.csv` (61,069 rows, 21 columns).
2. **Explore** the data: target balance, missing rate per column, poisonous rate by cap colour, gill colour, habitat, bruising and ring.
3. **Clean:** drop the four columns more than 80% empty (veil-type, spore-print-color, veil-color, stem-root) — 61,069 rows × 17 columns remain. The 146 exact duplicate rows are noted and left in place (see Section 8).
4. **Build three features of my own:** `cap_area` (cap-diameter squared), `stem_slenderness` (stem-height / stem-width) and `cap_stem_ratio` (cap-diameter / stem-width).
5. **Split** 80/20, stratified, seed 42: train 48,855, test 12,214 (6,778 poisonous, 55.5%).
6. **Preprocess** inside each pipeline: median imputation + standard scaling for numeric columns, constant "unknown" imputation + one-hot encoding for categorical columns.
7. **Train** four models: Logistic Regression (max_iter 2000), Decision Tree (max depth 4), Random Forest (300 trees) and XGBoost — all seed 42.
8. **Validate** with 5-fold stratified cross-validation on the training data (accuracy, ROC-AUC, F1).
9. **Evaluate** on the test set: accuracy, precision, recall on poisonous, F1, ROC-AUC, average precision, classification report for the headline tree, confusion matrices for all four models.
10. **Robustness test:** drop the strongest raw column (`cap-surface`, importance 0.104), retrain Random Forest from scratch, and compare accuracy and F1 with and without it.
11. **Draw** the depth-4 tree and save the comparison to `results_summary.csv`.

## 6. Dataset

| Item | Value |
|---|---|
| File | `mushroom.csv` — 61,069 rows, 21 columns |
| Target | class: poisonous 33,888 (55.5%), edible 27,181 (44.5%); modelled as `target` 1 = poisonous, 0 = edible |
| Columns | cap-diameter, cap-shape, cap-surface, cap-color, does-bruise-or-bleed, gill-attachment, gill-spacing, gill-color, stem-height, stem-width, stem-root, stem-surface, stem-color, veil-type, veil-color, has-ring, ring-type, spore-print-color, habitat, season |
| Exact duplicate rows | 146 (noted, not removed — see Section 8) |
| Dropped (>80% empty) | veil-type 94.8%, spore-print-color 89.6%, veil-color 87.9%, stem-root 84.4% |
| Kept with missing values | stem-surface 62.4% empty, gill-spacing 41.0%, cap-surface 23.1%, gill-attachment 16.2% (imputed inside the pipelines) |
| Model columns | 19 (16 kept + 3 engineered) |
| Train / test | 48,855 / 12,214 (stratified, seed 42); test poisonous 6,778 |

Poisonous rate by cap colour: red 0.889, e 0.782, p 0.736, o 0.707, u 0.642, k 0.608, y 0.580, w 0.511, n 0.488, g 0.480, l 0.454, b 0.208. By habitat: p 1.000 (360 rows), g 0.687, h 0.652, d 0.544, m 0.511, l 0.388, u 0.000 (115), w 0.000 (353). By gill colour: e 0.738 down to b 0.256. Bruising barely separates (f 0.559, t 0.533); having a ring barely separates (t 0.605, f 0.538).

![Cap diameter, stem height and stem width by class](figures/fig-size-shape-by-class.png)

## 7. Results

All numbers below come from the executed notebook outputs and `results_summary.csv`. Nothing is estimated or rounded beyond the four decimals shown.

### Cross-validation (5-fold, training data only)

| Model | CV accuracy | CV ROC-AUC | CV F1 |
|---|---|---|---|
| Random Forest | 1.0000 | 1.0000 | 1.0000 |
| XGBoost | 0.9848 | 0.9990 | 0.9863 |
| Logistic Regression | 0.8283 | 0.8909 | 0.8427 |
| Decision Tree (depth 4) | 0.7102 | 0.7689 | 0.6790 |

### Held-out test results (n = 12,214; 6,778 poisonous)

| Model | Accuracy | Precision | Recall (poisonous) | F1 | ROC-AUC | Avg precision |
|---|---|---|---|---|---|---|
| Random Forest | 0.9999 | 0.9999 | 1.0000 | 0.9999 | 1.0000 | 1.0000 |
| XGBoost | 0.9866 | 0.9886 | 0.9872 | 0.9879 | 0.9990 | 0.9992 |
| Logistic Regression | 0.8295 | 0.8559 | 0.8331 | 0.8443 | 0.8907 | 0.9139 |
| **Decision Tree (depth 4) — headline** | **0.7166** | **0.8840** | **0.5631** | **0.6880** | **0.7700** | **0.7863** |

The headline is the depth-4 tree at **0.7166 test accuracy**. Read the recall (poisonous) column: a poisonous mushroom called edible is the dangerous error. The tree's recall on poisonous is only 0.5631 — it calls 43.7% of poisonous mushrooms edible — so the honest headline comes with an honest caveat: this tree is checkable, but it is not safe enough to trust in the field.

### Headline model in detail — Decision Tree (depth 4) classification report (test set)

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| Edible (0) | 0.6250 | 0.9078 | 0.7403 | 5,436 |
| Poisonous (1) | 0.8840 | 0.5631 | 0.6880 | 6,778 |
| **Accuracy** | | | **0.7166** | **12,214** |
| Macro avg | 0.7545 | 0.7355 | 0.7142 | 12,214 |
| Weighted avg | 0.7687 | 0.7166 | 0.7113 | 12,214 |

![Confusion matrices, all four models](figures/fig-confusion-matrices.png)

### The robustness test

Strongest raw columns by Random Forest importance (summed over one-hot parts): cap-surface 0.104, gill-attachment 0.096, gill-color 0.075, stem-color 0.075, stem-surface 0.074, gill-spacing 0.069, stem 0.066, stem-width 0.064.

| Condition | Accuracy | F1 |
|---|---|---|
| With `cap-surface` | 0.9999 | 0.9999 |
| Without `cap-surface` | 0.9999 | 0.9999 |

Removing the strongest feature entirely leaves Random Forest unchanged at 0.9999 accuracy. The score is not a one-feature trick — the separability is spread across the columns and the near-duplicate rows, which is why the 0.9999 is not headlined.

### The depth-4 tree, drawn out

Four questions, then a decision. If its test score is close to the big models, it is the model I would hand to a human — because a human can check its reasoning. Its test score is 0.7166, well below the big models, so the honest reading is: the tree is the checkable model, the forest is the accurate one, and neither should be used as a field guide.

![Decision Tree (depth 4) — a rule a forager can actually follow](figures/fig-decision-tree-depth4.png)

## 8. Validation

- **Cross-validation:** 5-fold stratified CV on the 48,855 training rows. The headline tree scores CV accuracy 0.7102 (ROC-AUC 0.7689, F1 0.6790) against test accuracy 0.7166 — CV and test agree within 0.007. Random Forest scores CV 1.0000 on all three metrics, which is the red flag, not the reassurance: a perfect CV on this data says the folds contain near-duplicates of each other.
- **Train/test gap:** Logistic Regression −0.0008 (train 0.8287, test 0.8295), Decision Tree −0.0017 (train 0.7148, test 0.7166), Random Forest +0.0001 (train 1.0000, test 0.9999), XGBoost +0.0003 (train 0.9869, test 0.9866). Every gap is near zero.
- **Overfit / underfit verdict:** neither, by the gap — but the gap is not the whole story here. The headline tree underfits the task (0.7166 with four questions cannot capture the interactions the forest uses), while the forest's 0.9999 is memorisation via near-duplicate structure: 146 exact duplicate rows exist in the raw file and were not removed, and far more rows are near-duplicates that a random split cannot separate. The honest statement is that the random-split evaluation cannot distinguish "understands mushrooms" from "remembers mushrooms" for the big models, which is why the tree is the headline.
- **Data quality:** the four >80%-empty columns were dropped before modelling; remaining missing values are imputed inside the pipelines (median for numbers, "unknown" for categories); 146 exact duplicate rows are present in the raw file and were not removed — removing them would change the test score by at most a few rows, but they are part of why the forest's 0.9999 is not trusted as a headline.

## 9. Final prediction demo

The last notebook cell runs the headline model (Decision Tree, depth 4) live on 3 held-out test rows, chosen by a fixed rule — the first poisonous row and the first two edible rows in test order:

| # | Predicted | True | P(poisonous) | Verdict |
|---|---|---|---|---|
| 1 (first poisonous test row) | edible (0) | poisonous (1) | 0.391 | WRONG |
| 2 (first edible test row) | edible (0) | edible (0) | 0.391 | CORRECT |
| 3 (second edible test row) | poisonous (1) | edible (0) | 0.944 | WRONG |

**Correct: 1 / 3.** The demo is the caveat in miniature: the first poisonous mushroom is called edible, and an edible mushroom is called poisonous with 0.944 confidence. A model that is wrong on 2 of 3 single-row checks — including the dangerous error — is not a field guide, however checkable its rules are.

## 10. Future plan

1. **A leakage-proof split:** group near-duplicate rows (exact and near matches on the categorical columns) and split by group, so the test set measures understanding instead of memory. Re-score the forest under that split before quoting any number near 0.9999 again.
2. **A better checkable model:** a depth-6 to depth-8 tree, or a small rule list, tuned for recall on poisonous with a cost on the dangerous error — and report the recall trade-off explicitly.
3. **Fix the dangerous error directly:** class-weighted training or a lower decision threshold for "poisonous", with the false-alarm cost stated next to it.
4. **Feature pruning:** drop the six zero-gain-style columns the forest ignores and re-check CV and test accuracy; keep only what the model uses.
5. **External check:** test the tree on a second mushroom collection, since all current numbers come from one file with one split.
6. **Never a field guide:** whatever the score, state the recall-on-poisonous limit next to it — a foraging tool that misses 43.7% of poisonous mushrooms is a research demo, not advice.

## 11. References

- Mushroom dataset — 61,069 mushrooms with cap, gill, stem, veil, ring, habitat and season attributes and an edible/poisonous label; shipped here as the local file `mushroom.csv`.
- Scikit-learn — LogisticRegression, DecisionTreeClassifier, RandomForestClassifier, StratifiedKFold cross-validation, plot_tree, classification metrics.
- XGBoost — gradient-boosted trees (XGBClassifier).
- NumPy / pandas / Matplotlib / Seaborn — numerical work, data handling and figures.

## 12. Reproducibility

- **Notebook:** `05-mushroom-github.ipynb` — 34 code cells, all executed with stored outputs (execution counts 1–34, 0 errors). Run top to bottom; it regenerates `results_summary.csv` from the local CSV file.
- **Files needed in the same folder:** `mushroom.csv` (61,069 rows, 21 columns). The notebook loads the local file only — no download step and no external data path.
- **Environment:** Python 3.12.3; NumPy, pandas, Matplotlib, Seaborn, scikit-learn, XGBoost. Random seeds are fixed (`random_state=42`) for the split, the models and cross-validation, so a rerun gives the same numbers.
- **Split rule (exact):** after dropping the four >80%-empty columns (61,069 rows × 17 columns, plus 3 engineered features = 19 model columns), an 80/20 stratified split, seed 42 — train 48,855, test 12,214 (6,778 poisonous). CV is 5-fold stratified on the training data.
- **Expected outputs:** Decision Tree (depth 4) test accuracy 0.7166, CV accuracy 0.7102; Random Forest test 0.9999, CV 1.0000; XGBoost test 0.9866; Logistic Regression test 0.8295; robustness test with/without `cap-surface` both 0.9999; final demo 1/3 correct.
- **Figures:** all figures in `figures/` are the notebook's own stored plot outputs, extracted unchanged.
