# Mushroom Classification — Edible or Poisonous?

Repo 05 of the GitHub 200-notebooks project.

A reproduction and extension of a Kaggle notebook, with a full 30-cell EDA,
model training and validation. The notebook has **code cells only — 0 markdown
cells** (per the project rule for this repo); all explanation lives in
`REPORT.md`.

Training and results are identical to the checked baseline (same split, seed 0,
same preprocessing, same XGBoost model with the source's exact hyperparameters).
Only the variable names were renamed consistently throughout the notebook, the
30 EDA cells were rebuilt as code cells, and validation was added. No new model
was added and nothing in the training pipeline was changed.

- **Source notebook:** https://www.kaggle.com/code/vishalpnaik/mushroom-classification
- **Source author:** Naik Vishal (vishalpnaik) — published 2024-03-28 — License: Apache 2.0
- **Dataset:** Mushroom Classification: Edible or Poisonous? (`vishalpnaik/mushroom-classification-edible-or-poisonous`, CC0-1.0) — 61,069 rows, 20 features, target `class` (p = poisonous, e = edible)
- **Notebook:** `mushroom-classification-98.ipynb` (50 cells: 0 markdown, 50 code, 30 EDA code cells — executed, no errors)
- **Full report:** `REPORT.md`

## Results (reproduced, XGBoost, seed 0)

The source file has no stored outputs; its claim is written as text in the
file (test accuracy 97.72%, precision 99.79%, recall 96.09%, F1 97.9%,
AUC 99.95%). The reproduction verifies it — test accuracy 0.9811 against a
claimed 0.9772.

| Set | n | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Train | 48,855 | 0.9811 | 0.9990 | 0.9669 | 0.9827 | 0.9996 |
| Test | 12,214 | **0.9811** | 0.9985 | 0.9674 | 0.9827 | 0.9995 |

5-fold CV (training set): accuracy 0.9763 ± 0.0024, F1 0.9782 ± 0.0022.
Top features are flat (veil-type_u 0.0255, stem-color_w 0.0253, cap-color_r 0.0251)
— no single dominant feature. Note the honest caveat: the test set still holds
221 false negatives (poisonous mushrooms called edible), so this must never be
used to judge a real mushroom.

![Target balance](outputs/figures/eda06_target_balance.png)

![Poison rate by cap-color](outputs/figures/eda17_poison_rate_cap_color.png)

![Poison rate by spore-print-color (leaky feature, dropped before modelling)](outputs/figures/eda22_poison_rate_spore_print.png)

![Numeric distributions by class](outputs/figures/eda25_numeric_by_class.png)

![Confusion matrices, train and test](outputs/figures/confusion_matrices.png)

![ROC curves, train and test](outputs/figures/roc_curves.png)

![XGBoost feature importance, top 20](outputs/figures/feature_importance.png)

## What's inside

- `mushroom-classification-98.ipynb` — clean notebook: 30 EDA code cells (EDA 1–EDA 30),
  preprocessing (leak-feature drop, bias merge, missing fills, one-hot, Box-Cox,
  correlation selection), XGBoost, validation (CV, confusion matrices, ROC,
  classification reports, feature importance)
- `data/mushroom.csv` — dataset (61,069 rows)
- `outputs/figures/` — 19 PNG charts
- `outputs/tables/` — 28 CSV tables (model comparison, CV, classification report, dataset summary, …)
- `REPORT.md` — complete report (claimed vs reproduced, validation, limitations)

## How to run

```bash
cd 05-mushroom-classification-98
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
  mushroom-classification-98.ipynb \
  --output mushroom-classification-98.ipynb \
  --ExecutePreprocessor.timeout=3600
```

Runs in about 45 minutes on this VM (one XGBoost fit ≈ 6 minutes, plus 5
cross-validation folds) and regenerates `outputs/figures/` and `outputs/tables/`.

## License / attribution

Source notebook by Naik Vishal, Apache 2.0:
https://www.kaggle.com/code/vishalpnaik/mushroom-classification

Dataset: Mushroom Classification: Edible or Poisonous? (CC0-1.0).

This reproduction is released under the same Apache 2.0 terms. Please credit
the original author when reusing it. This is a learning notebook — never use it
to decide whether a real mushroom is safe to eat.
