# Mushroom Classification — Edible or Poisonous?

Predict whether a mushroom is edible or poisonous from its cap, gills, stem, habitat and season — and lead with the model a human can actually check, not the biggest number.

## Results

| Model | Test accuracy | Precision | Recall (poisonous) | F1 | ROC-AUC | Avg precision |
|---|---|---|---|---|---|---|
| Random Forest | 0.9999 | 0.9999 | 1.0000 | 0.9999 | 1.0000 | 1.0000 |
| XGBoost | 0.9866 | 0.9886 | 0.9872 | 0.9879 | 0.9990 | 0.9992 |
| Logistic Regression | 0.8295 | 0.8559 | 0.8331 | 0.8443 | 0.8907 | 0.9139 |
| **Decision Tree (depth 4) — headline** | **0.7166** | **0.8840** | **0.5631** | **0.6880** | **0.7700** | **0.7863** |

- Test set: **12,214 held-out mushrooms** (6,778 poisonous, 55.5%).
- Honest headline: the depth-4 tree at **0.7166** — four questions a forager can actually follow. Its 5-fold CV accuracy is 0.7102, agreeing with the test score.
- The big models are not headlined: Random Forest 0.9999 (CV 1.0000) memorises via near-duplicate structure. Proof: removing its strongest feature (`cap-surface`) entirely leaves it unchanged at 0.9999 accuracy.
- Safety note, stated plainly: the tree's recall on poisonous is only 0.5631 — it calls 43.7% of poisonous mushrooms edible. This is a research demo, not a field guide.
- Final live demo in the notebook: **1/3 CORRECT** — the first poisonous mushroom is called edible, and an edible one is called poisonous with 0.944 confidence.

## Data

`mushroom.csv` — 61,069 mushrooms, 21 columns (cap, gills, stem, veil, ring, habitat, season). Four columns more than 80% empty are dropped before modelling (veil-type 94.8%, spore-print-color 89.6%, veil-color 87.9%, stem-root 84.4%). Three features of my own design are added: cap area, stem slenderness and cap–stem ratio. Poisonous rate by habitat runs from 1.000 (p, 360 rows) to 0.000 (u and w); by cap colour from 0.889 (red) to 0.208 (b).

![Cap diameter, stem height and stem width by class](figures/fig-size-shape-by-class.png)

![Confusion matrices, all four models](figures/fig-confusion-matrices.png)

![Decision Tree (depth 4) — a rule a forager can actually follow](figures/fig-decision-tree-depth4.png)

## Files

- `05-mushroom-github.ipynb` — the full analysis, 34 code cells, executed with stored outputs (0 errors). Loads the local CSV file, builds three features of its own, trains four models, validates with 5-fold CV and runs the leave-one-feature-out robustness test.
- `REPORT.md` — the complete report: gap, innovation, methodology, dataset, results, validation, prediction demo, future plan, references, and rerun notes.
- `figures/` — the notebook's own plot outputs: size/shape by class, confusion matrices, the depth-4 tree.

## Rerunning

Python 3.12.3 with NumPy, pandas, Matplotlib, Seaborn, scikit-learn and XGBoost. Place `mushroom.csv` in the same folder as the notebook and run it top to bottom — it regenerates `results_summary.csv`. All random seeds are fixed (`random_state=42`), so a rerun gives the same numbers.
