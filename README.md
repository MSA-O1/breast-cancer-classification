# Breast Cancer Classification: Decision Tree (from scratch) vs SVM

Classifying tumours as malignant or benign on the Breast Cancer Wisconsin (Diagnostic) dataset
(569 samples, 30 features; loaded via `sklearn.datasets.load_breast_cancer`).

Originally a university AI course project (phase 2); this repo is a cleaned-up, reproducible rewrite.

## What's here
- `src/decision_tree.py`: CART decision tree implemented from scratch in NumPy (Gini/entropy, max-depth and min-samples stopping, sklearn-compatible API).
- `src/run_experiments.py`: compares the scratch tree, a tuned scikit-learn tree and a tuned SVM using stratified 5-fold CV. Hyper-parameters are tuned on the training split only; a stratified 80/20 hold-out is reported separately.
- `results/`: output table, per-class reports and confusion matrices.

## Results (seed 42)
| Model | CV accuracy (5-fold) | CV F1 | Hold-out accuracy |
|---|---|---|---|
| From-scratch tree (depth 3) | 0.909 +/- 0.016 | 0.928 | 0.939 |
| sklearn tree (tuned: depth 2) | 0.905 +/- 0.032 | 0.925 | 0.895 |
| SVM (tuned: linear, C=0.1, standardised) | **0.975 +/- 0.017** | **0.981** | **0.982** |

Takeaways: the from-scratch tree matches scikit-learn's tree, and the scaled linear SVM clearly beats both
trees (about 97.5% vs about 91% CV). Single hold-out scores are noisy on 114 test samples, so the CV column is the one to trust.

## Run
```
pip install -r requirements.txt
cd src && python run_experiments.py
```
The from-scratch tree is intentionally simple (O(n^2 d) split search), so the run takes a few minutes.

## License
MIT, see [LICENSE](LICENSE).
