# Breast Cancer Classification: Decision Tree (from scratch) vs SVM

[![CI](https://github.com/MSA-O1/breast-cancer-classification/actions/workflows/ci.yml/badge.svg)](https://github.com/MSA-O1/breast-cancer-classification/actions/workflows/ci.yml) **[Live demo](https://huggingface.co/spaces/haidymaher/breast-cancer-classifier)**

Classifying tumours as malignant or benign on the Breast Cancer Wisconsin (Diagnostic) dataset
(569 samples, 30 features; loaded via `sklearn.datasets.load_breast_cancer`).

Originally a university AI course project (phase 2); this repo is a cleaned-up, reproducible rewrite.

## What's here
- `src/decision_tree.py`: CART decision tree and a bagged random forest, both implemented from scratch in NumPy (vectorised split search, Gini/entropy, bootstrap sampling, random feature subsets, sklearn-compatible API).
- `src/datasets.py` and `src/run_experiments.py`: run on both datasets and compare the scratch tree and forest, scikit-learn tree/forest/gradient boosting, a tuned SVM, and voting and stacking ensembles using stratified 5-fold CV. Hyper-parameters are tuned on the training split only; a stratified 80/20 hold-out is reported separately.
- `data/`: the UCI Wisconsin Original data file.
- `results/`: per-dataset result tables, per-class reports and confusion matrices.

## Results (seed 42)
Same pipeline on two independent datasets. Positive class for recall is *malignant*. Folds are stratified, and on the
Original dataset they are also grouped by sample code number so one patient's repeated samples never straddle train and test.

### Dataset 1: Wisconsin Diagnostic (569 samples, 30 features)
| Model | CV accuracy (5-fold) | CV malignant recall | CV F1 | Hold-out accuracy |
|---|---|---|---|---|
| From-scratch tree (depth 3) | 0.930 +/- 0.015 | 0.908 | 0.944 | 0.912 |
| sklearn tree (tuned) | 0.930 +/- 0.018 | 0.895 | 0.945 | 0.912 |
| From-scratch random forest (100 trees) | 0.958 +/- 0.014 | 0.928 | 0.966 | 0.974 |
| sklearn random forest | 0.958 +/- 0.014 | 0.923 | 0.966 | 0.974 |
| sklearn gradient boosting | 0.960 +/- 0.014 | 0.923 | 0.968 | 0.974 |
| SVM (tuned) | 0.975 +/- 0.017 | 0.947 | 0.980 | 0.991 |
| Soft voting (SVM + RF + GB) | 0.968 +/- 0.012 | 0.937 | 0.975 | 0.982 |
| Stacking (SVM + RF + GB -> LogReg) | 0.972 +/- 0.014 | 0.946 | 0.977 | 0.982 |

### Dataset 2: Wisconsin Original (699 samples, 9 features scored 1-10, 16 missing values imputed)
| Model | CV accuracy (5-fold) | CV malignant recall | CV F1 | Hold-out accuracy |
|---|---|---|---|---|
| From-scratch tree (depth 3) | 0.930 +/- 0.005 | 0.917 | 0.946 | 0.933 |
| sklearn tree (tuned) | 0.939 +/- 0.006 | 0.932 | 0.953 | 0.940 |
| From-scratch random forest (100 trees) | 0.964 +/- 0.009 | 0.960 | 0.972 | 0.948 |
| sklearn random forest | 0.960 +/- 0.014 | 0.944 | 0.969 | 0.933 |
| sklearn gradient boosting | 0.954 +/- 0.012 | 0.948 | 0.965 | 0.940 |
| SVM (tuned) | 0.966 +/- 0.007 | 0.954 | 0.973 | 0.955 |
| Soft voting (SVM + RF + GB) | 0.964 +/- 0.010 | 0.952 | 0.972 | 0.948 |
| Stacking (SVM + RF + GB -> LogReg) | 0.964 +/- 0.010 | 0.952 | 0.972 | 0.948 |

Takeaways:
- Bagging my own trees into a random forest lifts accuracy by about 3 to 4 points over a single tree on both datasets, and matches scikit-learn's forest.
- On Diagnostic, the scaled linear SVM is clearly best (97.5% CV); the data is close to linearly separable, so ensembles don't beat it.
- On Original, the from-scratch random forest (96.4%) is level with the SVM (96.6%) within one standard deviation, so no model family wins everywhere.
- Single hold-out scores are noisy, so the CV columns are the ones to trust. Data: UCI Machine Learning Repository (Wisconsin Original, `data/`; Wisconsin Diagnostic via scikit-learn).

## Demo app
The live demo runs on a free Hugging Face Space (Gradio, `app/gradio_app.py`, auto-deployed from `main` by CI). A Streamlit version (`app/streamlit_app.py`, also used for the Docker image) serves the tuned SVM: pick a dataset example or upload a CSV, get P(malignant),
a per-feature contribution chart (exact SHAP values for a linear model), and an adjustable decision threshold.
The default threshold (0.08) is tuned on out-of-fold probabilities to catch 99% of malignant cases, trading extra false alarms for fewer missed cancers.
Educational demo only; not a medical device.

```
pip install -r requirements.txt
python scripts/train.py
streamlit run app/streamlit_app.py
```
Or with Docker (Streamlit): `docker build -t bc-app . && docker run -p 8501:8501 bc-app`

## CI
GitHub Actions (`.github/workflows/ci.yml`) runs on every push: ruff lint, pytest (scratch tree/forest vs scikit-learn, model sanity),
a quality gate (`scripts/quality_gate.py`: CV accuracy >= 0.95 and malignant recall >= 0.98 at the tuned threshold), and a Docker build.

## Run experiments
```
pip install -r requirements.txt
cd src && python run_experiments.py
```
The full run takes a minute or two.

## License
MIT, see [LICENSE](LICENSE).
