# Breast Cancer Classification: Decision Tree (from scratch) vs SVM

[![CI](https://github.com/MSA-O1/breast-cancer-classification/actions/workflows/ci.yml/badge.svg)](https://github.com/MSA-O1/breast-cancer-classification/actions/workflows/ci.yml) **[Live demo](https://huggingface.co/spaces/haidymaher/breast-cancer-classifier)**

Classifying tumours as malignant or benign on the Breast Cancer Wisconsin (Diagnostic) dataset
(569 samples, 30 features; loaded via `sklearn.datasets.load_breast_cancer`).

Originally a university AI course project (phase 2); this repo is a cleaned-up, reproducible rewrite.

## What's here
- `src/decision_tree.py`: CART decision tree and a bagged random forest, both implemented from scratch in NumPy (vectorised split search, Gini/entropy, bootstrap sampling, random feature subsets, sklearn-compatible API).
- `src/datasets.py` and `src/run_experiments.py`: run on all three datasets and compare the scratch tree and forest, scikit-learn tree/forest/gradient boosting, a tuned SVM, and voting and stacking ensembles using stratified 5-fold CV. Hyper-parameters are tuned on the training split only; a stratified 80/20 hold-out is reported separately.
- `data/`: the UCI Wisconsin Original data file (the 13.5 MB CDC file downloads on demand).
- `results/`: per-dataset result tables, per-class reports and confusion matrices.

## Results (seed 42)
The same pipeline on three datasets of increasing size. Folds are stratified (5-fold); on the Original dataset they are also grouped by
sample code number so one patient's repeated samples never straddle train and test. Hyper-parameters are tuned inside the training split only.

### 1. Wisconsin Diagnostic: 569 samples, 30 features (positive class: malignant)
| Model | CV accuracy (5-fold) | CV malignant recall | CV ROC-AUC | Hold-out accuracy |
|---|---|---|---|---|
| From-scratch tree (depth 3) | 0.914 +/- 0.024 | 0.864 | 0.923 | 0.921 |
| sklearn tree (tuned) | 0.928 +/- 0.023 | 0.878 | 0.907 | 0.939 |
| From-scratch random forest (100 trees) | 0.954 +/- 0.019 | 0.925 | 0.992 | 0.965 |
| sklearn random forest | 0.953 +/- 0.013 | 0.929 | 0.989 | 0.965 |
| sklearn gradient boosting | 0.949 +/- 0.024 | 0.906 | 0.993 | 0.956 |
| SVM (tuned) | 0.975 +/- 0.017 | 0.944 | 0.996 | 0.982 |
| Soft voting (SVM + RF + GB) | 0.968 +/- 0.021 | 0.939 | 0.995 | 0.991 |
| Stacking (SVM + RF + GB -> LogReg) | 0.970 +/- 0.018 | 0.939 | 0.995 | 0.991 |

### 2. Wisconsin Original: 699 samples, 9 features scored 1-10, 16 missing values imputed (positive class: malignant)
| Model | CV accuracy (5-fold) | CV malignant recall | CV ROC-AUC | Hold-out accuracy |
|---|---|---|---|---|
| From-scratch tree (depth 3) | 0.930 +/- 0.005 | 0.917 | 0.949 | 0.933 |
| sklearn tree (tuned) | 0.939 +/- 0.006 | 0.932 | 0.944 | 0.940 |
| From-scratch random forest (100 trees) | 0.964 +/- 0.009 | 0.960 | 0.992 | 0.948 |
| sklearn random forest | 0.960 +/- 0.014 | 0.944 | 0.992 | 0.933 |
| sklearn gradient boosting | 0.954 +/- 0.012 | 0.948 | 0.992 | 0.940 |
| SVM (tuned) | 0.966 +/- 0.007 | 0.954 | 0.994 | 0.955 |
| Soft voting (SVM + RF + GB) | 0.964 +/- 0.010 | 0.952 | 0.993 | 0.948 |
| Stacking (SVM + RF + GB -> LogReg) | 0.964 +/- 0.010 | 0.952 | 0.993 | 0.948 |

### 3. CDC Diabetes Health Indicators: 253,680 survey rows, 21 features, 13.9% diabetes (positive class: diabetes)
A different clinical topic, added to test scale and class imbalance. SVMs and sklearn's exact gradient boosting do not scale to this size, so this set uses
histogram gradient boosting and logistic regression instead, and the from-scratch models train on a stratified 20,000-row subset (they are pure NumPy).
The data is downloaded from UCI on first use (`data/cdc_diabetes.csv`, git-ignored).
| Model | CV accuracy (5-fold) | CV diabetes recall | CV ROC-AUC | Hold-out accuracy |
|---|---|---|---|---|
| From-scratch tree (depth 3, 20k-row subset) | 0.861 +/- 0.001 | 0.032 | 0.776 | 0.862 |
| From-scratch random forest (50 trees, 20k-row subset) | 0.863 +/- 0.001 | 0.031 | 0.817 | 0.862 |
| sklearn tree (tuned) | 0.865 +/- 0.001 | 0.101 | 0.805 | 0.863 |
| sklearn random forest | 0.866 +/- 0.001 | 0.101 | 0.827 | 0.865 |
| sklearn hist. gradient boosting | 0.867 +/- 0.000 | 0.160 | 0.830 | 0.867 |
| Logistic regression (scaled) | 0.864 +/- 0.000 | 0.156 | 0.822 | 0.863 |
| Soft voting (LR + RF + HGB) | 0.867 +/- 0.000 | 0.134 | 0.829 | 0.867 |
| Stacking (LR + RF + HGB -> LogReg) | 0.866 +/- 0.001 | 0.211 | 0.829 | 0.866 |

Takeaways:
- Bagging my own trees into a random forest lifts accuracy or AUC over a single tree on every dataset, and matches scikit-learn's forest.
- On the small, nearly linearly separable breast-cancer data a scaled linear SVM is best or tied; on Original the from-scratch forest ties it.
- On the large survey data, accuracy is about 86% for every model because 86% of people are healthy, so ROC-AUC and recall are the numbers to read.
  Gradient boosting and the ensembles tie at about 0.83 AUC, and recall at the default 0.5 cutoff is low (3-21%), which the imbalance section below addresses.
- Single hold-out scores are noisy, so the CV columns are the ones to trust. Data: UCI Machine Learning Repository (Original and CDC Diabetes); Diagnostic via scikit-learn.

### Handling class imbalance (CDC Diabetes, 13.9% positive)
Accuracy is meaningless here (a model that says "healthy" for everyone gets 86%), so I compare class weights and a tuned decision threshold with
ROC-AUC, PR-AUC and recall/precision on the diabetes class. The cut-off is chosen on out-of-fold predictions inside the training split for 80% recall,
then evaluated on a 50,736-row hold-out it never saw (`src/imbalance_experiments.py`).

| Model | ROC-AUC | PR-AUC | Recall @0.5 | Tuned cut-off | Recall @tuned | Precision @tuned | F2 @tuned | Flagged @tuned |
|---|---|---|---|---|---|---|---|---|
| Logistic regression | 0.826 | 0.407 | 0.161 | 0.124 | 0.819 | 0.299 | 0.608 | 38.2% |
| Logistic regression + class weights | 0.827 | 0.406 | 0.781 | 0.464 | 0.818 | 0.300 | 0.608 | 38.0% |
| Hist. gradient boosting | 0.834 | 0.434 | 0.163 | 0.134 | 0.818 | 0.304 | 0.611 | 37.4% |
| Hist. gradient boosting + class weights | 0.834 | 0.434 | 0.808 | 0.493 | 0.816 | 0.306 | 0.612 | 37.1% |

- At the default 0.5 cut-off the unweighted models catch only about 16% of diabetes cases; class weights alone lift that to 78-81%.
- A tuned cut-off reaches the same operating point (about 82% recall, 30% precision, 37% of people flagged) and generalises: the 80% target chosen on training predictions gave 82% on unseen data.
- ROC-AUC and PR-AUC do not change with class weights, so weighting and threshold tuning move the operating point along the same ranking and do not improve the ranking itself.
  Gradient boosting ranks best (PR-AUC 0.434 against 0.406 for logistic regression), against a no-skill PR-AUC of 0.139.
- Cost of 82% recall: roughly 7 of every 10 flagged people do not have diabetes, which is acceptable for a first-stage screening test but not for a diagnosis.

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
