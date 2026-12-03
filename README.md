# Breast Cancer Classification: Decision Tree (from scratch) vs SVM

[![CI](https://github.com/MSA-O1/breast-cancer-classification/actions/workflows/ci.yml/badge.svg)](https://github.com/MSA-O1/breast-cancer-classification/actions/workflows/ci.yml) **[Live demo](https://huggingface.co/spaces/haidymaher/breast-cancer-classifier)**

Classifying tumours as malignant or benign on the Breast Cancer Wisconsin (Diagnostic) dataset
(569 samples, 30 features; loaded via `sklearn.datasets.load_breast_cancer`).

Originally a university AI course project (phase 2); this repo is a cleaned-up, reproducible rewrite.

## What's here
- `src/decision_tree.py`: CART decision tree and a bagged random forest, both implemented from scratch in NumPy (vectorised split search, Gini/entropy, bootstrap sampling, random feature subsets, sklearn-compatible API).
- `src/run_experiments.py`: compares the scratch tree and forest, scikit-learn tree/forest/gradient boosting, a tuned SVM, and voting and stacking ensembles using stratified 5-fold CV. Hyper-parameters are tuned on the training split only; a stratified 80/20 hold-out is reported separately.
- `results/`: output table, per-class reports and confusion matrices.

## Results (seed 42)
| Model | CV accuracy (5-fold) | CV F1 | Hold-out accuracy |
|---|---|---|---|
| From-scratch decision tree (depth 3) | 0.921 +/- 0.021 | 0.937 | 0.939 |
| sklearn decision tree (tuned) | 0.905 +/- 0.032 | 0.925 | 0.895 |
| **From-scratch random forest (100 trees)** | 0.958 +/- 0.013 | 0.967 | 0.947 |
| sklearn random forest | 0.953 +/- 0.013 | 0.962 | 0.947 |
| sklearn gradient boosting | 0.949 +/- 0.024 | 0.960 | 0.956 |
| SVM (linear, C=0.1, standardised) | **0.975 +/- 0.017** | **0.981** | **0.982** |
| Soft voting (SVM + RF + GB) | 0.968 +/- 0.021 | 0.975 | 0.956 |
| Stacking (SVM + RF + GB -> LogReg) | 0.970 +/- 0.018 | 0.977 | 0.956 |

Takeaways:
- Bagging my own trees into a random forest lifts accuracy from about 92% to about 96% CV, and it matches scikit-learn's forest.
- The scaled linear SVM is still the best single model. This dataset is close to linearly separable, so the voting and stacking ensembles don't beat it; they land within one standard deviation.
- Single hold-out scores are noisy on 114 test samples, so the CV column is the one to trust.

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
