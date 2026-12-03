"""Production model: scaled linear SVM with calibrated probabilities and a recall-tuned threshold."""
import os

import joblib
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SEED = 42
MALIGNANT = 0  # in this dataset 0 = malignant, 1 = benign
TARGET_RECALL = 0.99
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "model.joblib")


def load_data():
    d = load_breast_cancer(as_frame=True)
    return d.data, d.target


def build_pipeline():
    return make_pipeline(StandardScaler(), SVC(kernel="linear", C=0.1, probability=True, random_state=SEED))


def tune_threshold(X, y, target_recall=TARGET_RECALL):
    """Largest P(malignant) cut-off that still catches `target_recall` of malignant cases.

    Uses out-of-fold probabilities, so the threshold is not fitted on data the model has seen.
    """
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    p_mal = cross_val_predict(build_pipeline(), X, y, cv=cv, method="predict_proba")[:, MALIGNANT]
    mal = np.asarray(y) == MALIGNANT
    for t in np.round(np.arange(0.99, 0.0, -0.01), 2):
        if np.mean(p_mal[mal] >= t) >= target_recall:
            return float(t)
    return 0.01


def train():
    X, y = load_data()
    threshold = tune_threshold(X, y)
    pipe = build_pipeline().fit(X, y)
    return {"pipeline": pipe, "threshold": threshold, "features": list(X.columns)}


def save(bundle, path=MODEL_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(bundle, path)


def load(path=MODEL_PATH):
    if not os.path.exists(path):
        save(train(), path)
    return joblib.load(path)


def predict_malignant_proba(bundle, X):
    return bundle["pipeline"].predict_proba(X[bundle["features"]])[:, MALIGNANT]


def contributions(bundle, x):
    """Per-feature contribution to the SVM decision score for one sample.

    For a linear model with mean-centred inputs this equals the exact SHAP value
    (coefficient * standardised feature value). Positive pushes towards benign.
    """
    scaler, svm = bundle["pipeline"].named_steps["standardscaler"], bundle["pipeline"].named_steps["svc"]
    z = scaler.transform(np.asarray(x, dtype=float).reshape(1, -1))[0]
    return svm.coef_[0] * z
