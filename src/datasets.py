"""Dataset loaders. Labels are encoded so that 0 = the condition of interest (malignant / diabetes), 1 = the other class."""
import os
import urllib.request

import pandas as pd
from sklearn.datasets import load_breast_cancer

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
WISC_COLUMNS = ["id", "clump_thickness", "cell_size_uniformity", "cell_shape_uniformity", "marginal_adhesion",
                "epithelial_cell_size", "bare_nuclei", "bland_chromatin", "normal_nucleoli", "mitoses", "class"]


def load_wdbc():
    """Breast Cancer Wisconsin (Diagnostic): 569 samples, 30 numeric features. No patient ids available."""
    d = load_breast_cancer(as_frame=True)
    return d.data, d.target, None


def load_wisconsin_original():
    """Breast Cancer Wisconsin (Original), UCI: 699 samples, 9 features scored 1-10, 16 missing values.

    The sample code number repeats for some patients, so it is returned as `groups`
    to keep a patient's samples inside a single CV fold.
    """
    d = pd.read_csv(os.path.join(DATA_DIR, "breast-cancer-wisconsin.data"), names=WISC_COLUMNS, na_values="?")
    y = (d["class"] == 2).astype(int)  # 2 = benign -> 1, 4 = malignant -> 0
    return d.drop(columns=["id", "class"]), y, d["id"]


CDC_URL = "https://archive.ics.uci.edu/static/public/891/data.csv"


def load_cdc_diabetes():
    """CDC Diabetes Health Indicators (UCI id 891): 253,680 survey rows, 21 features, 13.9 % have diabetes.

    The 13.5 MB CSV is downloaded from UCI on first use and cached in data/ (git-ignored).
    """
    path = os.path.join(DATA_DIR, "cdc_diabetes.csv")
    if not os.path.exists(path):
        os.makedirs(DATA_DIR, exist_ok=True)
        urllib.request.urlretrieve(CDC_URL, path)
    d = pd.read_csv(path)
    y = (d["Diabetes_binary"] == 0).astype(int)  # 1 diabetes -> 0 (condition of interest), 0 healthy -> 1
    return d.drop(columns=["ID", "Diabetes_binary"]), y, None


DATASETS = {
    "wdbc": {"load": load_wdbc, "names": ["malignant", "benign"]},
    "wisconsin_original": {"load": load_wisconsin_original, "names": ["malignant", "benign"]},
    "cdc_diabetes": {"load": load_cdc_diabetes, "names": ["diabetes", "no diabetes"]},
}
