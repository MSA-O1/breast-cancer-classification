"""Dataset loaders. Labels are encoded as 0 = malignant, 1 = benign everywhere."""
import os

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


DATASETS = {"wdbc": load_wdbc, "wisconsin_original": load_wisconsin_original}
