"""Compare from-scratch trees/forests, sklearn models, linear models and ensembles on three datasets.

Usage: python run_experiments.py [dataset ...]   (default: all)
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import (GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier,
                              StackingClassifier, VotingClassifier)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report, confusion_matrix, make_scorer,
                             recall_score)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from datasets import DATASETS
from decision_tree import DecisionTree, RandomForest, Subsample

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
os.makedirs(OUT, exist_ok=True)
SEED = 42
POS = 0  # class 0 is the condition of interest (malignant / diabetes)
LARGE = 50_000  # above this many rows SVMs and sklearn's exact gradient boosting are too slow
SCRATCH_SUBSET = 20_000  # rows the from-scratch models train on for large datasets


def with_imputer(est):
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("clf", est)])


def scaled(est):
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("clf", est)])


def splits(X, y, groups, n=5):
    """Stratified folds; samples sharing a group (patient id) never straddle train and test."""
    if groups is None:
        return list(StratifiedKFold(n, shuffle=True, random_state=SEED).split(X, y))
    return list(StratifiedGroupKFold(n, shuffle=True, random_state=SEED).split(X, y, np.asarray(groups)))


def small_models(X_tr, y_tr, inner):
    tree_gs = GridSearchCV(with_imputer(DecisionTreeClassifier(random_state=SEED)),
                           {"clf__max_depth": [2, 3, 4, 5, 6], "clf__min_samples_split": [2, 5, 10]},
                           cv=inner).fit(X_tr, y_tr)
    svm_gs = GridSearchCV(scaled(SVC(probability=True, random_state=SEED)),
                          {"clf__kernel": ["linear", "rbf"], "clf__C": [0.1, 1, 10]}, cv=inner).fit(X_tr, y_tr)
    rf, gb, svm = RandomForestClassifier(300, random_state=SEED), GradientBoostingClassifier(random_state=SEED), \
        svm_gs.best_estimator_
    base = [("svm", svm), ("rf", with_imputer(rf)), ("gb", with_imputer(gb))]
    models = {
        "From-scratch tree (depth 3)": with_imputer(DecisionTree(max_depth=3)),
        "sklearn tree (tuned)": tree_gs.best_estimator_,
        "From-scratch random forest (100 trees)": with_imputer(RandomForest(100, max_depth=6, random_state=SEED)),
        "sklearn random forest": with_imputer(rf),
        "sklearn gradient boosting": with_imputer(gb),
        "SVM (tuned)": svm,
        "Soft voting (SVM + RF + GB)": VotingClassifier(base, voting="soft"),
        "Stacking (SVM + RF + GB -> LogReg)": StackingClassifier(
            base, final_estimator=LogisticRegression(max_iter=1000), cv=5),
    }
    return models, f"tree {tree_gs.best_params_} | svm {svm_gs.best_params_}"


def large_models(X_tr, y_tr, inner):
    tree_gs = GridSearchCV(with_imputer(DecisionTreeClassifier(random_state=SEED)),
                           {"clf__max_depth": [3, 5, 8, 12]}, cv=inner[:2], n_jobs=-1).fit(X_tr, y_tr)
    rf = RandomForestClassifier(100, max_depth=12, min_samples_leaf=20, n_jobs=-1, random_state=SEED)
    hgb = HistGradientBoostingClassifier(random_state=SEED)
    lr = scaled(LogisticRegression(max_iter=1000))
    base = [("lr", lr), ("rf", with_imputer(rf)), ("hgb", with_imputer(hgb))]
    models = {
        f"From-scratch tree (depth 3, {SCRATCH_SUBSET // 1000}k-row subset)":
            with_imputer(Subsample(DecisionTree(max_depth=3), SCRATCH_SUBSET, SEED)),
        f"From-scratch random forest (50 trees, {SCRATCH_SUBSET // 1000}k-row subset)":
            with_imputer(Subsample(RandomForest(50, max_depth=6, random_state=SEED), SCRATCH_SUBSET, SEED)),
        "sklearn tree (tuned)": tree_gs.best_estimator_,
        "sklearn random forest": with_imputer(rf),
        "sklearn hist. gradient boosting": with_imputer(hgb),
        "Logistic regression (scaled)": lr,
        "Soft voting (LR + RF + HGB)": VotingClassifier(base, voting="soft"),
        "Stacking (LR + RF + HGB -> LogReg)": StackingClassifier(
            base, final_estimator=LogisticRegression(max_iter=1000), cv=3),
    }
    return models, f"tree {tree_gs.best_params_}"


def run(name):
    cfg = DATASETS[name]
    X, y, groups = cfg["load"]()
    X, y = X.reset_index(drop=True), y.reset_index(drop=True)
    g = None if groups is None else np.asarray(groups)
    folds = splits(X, y, g)
    tr, te = folds[0]                                   # first fold = 20 % hold-out
    X_tr, X_te, y_tr, y_te = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
    inner = splits(X_tr, y_tr, None if g is None else g[tr])

    models, params = (large_models if len(X) > LARGE else small_models)(X_tr, y_tr, inner)
    print(f"[{name}] {len(X)} rows | {params}")

    scoring = {"acc": "accuracy", "f1": "f1", "auc": "roc_auc",
               "rec": make_scorer(recall_score, pos_label=POS)}
    pos_name, neg_name = cfg["names"]
    rows, preds = [], {}
    for mname, m in models.items():
        r = cross_validate(m, X, y, cv=folds, scoring=scoring)
        m.fit(X_tr, y_tr)
        preds[mname] = m.predict(X_te)
        rows.append({"Model": mname,
                     "CV accuracy (5-fold)": f"{r['test_acc'].mean():.3f} +/- {r['test_acc'].std():.3f}",
                     f"CV {pos_name} recall": f"{r['test_rec'].mean():.3f}",
                     "CV ROC-AUC": f"{r['test_auc'].mean():.3f}",
                     "Hold-out accuracy": f"{(preds[mname] == y_te).mean():.3f}"})
        print(rows[-1], flush=True)

    table = pd.DataFrame(rows)
    with open(os.path.join(OUT, f"results_{name}.txt"), "w") as f:
        f.write(f"dataset: {name} ({X.shape[0]} samples, {X.shape[1]} features)\n")
        f.write(f"{params}\n\n{table.to_string(index=False)}\n\n")
        for mname, p in preds.items():
            f.write(f"== {mname}\n{classification_report(y_te, p, target_names=[pos_name, neg_name])}\n")

    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for ax, (mname, p) in zip(axes.ravel(), preds.items()):
        ConfusionMatrixDisplay(confusion_matrix(y_te, p), display_labels=[pos_name, neg_name]).plot(
            ax=ax, colorbar=False)
        ax.set_title(mname, fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, f"confusion_matrices_{name}.png"), dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    for ds in (sys.argv[1:] or DATASETS):
        run(ds)
