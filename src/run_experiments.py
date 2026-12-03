"""Compare a from-scratch decision tree / random forest, sklearn models, an SVM and ensembles on two datasets."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from datasets import DATASETS
from decision_tree import DecisionTree, RandomForest

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
os.makedirs(OUT, exist_ok=True)
SEED = 42
MALIGNANT = 0


def with_imputer(est):
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("clf", est)])


def svm_pipe(**kw):
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                     ("clf", SVC(probability=True, random_state=SEED, **kw))])


def splits(X, y, groups, n=5):
    """Stratified folds; samples sharing a group (patient id) never straddle train and test."""
    g = np.arange(len(y)) if groups is None else np.asarray(groups)
    return list(StratifiedGroupKFold(n, shuffle=True, random_state=SEED).split(X, y, g))


def run(name):
    X, y, groups = DATASETS[name]()
    X, y = X.reset_index(drop=True), y.reset_index(drop=True)
    g = None if groups is None else np.asarray(groups)
    folds = splits(X, y, g)
    tr, te = splits(X, y, g)[0]                      # first fold = 20 % hold-out
    X_tr, X_te, y_tr, y_te = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
    inner = splits(X_tr, y_tr, None if g is None else g[tr])

    tree_gs = GridSearchCV(with_imputer(DecisionTreeClassifier(random_state=SEED)),
                           {"clf__max_depth": [2, 3, 4, 5, 6], "clf__min_samples_split": [2, 5, 10]},
                           cv=inner).fit(X_tr, y_tr)
    svm_gs = GridSearchCV(svm_pipe(), {"clf__kernel": ["linear", "rbf"], "clf__C": [0.1, 1, 10]},
                          cv=inner).fit(X_tr, y_tr)
    print(f"[{name}] tree: {tree_gs.best_params_} | svm: {svm_gs.best_params_}")

    rf, gb = RandomForestClassifier(300, random_state=SEED), GradientBoostingClassifier(random_state=SEED)
    svm_best = svm_gs.best_estimator_
    base = [("svm", svm_best), ("rf", with_imputer(rf)), ("gb", with_imputer(gb))]
    models = {
        "From-scratch tree (depth 3)": with_imputer(DecisionTree(max_depth=3)),
        "sklearn tree (tuned)": tree_gs.best_estimator_,
        "From-scratch random forest (100 trees)": with_imputer(RandomForest(100, max_depth=6, random_state=SEED)),
        "sklearn random forest": with_imputer(rf),
        "sklearn gradient boosting": with_imputer(gb),
        "SVM (tuned)": svm_best,
        "Soft voting (SVM + RF + GB)": VotingClassifier(base, voting="soft"),
        "Stacking (SVM + RF + GB -> LogReg)": StackingClassifier(
            base, final_estimator=LogisticRegression(max_iter=1000), cv=5),
    }

    rows, preds = [], {}
    for mname, m in models.items():
        r = cross_validate(m, X, y, cv=folds, scoring={
            "acc": "accuracy", "f1": "f1",
            "mal_recall": lambda est, Xt, yt: recall_score(yt, est.predict(Xt), pos_label=MALIGNANT)})
        m.fit(X_tr, y_tr)
        preds[mname] = m.predict(X_te)
        rows.append({"Model": mname,
                     "CV accuracy (5-fold)": f"{r['test_acc'].mean():.3f} +/- {r['test_acc'].std():.3f}",
                     "CV malignant recall": f"{r['test_mal_recall'].mean():.3f}",
                     "CV F1": f"{r['test_f1'].mean():.3f}",
                     "Hold-out accuracy": f"{(preds[mname] == y_te).mean():.3f}"})

    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    with open(os.path.join(OUT, f"results_{name}.txt"), "w") as f:
        f.write(f"dataset: {name} ({X.shape[0]} samples, {X.shape[1]} features)\n")
        f.write(f"tree params: {tree_gs.best_params_}\nsvm params: {svm_gs.best_params_}\n\n")
        f.write(table.to_string(index=False) + "\n\n")
        for mname, p in preds.items():
            f.write(f"== {mname}\n{classification_report(y_te, p, target_names=['malignant', 'benign'])}\n")

    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for ax, (mname, p) in zip(axes.ravel(), preds.items()):
        ConfusionMatrixDisplay(confusion_matrix(y_te, p), display_labels=["malignant", "benign"]).plot(
            ax=ax, colorbar=False)
        ax.set_title(mname, fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, f"confusion_matrices_{name}.png"), dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    for ds in DATASETS:
        run(ds)
