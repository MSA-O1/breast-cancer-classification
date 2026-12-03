"""Compare a from-scratch decision tree, sklearn tree and SVM on Breast Cancer Wisconsin (Diagnostic)."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from decision_tree import DecisionTree, RandomForest

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
os.makedirs(OUT, exist_ok=True)
SEED = 42

data = load_breast_cancer(as_frame=True)
X, y = data.data, data.target  # 0 = malignant, 1 = benign
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

# Hyper-parameters are tuned on the training split only, so the test split stays untouched.
tree_gs = GridSearchCV(DecisionTreeClassifier(random_state=SEED),
                       {"max_depth": [2, 3, 4, 5, 6], "min_samples_split": [2, 5, 10]}, cv=cv).fit(X_tr, y_tr)
svm_gs = GridSearchCV(make_pipeline(StandardScaler(), SVC()),
                      {"svc__kernel": ["linear", "rbf"], "svc__C": [0.1, 1, 10]}, cv=cv).fit(X_tr, y_tr)

svm = svm_gs.best_estimator_
rf = RandomForestClassifier(300, random_state=SEED)
gb = GradientBoostingClassifier(random_state=SEED)
models = {
    "From-scratch tree (depth 3)": DecisionTree(max_depth=3),
    "sklearn tree (tuned)": tree_gs.best_estimator_,
    "From-scratch random forest (100 trees)": RandomForest(100, max_depth=6, random_state=SEED),
    "sklearn random forest": rf,
    "sklearn gradient boosting": gb,
    "SVM (tuned)": svm,
    "Soft voting (SVM + RF + GB)": VotingClassifier(
        [("svm", make_pipeline(StandardScaler(), SVC(kernel="linear", C=0.1, probability=True, random_state=SEED))),
         ("rf", rf), ("gb", gb)], voting="soft"),
    "Stacking (SVM + RF + GB -> LogReg)": StackingClassifier(
        [("svm", make_pipeline(StandardScaler(), SVC(kernel="linear", C=0.1, probability=True, random_state=SEED))),
         ("rf", rf), ("gb", gb)], final_estimator=LogisticRegression(max_iter=1000), cv=5),
}
print("tree params:", tree_gs.best_params_, "| svm params:", svm_gs.best_params_)

rows, preds = [], {}
for name, m in models.items():
    r = cross_validate(m, X, y, cv=cv, scoring=["accuracy", "f1"])
    m.fit(X_tr, y_tr)
    preds[name] = m.predict(X_te)
    rows.append({"Model": name,
                 "CV accuracy (5-fold)": f"{r['test_accuracy'].mean():.3f} +/- {r['test_accuracy'].std():.3f}",
                 "CV F1": f"{r['test_f1'].mean():.3f}",
                 "Test accuracy": f"{(preds[name] == y_te).mean():.3f}"})

table = pd.DataFrame(rows)
print(table.to_string(index=False))
with open(os.path.join(OUT, "results.txt"), "w") as f:
    f.write(f"tree params: {tree_gs.best_params_}\nsvm params: {svm_gs.best_params_}\n\n")
    f.write(table.to_string(index=False) + "\n\n")
    for name, p in preds.items():
        f.write(f"== {name}\n{classification_report(y_te, p, target_names=data.target_names)}\n")

fig, axes = plt.subplots(2, 4, figsize=(18, 8))
for ax, (name, p) in zip(axes.ravel(), preds.items()):
    ConfusionMatrixDisplay(confusion_matrix(y_te, p), display_labels=data.target_names).plot(ax=ax, colorbar=False)
    ax.set_title(name, fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "confusion_matrices.png"), dpi=130)
