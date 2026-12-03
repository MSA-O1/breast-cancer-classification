"""Class imbalance on the CDC Diabetes data: class weights and a tuned decision threshold.

The threshold is chosen on out-of-fold predictions inside the training split (target: 80 % recall on diabetes) and then
evaluated on a hold-out fold it has never seen. Metrics that ignore imbalance (accuracy) are not used.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, fbeta_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from datasets import DATASETS
from run_experiments import OUT, SEED, scaled, splits, with_imputer

TARGET_RECALL = 0.80
POS = 0  # diabetes


def tuned_threshold(y_pos, p, target=TARGET_RECALL):
    """Highest P(diabetes) cut-off that still reaches `target` recall."""
    _, recall, thr = precision_recall_curve(y_pos, p)
    return float(thr[np.flatnonzero(recall[:-1] >= target).max()])


def main():
    X, y, _ = DATASETS["cdc_diabetes"]["load"]()
    X, y = X.reset_index(drop=True), y.reset_index(drop=True)
    tr, te = splits(X, y, None)[0]
    X_tr, X_te, y_tr, y_te = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
    pos_tr, pos_te = (y_tr == POS).to_numpy(), (y_te == POS).to_numpy()
    inner = StratifiedKFold(5, shuffle=True, random_state=SEED)

    models = {
        "Logistic regression": scaled(LogisticRegression(max_iter=1000)),
        "Logistic regression + class weights": scaled(LogisticRegression(max_iter=1000, class_weight="balanced")),
        "Hist. gradient boosting": with_imputer(HistGradientBoostingClassifier(random_state=SEED)),
        "Hist. gradient boosting + class weights": with_imputer(
            HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED)),
    }

    rows, curves = [], {}
    for name, m in models.items():
        p_oof = cross_val_predict(m, X_tr, y_tr, cv=inner, method="predict_proba")[:, POS]
        t = tuned_threshold(pos_tr, p_oof)
        m.fit(X_tr, y_tr)
        p = m.predict_proba(X_te)[:, POS]
        curves[name] = precision_recall_curve(pos_te, p)[:2]
        at_default, at_tuned = p >= 0.5, p >= t
        rows.append({
            "Model": name,
            "ROC-AUC": f"{roc_auc_score(pos_te, p):.3f}",
            "PR-AUC": f"{average_precision_score(pos_te, p):.3f}",
            "Recall @0.5": f"{recall_score(pos_te, at_default):.3f}",
            "Tuned cut-off": f"{t:.3f}",
            "Recall @tuned": f"{recall_score(pos_te, at_tuned):.3f}",
            "Precision @tuned": f"{precision_score(pos_te, at_tuned):.3f}",
            "F2 @tuned": f"{fbeta_score(pos_te, at_tuned, beta=2):.3f}",
            "Flagged @tuned": f"{at_tuned.mean():.1%}",
        })
        print(rows[-1], flush=True)

    table = pd.DataFrame(rows)
    base_rate = pos_te.mean()
    with open(os.path.join(OUT, "imbalance_cdc_diabetes.txt"), "w") as f:
        f.write(f"CDC Diabetes hold-out ({len(y_te)} rows, {base_rate:.1%} diabetes). Cut-off tuned on out-of-fold "
                f"predictions of the training split for {TARGET_RECALL:.0%} recall.\n\n{table.to_string(index=False)}\n")

    fig, ax = plt.subplots(figsize=(6, 5))
    for name, (prec, rec) in curves.items():
        ax.plot(rec, prec, label=name)
    ax.axhline(base_rate, color="grey", ls=":", label=f"no skill ({base_rate:.1%})")
    ax.set_xlabel("Recall (diabetes)")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-recall, CDC Diabetes hold-out")
    ax.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "imbalance_cdc_diabetes.png"), dpi=130)


if __name__ == "__main__":
    main()
