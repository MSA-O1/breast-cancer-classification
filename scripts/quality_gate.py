"""Fail the build if the model gets worse. Exit code 1 = gate failed."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_predict  # noqa: E402

import model  # noqa: E402

MIN_ACCURACY, MIN_RECALL_AT_TUNED_THRESHOLD = 0.95, 0.98

X, y = model.load_data()
cv = StratifiedKFold(5, shuffle=True, random_state=model.SEED)
p_mal = cross_val_predict(model.build_pipeline(), X, y, cv=cv, method="predict_proba")[:, model.MALIGNANT]
accuracy = float(np.mean((p_mal < 0.5) == (np.asarray(y) != model.MALIGNANT)))
threshold = model.tune_threshold(X, y)
mal = np.asarray(y) == model.MALIGNANT
recall = float(np.mean(p_mal[mal] >= threshold))
print(f"accuracy={accuracy:.3f} (min {MIN_ACCURACY}) | malignant recall at t={threshold}: {recall:.3f} (min {MIN_RECALL_AT_TUNED_THRESHOLD})")
sys.exit(0 if accuracy >= MIN_ACCURACY and recall >= MIN_RECALL_AT_TUNED_THRESHOLD else 1)
