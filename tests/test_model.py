import numpy as np
import pytest

import model


@pytest.fixture(scope="module")
def bundle():
    return model.train()


def test_threshold_in_range(bundle):
    assert 0.0 < bundle["threshold"] < 1.0


def test_probabilities_valid(bundle):
    X, _ = model.load_data()
    p = model.predict_malignant_proba(bundle, X)
    assert p.shape == (len(X),) and np.all((p >= 0) & (p <= 1))


def test_contributions_are_linear_decision_score(bundle):
    X, _ = model.load_data()
    pipe = bundle["pipeline"]
    x = X.iloc[0].values
    score = pipe.decision_function(X.iloc[[0]])[0]
    c = model.contributions(bundle, x)
    assert c.shape == (30,)
    assert abs(c.sum() + pipe.named_steps["svc"].intercept_[0] - score) < 1e-6


def test_model_separates_classes(bundle):
    X, y = model.load_data()
    pred_malignant = model.predict_malignant_proba(bundle, X) >= 0.5
    assert np.mean(pred_malignant == (y.values == model.MALIGNANT)) > 0.95
