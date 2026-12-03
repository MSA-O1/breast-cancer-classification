import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.tree import DecisionTreeClassifier

from decision_tree import DecisionTree, RandomForest


def test_scratch_tree_matches_sklearn_closely():
    X, y = load_breast_cancer(return_X_y=True)
    mine = DecisionTree(max_depth=3).fit(X, y).score(X, y)
    ref = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X, y).score(X, y)
    assert abs(mine - ref) < 0.03


def test_tree_perfectly_separates_trivial_data():
    X = np.array([[0.0], [1.0], [2.0], [10.0], [11.0], [12.0]])
    y = np.array([0, 0, 0, 1, 1, 1])
    assert DecisionTree(max_depth=1).fit(X, y).score(X, y) == 1.0


def test_forest_is_deterministic_and_beats_chance():
    X, y = load_breast_cancer(return_X_y=True)
    a = RandomForest(10, random_state=1).fit(X, y).predict(X)
    b = RandomForest(10, random_state=1).fit(X, y).predict(X)
    assert np.array_equal(a, b)
    assert np.mean(a == y) > 0.9
