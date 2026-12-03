"""Decision tree classifier implemented from scratch with NumPy (CART, Gini / entropy)."""
import numpy as np


class _Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None, gain=0.0):
        self.feature, self.threshold = feature, threshold
        self.left, self.right = left, right
        self.value, self.gain = value, gain


def _impurity(y, n_classes, criterion):
    p = np.bincount(y, minlength=n_classes) / len(y)
    if criterion == "gini":
        return 1.0 - np.sum(p ** 2)
    p = p[p > 0]
    return -np.sum(p * np.log2(p))


class DecisionTree:
    def __init__(self, max_depth=3, min_samples_split=2, criterion="gini"):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.criterion = criterion
        self.root = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.classes_, y = np.unique(np.asarray(y), return_inverse=True)
        self.n_classes_ = len(self.classes_)
        self.root = self._build(X, y, 0)
        return self

    def _best_split(self, X, y):
        n, d = X.shape
        parent = _impurity(y, self.n_classes_, self.criterion)
        best = (0.0, None, None)
        for j in range(d):
            order = np.argsort(X[:, j])
            xs, ys = X[order, j], y[order]
            for i in range(1, n):
                if xs[i] == xs[i - 1]:
                    continue
                left, right = ys[:i], ys[i:]
                child = (len(left) * _impurity(left, self.n_classes_, self.criterion)
                         + len(right) * _impurity(right, self.n_classes_, self.criterion)) / n
                gain = parent - child
                if gain > best[0]:
                    best = (gain, j, (xs[i] + xs[i - 1]) / 2)
        return best

    def _build(self, X, y, depth):
        if depth < self.max_depth and len(y) >= self.min_samples_split and len(np.unique(y)) > 1:
            gain, j, t = self._best_split(X, y)
            if j is not None:
                mask = X[:, j] <= t
                return _Node(j, t, self._build(X[mask], y[mask], depth + 1),
                             self._build(X[~mask], y[~mask], depth + 1), gain=gain)
        return _Node(value=int(np.bincount(y, minlength=self.n_classes_).argmax()))

    def _predict_one(self, x):
        node = self.root
        while node.value is None:
            node = node.left if x[node.feature] <= node.threshold else node.right
        return node.value

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return self.classes_[[self._predict_one(x) for x in X]]

    # sklearn-compatible so it works with cross_validate / GridSearchCV
    def get_params(self, deep=True):
        return dict(max_depth=self.max_depth, min_samples_split=self.min_samples_split,
                    criterion=self.criterion)

    def set_params(self, **p):
        for k, v in p.items():
            setattr(self, k, v)
        return self

    def score(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y)))
