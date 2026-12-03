"""Decision tree classifier implemented from scratch with NumPy (CART, Gini / entropy)."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


class _Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None, gain=0.0, proba=None):
        self.feature, self.threshold = feature, threshold
        self.proba = proba
        self.left, self.right = left, right
        self.value, self.gain = value, gain


def _impurity_from_counts(counts, criterion):
    """Impurity for rows of class counts, shape (m, n_classes)."""
    p = counts / counts.sum(axis=1, keepdims=True)
    if criterion == "gini":
        return 1.0 - np.sum(p ** 2, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.nansum(np.where(p > 0, p * np.log2(p), 0.0), axis=1)


class DecisionTree(ClassifierMixin, BaseEstimator):
    def __init__(self, max_depth=3, min_samples_split=2, criterion="gini", max_features=None, random_state=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.criterion = criterion
        self.max_features = max_features  # None = all, "sqrt", or an int
        self.random_state = random_state
        self.root = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.classes_, y = np.unique(np.asarray(y), return_inverse=True)
        self.n_classes_ = len(self.classes_)
        self._rng = np.random.default_rng(self.random_state)
        self.root = self._build(X, y, 0)
        return self

    def _n_features_to_try(self, d):
        if self.max_features == "sqrt":
            return max(1, int(np.sqrt(d)))
        return d if self.max_features is None else min(d, int(self.max_features))

    def _best_split(self, X, y):
        n, d = X.shape
        onehot = np.eye(self.n_classes_)[y]
        total = onehot.sum(axis=0)
        parent = _impurity_from_counts(total[None, :], self.criterion)[0]
        best = (0.0, None, None)
        feats = self._rng.choice(d, self._n_features_to_try(d), replace=False)
        for j in feats:
            order = np.argsort(X[:, j], kind="stable")
            xs = X[order, j]
            left = np.cumsum(onehot[order], axis=0)[:-1]      # counts for split after row i
            right = total - left
            nl = np.arange(1, n)
            child = (nl * _impurity_from_counts(left, self.criterion)
                     + (n - nl) * _impurity_from_counts(right, self.criterion)) / n
            gain = parent - child
            gain[xs[1:] == xs[:-1]] = -np.inf                  # can't split between equal values
            i = int(np.argmax(gain))
            if gain[i] > best[0]:
                best = (float(gain[i]), int(j), (xs[i] + xs[i + 1]) / 2)
        return best

    def _build(self, X, y, depth):
        if depth < self.max_depth and len(y) >= self.min_samples_split and len(np.unique(y)) > 1:
            gain, j, t = self._best_split(X, y)
            if j is not None:
                mask = X[:, j] <= t
                return _Node(j, t, self._build(X[mask], y[mask], depth + 1),
                             self._build(X[~mask], y[~mask], depth + 1), gain=gain)
        counts = np.bincount(y, minlength=self.n_classes_)
        return _Node(value=int(counts.argmax()), proba=counts / counts.sum())

    def _leaf(self, x):
        node = self.root
        while node.proba is None:
            node = node.left if x[node.feature] <= node.threshold else node.right
        return node

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        return np.array([self._leaf(x).proba for x in X])



class RandomForest(ClassifierMixin, BaseEstimator):
    """Bagged ensemble of DecisionTree (bootstrap samples + random feature subsets, averaged class probabilities)."""

    def __init__(self, n_estimators=100, max_depth=6, min_samples_split=2, max_features="sqrt", random_state=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.random_state = random_state

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        self.classes_ = np.unique(y)
        rng = np.random.default_rng(self.random_state)
        self.trees_ = []
        for _ in range(self.n_estimators):
            idx = rng.integers(0, len(y), len(y))
            t = DecisionTree(self.max_depth, self.min_samples_split, "gini", self.max_features,
                             int(rng.integers(0, 2**31 - 1)))
            self.trees_.append(t.fit(X[idx], y[idx]))
        return self

    def predict_proba(self, X):
        return np.mean([t.predict_proba(X) for t in self.trees_], axis=0)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]



class Subsample(ClassifierMixin, BaseEstimator):
    """Wrap an estimator so it trains on a stratified random subset (keeps slow from-scratch models usable on big data)."""

    def __init__(self, estimator, n_samples=20000, random_state=0):
        self.estimator = estimator
        self.n_samples = n_samples
        self.random_state = random_state

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        rng = np.random.default_rng(self.random_state)
        if len(y) > self.n_samples:
            idx = np.concatenate([rng.choice(np.flatnonzero(y == c), int(round(self.n_samples * np.mean(y == c))),
                                             replace=False) for c in np.unique(y)])
            X, y = X[idx], y[idx]
        self.estimator.fit(X, y)
        self.classes_ = self.estimator.classes_
        return self

    def predict(self, X):
        return self.estimator.predict(X)

    def predict_proba(self, X):
        return self.estimator.predict_proba(X)

