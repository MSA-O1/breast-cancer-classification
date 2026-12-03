"""Decision tree classifier implemented from scratch with NumPy (CART, Gini / entropy)."""
import numpy as np


class _Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None, gain=0.0):
        self.feature, self.threshold = feature, threshold
        self.left, self.right = left, right
        self.value, self.gain = value, gain


def _impurity_from_counts(counts, criterion):
    """Impurity for rows of class counts, shape (m, n_classes)."""
    p = counts / counts.sum(axis=1, keepdims=True)
    if criterion == "gini":
        return 1.0 - np.sum(p ** 2, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.nansum(np.where(p > 0, p * np.log2(p), 0.0), axis=1)


class DecisionTree:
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
        return {"max_depth": self.max_depth, "min_samples_split": self.min_samples_split,
                "criterion": self.criterion, "max_features": self.max_features,
                "random_state": self.random_state}

    def set_params(self, **p):
        for k, v in p.items():
            setattr(self, k, v)
        return self

    def score(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y)))


class RandomForest:
    """Bagged ensemble of DecisionTree (bootstrap samples + random feature subsets, majority vote)."""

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

    def predict(self, X):
        votes = np.stack([t.predict(X) for t in self.trees_])           # (trees, samples)
        counts = np.stack([(votes == c).sum(axis=0) for c in self.classes_])
        return self.classes_[counts.argmax(axis=0)]

    def get_params(self, deep=True):
        return {"n_estimators": self.n_estimators, "max_depth": self.max_depth,
                "min_samples_split": self.min_samples_split, "max_features": self.max_features,
                "random_state": self.random_state}

    def set_params(self, **p):
        for k, v in p.items():
            setattr(self, k, v)
        return self

    def score(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y)))
