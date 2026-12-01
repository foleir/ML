import numpy as np
from collections import Counter
from sklearn.base import BaseEstimator, ClassifierMixin


def _split_scores(feature_vector, target_vector, min_leaf=1):
    x = np.asarray(feature_vector, dtype=float)
    y = np.asarray(target_vector)
    order = np.argsort(x, kind='stable')
    x, y = x[order], y[order]
    n = len(x)
    positions = np.flatnonzero(x[:-1] != x[1:]) + 1
    positions = positions[(positions >= min_leaf) & (n - positions >= min_leaf)]
    thresholds = (x[positions - 1] + x[positions]) / 2
    positives = np.cumsum(y == 1)
    left = positives[positions - 1] / positions
    right = (positives[-1] - positives[positions - 1]) / (n - positions) if n else np.array([])
    ginis = -(positions * 2 * left * (1 - left) + (n - positions) * 2 * right * (1 - right)) / max(n, 1)
    return thresholds, ginis


def find_best_split(feature_vector, target_vector):
    thresholds, ginis = _split_scores(feature_vector, target_vector)
    if not len(thresholds):
        return thresholds, ginis, None, None
    best = np.flatnonzero(np.isclose(ginis, ginis.max(), rtol=0, atol=1e-14))[0]
    return thresholds, ginis, thresholds[best], ginis[best]


class DecisionTree(ClassifierMixin, BaseEstimator):
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        if any(t not in ('real', 'categorical') for t in feature_types):
            raise ValueError('There is unknown feature type')
        self._tree = {}

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        n = len(sub_y)
        node['class'] = Counter(sub_y).most_common(1)[0][0]
        node['type'] = 'terminal'
        self.depth_ = max(self.depth_, depth)
        min_leaf = self.min_samples_leaf or 1
        if (np.all(sub_y == sub_y[0]) or n < (self.min_samples_split or 2)
                or n < 2 * min_leaf or (self.max_depth is not None and depth >= self.max_depth)):
            return
        feature_best, threshold_best, gini_best, split = None, None, None, None
        for feature, feature_type in enumerate(self.feature_types):
            values = sub_X[:, feature]
            if feature_type == 'categorical':
                counts = Counter(values)
                positives = Counter(values[sub_y == 1])
                categories = sorted(counts, key=lambda k: (positives[k] / counts[k], k))
                categories_map = {k: i for i, k in enumerate(categories)}
                vector = np.array([categories_map[k] for k in values])
            else:
                vector = values.astype(float)
            thresholds, ginis = _split_scores(vector, sub_y, min_leaf)
            if not len(thresholds):
                continue
            best = np.flatnonzero(np.isclose(ginis, ginis.max(), rtol=0, atol=1e-14))[0]
            threshold, gini = thresholds[best], ginis[best]
            if gini_best is None or gini > gini_best + 1e-14:
                feature_best, gini_best = feature, gini
                split = vector < threshold
                threshold_best = threshold if feature_type == 'real' else [k for k in categories if categories_map[k] < threshold]
        if feature_best is None:
            return
        node['type'] = 'nonterminal'
        node['feature_split'] = feature_best
        if self.feature_types[feature_best] == 'real':
            node['threshold'] = threshold_best
        else:
            node['categories_split'] = threshold_best
        node['left_child'], node['right_child'] = {}, {}
        self._fit_node(sub_X[split], sub_y[split], node['left_child'], depth + 1)
        self._fit_node(sub_X[~split], sub_y[~split], node['right_child'], depth + 1)

    def _predict_node(self, x, node):
        if node['type'] == 'terminal':
            return node['class']
        feature = node['feature_split']
        if self.feature_types[feature] == 'real':
            left = float(x[feature]) < node['threshold']
        else:
            left = x[feature] in node['categories_split']
        return self._predict_node(x, node['left_child'] if left else node['right_child'])

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        self.classes_, encoded = np.unique(y, return_inverse=True)
        if len(self.classes_) > 2 or not len(y) or X.shape[1] != len(self.feature_types):
            raise ValueError('Invalid binary classification data')
        self.n_features_in_ = X.shape[1]
        self._tree = {}
        self.depth_ = 0
        self._fit_node(X, encoded, self._tree)
        return self

    def predict(self, X):
        return self.classes_[np.array([self._predict_node(x, self._tree) for x in np.asarray(X)], dtype=int)]
