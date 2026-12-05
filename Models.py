"""Ready-made Decision Tree / Random Forest models, stored as plain numpy arrays.

Why this file exists: importing scikit-learn takes about 2 seconds, which made the game
slow to open. Training happens once (Algorithm.prepare, needs scikit-learn) and the trained
trees are saved to ai_models.npz. Opening the game then only loads that file, with numpy,
and never imports scikit-learn. Predictions are identical to scikit-learn's.
"""
import hashlib
from pathlib import Path

import numpy as np

FIELDS = ('classes_', 'left', 'right', 'feature', 'threshold', 'proba', 'roots')


class TreeEnsemble:
    # One tree = Decision Tree, many trees = Random Forest. Same predict / predict_proba API.
    def __init__(self, classes_, left, right, feature, threshold, proba, roots):
        self.classes_, self.left, self.right = classes_, left, right
        self.feature, self.threshold, self.proba, self.roots = feature, threshold, proba, roots

    @classmethod
    def from_sklearn(cls, model):
        trees = [e.tree_ for e in model.estimators_] if hasattr(model, 'estimators_') else [model.tree_]
        roots = np.cumsum([0] + [t.node_count for t in trees[:-1]])
        shift = lambda children, root: np.where(children >= 0, children + root, -1)
        left = np.concatenate([shift(t.children_left, r) for t, r in zip(trees, roots)])
        right = np.concatenate([shift(t.children_right, r) for t, r in zip(trees, roots)])
        feature = np.concatenate([t.feature for t in trees])            # negative = leaf
        threshold = np.concatenate([t.threshold for t in trees])
        value = np.concatenate([t.value[:, 0, :] for t in trees])
        total = value.sum(axis=1, keepdims=True)
        # Newer scikit-learn already stores fractions; older versions store counts.
        proba = value if np.allclose(total, 1) else value / total
        return cls(model.classes_, left, right, feature, threshold, proba, roots)

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float32)
        rows, total = np.arange(len(X)), 0
        for root in self.roots:
            node = np.full(len(X), root)
            while True:
                feature = self.feature[node]
                active = feature >= 0
                if not active.any():
                    break
                go_left = X[rows, np.maximum(feature, 0)] <= self.threshold[node]
                node = np.where(active, np.where(go_left, self.left[node], self.right[node]), node)
            total = total + self.proba[node]
        return total / len(self.roots)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def signature():
    # Models are only reused while Algorithm.py is unchanged (line endings do not matter).
    source = Path(__file__).with_name('Algorithm.py').read_bytes().replace(b'\r\n', b'\n')
    return hashlib.sha256(source).hexdigest()


def save(path, models, scores, weights):
    arrays = {'signature': np.array(signature()), 'scores': np.array(scores), 'weights': np.array(weights)}
    for i, model in enumerate(models):
        arrays.update({f'm{i}_{field}': getattr(model, field) for field in FIELDS})
    np.savez_compressed(path, **arrays)


def load(path):
    # Returns (models, scores, weights), or None if the file is missing, damaged or outdated.
    try:
        with np.load(path, allow_pickle=False) as f:
            if str(f['signature']) != signature():
                return None
            models = [TreeEnsemble(*[f[f'm{i}_{field}'] for field in FIELDS]) for i in range(2)]
            return models, f['scores'].tolist(), f['weights'].tolist()
    except Exception:
        return None
