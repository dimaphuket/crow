import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from scipy.stats import gmean
from collections import Counter


class CrowCounterClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, n_runs=100, crows=10, use_log=False, random_state=None):
        self.n_runs = n_runs
        self.crows = crows
        self.use_log = use_log
        self.random_state = random_state

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.class_priors_ = Counter(y)
        self.class_priors_ = {
            cls: count / len(y) for cls, count in self.class_priors_.items()
        }
        self.X_ = np.asarray(X)
        self.y_ = np.asarray(y)
        return self

    def predict(self, X):
        rng = np.random.default_rng(self.random_state)
        X = np.asarray(X)
        n_samples, n_features = X.shape

        votes = np.zeros((n_samples, len(self.classes_)))

        for run in range(self.n_runs):
            crow_indices = rng.choice(n_features, size=self.crows, replace=False)
            for i in range(n_samples):
                weighted_votes = []
                for j in crow_indices:
                    val = X[i, j]
                    if self.use_log:
                        val = np.log1p(val) if val > -1 else 0
                    idx = rng.random(len(self.X_)) < 0.5
                    selected_y = self.y_[idx]
                    if len(selected_y) == 0:
                        prediction = rng.choice(self.classes_)
                    else:
                        prediction = Counter(selected_y).most_common(1)[0][0]
                    weighted_votes.append(prediction)
                final = Counter(weighted_votes).most_common(1)[0][0]
                class_index = np.where(self.classes_ == final)[0][0]
                votes[i, class_index] += 1

        return self.classes_[np.argmax(votes, axis=1)]


class CrowCounterRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, n_runs=100, crows=10, use_log=False, random_state=None,
                 intelligent_crows=True, learning_crows=True):
        self.n_runs = n_runs
        self.crows = crows
        self.use_log = use_log
        self.random_state = random_state
        self.intelligent_crows = intelligent_crows
        self.learning_crows = learning_crows
        self.feature_scores_ = None

    def fit(self, X, y):
        rng = np.random.default_rng(self.random_state)
        X = np.asarray(X)
        y = np.asarray(y)
        n_samples, n_features = X.shape

        crow_probs = np.ones(n_features) / n_features
        results = []
        feature_success = np.zeros(n_features)

        for run in range(self.n_runs):
            if self.intelligent_crows:
                chosen = rng.choice(n_features, size=self.crows, replace=False, p=crow_probs)
            else:
                chosen = rng.choice(n_features, size=self.crows, replace=False)

            coefs = []
            for i in chosen:
                col = X[:, i]
                if self.use_log:
                    with np.errstate(divide='ignore', invalid='ignore'):
                        col = np.where(col > -1, np.log1p(col), 0)
                selection_mask = rng.random(n_samples) < 0.5
                selected = col[selection_mask]
                if len(selected) == 0 or np.any(np.isnan(selected)) or np.any(np.isinf(selected)):
                    coef = 1.0
                else:
                    coef = gmean(np.abs(selected[selected != 0])) if np.any(selected != 0) else 1.0
                coefs.append(coef)

            coefs = np.array(coefs)
            denom = coefs.mean() if len(coefs) > 0 else 1.0
            denom = denom if denom != 0 else 1.0
            preds = y / denom
            results.append(preds)

            if self.learning_crows:
                errors = np.abs(preds - y)
                avg_error = np.mean(errors)
                for i in chosen:
                    feature_success[i] += 1 / (avg_error + 1e-6)

        final_preds = np.mean(results, axis=0)
        self.feature_scores_ = feature_success
        self.mean_prediction_ = np.mean(final_preds)
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_prediction_)