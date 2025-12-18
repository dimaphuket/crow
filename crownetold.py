from sklearn.base import BaseEstimator, RegressorMixin, ClassifierMixin
from sklearn.utils.validation import check_X_y, check_array
from scipy.stats import gmean
import numpy as np


class CrowCounterRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, n_runs=100, min_crows=5, max_crows=15, random_state=None, use_log=True):
        self.n_runs = n_runs
        self.min_crows = min_crows
        self.max_crows = max_crows
        self.random_state = random_state
        self.use_log = use_log

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        rng = np.random.RandomState(self.random_state)

        n_features = X.shape[1]
        coefs = []
        errors = []
        crow_memory = np.zeros(n_features)

        for _ in range(self.n_runs):
            coef = []
            local_errors = []

            for i in range(n_features):
                if self.use_log:
                    offset = -np.min(X[:, i]) + 1e-6 if np.min(X[:, i]) < 0 else 0
                    col = np.log1p(X[:, i] + offset)
                else:
                    col = X[:, i]

                n_crows = rng.randint(self.min_crows, self.max_crows + 1)
                idx = rng.choice(len(col), n_crows, replace=True)

                kept = [col[j] for j in idx if rng.rand() < 0.5]  # Вороны каркают

                if kept:
                    value = gmean(np.abs(kept)) + 1e-6
                else:
                    value = 1.0

                ratio = y[idx] / value
                weight = np.mean(ratio)

                pred = col * weight
                mse = np.mean((y - pred) ** 2)
                local_errors.append(mse)
                coef.append(weight)

            coefs.append(coef)
            errors.append(np.mean(local_errors))

            # Обновление памяти ворон: меньше ошибка -> больше доверие признаку
            crow_memory += np.exp(-np.array(local_errors))

        weights = 1 / (np.array(errors) + 1e-6)
        self.coef_ = np.average(coefs, axis=0, weights=weights)

        # Вороны запоминают важные признаки
        self.crow_attention_ = crow_memory / self.n_runs

        return self

    def predict(self, X):
        X = check_array(X)
        return X @ self.coef_


class CrowCounterClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, n_runs=100, min_crows=5, max_crows=15, random_state=None, use_log=True):
        self.n_runs = n_runs
        self.min_crows = min_crows
        self.max_crows = max_crows
        self.random_state = random_state
        self.use_log = use_log

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        rng = np.random.RandomState(self.random_state)

        n_features = X.shape[1]
        all_weights = []
        crow_memory = np.zeros(n_features)

        for _ in range(self.n_runs):
            weights = []
            local_scores = []

            for i in range(n_features):
                if self.use_log:
                    offset = -np.min(X[:, i]) + 1e-6 if np.min(X[:, i]) < 0 else 0
                    col = np.log1p(X[:, i] + offset)
                else:
                    col = X[:, i]

                n_crows = rng.randint(self.min_crows, self.max_crows + 1)
                idx = rng.choice(len(col), n_crows, replace=True)

                kept = [col[j] for j in idx if rng.rand() < 0.5]
                value = gmean(np.abs(kept)) + 1e-6 if kept else 1.0
                weights.append(value)

                # простая оценка: корреляция со значением класса
                score = np.abs(np.corrcoef(col[idx], y[idx])[0, 1]) if len(idx) > 1 else 0
                local_scores.append(score if not np.isnan(score) else 0)

            all_weights.append(weights)
            crow_memory += local_scores

        self.coef_ = np.mean(all_weights, axis=0)
        self.crow_attention_ = crow_memory / self.n_runs
        return self

    def decision_function(self, X):
        X = check_array(X)
        return X @ self.coef_

    def predict_proba(self, X):
        margin = self.decision_function(X)
        prob = 1 / (1 + np.exp(-margin))
        return np.vstack([1 - prob, prob]).T

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
