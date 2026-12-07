"""Estimators from the catalogue that scikit-learn does not ship.

Every class here is a real implementation of the named method, written with
numpy/scipy only, and speaks the small part of the scikit-learn API the engine
uses: ``fit``, ``predict`` and, where the method yields a score, ``predict_proba``.
Nothing is a rename of an existing sklearn model unless the two methods are the
same estimator (least absolute deviations is the 0.5 quantile, Rocchio is the
nearest-centroid rule).

The point is honesty: a catalogue entry is either implemented here, implemented
by scikit-learn, or listed with the reason it cannot run on this machine.
"""

from __future__ import annotations

import numpy as np


def _proba_from_scores(scores: np.ndarray) -> np.ndarray:
    """Two-column logistic link for a real-valued decision score."""
    p = 1.0 / (1.0 + np.exp(-np.clip(scores, -40.0, 40.0)))
    return np.column_stack([1.0 - p, p])


class TotalLeastSquares:
    """Orthogonal regression: the direction of smallest variance of ``[X, y]``.

    Ordinary least squares minimises the vertical residuals; this minimises the
    perpendicular distance to the fitted hyperplane, so it is also the
    errors-in-variables solution when both sides carry noise.
    """

    def __init__(self, fit_intercept: bool = True) -> None:
        self.fit_intercept = fit_intercept

    def fit(self, x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        self.x_mean_ = x.mean(axis=0) if self.fit_intercept else np.zeros(x.shape[1])
        self.y_mean_ = float(y.mean()) if self.fit_intercept else 0.0
        z = np.column_stack([x - self.x_mean_, y - self.y_mean_])
        _, _, vt = np.linalg.svd(z, full_matrices=False)
        normal = vt[-1]
        if abs(normal[-1]) < 1e-12:
            raise ValueError("degenerate total least squares fit")
        self.coef_ = -normal[:-1] / normal[-1]
        self.intercept_ = self.y_mean_ - float(self.x_mean_ @ self.coef_)
        return self

    def predict(self, x):
        return np.asarray(x, dtype=float) @ self.coef_ + self.intercept_


class DemingRegression(TotalLeastSquares):
    """Deming regression: orthogonal fit with a stated error-variance ratio.

    ``lambda_`` scales the features before the orthogonal fit, so ``lambda_=1``
    is total least squares and other values weight the two axes differently.
    """

    def __init__(self, lambda_: float = 1.0, fit_intercept: bool = True) -> None:
        super().__init__(fit_intercept=fit_intercept)
        self.lambda_ = float(lambda_)

    def fit(self, x, y):
        scaled = np.asarray(x, dtype=float) * np.sqrt(self.lambda_)
        super().fit(scaled, y)
        self.coef_ = self.coef_ * np.sqrt(self.lambda_)
        return self


class LiuEstimator:
    """Liu's biased estimator: a ridge-like shrinkage with the OLS direction.

    ``beta = (X'X + I)^-1 (X'y + d * beta_ols)``.  ``d=1`` is ordinary least
    squares; smaller ``d`` pulls the coefficients towards zero along the ridge
    path without rescaling them the way ridge does.
    """

    def __init__(self, d: float = 0.5, fit_intercept: bool = True) -> None:
        self.d = float(d)
        self.fit_intercept = fit_intercept

    def fit(self, x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        self.x_mean_ = x.mean(axis=0) if self.fit_intercept else np.zeros(x.shape[1])
        self.y_mean_ = float(y.mean()) if self.fit_intercept else 0.0
        xc = x - self.x_mean_
        yc = y - self.y_mean_
        gram = xc.T @ xc
        eye = np.eye(gram.shape[0])
        beta_ols = np.linalg.solve(gram + 1e-9 * eye, xc.T @ yc)
        self.coef_ = np.linalg.solve(gram + eye, xc.T @ yc + self.d * beta_ols)
        self.intercept_ = self.y_mean_ - float(self.x_mean_ @ self.coef_)
        return self

    def predict(self, x):
        return np.asarray(x, dtype=float) @ self.coef_ + self.intercept_


class DantzigSelector:
    """Dantzig selector: least L1 norm subject to a max-correlation bound.

    ``min ||b||_1  s.t.  ||X'(y - Xb)||_inf <= delta``, solved with HiGHS.
    """

    def __init__(self, delta_ratio: float = 0.1) -> None:
        self.delta_ratio = float(delta_ratio)

    def fit(self, x, y):
        from scipy.optimize import linprog

        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        self.x_mean_ = x.mean(axis=0)
        self.y_mean_ = float(y.mean())
        xc = x - self.x_mean_
        yc = y - self.y_mean_
        n, p = xc.shape
        delta = max(1e-8, self.delta_ratio * float(np.max(np.abs(xc.T @ yc))))
        # variables: b+ (p), b- (p);  b = b+ - b-
        cost = np.concatenate([np.ones(p), np.ones(p)])
        gram = xc.T @ xc
        a_ub = np.vstack([np.hstack([gram, -gram]), np.hstack([-gram, gram])])
        b_ub = np.concatenate([xc.T @ yc + delta, -(xc.T @ yc) + delta])
        bounds = [(0, None)] * (2 * p)
        result = linprog(cost, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if not result.success:
            raise ValueError(f"dantzig selector did not converge: {result.message}")
        beta = result.x[:p] - result.x[p:]
        self.coef_ = beta
        self.intercept_ = self.y_mean_ - float(self.x_mean_ @ beta)
        return self

    def predict(self, x):
        return np.asarray(x, dtype=float) @ self.coef_ + self.intercept_


class NadarayaWatson:
    """Kernel regression: a Gaussian-weighted average of the training targets."""

    def __init__(self, bandwidth: float = 1.0) -> None:
        self.bandwidth = float(bandwidth)

    def fit(self, x, y):
        self.x_ = np.asarray(x, dtype=float)
        self.y_ = np.asarray(y, dtype=float).ravel()
        self.scale_ = float(np.median(np.var(self.x_, axis=0))) or 1.0
        return self

    def predict(self, x):
        x = np.asarray(x, dtype=float)
        h2 = 2.0 * (self.bandwidth**2) * self.scale_ * x.shape[1]
        out = np.empty(x.shape[0])
        for start in range(0, x.shape[0], 256):
            block = x[start : start + 256]
            d2 = (
                np.sum(block**2, axis=1)[:, None]
                + np.sum(self.x_**2, axis=1)[None, :]
                - 2.0 * block @ self.x_.T
            )
            w = np.exp(-np.clip(d2, 0.0, None) / h2)
            total = w.sum(axis=1)
            out[start : start + 256] = (w @ self.y_) / np.where(total == 0, 1.0, total)
        return out


class StepwiseRegression:
    """Forward stepwise selection: add the feature that lowers the residual most."""

    def __init__(self, n_features: int = 5) -> None:
        self.n_features = int(n_features)

    def fit(self, x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        self.x_mean_ = x.mean(axis=0)
        self.y_mean_ = float(y.mean())
        xc = x - self.x_mean_
        yc = y - self.y_mean_
        chosen: list[int] = []
        remaining = list(range(xc.shape[1]))
        for _ in range(min(self.n_features, xc.shape[1])):
            best = (np.inf, None)
            for column in remaining:
                trial = chosen + [column]
                coef, *_ = np.linalg.lstsq(xc[:, trial], yc, rcond=None)
                residual = float(np.sum((yc - xc[:, trial] @ coef) ** 2))
                if residual < best[0]:
                    best = (residual, column)
            chosen.append(best[1])
            remaining.remove(best[1])
        self.support_ = np.array(sorted(chosen))
        coef, *_ = np.linalg.lstsq(xc[:, self.support_], yc, rcond=None)
        self.coef_ = np.zeros(xc.shape[1])
        self.coef_[self.support_] = coef
        self.intercept_ = self.y_mean_ - float(self.x_mean_ @ self.coef_)
        return self

    def predict(self, x):
        return np.asarray(x, dtype=float) @ self.coef_ + self.intercept_


class ProbitClassifier:
    """Binary probit by iteratively reweighted least squares."""

    def __init__(self, max_iter: int = 40, tol: float = 1e-6) -> None:
        self.max_iter = int(max_iter)
        self.tol = float(tol)

    def fit(self, x, y):
        from scipy.stats import norm

        x = np.asarray(x, dtype=float)
        y = np.asarray(y).astype(int).ravel()
        design = np.column_stack([np.ones(x.shape[0]), x])
        beta = np.zeros(design.shape[1])
        for _ in range(self.max_iter):
            eta = np.clip(design @ beta, -20.0, 20.0)
            phi = norm.pdf(eta)
            cdf = np.clip(norm.cdf(eta), 1e-9, 1 - 1e-9)
            w = np.where(phi > 1e-12, phi**2 / (cdf * (1 - cdf)), 1e-12)
            # IRLS score for the probit likelihood
            z = eta + np.where(y == 1, phi / cdf, -phi / (1 - cdf))
            hessian = design.T @ (w[:, None] * design)
            step = np.linalg.solve(
                hessian + 1e-9 * np.eye(hessian.shape[0]), design.T @ (w * (z - eta))
            )
            beta = beta + step
            if float(np.max(np.abs(step))) < self.tol:
                break
        self.coef_ = beta[1:]
        self.intercept_ = float(beta[0])
        self.classes_ = np.array([0, 1])
        return self

    def decision_function(self, x):
        return np.asarray(x, dtype=float) @ self.coef_ + self.intercept_

    def predict(self, x):
        from scipy.stats import norm

        return (norm.cdf(self.decision_function(x)) >= 0.5).astype(int)

    def predict_proba(self, x):
        from scipy.stats import norm

        p = norm.cdf(self.decision_function(x))
        return np.column_stack([1.0 - p, p])


class LeastSquaresSVM:
    """Least-squares SVM: ridge regression on ±1 labels, then a sign rule.

    The closed-form solution of the LS-SVM primal is exactly a kernel ridge fit
    on the ±1 target; the class score is that fit.
    """

    def __init__(self, C: float = 1.0, gamma: float = "scale") -> None:
        self.C = float(C)
        self.gamma = gamma

    def fit(self, x, y):
        from sklearn.kernel_ridge import KernelRidge

        gamma = 1.0 / x.shape[1] if self.gamma == "scale" else float(self.gamma)
        self.model_ = KernelRidge(alpha=1.0 / self.C, kernel="rbf", gamma=gamma)
        self.model_.fit(x, np.where(np.asarray(y).astype(int).ravel() == 1, 1.0, -1.0))
        self.classes_ = np.array([0, 1])
        return self

    def decision_function(self, x):
        return np.ravel(self.model_.predict(x))

    def predict(self, x):
        return (self.decision_function(x) >= 0).astype(int)

    def predict_proba(self, x):
        return _proba_from_scores(self.decision_function(x))


class VotedPerceptron:
    """Voted perceptron: every update keeps its weight vector as a vote."""

    def __init__(self, epochs: int = 10, shuffle: bool = True, random_state: int = 0) -> None:
        self.epochs = int(epochs)
        self.shuffle = bool(shuffle)
        self.random_state = int(random_state)

    def fit(self, x, y):
        x = np.asarray(x, dtype=float)
        labels = np.where(np.asarray(y).astype(int).ravel() == 1, 1.0, -1.0)
        rng = np.random.RandomState(self.random_state)
        w = np.zeros(x.shape[1])
        self.votes_: list[tuple[np.ndarray, int]] = []
        self.votes_.append((w.copy(), 1))
        for _ in range(self.epochs):
            order = rng.permutation(x.shape[0]) if self.shuffle else np.arange(x.shape[0])
            for index in order:
                if labels[index] * float(w @ x[index]) <= 0:
                    w = w + labels[index] * x[index]
                    if self.votes_ and np.allclose(self.votes_[-1][0], w):
                        self.votes_[-1] = (w, self.votes_[-1][1] + 1)
                    else:
                        self.votes_.append((w.copy(), 1))
        self.classes_ = np.array([0, 1])
        return self

    def decision_function(self, x):
        x = np.asarray(x, dtype=float)
        score = np.zeros(x.shape[0])
        for vector, count in self.votes_:
            score += count * np.sign(x @ vector)
        return score / max(1, len(self.votes_))

    def predict(self, x):
        return (self.decision_function(x) >= 0).astype(int)

    def predict_proba(self, x):
        return _proba_from_scores(self.decision_function(x))


class OneR:
    """One rule: for each feature pick the best single threshold, keep the best."""

    def __init__(self, n_thresholds: int = 12) -> None:
        self.n_thresholds = int(n_thresholds)

    def fit(self, x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y).astype(int).ravel()
        n, p = x.shape
        majority = int(np.bincount(y).argmax())
        best = (float(np.sum(y != majority)), None, None, majority, majority)
        for column in range(p):
            values = np.unique(np.quantile(x[:, column], np.linspace(0.1, 0.9, self.n_thresholds)))
            for threshold in values:
                low = y[x[:, column] <= threshold]
                high = y[x[:, column] > threshold]
                if low.size == 0 or high.size == 0:
                    continue
                low_label = int(np.bincount(low).argmax())
                high_label = int(np.bincount(high).argmax())
                error = int(np.sum(low != low_label) + np.sum(high != high_label))
                if error < best[0]:
                    best = (error, column, float(threshold), low_label, high_label)
        self.error_, self.column_, self.threshold_, self.low_label_, self.high_label_ = best
        self.prior_ = int(np.bincount(y).argmax())
        self.classes_ = np.array([0, 1])
        return self

    def predict(self, x):
        x = np.asarray(x, dtype=float)
        if self.column_ is None:
            return np.full(x.shape[0], self.prior_, dtype=int)
        return np.where(
            x[:, self.column_] <= self.threshold_, self.low_label_, self.high_label_
        ).astype(int)

    def predict_proba(self, x):
        p = self.predict(x).astype(float)
        return np.column_stack([1.0 - p, p])
