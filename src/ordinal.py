"""Proportional-odds (cumulative-logit) classifier implemented from scratch.

Why an ordinal model?  The three tiers are *intervals of one hidden quantity*,
price:  Budget < $1,500 <= Mid-range < $5,000 <= Premium. A cumulative-link
model mirrors exactly this data-generating story:

    latent score   s(x) = w . x          (a learned "log-price index")
    P(y <= k | x)  = sigmoid(theta_k - s(x)),   theta_0 < theta_1

so the model needs ONE weight vector plus two cut-points, instead of the
2 x p weights of a multinomial model, and it can never predict
"Budget is more likely than Mid-range but Premium is more likely than both"
patterns that make no sense for ordered classes.

Fitting: penalised maximum likelihood (L2 on w, not on the cut-points) with
L-BFGS and an analytic gradient. theta is re-parametrised as
theta_0 = t0,  theta_k = theta_{k-1} + exp(g_k)  to guarantee ordering.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted


class OrdinalLogisticRegression(ClassifierMixin, BaseEstimator):
    """Cumulative-logit model for ordered classes (labels must be 0..K-1).

    Parameters
    ----------
    alpha : float
        L2 penalty strength on the weight vector (per sample, i.e. the
        objective is mean NLL + alpha/2 * ||w||^2).
    max_iter : int
        Maximum L-BFGS iterations.
    """

    def __init__(self, alpha: float = 1e-4, max_iter: int = 5000):
        self.alpha = alpha
        self.max_iter = max_iter

    # ---------------------------------------------------------------- utils
    @staticmethod
    def _thresholds(t0, gaps):
        return np.concatenate([[t0], t0 + np.cumsum(np.exp(gaps))])

    def _unpack(self, params, p):
        w = params[:p]
        t0 = params[p]
        gaps = params[p + 1:]
        return w, t0, gaps

    def _nll_and_grad(self, params, X, y, sw):
        n, p = X.shape
        K = self.n_classes_
        w, t0, gaps = self._unpack(params, p)
        theta = self._thresholds(t0, gaps)                  # (K-1,)
        eta = X @ w                                         # (n,)
        # cumulative probabilities with -inf / +inf padding
        upper = np.where(y < K - 1, theta[np.minimum(y, K - 2)] - eta, np.inf)
        lower = np.where(y > 0, theta[np.maximum(y - 1, 0)] - eta, -np.inf)
        Fu, Fl = expit(upper), expit(lower)
        prob = np.clip(Fu - Fl, 1e-15, None)
        fu = np.where(np.isfinite(upper), Fu * (1 - Fu), 0.0)  # sigmoid'
        fl = np.where(np.isfinite(lower), Fl * (1 - Fl), 0.0)

        wsum = sw.sum()
        nll = -(sw * np.log(prob)).sum() / wsum + 0.5 * self.alpha * w @ w

        # d(-log p)/d eta = (fu - fl) / prob
        g_eta = sw * (fu - fl) / prob / wsum
        grad_w = X.T @ g_eta + self.alpha * w
        # d(-log p)/d theta_j
        g_theta = np.zeros(K - 1)
        up_idx, lo_idx = np.minimum(y, K - 2), np.maximum(y - 1, 0)
        np.add.at(g_theta, up_idx[y < K - 1], -(sw * fu / prob)[y < K - 1] / wsum)
        np.add.at(g_theta, lo_idx[y > 0], (sw * fl / prob)[y > 0] / wsum)
        # chain rule to (t0, gaps): theta_j = t0 + sum_{m<=j} exp(g_m)
        grad_t0 = g_theta.sum()
        grad_gaps = np.array([g_theta[m + 1:].sum() * np.exp(gaps[m]) for m in range(K - 2)])
        return nll, np.concatenate([grad_w, [grad_t0], grad_gaps])

    # ---------------------------------------------------------------- API
    def fit(self, X, y, sample_weight=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        if not np.array_equal(self.classes_, np.arange(len(self.classes_))):
            raise ValueError("labels must be integer-coded 0..K-1 in their natural order")
        self.n_classes_ = len(self.classes_)
        self.n_features_in_ = X.shape[1]
        sw = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float)

        # start: w = 0, cut-points at the empirical cumulative log-odds
        cum = np.cumsum(np.bincount(y, minlength=self.n_classes_))[:-1] / len(y)
        theta0 = np.log(cum / (1 - cum))
        x0 = np.concatenate([np.zeros(X.shape[1]), [theta0[0]], np.log(np.diff(theta0) + 1e-3)])
        res = minimize(self._nll_and_grad, x0, args=(X, y.astype(int), sw), jac=True,
                       method="L-BFGS-B", options={"maxiter": self.max_iter, "gtol": 1e-7})
        w, t0, gaps = self._unpack(res.x, X.shape[1])
        self.coef_ = w
        self.thresholds_ = self._thresholds(t0, gaps)
        self.converged_ = bool(res.success)
        self.n_iter_ = int(res.nit)
        return self

    def decision_function(self, X):
        """The latent score s(x) (higher = more expensive)."""
        check_is_fitted(self, "coef_")
        return np.asarray(X, dtype=float) @ self.coef_

    def predict_proba(self, X):
        s = self.decision_function(X)[:, None]
        cdf = expit(self.thresholds_[None, :] - s)                 # (n, K-1)
        cdf = np.hstack([np.zeros((len(s), 1)), cdf, np.ones((len(s), 1))])
        return np.clip(np.diff(cdf, axis=1), 0.0, 1.0)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
