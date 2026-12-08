"""Hierarchical (empirical-Bayes) model of settlement rates by creditor.

For creditor c with observations y_c1..y_cn:

    mu_c ~ N(mu, tau2)                      creditor mean
    sigma_c = 0                  w.p. pi    "fixed-rate" creditor (all rates identical)
    z_c = log(sigma_c) ~ N(a, b) w.p. 1-pi  "varying" creditor
    y_ci | mu_c, sigma_c ~ N(mu_c, sigma_c^2)

Hyperparameters: mu, tau2, a, b, pi.  mu_c and z_c are integrated out for the
likelihood; `creditor_posterior` gives their posterior given a creditor's data.

A creditor with n >= 2 identical rates can only come from the fixed-rate
component (a varying creditor produces identical values with probability 0), so
it contributes pi * N(y_bar; mu, tau2).  Every other creditor contributes
(1 - pi) * (integral over z).  Only n == 1 is genuinely ambiguous and is handled
as a proper two-component mixture.
"""
import numpy as np
from numpy.typing import NDArray
from scipy import stats
from scipy.optimize import minimize
from scipy.special import expit
import pandas as pd
from pathlib import Path

data_dir = Path(__file__).resolve().parents[2] / "data"
data_path = data_dir / "historical_settlements.csv"

FIXED_TOL = 1e-12   # max spread (max - min) for a creditor's rates to count as "identical"
Z_MIN, Z_MAX = -12.0, 3.0   # integration range for z = log(sigma): sigma in ~[6e-6, 20]
N_GRID = 2001


def load_settlement_rates() -> dict:
    historical_settlements = pd.read_csv(data_path)
    return {
        creditor_id: group.to_numpy()
        for creditor_id, group in historical_settlements.groupby('creditor_id')['settlement_rate']
    }


def is_fixed_rate(y: NDArray, tol: float = FIXED_TOL) -> bool:
    """True if the creditor has >= 2 observations that are all identical (within tol)."""
    return len(y) >= 2 and np.ptp(y) <= tol


# ---------------------------------------------------------------------------
# Varying-creditor component: integral over z = log(sigma)
# ---------------------------------------------------------------------------

def _z_grid(a: float, b: float):
    """Uniform grid over the bulk of the z prior (a +/- 10 sd), clipped to [Z_MIN, Z_MAX]."""
    half_width = 10 * np.sqrt(b)
    lo, hi = max(a - half_width, Z_MIN), min(a + half_width, Z_MAX)
    if not lo < hi:
        return None
    return np.linspace(lo, hi, N_GRID)


def _trapezoid_weights() -> NDArray:
    w = np.ones(N_GRID)
    w[0] = w[-1] = 0.5
    return w


def _log_integrand(z, n, y_bar, S, mu, log_tau2, a, b):
    """log of  p(y | z, mu, tau2) * p(z | a, b)  with the creditor mean integrated out (n >= 1)."""
    log_s2 = 2 * z                                       # log(sigma^2)
    log_denom = np.logaddexp(log_s2, np.log(n) + log_tau2)   # log(sigma^2 + n*tau2)
    return (
        -n / 2 * np.log(2 * np.pi)
        - (n - 1) * z
        - 0.5 * log_denom
        - 0.5 * S * np.exp(-log_s2)
        - n * (y_bar - mu) ** 2 / 2 * np.exp(-log_denom)
        - 0.5 * np.log(2 * np.pi * b)
        - (z - a) ** 2 / (2 * b)
    )


def varying_log_likelihood(y: NDArray, mu: float, log_tau2: float, a: float, log_b: float) -> float:
    """Log marginal likelihood of y under the varying component (mu_c and z integrated out).

    Computed in log space on a fixed fine grid, with the max factored out, so nothing
    overflows/underflows and a narrow peak can't be missed.
    """
    n = len(y)
    y_bar = np.mean(y)
    S = np.sum((y - y_bar) ** 2)
    b = np.exp(log_b)
    grid = _z_grid(a, b)
    if grid is None:
        return -np.inf
    with np.errstate(over="ignore", invalid="ignore"):
        log_f = _log_integrand(grid, n, y_bar, S, mu, log_tau2, a, b)
    shift = np.max(log_f)
    if not np.isfinite(shift):
        return -np.inf
    h = grid[1] - grid[0]
    return shift + np.log(h * np.sum(_trapezoid_weights() * np.exp(log_f - shift)))


def _fixed_log_density(y_bar: float, mu: float, log_tau2: float) -> NDArray:
    """Log density of the common value of a fixed-rate creditor: y_bar ~ N(mu, tau2)."""
    return stats.norm.logpdf(y_bar, loc=mu, scale=np.exp(0.5 * log_tau2))


def creditor_log_likelihood(y, mu, log_tau2, a, log_b, logit_pi, tol=FIXED_TOL) -> float:
    log_pi = -np.logaddexp(0.0, -logit_pi)       # log(pi)
    log_1m_pi = -np.logaddexp(0.0, logit_pi)     # log(1 - pi)
    n = len(y)
    if n >= 2:
        if is_fixed_rate(y, tol):
            return log_pi + _fixed_log_density(np.mean(y), mu, log_tau2)
        return log_1m_pi + varying_log_likelihood(y, mu, log_tau2, a, log_b)
    # n == 1: both components give a density on the same 1-D space, so mix them.
    return np.logaddexp(
        log_pi + _fixed_log_density(y[0], mu, log_tau2),
        log_1m_pi + varying_log_likelihood(y, mu, log_tau2, a, log_b),
    )


# ---------------------------------------------------------------------------
# Hyperparameter estimation
# ---------------------------------------------------------------------------

def get_log_likelihood(y_dict: dict, tol: float = FIXED_TOL):
    # y_dict needs to be of the form {'creditor_name' : y_c}, where y_c is an array of floats
    # theta = [mu, log(tau2), a, log(b), logit(pi)]; tau2 and b are optimized on the log scale
    # so they stay positive, and pi on the logit scale so it stays in (0, 1).
    def negative_ll(theta):
        mu, log_tau2, a, log_b, logit_pi = theta
        nll = 0.0
        for creditor, y in y_dict.items():
            nll -= creditor_log_likelihood(y, mu, log_tau2, a, log_b, logit_pi, tol)
        return nll
    return negative_ll


def get_hyperparameters(y_dict: dict, tol: float = FIXED_TOL) -> dict:
    negative_ll = get_log_likelihood(y_dict, tol)
    x0 = np.array([0.5, np.log(0.01), -3.0, np.log(0.5), np.log(0.2 / 0.8)])
    result = minimize(negative_ll, x0, method="Nelder-Mead",
                      options={"maxiter": 3000, "maxfev": 3000, "xatol": 1e-4, "fatol": 1e-6})
    mu, log_tau2, a, log_b, logit_pi = result.x
    return {
        "mu": mu, "tau2": np.exp(log_tau2), "a": a, "b": np.exp(log_b), "pi": expit(logit_pi),
        "n_fixed": sum(is_fixed_rate(y, tol) for y in y_dict.values()),
        "n_creditors": len(y_dict),
        "success": result.success, "neg_log_likelihood": result.fun,
    }


# ---------------------------------------------------------------------------
# Per-creditor posterior
# ---------------------------------------------------------------------------

def _varying_moments(y: NDArray, mu: float, tau2: float, a: float, b: float) -> NDArray:
    """Posterior moments under the varying component:
    [E mu_c, E mu_c^2, E sigma, E sigma^2, E sigma^4].
    Given z, mu_c | y is normal (precision-weighted shrinkage); z has a 1-D posterior on the grid."""
    n = len(y)
    grid = _z_grid(a, b)
    if n == 0:
        log_w = -(grid - a) ** 2 / (2 * b)
        m = np.full_like(grid, mu)
        v = np.full_like(grid, tau2)
    else:
        y_bar = np.mean(y)
        S = np.sum((y - y_bar) ** 2)
        with np.errstate(over="ignore", invalid="ignore"):
            log_w = _log_integrand(grid, n, y_bar, S, mu, np.log(tau2), a, b)
        s2 = np.exp(2 * grid)
        v = 1.0 / (n / s2 + 1.0 / tau2)
        m = v * (n * y_bar / s2 + mu / tau2)
    w = _trapezoid_weights() * np.exp(log_w - np.max(log_w))
    w /= w.sum()
    return np.array([
        np.sum(w * m), np.sum(w * (v + m ** 2)),
        np.sum(w * np.exp(grid)), np.sum(w * np.exp(2 * grid)), np.sum(w * np.exp(4 * grid)),
    ])


def _fixed_moments(y: NDArray, mu: float, tau2: float) -> NDArray:
    """Posterior moments under the fixed-rate component (sigma = 0, so y_i = mu_c exactly)."""
    if len(y) == 0:
        return np.array([mu, tau2 + mu ** 2, 0.0, 0.0, 0.0])
    y_bar = np.mean(y)
    return np.array([y_bar, y_bar ** 2, 0.0, 0.0, 0.0])


def creditor_posterior(y: NDArray, hyper: dict, tol: float = FIXED_TOL) -> dict:
    """Posterior of a creditor's mean mu_c and std dev sigma_c given its rates y and the
    fitted hyperparameters (the dict from get_hyperparameters).  y may be empty (new creditor).

    Returns p_fixed (P(sigma_c = 0)), mu_mean, mu_var, sigma_mean, sigma2_mean, sigma2_var.
    """
    y = np.asarray(y, dtype=float)
    mu, tau2, a, b, pi = hyper["mu"], hyper["tau2"], hyper["a"], hyper["b"], hyper["pi"]
    n = len(y)

    if n >= 2:
        p_fixed = 1.0 if is_fixed_rate(y, tol) else 0.0
    elif n == 1:
        with np.errstate(divide="ignore"):
            lf = np.log(pi) + _fixed_log_density(y[0], mu, np.log(tau2))
            lv = np.log1p(-pi) + varying_log_likelihood(y, mu, np.log(tau2), a, np.log(b))
        p_fixed = float(expit(lf - lv))
    else:
        p_fixed = pi

    moments = np.zeros(5)
    if p_fixed > 0:
        moments += p_fixed * _fixed_moments(y, mu, tau2)
    if p_fixed < 1:
        moments += (1 - p_fixed) * _varying_moments(y, mu, tau2, a, b)

    mu_mean, mu_2, sigma_mean, sigma2_mean, sigma2_4 = moments
    return {
        "p_fixed": p_fixed,
        "mu_mean": mu_mean, "mu_var": mu_2 - mu_mean ** 2,
        "sigma_mean": sigma_mean,
        "sigma2_mean": sigma2_mean, "sigma2_var": sigma2_4 - sigma2_mean ** 2,
    }


if __name__ == "__main__":
    y_settlement_rates = load_settlement_rates()
    hyper = get_hyperparameters(y_settlement_rates)
    print(hyper)
    posteriors = pd.DataFrame(
        {creditor: creditor_posterior(y, hyper) for creditor, y in y_settlement_rates.items()}
    ).T
    print(posteriors)
