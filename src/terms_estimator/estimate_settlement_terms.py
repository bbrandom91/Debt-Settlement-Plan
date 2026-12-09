"""Empirical Bayes estimates of settlement terms per creditor.

Estimates the typical settlement rate and number of payments for each creditor. Information is
pooled across all creditors, so creditors with few historical settlements are pulled toward the
population average, and creditors with no history get the global values.

How it works:
 1. Model. Each creditor c has its own mean mu_c, drawn from a population distribution
    N(mu, tau2). Individual observations scatter around mu_c with a creditor-specific standard
    deviation sigma_c, where log(sigma_c) ~ N(a, b). A fraction pi of creditors are "fixed-rate":
    they always settle at the same value (sigma = 0). A creditor is detected as fixed-rate when it
    has two or more observations that are identical within a small tolerance.
 2. Fitting hyperparameters (the empirical Bayes step). The marginal likelihood is maximized over
    [mu, tau2, a, b, pi] with Nelder-Mead. For each creditor, mu_c is integrated out analytically
    (a normal-normal conjugate update) and log(sigma_c) is integrated out numerically with the
    trapezoid rule on a fine grid in log space. A creditor with a single observation could be
    either type, so its likelihood mixes the two components.
 3. Per-creditor posterior. Given the fitted hyperparameters, each creditor's posterior mean for
    mu_c is a precision-weighted shrinkage of its own average toward the population mean mu.
    The posterior also gives the variability (sigma and sigma^2) and the probability that the
    creditor is fixed-rate. Creditors with few observations are shrunk the most.
 4. Output. The same procedure is run once on settlement_rate and once on num_pays. The results
    are written to a JSON file with global values and per-creditor values. The settlement rate is
    left unrounded; the number of payments is rounded to an integer of at least 1.
"""
import json
import numpy as np
from numpy.typing import NDArray
from scipy import stats
from scipy.optimize import minimize
from scipy.special import expit # logistic function: 1/( + exp(-x))
import pandas as pd
from pathlib import Path

# where the data is
data_dir = Path(__file__).resolve().parents[2] / "data"
data_path = data_dir / "historical_settlements.csv"
creditors_path = data_dir / "creditors.csv"   # only the creditor_id column is used (the list of creditors)
output_path = data_dir / "fitted_settlement_terms.json"

# numerical integration parameters
FIXED_TOL = 1e-12   # max spread (max - min) for a creditor's rates to count as "identical"
# Z_MIN, Z_MAX = -12.0, 3.0   # integration range for z = log(sigma): sigma in ~[6e-6, 20]
N_GRID = 2001

def load_settlement_rates() -> dict:
    """Grabs historical settlements data from disk.

    Returns:
        A dictionary with creditor id as the keys, and an array of settlement rates as the values
    """
    historical_settlements = pd.read_csv(data_path)
    return {
        creditor_id: group.to_numpy()
        for creditor_id, group in historical_settlements.groupby('creditor_id')['settlement_rate']
    }

def load_number_pays() -> dict:
    """Grabs historical settlements data from disk.

    Returns:
        A dictionary with creditor id as the keys, and an array of number of pays as the values
    """
    historical_pay_counts = pd.read_csv(data_path)
    return {
        creditor_id: group.to_numpy()
        for creditor_id, group in historical_pay_counts.groupby('creditor_id')['num_pays']
    }

def is_fixed_rate(y: NDArray, tol: float = FIXED_TOL) -> bool:
    """True if the creditor has >= 2 observations that are all identical (within tol).
    
    Args:
        y: numpy array of settlement rates for a given creditor
        tol: a float indicating the tolerance level for peak-to-peak comparison for if the values are sufficiently close

    Returns:
        A boolean, true iff at least 2 observations and the peak-to-peak difference is sufficiently small
    """
    return len(y) >= 2 and np.ptp(y) <= tol


# ---------------------------------------------------------------------------
# Setting up integrals over z = log(sigma) when creditors are not fixed rate
# ---------------------------------------------------------------------------

def _z_grid(a: float, b:float) -> NDArray:
    """Sets up the grid used to do numerical integration over z using trapezoid rule.

    Assuming a prior of the form log(s) ~ N(a,b), defining an integration grid around a.

    Args:
        a: float representing mean of a 1D gaussian
        b: float representing the variance

    Returns:
        1D grid of points integrand is evaluated at
    """
    half_width = 10 * np.sqrt(b)
    # lo, hi = max(a - half_width, Z_MIN), min(a + half_width, Z_MAX)
    lo, hi = a - half_width, a + half_width
    if not lo < hi:
        raise ValueError("lo cannot be higher than hi in _z_grid")
    return np.linspace(lo, hi, N_GRID)

def _trapezoid_weights() -> NDArray:
    """Sets up weights for trapezoid rule.

    Writing Integral(f) = (1/2)(f(x0) + f(xN)) + sum f(xk), w=1 for 0 < k < N, 1/2 for ends
    Returns:
        1D array of weights for corresponding z grid
    """
    w = np.ones(N_GRID)
    w[0] = w[-1] = 0.5
    return w

def _log_integrand(z, n, y_bar, S, mu, log_tau2, a, b):
    """Log of p(y | z, mu, tau2) * p(z | a, b), with the creditor mean mu_c integrated out (n >= 1).

    Depends on y only through its sample size, mean, and sum of squared deviations. Evaluated
    elementwise over z, so it can be called on the whole integration grid at once.

    Args:
        z: float or array of values of log(sigma_c) at which to evaluate the integrand
        n: number of observations for the creditor (must be >= 1)
        y_bar: sample mean of the creditor's observations
        S: sum of squared deviations of the observations about y_bar
        mu: population mean of the creditor means
        log_tau2: log of tau2, the population variance of the creditor means
        a: mean of the normal prior on z = log(sigma_c)
        b: variance of the normal prior on z = log(sigma_c)

    Returns:
        Log integrand value(s), with the same shape as z
    """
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

    Args:
        y: numpy array of observations (settlement rates or payment counts) for one creditor
        mu: population mean of the creditor means
        log_tau2: log of tau2, the population variance of the creditor means
        a: mean of the normal prior on z = log(sigma_c)
        log_b: log of b, the variance of the normal prior on z = log(sigma_c)

    Returns:
        A float, the log marginal likelihood of y under the varying component, or -inf if the
        integrand is not finite anywhere on the grid
    """
    n = len(y)
    y_bar = np.mean(y)
    S = np.sum((y - y_bar) ** 2)
    b = np.exp(log_b)
    grid = _z_grid(a, b)
    # if grid is None:
    #     return -np.inf
    with np.errstate(over="ignore", invalid="ignore"):
        log_f = _log_integrand(grid, n, y_bar, S, mu, log_tau2, a, b)
    shift = np.max(log_f)
    if not np.isfinite(shift):
        return -np.inf
    h = grid[1] - grid[0]
    return shift + np.log(h * np.sum(_trapezoid_weights() * np.exp(log_f - shift)))

def _fixed_log_density(y_bar: float, mu: float, log_tau2: float) -> float:
    """Log density of the common value of a fixed-rate creditor: y_bar ~ N(mu, tau2).

    Args:
        y_bar: the value the creditor always settles at (the mean of its identical observations)
        mu: population mean of the creditor means
        log_tau2: log of tau2, the population variance of the creditor means

    Returns:
        The normal log density of y_bar with mean mu and variance tau2
    """
    return float(stats.norm.logpdf(y_bar, loc=mu, scale=np.exp(0.5 * log_tau2)))


def creditor_log_likelihood(y, mu, log_tau2, a, log_b, logit_pi, tol=FIXED_TOL) -> float:
    """Log marginal likelihood of a single creditor's observations under the two-component mixture.

    A creditor with two or more observations is classified as fixed-rate or varying by
    is_fixed_rate, and only the matching component contributes. A creditor with a single
    observation could be either type, so the two components are mixed with weights pi and 1 - pi.

    Args:
        y: numpy array of observations for one creditor (must be non-empty)
        mu: population mean of the creditor means
        log_tau2: log of tau2, the population variance of the creditor means
        a: mean of the normal prior on z = log(sigma_c)
        log_b: log of b, the variance of the normal prior on z = log(sigma_c)
        logit_pi: logit of pi, the prior probability that a creditor is fixed-rate
        tol: tolerance passed to is_fixed_rate for deciding whether observations are identical

    Returns:
        A float, the log likelihood of y for this creditor
    """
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
    """Builds the objective function minimized to fit the hyperparameters.

    The returned function takes theta = [mu, log(tau2), a, log(b), logit(pi)] and sums
    creditor_log_likelihood over all creditors. tau2 and b are optimized on the log scale so they
    stay positive, and pi on the logit scale so it stays in (0, 1).

    Args:
        y_dict: dictionary of the form {creditor_id: y_c}, where y_c is an array of floats
        tol: tolerance passed to is_fixed_rate for deciding whether observations are identical

    Returns:
        A function of theta that returns the negative log likelihood of the whole dataset
    """
    def negative_ll(theta):
        mu, log_tau2, a, log_b, logit_pi = theta
        nll = 0.0
        for y in y_dict.values():
            nll -=creditor_log_likelihood(y, mu, log_tau2, a, log_b, logit_pi, tol)
        return nll
    return negative_ll

def get_hyperparameters(y_dict: dict, x0: NDArray, tol: float = FIXED_TOL) -> dict:
    """Fits the population hyperparameters by maximizing the marginal likelihood (empirical Bayes).

    Minimizes the negative log likelihood from get_log_likelihood with Nelder-Mead
    (at most 3000 iterations / function evaluations).

    Args:
        y_dict: dictionary of the form {creditor_id: y_c}, where y_c is an array of floats
        x0: initial guess for theta = [mu, log(tau2), a, log(b), logit(pi)]
        tol: tolerance passed to is_fixed_rate for deciding whether observations are identical

    Returns:
        A dictionary with the fitted values on their natural scale: "mu", "tau2", "a", "b", "pi";
        the counts "n_fixed" (creditors detected as fixed-rate) and "n_creditors"; and the optimizer
        diagnostics "success" and "neg_log_likelihood"
    """
    negative_ll = get_log_likelihood(y_dict, tol)
    # x0 = np.array([0.5, np.log(0.01), -3.0, np.log(0.5), np.log(0.2 / 0.8)])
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
    """Posterior moments of mu_c and sigma_c under the varying component.

    Given z = log(sigma_c), mu_c | y is normal (precision-weighted shrinkage); z has a 1-D
    posterior computed on the integration grid. The moments are averaged over that posterior.
    With no observations, the posterior is just the prior (z ~ N(a, b), mu_c ~ N(mu, tau2)).

    Args:
        y: numpy array of observations for one creditor; may be empty
        mu: population mean of the creditor means
        tau2: population variance of the creditor means
        a: mean of the normal prior on z = log(sigma_c)
        b: variance of the normal prior on z = log(sigma_c)

    Returns:
        A length-5 array [E mu_c, E mu_c^2, E sigma, E sigma^2, E sigma^4]
    """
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
    """Posterior moments of mu_c and sigma_c under the fixed-rate component.

    With sigma = 0 every observation equals mu_c exactly, so the posterior of mu_c is a point mass
    at the observed value. With no observations, mu_c falls back to its prior N(mu, tau2).

    Args:
        y: numpy array of observations for one creditor; may be empty
        mu: population mean of the creditor means
        tau2: population variance of the creditor means

    Returns:
        A length-5 array [E mu_c, E mu_c^2, E sigma, E sigma^2, E sigma^4], where the last three are 0
    """
    if len(y) == 0:
        return np.array([mu, tau2 + mu ** 2, 0.0, 0.0, 0.0])
    y_bar = np.mean(y)
    return np.array([y_bar, y_bar ** 2, 0.0, 0.0, 0.0])


def creditor_posterior(y: NDArray, hyper: dict, tol: float = FIXED_TOL) -> dict:
    """Posterior of a creditor's mean mu_c and std dev sigma_c given its observations.

    The posterior is a mixture of the fixed-rate and varying components. With two or more
    observations the creditor is classified as fixed-rate or not by is_fixed_rate; with one
    observation the probability of being fixed-rate is computed from the two likelihoods; with
    none (a new creditor) it is the prior pi.

    Args:
        y: array-like of observations for the creditor; may be empty
        hyper: fitted hyperparameters, the dict returned by get_hyperparameters
        tol: tolerance passed to is_fixed_rate for deciding whether observations are identical

    Returns:
        A dictionary with "p_fixed" (P(sigma_c = 0)), "mu_mean" and "mu_var" (posterior mean and
        variance of mu_c), "sigma_mean" (posterior mean of sigma_c), and "sigma2_mean" and
        "sigma2_var" (posterior mean and variance of sigma_c^2)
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


# ---------------------------------------------------------------------------
# Writing out the fitted terms
# ---------------------------------------------------------------------------

def round_num_pays(x: float) -> int:
    """Rounds a posterior mean number of payments to the nearest integer (halves round up), never below 1.

    Args:
        x: posterior mean number of payments

    Returns:
        An integer, x rounded to the nearest whole number and at least 1
    """
    return max(1, int(np.floor(x + 0.5)))

def write_fitted_terms(hyper_sr: dict, hyper_pays: dict, y_settlement_rates: dict, y_num_pays: dict,
                       path: Path = output_path) -> dict:
    """Writes the posterior mean settlement rate and number of payments, globally and per creditor, to JSON.

    Global values are the fitted population means (hyper['mu']), i.e. the posterior mean for a creditor
    we know nothing about. Per-creditor values are the posterior mean of that creditor's mean. Creditors
    listed in creditors.csv that have no settlements get the global values (n_settlements = 0).
    The settlement rate is left unrounded; the number of payments is rounded to an integer >= 1.

    Args:
        hyper_sr: fitted hyperparameters for settlement rate (from get_hyperparameters)
        hyper_pays: fitted hyperparameters for number of payments (from get_hyperparameters)
        y_settlement_rates: dictionary of {creditor_id: array of settlement rates}
        y_num_pays: dictionary of {creditor_id: array of payment counts}
        path: where to write the JSON file; defaults to output_path

    Returns:
        The dictionary that was written, with "global" ({settlement_rate, num_pays}) and "creditors"
        ({creditor_id: {settlement_rate, num_pays, n_settlements}}) entries
    """
    creditor_ids = {int(c) for c in pd.read_csv(creditors_path, usecols=["creditor_id"])["creditor_id"]}
    creditor_ids |= {int(c) for c in y_settlement_rates} | {int(c) for c in y_num_pays}
    no_data = np.array([])

    creditors = {}
    for creditor_id in sorted(creditor_ids):
        rates = y_settlement_rates.get(creditor_id, no_data)
        pays = y_num_pays.get(creditor_id, no_data)
        creditors[creditor_id] = {
            "settlement_rate": float(creditor_posterior(rates, hyper_sr)["mu_mean"]),
            "num_pays": round_num_pays(creditor_posterior(pays, hyper_pays)["mu_mean"]),
            "n_settlements": int(len(rates)),
        }

    results = {
        "global": {
            "settlement_rate": float(hyper_sr["mu"]),
            "num_pays": round_num_pays(hyper_pays["mu"]),
        },
        "creditors": creditors,
    }
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    return results


if __name__ == "__main__":
    y_settlement_rates = load_settlement_rates()
    y_num_pays = load_number_pays()
    x0_sr = np.array([0.5, np.log(0.01), -3.0, np.log(0.5), np.log(0.2 / 0.8)])
    x0_pays = np.array([10, 1, -3.0, np.log(0.5), np.log(0.2 / 0.8)])
    hyper_sr = get_hyperparameters(y_settlement_rates, x0 = x0_sr)
    hyper_pays = get_hyperparameters(y_num_pays, x0 = x0_pays)
    print(hyper_sr)
    print(hyper_pays)
    posteriors_sr = pd.DataFrame(
        {creditor: creditor_posterior(y, hyper_sr) for creditor, y in y_settlement_rates.items()}
    ).T
    print(posteriors_sr)
    posteriors_pays = pd.DataFrame(
        {creditor: creditor_posterior(y, hyper_pays) for creditor, y in y_num_pays.items()}
    ).T
    print(posteriors_pays)
    write_fitted_terms(hyper_sr, hyper_pays, y_settlement_rates, y_num_pays)
    print(f"Wrote {output_path}")
