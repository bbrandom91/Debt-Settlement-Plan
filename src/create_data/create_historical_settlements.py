"""Simulates and saves to disk a collection of historical settlements and creditor parameters and current inventory.

This project models creditors as settling according to a somewhat simplified set of rules:
1. Creditors have a 'preferred' settlement rate and number of pays. The settlement rate in a given settlement
may differ, and some creditors will have more variance than others in what terms they agree to in a given settlement.
We formalize this by treating these as coming from distributions where the mode is the preferred rate and number of pays.
2. Some creditors are highly predictable; they always settle for the same settlement rate and number of payments.
I was not sure what to term this; I just called them 'easy to negotiate with'.
3. Some creditors accept lump sums only. That is: the number of pays has to be equal to 1.

To create this toy dataset, I first generate a set of creditor parameters. These are:
- Are they 'easy to negotiate with?' -- Boolean
- Lump sum only? -- Boolean
- Preferred settlement rate -- float
- settlement rate concentration parameter (used to control variability in settlement rates) -- float
- Preferred number of pays - int
- Number of pays temperature (used to control variability in number of pays) -- float
- Name of the company -- generated using faker

These are generated in the following way:
zc ~ Ber(pi_c) // easy to negotiate with
zl ~ Ber(pi_l) // lump sum only
logit(mu_c) ~ N(m_r, s_r^2) // preferred settlement rate sampled from a logit normal
log(kappa_c) ~ N(m_k, s_k^2) // settlement rate concentration parameter sampled from a log normal
nc ~ {1 if zl = 1 else Unif[1,2,...,U]} // preferred number of pays: 1 if lump sum, else sampled uniformly from 1 to some upper bound
log(Tc) ~ {-infty if zc = 1 or zl = 1 else N(m_T, s_T^2)} // if lump sum or equal pays, -infty temperature gives one answer only.
    Otherwise get some randomness


We then do the same for settlements. For each settlement:
- sample a random creditor
- compute / sample the settlement rate
- compute / sample the number of pays

This is done like this:
c ~ Boltzmann({creditors}) // we use a kind of Boltzmann distribution using creditor ids. To capture the fact that in practice, there are
    some creditors with lots of data, and some with very little, we use a simple trick to put creditors into buckets, and creditors in a given
    bucket are more or less likely to be sampled than creditors in a different bucket, but creditors in the same bucket are equally likely
r_{ic} | mu_c, kappa_c ~ {mu_c if zc = 1 else Beta(mu_c * kappa_c, (1 - mu_c)*kappa_c)} // settlement rate is sampled from parameters sampled from
    hyperpriors. If easy to negotiate with, we use the creditor's preferred settlement rate. Otherwise, we sample from a beta distribution with mean mu_c.
    Higher kappa_c means less variance in r_{ic}: Var[r_{ic} | c] = mu_c(1 - mu_c)/(kappa_c + 1)
n_{ic} | n_c, T_c propto exp(-(n - n_c)^2 / Tc) // use a Boltzmann distribution with quadratic weights

Finally we create a dataset for the client inventory. For each client, we give them an id, a name, a collection of debts (the number of debts per client
is a random number between 2 and 10, and each debt is given a random creditor and balance).

Run as a script, it writes creditors.csv, historical_settlements.csv and client_data.csv to the data directory.
"""

import numpy as np
from numpy.typing import NDArray
from scipy import stats
import pandas as pd
from faker import Faker
from pathlib import Path

n_creditors = 50 # create data for this many creditors
max_pays = 18 # no settlements with more than this many payments
num_settlements = 20_000

def sigmoid(z: NDArray[np.float64]) -> NDArray[np.float64]:
    """Applies the logistic function elementwise.

    Args:
        z: Array of real numbers.

    Returns:
        Array of the same shape as z, with values 1 / (1 + exp(-z)), each in (0, 1).
    """
    return 1/(1 + np.exp(-z))

def sample_num_pays(nc: int, Tc: float, rng: np.random.Generator) -> int:
    """Samples the number of payments for a given settlement.

    Applies a Boltzmann weight to each possible value n in 1..max_pays, given by
    w_n = exp(-(n - nc)^2 / Tc), and samples n from the corresponding distribution. A temperature
    of zero puts essentially all of the weight on n = nc.

    Args:
        nc: Creditor preferred number of payments.
        Tc: Creditor temperature parameter. Higher values give more variability in the number of
            payments.
        rng: A numpy random generator; contains methods for generating random numbers.

    Returns:
        The sampled number of payments, an integer between 1 and max_pays.
    """
    ns = np.arange(1,max_pays + 1)
    boltzmann_factors = np.exp(-(ns - nc)**2 / (Tc + 1e-10))
    probs = boltzmann_factors / np.sum(boltzmann_factors)
    num_pays = rng.choice(ns, size=1, p=probs)
    num_pays = num_pays[0]
    return num_pays

def sample_random_creditor(creditor_weights: NDArray[np.float64], rng: np.random.Generator) -> int:
    """Samples a creditor for a given settlement.

    Applies a Boltzmann weight to each creditor, given by w_c = exp(creditor_weights[c]), and
    samples a creditor id from the corresponding distribution. This is a simple way to give higher
    probability to some creditors than others (could probably do something more sophisticated but
    it works for now).

    Args:
        creditor_weights: Array of length n_creditors holding one logit weight per creditor id.
        rng: A numpy random generator; contains methods for generating random numbers.

    Returns:
        The sampled creditor id, an integer between 0 and n_creditors - 1.
    """
    cred_id_list = np.arange(n_creditors)
    boltzmann_factors = np.exp(creditor_weights)
    probs = boltzmann_factors / np.sum(boltzmann_factors)
    creditor = rng.choice(cred_id_list, size=1, p=probs)
    creditor = creditor[0]
    return creditor


def main() -> None:
    """Generates and saves the synthetic creditor, settlement and client data.

    Samples creditor parameters, then historical settlements, then a client inventory, and writes
    creditors.csv, historical_settlements.csv and client_data.csv to the data directory, creating
    it if needed. Existing files are overwritten.

    Returns:
        None. The files are written as a side effect.
    """
    fake = Faker()

    rng = np.random.default_rng(seed=137)

    # create creditor sampling logit weights
    dists = [stats.Normal(mu=mu, sigma=0.5) for mu in [-1,1,2,4]]
    mixture = stats.Mixture(dists, weights=4*[1/4.0])
    creditor_weights = mixture.sample(shape=n_creditors, rng=137)

    # generate creditor parameters
    # hyperparameters were chosen by trial and error until data distribution looked okay
    zc = np.random.binomial(n=1, p=0.25, size=n_creditors)
    zl = np.random.binomial(n=1, p=0.1, size=n_creditors)
    logit_muc = np.random.normal(loc=0.0, scale=0.25, size=n_creditors)
    muc = sigmoid(logit_muc + 0.8*logit_muc**2) # add a little right skew
    kappac = np.exp(np.random.normal(loc=5.0, scale=0.1, size=n_creditors))
    nc = zl*np.ones(n_creditors) + (1 - zl)*rng.integers(low=1, high=max_pays, size=n_creditors)
    Tc = np.exp(np.random.normal(loc=0.0, scale=0.5, size=n_creditors))

    # creditor parameters
    creditor_params = {}
    for creditor_id in range(n_creditors):
        creditor_params[creditor_id] = {"easy_negotiate": zc[creditor_id],
                                        "lump_sum_only": zl[creditor_id],
                                        "pref_settlement_rate": muc[creditor_id],
                                        "settlement_rate_concentration_parameter" : kappac[creditor_id],
                                        "pref_num_pays": nc[creditor_id],
                                        "num_pays_temperature": (1 -np.max([zc[creditor_id], zl[creditor_id]])) * Tc[creditor_id],
                                        'sample_weight': creditor_weights[creditor_id],
                                        "name": fake.company()}
    creditors_data = pd.DataFrame.from_dict(creditor_params, orient='index')

    # settlements data
    settlements = {}
    for settlement_id in range(num_settlements):
        creditor_id = sample_random_creditor(creditor_weights, rng)
        creditor = creditor_params[creditor_id]
        muc, kappac = creditor["pref_settlement_rate"], creditor["settlement_rate_concentration_parameter"]
        nc = creditor["pref_num_pays"]
        Tc = creditor['num_pays_temperature']
        settlement_rate = muc if creditor['easy_negotiate']==1 else rng.beta(a=muc*kappac, b=(1-muc)*kappac)
        num_pays = sample_num_pays(nc, Tc, rng)
        settlements[settlement_id] = {"settlement_rate": settlement_rate,
                                      "num_pays": num_pays,
                                      "creditor_id": creditor_id}
    settlements_data = pd.DataFrame.from_dict(settlements, orient='index')

    # write out results
    data_dir = Path(__file__).resolve().parents[2] / "data"
    data_dir.mkdir(parents=False, exist_ok=True)

    creditors_data.to_csv(data_dir / "creditors.csv", index_label="creditor_id")
    settlements_data.to_csv(data_dir / "historical_settlements.csv", index_label="settlement_id")

    # create client portfolio data
    clients = {}
    client_ids = np.arange(500)
    for client_id in client_ids:
        name = fake.name()
        num_debts = rng.integers(low=2, high=10)
        debts = {}
        total_enrolled_balance = 0.0
        for _debt_id in range(num_debts):
            debt_id = str(client_id) + '-' + str(_debt_id)
            creditor_id = sample_random_creditor(creditor_weights, rng)
            balance = round(1000 + 9000*np.random.default_rng().uniform(),2)
            debts[debt_id] = {'creditor_id': creditor_id,
                              'balance': balance}
            total_enrolled_balance += balance
        clients[client_id] = {'name': name,
                              'total_enrolled_balance': total_enrolled_balance,
                              'monthly_deposit': round(total_enrolled_balance*0.8/60, 2),
                              'debts': debts}


    client_data = pd.DataFrame(
        [
            {'client_id': client_id,
             'name': client_info['name'],
             'total_enrolled_balance': client_info['total_enrolled_balance'],
             'monthly_deposit': client_info['monthly_deposit'],
             'debt_id': debt_id,
             'balance': debt_info['balance'],
             'creditor_id': debt_info['creditor_id']
             }
            for client_id, client_info in clients.items()
            for debt_id, debt_info in client_info['debts'].items()
        ]
    ).set_index(['client_id', 'debt_id'])

    client_data.to_csv(data_dir / "client_data.csv", index_label=['client_id', 'debt_id'])


if __name__ == "__main__":
    main()
