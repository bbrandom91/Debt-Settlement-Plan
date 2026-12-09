"""Builds optimized settlement schedules for sample clients and saves them to disk.

Run as a script. It reads the fitted settlement terms (data/fitted_settlement_terms.json) and the
client and creditor tables (data/client_data.csv, data/creditors.csv), and builds a Client, with
its Debts, for each client. Each debt's settlement rate and number of payments come from the
fitted terms for its creditor, or the global values if the creditor has no fitted terms. Every
client is assumed to have enrolled on 2020-01-01.

Only the first 10 clients are optimized, to get a workable sample quickly. Each is passed to
run_optimization, and the resulting schedules are saved to data/schedules.
"""
import pandas as pd
from tqdm import tqdm
from schemas import Client, Debt
from pathlib import Path
from datetime import date
import json
from optimization_model import run_optimization
from persistence import save_client_schedules

data_dir = Path(__file__).resolve().parents[2] / "data"
settlement_params_path = data_dir / "fitted_settlement_terms.json"
client_data_path = data_dir / "client_data.csv"
creditor_data_path = data_dir / "creditors.csv"


def get_settlement_rate_and_num_pays(creditor_id, settlement_params: dict):
    """Gets the expected settlement rate and number of pays for a given creditor.

    Looks up the estimated settlement rate and number of payments for the creditor in the fitted
    settlement terms. If the creditor has no fitted terms, the global values are used instead.

    Args:
        creditor_id: Unique identifier for the creditor. Matched against the string keys of the
            fitted terms.
        settlement_params: The fitted settlement terms, as loaded from the JSON file, with
            "creditors" (keyed by creditor id) and "global" entries.

    Returns:
        A tuple (settlement_rate, num_pays) of a float and an int.
    """
    if str(creditor_id) in settlement_params['creditors'].keys():
        settlement_rate = settlement_params['creditors'][str(creditor_id)]['settlement_rate']
        num_pays = settlement_params['creditors'][str(creditor_id)]['num_pays']
    else:
        settlement_rate = settlement_params['global']['settlement_rate']
        num_pays = settlement_params['global']['num_pays']
    return float(settlement_rate), int(num_pays)


def main() -> None:
    """Builds, optimizes and saves settlement schedules for the sample clients.

    Loads the fitted settlement terms and the client and creditor data, builds a Client for each
    client, runs the optimization for the first 10, and saves the schedules to data/schedules.

    Returns:
        None. The schedules are written to disk as a side effect.
    """
    with open(settlement_params_path, "r", encoding="utf-8") as file:
        settlement_params = json.load(file)

    client_data = pd.read_csv(client_data_path, usecols=['client_id', 'debt_id', 'name', 'monthly_deposit', 'balance', 'creditor_id'])
    client_data.rename(columns={'name': 'client_name'}, inplace=True)
    creditor_data = pd.read_csv(creditor_data_path, usecols=['creditor_id', 'name'])
    creditor_data.rename(columns={'name': 'creditor_name'}, inplace=True)

    client_data = pd.merge(left=client_data, right=creditor_data, on='creditor_id', how='left')

    # Build the client objects
    gb = client_data.groupby(['client_id', 'client_name', 'monthly_deposit'])
    clients = []
    for (client_id, client_name, monthly_deposit), debt in gb:
        debts = tuple(Debt(str(row.debt_id), int(row.creditor_id), str(row.creditor_name), float(row.balance), *get_settlement_rate_and_num_pays(row.creditor_id, settlement_params)) for row in debt.itertuples())  # pyright: ignore[reportArgumentType]
        client = Client(int(client_id), str(client_name), date(2020, 1, 1), float(monthly_deposit), debts)  # pyright: ignore[reportArgumentType]
        clients.append(client)

    client_schedules = []
    clients = clients[:10]  # this is here so we get a workable sample quickly
    for client in tqdm(clients, desc="Optimizing clients", unit="client"):
        client_schedule = run_optimization(client)
        client_schedules.append(client_schedule)

    schedules_dir = data_dir / "schedules"
    save_client_schedules(client_schedules, schedules_dir)
    print(f"Saved {len(client_schedules)} client schedules to {schedules_dir}")


if __name__ == "__main__":
    main()
