import pandas as pd
from tqdm import tqdm
from schemas import *
from pathlib import Path
from datetime import date
import json
from optimization_model import run_optimization
from persistence import save_client_schedules

data_dir = Path(__file__).resolve().parents[2] / "data"
settlement_params_path = data_dir / "fitted_settlement_terms.json"
client_data_path = data_dir / "client_data.csv"
creditor_data_path = data_dir / "creditors.csv"

with open(settlement_params_path, "r", encoding="utf-8") as file:
    settlement_params = json.load(file)

client_data = pd.read_csv(client_data_path, usecols=['client_id', 'debt_id', 'name', 'monthly_deposit', 'balance', 'creditor_id'])
client_data.rename(columns={'name': 'client_name'}, inplace=True)
creditor_data = pd.read_csv(creditor_data_path, usecols=['creditor_id', 'name'])
creditor_data.rename(columns={'name': 'creditor_name'}, inplace=True)

client_data = pd.merge(left=client_data, right=creditor_data, on='creditor_id', how='left')

def get_settlement_rate_and_num_pays(creditor_id):
  """Gets the expected settlement rate and number of pays for a given creditor.

  Returns the estimated settlement rate and number of payments for the creditor id if the data exists.
  If the data does not exist, grab the global values instead.
  """
  if str(creditor_id) in settlement_params['creditors'].keys():
    settlement_rate = settlement_params['creditors'][str(creditor_id)]['settlement_rate']
    num_pays = settlement_params['creditors'][str(creditor_id)]['num_pays']
  else:
    settlement_rate = settlement_params['global']['settlement_rate']
    num_pays = settlement_params['global']['num_pays']
  return float(settlement_rate), int(num_pays)

# Build the client objects
gb = client_data.groupby(['client_id', 'client_name', 'monthly_deposit'])
clients = []
for (client_id, client_name, monthly_deposit), debt in gb:
  debts = tuple(Debt(str(row.debt_id), int(row.creditor_id), str(row.creditor_name), float(row.balance), *get_settlement_rate_and_num_pays(row.creditor_id)) for row in debt.itertuples())
  client = Client(int(client_id), str(client_name), date(2020, 1, 1), float(monthly_deposit), debts)
  clients.append(client)
# print(len(clients))
# print(clients[0])

client_schedules = []
clients = clients[:10]
for client in tqdm(clients, desc="Optimizing clients", unit="client"):
  client_schedule = run_optimization(client)
  client_schedules.append(client_schedule)

schedules_dir = data_dir / "schedules"
save_client_schedules(client_schedules, schedules_dir)
print(f"Saved {len(client_schedules)} client schedules to {schedules_dir}")

