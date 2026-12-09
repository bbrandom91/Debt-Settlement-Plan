"""Persist client schedules to disk as parquet long tables.

The files written here are the contract with the Streamlit dashboard (see
``dashboard/``), which reads them directly and does not import from ``src``.

Files written to ``out_dir``:
    clients.parquet        one row per client
    debt_schedules.parquet one row per scheduled debt
    debt_monthly.parquet   one row per debt per month with a payment or fee

Months are stored as integer offsets from enrollment (month 0 is the
enrollment month); the dashboard converts them to dates.
"""

from pathlib import Path
from typing import Sequence

import pandas as pd

from optimization_model import FEE_RATE
from schemas import ClientSchedule

CLIENTS_FILE = "clients.parquet"
DEBT_SCHEDULES_FILE = "debt_schedules.parquet"
DEBT_MONTHLY_FILE = "debt_monthly.parquet"


def schedules_to_frames(
    client_schedules: Sequence[ClientSchedule],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Flattens client schedules into three tables.

    Produces one row per client, one row per scheduled debt, and one row per debt per month that
    has a payment or a fee. Months are integer offsets from enrollment.

    Args:
        client_schedules: The schedules to flatten, as returned by run_optimization.

    Returns:
        A tuple (clients, debt_schedules, debt_monthly) of DataFrames, with the columns written to
        the corresponding parquet files. An empty input gives empty frames with the same columns.
    """
    client_rows = []
    debt_rows = []
    monthly_rows = []

    for client_schedule in client_schedules:
        client = client_schedule.client
        client_rows.append(
            {
                "client_id": client.client_id,
                "client_name": client.client_name,
                "enrollment_date": pd.Timestamp(client.enrollment_date),
                "total_balance": client.total_balance,
                "monthly_deposit": client.monthly_deposit,
                "gross_possible_fees": FEE_RATE * client.total_balance,
            }
        )

        for debt_schedule in client_schedule.debt_schedules:
            debt = debt_schedule.debt
            # a debt's activity spans its payments and fees; payments always cover
            # the whole settlement so they define the end month
            debt_rows.append(
                {
                    "client_id": client.client_id,
                    "debt_id": debt.debt_id,
                    "creditor_id": debt.creditor_id,
                    "creditor_name": debt.creditor_name,
                    "balance": debt.balance,
                    "settlement_rate": debt.settlement_rate,
                    "num_pays": debt.num_pays,
                    "start_month_index": debt_schedule.start_month_index,
                    "end_month_index": max(debt_schedule.payments),
                }
            )

            for month_index in sorted(set(debt_schedule.payments) | set(debt_schedule.fees)):
                monthly_rows.append(
                    {
                        "client_id": client.client_id,
                        "debt_id": debt.debt_id,
                        "month_index": month_index,
                        "payment": debt_schedule.payments.get(month_index, 0.0),
                        "fee": debt_schedule.fees.get(month_index, 0.0),
                    }
                )

    clients = pd.DataFrame(
        client_rows,
        columns=[
            "client_id", "client_name", "enrollment_date",
            "total_balance", "monthly_deposit", "gross_possible_fees",
        ],
    )
    debt_schedules = pd.DataFrame(
        debt_rows,
        columns=[
            "client_id", "debt_id", "creditor_id", "creditor_name", "balance",
            "settlement_rate", "num_pays", "start_month_index", "end_month_index",
        ],
    )
    debt_monthly = pd.DataFrame(
        monthly_rows,
        columns=["client_id", "debt_id", "month_index", "payment", "fee"],
    )
    return clients, debt_schedules, debt_monthly


def save_client_schedules(client_schedules: Sequence[ClientSchedule], out_dir: Path) -> None:
    """Writes the schedules to disk as three parquet files, overwriting any existing ones.

    Args:
        client_schedules: The schedules to save, as returned by run_optimization.
        out_dir: Directory to write clients.parquet, debt_schedules.parquet and
            debt_monthly.parquet to. Created, with any missing parents, if it does not exist.

    Returns:
        None. The files are written as a side effect.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    clients, debt_schedules, debt_monthly = schedules_to_frames(client_schedules)
    clients.to_parquet(out_dir / CLIENTS_FILE, index=False)
    debt_schedules.to_parquet(out_dir / DEBT_SCHEDULES_FILE, index=False)
    debt_monthly.to_parquet(out_dir / DEBT_MONTHLY_FILE, index=False)


__all__ = ["save_client_schedules", "schedules_to_frames"]
