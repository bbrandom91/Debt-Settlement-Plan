from datetime import date

import pandas as pd
import pytest

from optimization_model import FEE_RATE
from persistence import save_client_schedules
from rollups import client_monthly_rollup, month_to_date
from schemas import Client, ClientSchedule, Debt, DebtSchedule


@pytest.fixture
def client_schedule() -> ClientSchedule:
    debt_a = Debt("1-0", 7, "Alpha Bank", 1000.0, 0.5, 2)
    debt_b = Debt("1-1", 9, "Beta Card", 600.0, 0.5, 1)
    client = Client(1, "Test Client", date(2020, 1, 1), 300.0, (debt_a, debt_b))
    # debt A: 2 payments of 250 starting month 1, fees 100 x 2 months
    schedule_a = DebtSchedule(
        debt_a, {1: 250.0, 2: 250.0}, {1: 125.0, 2: 125.0}
    )
    # debt B: 1 payment of 300 at month 0, fee 150 in one month
    schedule_b = DebtSchedule(debt_b, {0: 300.0}, {0: 150.0})
    return ClientSchedule(client, (schedule_a, schedule_b))


def test_save_round_trip(client_schedule, tmp_path):
    save_client_schedules([client_schedule], tmp_path)

    clients = pd.read_parquet(tmp_path / "clients.parquet")
    debts = pd.read_parquet(tmp_path / "debt_schedules.parquet")
    monthly = pd.read_parquet(tmp_path / "debt_monthly.parquet")

    assert len(clients) == 1
    assert clients.loc[0, "total_balance"] == pytest.approx(1600.0)
    assert clients.loc[0, "gross_possible_fees"] == pytest.approx(FEE_RATE * 1600.0)
    assert clients.loc[0, "enrollment_date"] == pd.Timestamp("2020-01-01")

    debts = debts.set_index("debt_id")
    assert len(debts) == 2
    assert debts.loc["1-0", "start_month_index"] == 1
    assert debts.loc["1-0", "end_month_index"] == 2
    assert debts.loc["1-1", "start_month_index"] == 0
    assert debts.loc["1-1", "end_month_index"] == 0

    sums = monthly.groupby("debt_id")[["payment", "fee"]].sum()
    assert sums.loc["1-0", "payment"] == pytest.approx(500.0)
    assert sums.loc["1-0", "fee"] == pytest.approx(250.0)
    assert sums.loc["1-1", "payment"] == pytest.approx(300.0)
    assert len(monthly) == 3  # 2 rows for debt A, 1 for debt B


def test_save_overwrites_existing_files(client_schedule, tmp_path):
    save_client_schedules([client_schedule], tmp_path)
    save_client_schedules([client_schedule], tmp_path)
    assert len(pd.read_parquet(tmp_path / "clients.parquet")) == 1


def test_client_monthly_rollup_escrow_balance():
    monthly = pd.DataFrame(
        {
            "month_index": [0, 0, 1, 2],
            "payment": [300.0, 0.0, 250.0, 250.0],
            "fee": [150.0, 0.0, 125.0, 125.0],
        }
    )
    timeline = client_monthly_rollup(monthly, monthly_deposit=300.0, gross_possible_fees=400.0)

    assert list(timeline.index) == [0, 1, 2]
    # deposits cum: 300, 600, 900; outflows cum: 450, 825, 1200
    assert timeline["escrow_balance"].tolist() == pytest.approx([-150.0, -225.0, -300.0])
    assert timeline["cum_fees_pct"].tolist() == pytest.approx([37.5, 68.75, 100.0])


def test_client_monthly_rollup_fills_gap_months():
    monthly = pd.DataFrame({"month_index": [0, 3], "payment": [10.0, 10.0], "fee": [0.0, 0.0]})
    timeline = client_monthly_rollup(monthly, monthly_deposit=100.0, gross_possible_fees=0.0)
    assert list(timeline.index) == [0, 1, 2, 3]
    assert timeline["payments"].tolist() == [10.0, 0.0, 0.0, 10.0]
    assert timeline["cum_fees_pct"].tolist() == [0.0] * 4  # no divide-by-zero


def test_month_to_date():
    assert month_to_date(date(2020, 1, 1), 0) == pd.Timestamp("2020-01-01")
    assert month_to_date(date(2020, 1, 1), 14) == pd.Timestamp("2021-03-01")
