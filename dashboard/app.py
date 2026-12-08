"""Streamlit dashboard for client settlement schedules.

Run from the repo root:
    streamlit run dashboard/app.py

Reads the parquet files written by src/schedule_optimizer/build_settlements.py
from data/schedules/. It deliberately does not import from src/.
"""

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from rollups import client_monthly_rollup, month_to_date

SCHEDULES_DIR = Path(__file__).resolve().parents[1] / "data" / "schedules"

st.set_page_config(page_title="Settlement schedules", layout="wide")


@st.cache_data
def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    clients = pd.read_parquet(SCHEDULES_DIR / "clients.parquet")
    debts = pd.read_parquet(SCHEDULES_DIR / "debt_schedules.parquet")
    monthly = pd.read_parquet(SCHEDULES_DIR / "debt_monthly.parquet")
    return clients, debts, monthly


try:
    clients, debts, monthly = load_data()
except FileNotFoundError:
    st.error(
        f"No schedules found in `{SCHEDULES_DIR}`. "
        "Run `python src/schedule_optimizer/build_settlements.py` first."
    )
    st.stop()

# --- sidebar: client picker -------------------------------------------------
names = clients.set_index("client_id")["client_name"]
client_id = st.sidebar.selectbox(
    "Client",
    options=names.index.tolist(),
    format_func=lambda cid: f"{cid} - {names[cid]}",
)

client = clients[clients["client_id"] == client_id].iloc[0]
client_debts = debts[debts["client_id"] == client_id].copy()
client_monthly = monthly[monthly["client_id"] == client_id]
enrollment_date = client["enrollment_date"]

client_debts["start_date"] = client_debts["start_month_index"].map(
    lambda i: month_to_date(enrollment_date, i)
)
# end bar one month after the last payment so single-payment debts stay visible
client_debts["end_date"] = client_debts["end_month_index"].map(
    lambda i: month_to_date(enrollment_date, i + 1)
)

# --- header card ------------------------------------------------------------
st.title(f"{client['client_name']}")
with st.container(border=True):
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Client ID", int(client["client_id"]))
    c2.metric("Client name", client["client_name"])
    c3.metric("Enrollment date", enrollment_date.strftime("%Y-%m-%d"))
    c4.metric("Total enrolled balance", f"${client['total_balance']:,.2f}")
    c5.metric("Gross possible fees", f"${client['gross_possible_fees']:,.2f}")

# --- debts table ------------------------------------------------------------
st.subheader("Debts")
table = client_debts.sort_values("start_month_index")[
    ["debt_id", "creditor_name", "balance", "settlement_rate", "num_pays", "start_date"]
]
st.dataframe(
    table,
    hide_index=True,
    width="stretch",
    column_config={
        "debt_id": "Debt ID",
        "creditor_name": "Creditor",
        "balance": st.column_config.NumberColumn("Balance", format="$%.2f"),
        "settlement_rate": st.column_config.NumberColumn("Est. settlement rate", format="percent"),
        "num_pays": st.column_config.NumberColumn("Est. # pays", format="%d"),
        "start_date": st.column_config.DateColumn("Start date", format="MMM YYYY"),
    },
)

# --- gantt ------------------------------------------------------------------
st.subheader("Settlement timeline")
gantt = client_debts.sort_values("start_month_index").copy()
gantt["start_label"] = gantt["start_date"].dt.strftime("%b %Y")
fig = px.timeline(
    gantt,
    x_start="start_date",
    x_end="end_date",
    y="debt_id",
    custom_data=["debt_id", "creditor_name", "balance", "start_label"],
)
fig.update_traces(
    hovertemplate=(
        "Debt ID: %{customdata[0]}<br>"
        "Creditor: %{customdata[1]}<br>"
        "Balance: $%{customdata[2]:,.2f}<br>"
        "Start: %{customdata[3]}<extra></extra>"
    )
)
fig.update_yaxes(autorange="reversed", title="Debt")
fig.update_xaxes(title=None)
st.plotly_chart(fig, width="stretch")

# --- balance and fee charts -------------------------------------------------
timeline = client_monthly_rollup(
    client_monthly,
    monthly_deposit=client["monthly_deposit"],
    gross_possible_fees=client["gross_possible_fees"],
).reset_index()
timeline["date"] = timeline["month_index"].map(lambda i: month_to_date(enrollment_date, i))

left, right = st.columns(2)
with left:
    st.subheader("Escrow balance")
    balance_fig = px.line(timeline, x="date", y="escrow_balance")
    balance_fig.add_hline(y=0, line_dash="dot", line_color="gray")
    balance_fig.update_yaxes(title="Balance ($)", tickprefix="$")
    balance_fig.update_xaxes(title=None)
    st.plotly_chart(balance_fig, width="stretch")
with right:
    st.subheader("Cumulative fees collected")
    fee_fig = px.line(timeline, x="date", y="cum_fees_pct")
    fee_fig.update_yaxes(title="% of gross possible fees", ticksuffix="%")
    fee_fig.update_xaxes(title=None)
    st.plotly_chart(fee_fig, width="stretch")
