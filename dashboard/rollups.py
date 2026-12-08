"""Pure helpers for the dashboard (no Streamlit imports so they can be unit-tested)."""

import pandas as pd


def month_to_date(enrollment_date, month_index: int) -> pd.Timestamp:
    """Date of a month index, where month 0 is the enrollment month."""
    return pd.Timestamp(enrollment_date) + pd.DateOffset(months=int(month_index))


def client_monthly_rollup(
    debt_monthly: pd.DataFrame,
    monthly_deposit: float,
    gross_possible_fees: float,
) -> pd.DataFrame:
    """Roll one client's per-debt monthly rows up into a month-by-month timeline.

    Args:
        debt_monthly: rows for a single client with columns month_index, payment, fee.
        monthly_deposit: amount deposited into escrow every month starting at month 0.
        gross_possible_fees: total fees if every enrolled dollar is fully fee-assessed.

    Returns:
        Frame indexed by month_index (0 through the last active month) with columns
        payments, fees, deposits_cum, escrow_balance and cum_fees_pct.
        escrow_balance = cumulative deposits - cumulative payments - cumulative fees,
        matching the balance constraint in the optimizer.
    """
    by_month = debt_monthly.groupby("month_index")[["payment", "fee"]].sum()
    last_month = int(by_month.index.max())
    timeline = by_month.reindex(range(last_month + 1), fill_value=0.0)
    timeline.index.name = "month_index"
    timeline = timeline.rename(columns={"payment": "payments", "fee": "fees"})

    timeline["deposits_cum"] = monthly_deposit * (timeline.index + 1)
    timeline["escrow_balance"] = (
        timeline["deposits_cum"] - timeline["payments"].cumsum() - timeline["fees"].cumsum()
    )
    if gross_possible_fees:
        timeline["cum_fees_pct"] = timeline["fees"].cumsum() / gross_possible_fees * 100
    else:
        timeline["cum_fees_pct"] = 0.0
    return timeline
