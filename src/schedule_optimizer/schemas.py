from collections import Counter
from dataclasses import dataclass
from dataclasses import field
from datetime import date
from enum import Enum
from enum import StrEnum
from typing import Dict, List, Optional, Tuple, Mapping

@dataclass(frozen=True)
class Debt:
    """A single enrolled debt and its estimated expected settlement parameters.

    Attributes:
        debt_id: Unique identifier for an enrolled debt.
        creditor_id: Unique identifier for a creditor.
        creditor_name: Human readable, real world name for the creditor.
        balance: Enrolled balance for the debt in dollars and cents.
        settlement_rate: Expected settlement rate, estimated from data.
        num_pays: Expected number of payments, estimated from data.
    """

    debt_id: str
    creditor_id: int
    creditor_name: str
    balance: float
    settlement_rate: float
    num_pays: int

@dataclass(frozen=True)
class Client:
    """A single client, including all the client information necessary for the settlement scheduler.

    Attributes:
        client_id: Unique identifier for a client.
        client_name: Human readable, real world name for the client.
        enrollment_date: date the client enrolled
        total_balance: Total enrolled balance for the client. Computed by summing over enrolled debts.
        monthly_deposit: How much the client deposits into escrow each month.
        debts: Enrolled debts for the client.
    """

    client_id: int
    client_name: str
    enrollment_date: date
    total_balance: float = field(init=False)
    monthly_deposit: float
    debts: Tuple[Debt]

    def __post_init__(self) -> None:
        total_balance = sum([debt.balance for debt in self.debts])
        object.__setattr__(self, "total_balance", total_balance)

@dataclass(frozen=True)
class DebtSchedule:
    """A projected settlement for a single debt.

    Attributes:
        debt: the debt being settled
        payments: dict like {month_index: payment}, where month_index is number of months offset from enrollment,
            and payment is the actual amount in dollars and cents.
        fees: same structure as payments, but for fees
        start_month: month index of when the settlement starts
    """
    debt: Debt
    payments: Mapping[int, float]
    fees: Mapping[int, float]

    @property
    def start_month_index(self) -> int:
        # min(dict) returns min(dict.keys)
        return min(self.payments)

@dataclass(frozen=True)
class ClientSchedule:
    """All scheduled debts for a client.

    Attributes:
        client: Client object for the client whose schedule we are building
        debt_schedules: collection of schedules for each debt in client's debt portfolio
        monthly_payments: Per month index, total amount paid out in settlement payments
        monthly_fees: Per month index, total amount paid out in fees
    """

    client: Client
    debt_schedules: Tuple[DebtSchedule, ...]
    # this doesn't double on memory per debt, just creates pointers
    monthly_payments: Mapping[int, float] = field(init=False)
    monthly_fees: Mapping[int, float] = field(init=False)

    def __post_init__(self):
        # build monthly_payments and monthly_fees
        monthly_payments = {}
        monthly_fees = {}
        for debt_schedule in self.debt_schedules:
            for month_index, payment in debt_schedule.payments.items():
                monthly_payments[month_index] = monthly_payments.get(month_index, 0.0) + payment
            for month_index, fee in debt_schedule.fees.items():
                monthly_fees[month_index] = monthly_fees.get(month_index, 0.0) + fee
        object.__setattr__(self, "monthly_payments", monthly_payments)
        object.__setattr__(self, "monthly_fees", monthly_fees)




__all__ = ['Debt', 'Client', 'DebtSchedule', 'ClientSchedule']


