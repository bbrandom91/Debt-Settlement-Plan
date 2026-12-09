"""Immutable data classes describing the inputs and outputs of the settlement schedule optimizer.

Debt and Client describe what is enrolled. DebtSchedule and ClientSchedule describe the projected
payments and fees the optimizer produces for a single debt and for a whole client, respectively.
Months are always expressed as integer offsets from the client's enrollment date.
"""
from dataclasses import dataclass
from dataclasses import field
from datetime import date
from typing import Tuple, Mapping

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
        enrollment_date: Date the client enrolled.
        total_balance: Total enrolled balance for the client. Computed by summing over enrolled debts.
        monthly_deposit: How much the client deposits into escrow each month.
        debts: Enrolled debts for the client.
    """

    client_id: int
    client_name: str
    enrollment_date: date
    total_balance: float = field(init=False)
    monthly_deposit: float
    debts: Tuple[Debt, ...]

    def __post_init__(self) -> None:
        """Computes total_balance by summing the balances of the enrolled debts.

        The class is frozen, so the derived field is set with object.__setattr__.
        """
        total_balance =sum([debt.balance for debt in self.debts])
        object.__setattr__(self, "total_balance", total_balance)

@dataclass(frozen=True)
class DebtSchedule:
    """A projected settlement for a single debt.

    Attributes:
        debt: The debt being settled.
        payments: Dict like {month_index: payment}, where month_index is the number of months offset
            from enrollment, and payment is the actual amount in dollars and cents.
        fees: Same structure as payments, but for fees.
    """
    debt: Debt
    payments: Mapping[int, float]
    fees: Mapping[int, float]

    @property
    def start_month_index(self) -> int:
        """Month index of the earliest payment, i.e. when the settlement starts."""
        # min(dict) returns min(dict.keys)
        return min(self.payments)

@dataclass(frozen=True)
class ClientSchedule:
    """All scheduled debts for a client.

    Attributes:
        client: Client object for the client whose schedule we are building.
        debt_schedules: Collection of schedules for each debt in the client's debt portfolio.
        monthly_payments: Per month index, total amount paid out in settlement payments.
        monthly_fees: Per month index, total amount paid out in fees.
    """

    client: Client
    debt_schedules: Tuple[DebtSchedule, ...]
    # derived in __post_init__ by summing over debt_schedules; not constructor arguments
    monthly_payments: Mapping[int, float] = field(init=False)
    monthly_fees: Mapping[int, float] = field(init=False)

    def __post_init__(self):
        """Computes monthly_payments and monthly_fees by summing across the debt schedules.

        The class is frozen, so the derived fields are set with object.__setattr__.
        """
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


