"""Constraint-programming model that schedules a client's debt settlements.

Given a client's monthly deposit and enrolled debts, builds an OR-Tools CP-SAT model that picks a
start month for each debt's settlement. Every debt is settled exactly once, in equal monthly
payments, with the settlement fee spread over the first (at most) 12 payments. The escrow balance
must never go negative in any month. The solve has two stages: first minimize the month the client
graduates (the last payment), then, holding that month fixed, minimize the sum of start months so
settlements happen as early as possible. Solves are tried over an expanding time horizon, which
keeps the number of variables, and so the solve time, small when a short schedule is feasible.

All money inside the model is in integer cents (see SCALE); schedules are returned in dollars.
"""
from math import ceil

from ortools.sat.python import cp_model

from schemas import Client, DebtSchedule, ClientSchedule

SCALE = 100  # dollars -> cents conversion factor
FEE_RATE = 0.25 # fee is 25%

def run_optimization(
        client: Client,
        initial_T: int = 60, 
        step: int = 20,
        max_T: int = 120,
        time_limit_seconds: float = 60.0,
        relative_gap: float = 0.01,
        absolute_gap: float = 1.0
) -> ClientSchedule :
    """Builds an optimized settlement schedule for a client.

    Solves the model over horizons of initial_T, initial_T + step, ... up to max_T months,
    stopping at the first horizon that is feasible. At each horizon, stage 1 minimizes the
    graduation month and stage 2 minimizes the sum of settlement start months with the graduation
    month held fixed. Each settlement payment is the settlement amount divided by num_pays, and
    the fee is FEE_RATE of the balance spread over min(num_pays, 12) payments, both rounded up to
    the cent. Monthly deposits are assumed to equal client.monthly_deposit in every month starting
    at month 0.

    Args:
        client: The client to schedule, with their monthly deposit and enrolled debts.
        initial_T: Number of months in the first horizon tried.
        step: Number of months added to the horizon after each infeasible solve.
        max_T: Largest horizon, in months, that will be tried.
        time_limit_seconds: Intended solver time limit. Currently not applied to the solver.
        relative_gap: Intended relative optimality gap. Currently not applied to the solver.
        absolute_gap: Intended absolute optimality gap. Currently not applied to the solver.

    Returns:
        A ClientSchedule with, for each debt, the payments and fees by month index (months offset
        from enrollment, amounts in dollars and cents).

    Raises:
        ValueError: If the solver fails without proving infeasibility, or if no horizon up to
            max_T admits a feasible schedule.
    """
    # some useful constant to define now
    num_debts = len(client.debts)
    result_status = 'UNKNOWN'
    debts = client.debts
    debts_dict = {i: d for (i, d) in enumerate(debts)}
    debt_ids = list(debts_dict.keys())
    horizons = list(range(initial_T, max_T + 1, step))
    # for net scheduled transactions: for POC we'll simply copy scheduled transactions
    scheduled_transactions = max_T * [round(SCALE * client.monthly_deposit)]

    for horizon_end in horizons:
        horizon_end = int(horizon_end)

        model = cp_model.CpModel()
        solver = cp_model.CpSolver()
        # solver.parameters.relative_gap_limit = float(relative_gap)
        # solver.parameters.absolute_gap_limit = float(absolute_gap)

        # decision variable: x is a dictionary such that x[(i,t)] = x_{i,t}
        x = {(i,t) : model.NewBoolVar(f"x_{i}_{t}") for i in debt_ids for t in range(horizon_end)}

        # every debt i needs to be settled exactly once: forall i sum_t x_{i,t} = 1
        for debt_id in debt_ids:
            model.add(sum([x[(debt_id, t)] for t in range(horizon_end)]) == 1)

        # balance needs to be non-negative
        # first define a few useful parameters
        qp = {i: ceil(SCALE * debts_dict[i].settlement_rate*debts_dict[i].balance/debts_dict[i].num_pays) for i in debt_ids}
        qf = {i: ceil(SCALE * FEE_RATE * debts_dict[i].balance / min(debts_dict[i].num_pays, 12)) for i in debt_ids}

        ap = {(i,tp,t) : min(debts_dict[i].num_pays, max(0, t - tp + 1))
              for i in debt_ids
              for tp in range(horizon_end)
              for t in range(horizon_end)
              }
        af = {(i,tp,t) : min(min(debts_dict[i].num_pays, 12), max(0, t - tp + 1))
              for i in debt_ids
              for tp in range(horizon_end)
              for t in range(horizon_end)
              }
        # using fancy formula for balance at time t: set B_t >= 0
        for t in range(horizon_end):
            model.add(
                sum(scheduled_transactions[tp] for tp in range(t+1)) -
                sum(qp[i] * ap[(i,tp,t)] * x[i,tp] for i in debt_ids for tp in range(t+1)) -
                sum(qf[i] * af[(i,tp,t)] * x[i,tp] for i in debt_ids for tp in range(t+1))
                >= 0
            )

        # Create variable for graduation date; it must be larger than all last payments
        T_end = model.NewIntVar(0, horizon_end - 1, "T_end")
        for i in debt_ids:
            model.add(
                T_end >= sum(t * x[i,t] for t in range(horizon_end)) + debts[i].num_pays - 1
            )

        # stage 1 solve: minimize time in program
        model.Minimize(T_end)
        status = solver.Solve(model)

        # check if solved, and if not redo solve
        if status == cp_model.INFEASIBLE:
            continue
        elif status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            raise ValueError("failed to find sovability for model")

        # stage 2: hold T_end fixed, then minimize sum of start times
        model.Add(T_end == int(solver.Value(T_end)))
        model.Minimize(sum(t * x[i, t] for i in debt_ids for t in range(horizon_end)))
        status = solver.Solve(model)
        break

    # extract solution
    if status == cp_model.INFEASIBLE:
        raise ValueError("could not find solution for model")

    debt_schedules = []
    for debt_id in debt_ids:
        debt = debts_dict[debt_id]
        payments = {}
        fees = {}
        for t in range(horizon_end):
            x_it = solver.value(x[(debt_id, t)])
            if x_it:
                # payments[t] = qp[debt_id] / SCALE
                payments = {tp: qp[debt_id] / SCALE for tp in range(t, t + debt.num_pays)}
        start_month = min(payments)
        num_fee_pays = min(12, debt.num_pays)
        for t in range(start_month, start_month + num_fee_pays):
            fees[t] = qf[debt_id] / SCALE
        debt_schedule = DebtSchedule(debt, payments, fees)
        debt_schedules.append(debt_schedule)
    client_schedule = ClientSchedule(client, tuple(debt_schedules))

    return client_schedule








