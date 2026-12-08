# Introduction

This is a simplified version of a model I developed for planning out settlement schedules for clients in a debt settlement program. The basic high level idea is that there are certain rules a schedule must follow (escrow never going negative, all debts settled exactly once, no missed payments, etc.), and we can define what an optimal schedule looks like (in this case I simply use quickest program completion as the objective). We can feed these rules into a model and it spits out a settlement schedule plan. This plan yields a rich collection of information with several downstream use cases; here I am just making a few plots.

Getting into the formal technical details: we treat the problem as a binary integer linear programming problem, where we introduce variables for when to try to settle each account, business rules get baked in as constraints, and business obectives become objective functions within the problem. 

This approach has some very nice properties to it, such as:
- The model is defined declaratively, meaning we specify what we want and the solver figures it out for us; we don't need to tinker with the inner workings of the solver.
- The approach is highly modular; new rules can be introduced simply as additional constraints, provided you can come up with an appropriate mapping from the business problem to the math problem. A new rule can be accomodated in as little as a single line of code.
-  The model is (somewhat) easy to interpret. The math is complicated but concepts translate over naturally, so that it's easy to explain to someone else what the model is doing.
- A well developed theory on the subject allows us to be sure that a solution is optimal (or at least: we can differentiate between an optimal solution and one that is merely feasible)

The main downside is that it does not handle stochasticity very well. Uncertain model inputs get reduced to mere point estimates. Stochastic optimization methods like reinforcement learning can overcome this, but they come with more compute overhead, are not as easy to interpret, and don't come with the same theoretical guarantees of optimality. That's the tradeoff to be made, but if using point estimates is sufficient then the approach laid out here provides a good starting point for building a more sophisticated model. 

## The problem

A client enrolls a set of debts and makes a *fixed* monthly deposit into an escrow account. Over the duration of the program each debt is settled with its creditor for a fraction of the balance (the *settlement rate*), paid in one or more monthly installments, and the company collects a fee (modeled here as 25% of the balance in 12 monthly installments after the settlement). Debts are not settled all at the same time; negotiators can negotiate a settlement only when the client has enough funds, meaning once the settlement is made, the client will be able to make all the future installment payments (both for the settlement and the fee). 

The timing is important. Too soon and the client can't make the payments; too late and the client is in the program longer than necessary, and they may become more impatient, or the creditor may become impatient and open up litigation. But the *order* matters as well. Settling account A before account B may cause the client to have to stay in the program longer than if B were settled before A. And that's to say nothing of managing litigation risk.

## The optimization model

For each client, the model decides the month in which each debt's settlement begins. The rules are:

- Every debt is settled exactly once.
- A settlement pays `settlement_rate * balance / num_pays` per month for `num_pays` consecutive months, with no missed payments.
- Fees are 25% of the balance, collected in equal installments over the first `min(num_pays, 12)` months of each settlement.
- The escrow balance (cumulative deposits minus payments and fees) can never go negative in any month.

The objective is lexicographic. First, minimize the month the client graduates (the last payment of the last settlement). Then, holding graduation fixed, minimize the sum of start times so that settlements happen as early as possible. The second solve is important because without it the solver could push settlements out without penalty. The output is a target settlement *month* for each debt.

The model is built with [OR-Tools](https://developers.google.com/optimization) CP-SAT in [optimization_model.py](src/schedule_optimizer/optimization_model.py). It tries several solves over an expanding time horizon. It does this to reduce the number of variables and thus increase the solve speed.

## Where the model inputs come from

The optimizer needs an expected settlement rate and number of payments for each debt, and these depend on the creditor. In practice they are estimated from historical settlements. Many creditors have little history, and a few have none, so naive per-creditor averages would be noisy.

[estimate_settlement_terms.py](src/terms_estimator/estimate_settlement_terms.py) fits an empirical Bayes hierarchical model. Creditor means are drawn from a population distribution, and some creditors are detected as "fixed-rate" (they always settle on identical terms). Creditors with few settlements are shrunk toward the population average, and creditors with no history fall back to the global values. Settlement rates and number of payments are for simplicity treated similarly (as normal random variables), and in practice number of payments is rounded to a whole number.

## Data

All data is synthetic. [create_historical_settlements.py](src/create_data/create_historical_settlements.py) generates, from a seeded random number generator and Faker:

- A set of creditors, each with a preferred settlement rate and number of payments, a varying amount of negotiating variability, and some that accept lump sums only
- A set of historical settlements drawn from those creditors, including observed settlement rates
- A set of clients each with 2-10 debts, with monthly deposits sized to approximately a 60-month program

The generating process is documented in the docstring at the top of that file. The `data/` directory is not checked in; the commands below regenerate it.

## Running it

Requires Linux, macOS or WSL, plus [uv](https://docs.astral.sh/uv/) and `make`.

```bash
make dev                                                  # create .venv with all dependencies
uv run python src/create_data/create_historical_settlements.py   # 1. simulate creditors, settlements and clients
uv run python src/terms_estimator/estimate_settlement_terms.py   # 2. fit settlement terms per creditor
make schedules                                            # 3. optimize each client and save the schedules
make dashboard                                            # 4. explore the results in Streamlit
```

Other targets: `make test` runs the tests, `make lint` runs Ruff, and `make help` lists everything.

Step 3 currently optimizes only the first 10 clients (see `clients[:10]` in [build_settlements.py](src/schedule_optimizer/build_settlements.py)). Remove that slice to run on all, but this can be a time intensive process.

## The dashboard

The Streamlit app in [dashboard/](dashboard/) reads the saved schedules and, for a selected client, shows the debts and their estimated terms, a Gantt chart of when each settlement runs, the escrow balance over time, and cumulative fees collected as a percentage of the maximum possible. The screenshots below are for one synthetic client.

**Debts and start dates.** Each debt's balance, estimated settlement rate and number of payments, and the month the optimizer chose to start settling it.

![Client summary and a table of the client's debts with balance, estimated settlement rate, estimated number of payments and settlement start date](docs/dashboard-table.png)

**Settlement timeline.** One bar per debt, spanning the months in which payments are made. Lump-sum settlements show up as short bars and multi-payment settlements as long ones, and the optimizer overlaps them as far as the escrow balance allows.

![Gantt chart showing when each of the client's nine settlements starts and ends between 2020 and 2025](docs/dashboard-gantt-timeline.png)

**Escrow balance and fees.** On the left, the escrow balance after each month's deposits, payments and fees. It stays at or above the dotted zero line, which is the model's central constraint, and several of the dips come close to touching it. On the right, cumulative fees collected as a percentage of the maximum possible.

![Two line charts: the client's escrow balance over time, which never goes below zero, and cumulative fees collected as a percentage of gross possible fees, rising to 100%](docs/dashboard-balance-and-fees.png)

## Project layout

```
src/
  create_data/         simulates creditors, historical settlements and clients
  terms_estimator/     empirical Bayes estimates of settlement terms per creditor
  schedule_optimizer/  the CP-SAT model, data schemas, and parquet persistence
dashboard/             Streamlit app and rollup helpers (reads parquet only, never imports src/)
tests/                 tests for persistence and rollups
```

## Simplifications

This is a proof of concept, and several things are deliberately simplified:

- Settlement terms are point estimates; uncertainty in the estimates is not carried into the optimization (see the discussion above).
- Future deposits are assumed to be the same fixed amount every month. That also means other kinds of fees are not included.
- The only objective is time to graduation, with no trade-off against fees or client risk, whether it be churn or legal.
- Creditors always honor the estimated terms, so there are no failed or renegotiated settlements.
- There is no distinction between original creditors and debt collectors / debt buyers. And in particular no accounting for transfer of debt from original creditor to a third party.
- The synthetic data is much cleaner than real-world data.
