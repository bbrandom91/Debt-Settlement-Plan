# Introduction

This is a simplified version of a model I developed for planning out settlement schedules for clients in a debt settlement program. The basic high level idea is that there are certain rules a schedule must follow (escrow never going negative, all debts settled exactly once, no missed payments, etc.), and we can define what an optimal schedule looks like (in this case I simply use quickest program completion as the objective). We can then use open source tools to actually construct that schedule. The output is a rich collection of information with several downstream use cases; here I am just making a few plots.

Getting into the formal technical details: we treat the problem as a binary integer linear programming problem, where we introduce variables for when to try to settle each account, business rules get baked in as constraints, and business obectives become objective functions within the problem. 

This approach has some very nice properties to it, such as:
- The model is defined declaratively, meaning we specify what we want and the solver figures it out for us; we don't need to tinker with the inner workings of the solver.
- The approach is highly modular; new rules can be introduced simply as additional constraints, provided you can come up with an appropriate mapping from the business problem to the math problem. A new rule can be accomodated in as little as a single line of code.
-  The model is (somewhat) easy to interpret. The math is complicated but concepts translate over naturally, so that it's easy to explain to someone else what the model is doing.
- A well developed theory on the subject allows us to be sure that a solution is optimal (or at least: we can differentiate between an optimal solution and one that is merely feasible)

The main downside is that it does not handle stochasticity very well. Uncertain model inputs get reduced to mere point estimates. Stochastic optimization methods like reinforcement learning can overcome this, but they come with more compute overhead, are not as easy to interpret, and don't come with the same theoretical guarantees of optimality. That's the tradeoff to be made, but if using point estimates is sufficient then the approach laid out here provides a good starting point for building a more sophisticated model. 