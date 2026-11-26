# Stage 1 design

The environment is a Gymnasium-compatible simultaneous two-agent world. A connected undirected NetworkX graph represents an abstract network. The attacker moves toward a designated target using a finite action budget. The defender can wait, spend a monitoring resource to probabilistically generate an abstract alert, or contain an alerted attacker.

Observations are fixed-size vectors. The node portion exposes only nodes within a configured graph radius; the remaining features expose normalized budget, time, and abstract detection/containment flags. The target is deliberately not exposed directly to the attacker or defender.

An episode ends with `attacker_success`, `defender_contained`, or a time-limit truncation. Reward calculation is isolated in `rewards.py` for later ablation studies. Seeds control topology generation and stochastic alerts.

Stage 1 gate: tests must pass, the smoke test must run, and no Stage 2 baseline or learning code should be added before this contract is stable.
