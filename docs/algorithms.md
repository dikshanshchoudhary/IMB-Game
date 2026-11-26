# Algorithms

## Baselines

Random policies sample uniformly from the role’s three abstract actions. Rule-based policies use only observation features: the attacker selects the abstract approach action while budget remains, and the defender monitors until detection then selects containment.

## Independent PPO

Stage 3 trains one actor-critic per role against a fixed opponent. The policy is categorical, the value function is scalar, and the rollout buffer computes GAE-Lambda returns. PPO uses clipped importance ratios, entropy regularization, minibatches, and gradient clipping.

## MAPPO

Stage 4 uses one decentralized actor per role and a centralized critic that receives concatenated local observations during training. Execution uses only each actor’s local observation. The joint rollout buffer stores separate rewards, values, and advantages for the two roles.

## Checkpoints

PPO checkpoints contain policy/value/optimizer states, observation size, action count, and PPO configuration. MAPPO checkpoints contain both actor states, centralized critic state, optimizers, action counts, observation size, and MAPPO configuration. Stage 5/6 adapters reconstruct network widths from this metadata.

Neither PPO nor MAPPO is assumed to dominate. Short runs validate code paths only; comparisons require matched seeds, fixed protocols, multiple scenarios, and uncertainty intervals.
