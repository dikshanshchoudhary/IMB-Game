# Environment and simulator contract

`imb.environment.IMBEnv` is a Gymnasium-compatible simultaneous two-agent environment.

## World

Each episode generates a connected undirected NetworkX graph. Nodes have abstract risk metadata and one target node. The attacker starts at a seeded node and the defender starts at a fixed abstract node. No real host, protocol, credential, packet, malware, exploit, or scan exists.

## Actions

Both agents use `Discrete(3)`:

| Role | 0 | 1 | 2 |
|---|---|---|---|
| Attacker | wait | move to a random neighbor | approach target through an abstract shortest-path primitive |
| Defender | wait | monitor using budget | contain after detection using budget |

## Observations

Each observation is a fixed vector of `num_nodes + 5` floats. The node prefix marks nodes visible within `observation_radius`; final features encode normalized budget, normalized time, detection, containment where applicable, and a constant marker. Target identity is not directly exposed.

## Rewards and termination

Rewards are role-specific and defined in `imb/environment/rewards.py`. An episode terminates on attacker success or defender containment and truncates at `max_steps`. Episode `info` records the abstract outcome and step count.

## Modeling limits

The defender position is fixed in the current Stage 1 world. The environment uses a simple stochastic alert model and does not model real telemetry, protocols, host state, or operational costs. These are research simplifications, not claims of realism.
