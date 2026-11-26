# Results report template

This is a template. Replace bracketed fields only after running the documented evaluation pipeline. Do not fill missing values with estimates.

## Study metadata

- Study ID: `[identifier]`
- Source revision: `[commit or archive hash]`
- Date: `[YYYY-MM-DD]`
- Environment: `[Python/package export]`
- Configs: `[paths]`
- Seeds: `[list or generation rule]`
- Episodes per seed: `[integer]`

## Research question

`[State one primary comparison and preregistered secondary analyses.]`

## Methods

Describe simulator config, checkpoints, opponents, scenario split, action space, primary metric, interval method, statistical test, and multiple-comparison policy.

## Results

| Condition | Policy pair | Seeds | Episodes | Metric mean | CI low | CI high | Success | Containment | p-value |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `[scenario]` | `[attacker vs defender]` | `[n]` | `[n]` | `[not run]` | `[not run]` | `[not run]` | `[not run]` | `[not run]` | `[not run]` |

Insert generated figures with captions stating seed count, episode count, uncertainty method, and whether the figure is smoke-test or research evidence.

## Interpretation and limitations

State only conclusions supported by reported intervals and preregistered tests. List hardware, deterministic settings, failed runs, exclusions, and simulator limitations. Attach raw episodes, summaries, comparisons, and assumptions.
