# Research documentation

IMB studies adaptive competitive pursuit-evasion under partial observation and finite resources. The goal is to test, not assume, whether learning, opponent diversity, self-play, and resource-aware behavior improve outcomes or robustness.

## Hypotheses

1. Adaptive policies may outperform fixed baselines under matched evaluation.
2. Partial observation may change defensive effectiveness.
3. Resource-aware policies may improve containment efficiency.
4. Self-play or opponent diversity may improve robustness to unfamiliar policies.

Each hypothesis requires a preregistered comparison, repeated seeds, scenario controls, and uncertainty reporting. The repository contains an executable framework, not completed scientific evidence for these claims.

## Threats to validity

- Mechanics are abstract and intentionally narrow.
- The defender’s position is fixed in the current environment.
- One-hot node observations constrain variable-size topology transfer.
- Short checkpoints and smoke reports are not converged studies.
- Seeds are computational replicates, not independent real-world samples.
- Multiple evaluations can inflate false-positive risk without a correction plan.
- Checkpoints may be sensitive to training budget, opponent, and reward shaping.

## Ethics

Keep the simulator disconnected from real networks and operational security tooling. Do not add exploit code, malware, credentials, persistence, unauthorized scanning, or actionable evasion behavior. Frame outputs as abstract simulation outcomes and disclose configs, seeds, source revision, limitations, and unstable runs.

## Public release checklist

- Add an approved license and citation record.
- Run tests from a clean environment.
- Archive configs, checkpoints, raw reports, and package versions.
- Check reports for secrets and personal paths.
- Mark smoke-test results as smoke tests.
- Review dashboard text and figures for unsupported claims.
