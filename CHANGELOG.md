# Changelog

## 0.2.1

- `request_energy` with a NaN or infinite amount returns 0. Before, it handed over the pool.
- README: the apoptosis counter is not of consecutive ticks.

## 0.2.0

- `consume` and pool transfers refuse negative and non-finite amounts.
- `tick` no longer shrinks each agent's stored generation rate.
- The pool only pays for what an agent can hold; `request_energy` returns what
  arrived, and 0 for an unknown agent.
- A level or reading that is not a number counts as depleted or low.
- `add_agent` returns a replaced budget; `reinforce` returns whether it was applied.
- README examples now match the code and are tested.
- Licence: MIT.
