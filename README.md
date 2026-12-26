# cuda-energy

**ATP budgets, circadian rhythms, and the thermodynamics of agent computation.**

Bookkeeping in plain Rust; there is no GPU or CUDA code here.

> Every computation has a cost. Every action consumes energy. Rest generates it.

## Energy Model

### ATP (Adenosine Triphosphate)
The universal energy currency. You generate it each tick and spend it with `consume`.
These are the suggested costs in `EnergyCosts`; nothing applies them for you.

| Operation | ATP Cost |
|-----------|----------|
| Perception | 0.5 |
| Arithmetic | 0.1 |
| Deliberation | 2.0 |
| Communication | 1.0 |
| Memory access | 0.2 |
| Instinct activation | 0.8 |
| Rest (generates) | -1.0 |
| Apoptosis | 0.0 (terminal) |

### Circadian Rhythm
Cosine modulation of instinct strength based on time of day:
- Navigate peaks at noon (12:00)
- Rest peaks at 02:00
- Other peak hours can be passed to `modulation`
- Floor at 0.1 (no instinct ever goes completely silent)

### Epigenetic Memory
Outcomes you report move a weight per instinct name, between -1 and 1; `decay` fades it. This is the "learned" layer on top of inherited instincts.

### Apoptosis Protocol
Graceful self-termination when fitness drops:
- Energy threshold: 0.05
- Fitness threshold: 0.1
- Patience: 10. A low tick adds one, a good tick takes one off; it triggers at 10
- It reports; stopping the agent is up to you

## Install

```toml
[dependencies]
cuda-energy = "0.2"
```

## Usage

```rust
use cuda_energy::{CircadianRhythm, EnergyBudget, EnergyCosts};

let costs = EnergyCosts::default();
let mut budget = EnergyBudget::new(100.0, 5.0); // maximum, gain per tick
assert!(budget.consume(costs.deliberation)); // -2.0 ATP
assert_eq!(budget.generate(), 2.0); // up to the maximum

let rhythm = CircadianRhythm::new();
assert!(rhythm.navigate_strength(12.0) > 0.99);
assert!(rhythm.rest_strength(2.0) > 0.99);
```

## Version history

See CHANGELOG.md and see crates.io.

## Ecosystem Integration

- [cuda-genepool](https://github.com/Lucineer/cuda-genepool) -- Instinct energy costs
- [cuda-biology](https://github.com/Lucineer/cuda-biology) -- Biological energy management
- [cuda-deliberation](https://github.com/Lucineer/cuda-deliberation) -- Deliberation costs 2.0 ATP
- [cuda-communication](https://github.com/Lucineer/cuda-communication) -- Communication costs by intent
- [cuda-filtration](https://github.com/Lucineer/cuda-filtration) -- Budget-based intelligence filtration

## License

MIT