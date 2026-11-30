# Shared models

All 16 aircraft types have fuel-flow networks trained directly on fuel burned between public ACARS reports. Each aircraft and engine variant has a standard (3 × 64) and an XS (3 × 32) network. The A320 CFM56-5B also has both sizes trained on recorder measurements. `load("a320")` selects the standard recorder model. `load("a320", tier="osint")` selects the ACARS model for all engines. An explicit engine family selects that variant. [Load a model](../docs/use.md)

## Direct ACARS models

The figures below are mean absolute percentage errors for the **standard** model on **interval-average fuel flow** from held-out aircraft. Each interval receives equal weight. Counts, signed biases, XS results and the experimental descent tests are in the aircraft cards. The A320 card also gives a separate comparison with recorder measurements.

For descent, both report spacing and the number of held-out aircraft matter. A continuous path allows the model to account for speed changes and level-offs between fuel measurements. The trainer accepts matched trajectories for local fits. [Training with observed paths](../docs/training.md#training-with-a-measured-trajectory) · [Phase error measures](../docs/validation.md#interval-trained-phase-models)

| Aircraft | Engine family | Climb MAPE | Cruise MAPE |
|---|---|---:|---:|
| [A20N](a20n/README.md) | All engines | 17.7% | 14.5% |
| [A20N](a20n/README.md) | LEAP-1A | 16.3% | 8.4% |
| [A20N](a20n/README.md) | PW1100G | 16.5% | 27.9% |
| [A21N](a21n/README.md) | PW1100G | 15.5% | 10.6% |
| [A319](a319/README.md) | CFM56-5B | 5.9% | 9.4% |
| [A320](a320/README.md) | All engines | 13.9% | 11.6% |
| [A320](a320/README.md) | CFM56-5B | 14.6% | 12.0% |
| [A320](a320/README.md) | V2500 | 16.4% | 16.0% |
| [A321](a321/README.md) | All engines | 9.1% | 7.4% |
| [A332](a332/README.md) | All engines | 25.6% | 22.1% |
| [A333](a333/README.md) | All engines | 8.8% | 8.8% |
| [A359](a359/README.md) | Trent XWB | 5.5% | 6.4% |
| [B737](b737/README.md) | CFM56-7B | 9.5% | 6.7% |
| [B738](b738/README.md) | CFM56-7B | 7.5% | 9.1% |
| [B739](b739/README.md) | CFM56-7B | 8.4% | 9.5% |
| [B744](b744/README.md) | All engines | 4.0% | 8.6% |
| [B772](b772/README.md) | All engines | 5.6% | 6.5% |
| [B77W](b77w/README.md) | GE90-115B | 4.6% | 5.3% |
| [B789](b789/README.md) | All engines | 5.3% | 6.1% |
| [B78X](b78x/README.md) | All engines | 7.4% | 6.1% |

## Phase coverage and accuracy

The interval loss fits measured fuel consumption with a neural network initialized from scratch. Smoothness and physical shape constraints guide predictions across the envelope. Climb and descent training intervals span 3–20 minutes with both endpoints at or above 10,000 ft. The held-out aircraft differ from the training and validation aircraft. A few types have only one test aircraft in climb.

The data region describes training interval midpoints. For ACARS models a state receives the `data` flag only within the supported model envelope. Check `predict(model, x, coverage=True)` before interpreting a result. Unmeasured instantaneous cruise error and systematic uncertainty are stored as null. [Coverage](../docs/use.md#coverage)

Descent remained difficult in the independent A320 test. Sharing the weight for acceleration and flight-path angle and adding a soft fuel-flow floor reduced standard-model descent MAPE from 38.73% to 38.35%. The A320 recorder model achieved 7.03% on the same blocks. [A320 evidence](a320/README.md#independent-a320-cfm56-5b-recorder-comparison)

## Files

Every ACARS fit ships PyTorch weights, an ONNX export, a `.run.json` with held-out errors and split counts, and a `.check.json` with shape and export checks. Recorder fits ship their `.validation.json` with the run record. A merged release uses `.merge.json`. Model names retain the aircraft, optional engine family, optional `-osint` tier and optional `-xs` size. [Training](../docs/training.md)
