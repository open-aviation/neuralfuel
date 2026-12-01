# Shared models

The package covers 21 aircraft types. Sixteen have fuel-flow networks trained directly on fuel burned between public ACARS reports. The catalogue contains 20 ACARS models, one per aircraft and engine configuration. The A320 CFM56-5B also has a model trained on flight-recorder data. `load("a320")` selects the recorder model. `load("a320", tier="osint")` selects the ACARS model for all engines. An explicit engine family selects that variant. [Load a model](../docs/use.md)

![A. Five flight inputs feed the recorder MLP. Temperature supplies a separate correction. Five sketches show the recorder training penalties. B. The ACARS neural network corrects the drag-based fuel estimate used in climb, cruise and descent.](../docs/img/model.png)

## Acropole distilled models

Eight aircraft types have a model distilled from DGAC Acropole. Select one with `load("A320", tier="acropole")`. Each aircraft folder contains the `-acropole.pt` checkpoint, ONNX export and JSON report beside its model card. These models are experimental. [Aircraft, reference engines and validation](../docs/acropole.md#results)

## Direct ACARS models

The figures below are mean absolute percentage errors for each ACARS model on **interval-average fuel flow** from held-out aircraft. Each interval receives equal weight. Counts, aircraft-weighted results and the experimental descent tests are in the aircraft cards. The A320 card also gives a separate comparison with recorder measurements.

For descent, both report spacing and the number of held-out aircraft matter. A continuous path allows the model to account for speed changes and level-offs between fuel measurements. The trainer accepts matched trajectories for local fits. [Training with observed paths](../docs/training.md#training-with-a-measured-trajectory) · [Phase error measures](../docs/validation.md#interval-trained-phase-models)

| Aircraft | Engine family | Climb MAPE | Cruise MAPE |
|---|---|---:|---:|
| [A20N](a20n/README.md) | All engines | 21.4% | 14.3% |
| [A20N](a20n/README.md) | LEAP-1A | 21.8% | 8.7% |
| [A20N](a20n/README.md) | PW1100G | 18.2% | 28.3% |
| [A21N](a21n/README.md) | PW1100G | 16.5% | 10.9% |
| [A319](a319/README.md) | CFM56-5B | 8.0% | 9.5% |
| [A320](a320/README.md) | All engines | 14.1% | 11.6% |
| [A320](a320/README.md) | CFM56-5B | 14.7% | 12.1% |
| [A320](a320/README.md) | V2500 | 17.5% | 16.1% |
| [A321](a321/README.md) | All engines | 8.5% | 7.3% |
| [A332](a332/README.md) | All engines | 27.7% | 22.9% |
| [A333](a333/README.md) | All engines | 9.8% | 9.4% |
| [A359](a359/README.md) | Trent XWB | 5.7% | 6.4% |
| [B737](b737/README.md) | CFM56-7B | 9.7% | 8.3% |
| [B738](b738/README.md) | CFM56-7B | 8.5% | 8.9% |
| [B739](b739/README.md) | CFM56-7B | 9.3% | 10.4% |
| [B744](b744/README.md) | All engines | 4.6% | 11.5% |
| [B772](b772/README.md) | All engines | 6.6% | 6.6% |
| [B77W](b77w/README.md) | GE90-115B | 5.1% | 5.7% |
| [B789](b789/README.md) | All engines | 5.7% | 6.1% |
| [B78X](b78x/README.md) | All engines | 7.0% | 6.2% |

## Phase coverage and accuracy

Climb and cruise measurements are used together to fit steady-flight fuel flow and the extra fuel needed to climb or accelerate. A small neural network corrects the estimate from drag. Descent measurements then determine how fuel flow falls toward idle. Climb and descent training intervals span 3–20 minutes with both endpoints at or above 10,000 ft. The held-out aircraft differ from the training and validation aircraft. A few types have only one test aircraft in climb.

The data region describes training interval midpoints. For ACARS models a state receives the `data` flag only within the supported model envelope. Check `predict(model, x, coverage=True)` before interpreting a result. Unmeasured instantaneous cruise error and systematic uncertainty are stored as null. [Coverage](../docs/use.md#coverage)

The A320 CFM56-5B joint fit achieved 22.81% descent MAPE on independent high-altitude recorder flights. The recorder model achieved 7.03% on the same blocks. [A320 evidence](a320/README.md#independent-a320-cfm56-5b-recorder-comparison)

The cruise-calibrated correction factor in the A320 comparison is the AeroX grey-box fuel model. To reproduce that row, use `build_fuel_model("A320", engine="CFM56-5B4")` in AeroX 0.8. To reproduce the direct-network row, load `load("a320", tier="osint", engine="cfm56_5b")` in NeuralFuel. [AeroX fuel model](https://github.com/open-aviation/aerox/blob/main/docs/fuel.md)

## Files

Every ACARS fit ships PyTorch weights, an ONNX export, a `.run.json` with held-out errors and split counts, and a `.check.json` with shape and export checks. The ACARS fits train from scratch. Their check reports mark comparisons such as `fuel_level` and `best_mach` as skipped because those checks require a base model for comparison. Recorder fits ship their `.validation.json` with the run record. A merged release uses `.merge.json`. ACARS filenames end in `-osint`. Recorder filenames use the aircraft and engine family. [Training](../docs/training.md)
