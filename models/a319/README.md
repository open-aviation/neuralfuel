# A319 fuel-flow models

Each ACARS model uses measured fuel burn to learn how much fuel an aircraft needs to maintain steady flight and how much extra it needs to climb or accelerate. Clean climb and cruise are supported within the model’s coverage. Descent is experimental. Below −300 ft/min the model returns a fuel-flow estimate with the coverage label `outside`. [Training method](../../docs/training.md#direct-acars-interval-training)

Training, validation and test sets contain different aircraft. Counts in parentheses are aircraft per phase. Load-sheet share is the fraction of training intervals with a reported zero-fuel weight. The error tables give mean absolute percentage error (MAPE) against measured burn, weighting either each test interval or each test aircraft equally.

## CFM56-5B

Load this model with `load("a319", tier="osint", engine="cfm56_5b")`.

| Phase | Train intervals (aircraft) | Validation intervals (aircraft) | Test intervals (aircraft) | Load-sheet share |
|---|---:|---:|---:|---:|
| Climb | 354 (7) | 47 (1) | 40 (1) | 9.3% |
| Cruise | 1,512 (7) | 241 (1) | 178 (1) | 3.6% |
| Descent | 303 (7) | 54 (1) | 43 (1) | 0.0% |

The climb test contains 40 intervals from one aircraft. It gives little information about variation across aircraft.

| Phase | Interval-weighted MAPE | Aircraft-weighted MAPE |
|---|---:|---:|
| Climb | 8.0% | 8.0% |
| Cruise | 9.5% | 9.5% |
| Descent (experimental) | 33.7% | 33.7% |

[PyTorch](nf-a319-cfm56_5b-osint.pt) · [ONNX](nf-a319-cfm56_5b-osint.onnx) · [Training record](nf-a319-cfm56_5b-osint.run.json) · [Model checks](nf-a319-cfm56_5b-osint.check.json)

## Interpreting coverage

The run record reports the central 98% of training interval midpoints for each input and phase. Temperature can be reconstructed from ISA when a report lacks it. Cruise inputs use zero vertical speed and acceleration. Climb and descent use endpoint differences, which can hide changes in thrust or level segments between reports. Held-out burn is integrated along the observed path where available and from the report endpoints otherwise.

The check record includes the observed shape-constraint violations and the ONNX comparison. The model metadata leaves pointwise cruise error and systematic uncertainty unquantified. [Coverage and inference](../../docs/use.md#coverage)
