# B737 fuel-flow models

Each ACARS model uses measured fuel burn to learn how much fuel an aircraft needs to maintain steady flight and how much extra it needs to climb or accelerate. Clean climb and cruise are supported within the model’s coverage. Descent is experimental. Below −300 ft/min the model returns a fuel-flow estimate with the coverage label `outside`. [Training method](../../docs/training.md#direct-acars-interval-training)

Training, validation and test sets contain different aircraft. Counts in parentheses are aircraft per phase. Load-sheet share is the fraction of training intervals with a reported zero-fuel weight. The error tables give mean absolute percentage error (MAPE) against measured burn, weighting either each test interval or each test aircraft equally.

## CFM56-7B

Load this model with `load("b737", tier="osint", engine="cfm56_7b")`.

| Phase | Train intervals (aircraft) | Validation intervals (aircraft) | Test intervals (aircraft) | Load-sheet share |
|---|---:|---:|---:|---:|
| Climb | 501 (5) | 119 (1) | 118 (1) | 3.0% |
| Cruise | 829 (5) | 171 (1) | 166 (1) | 2.2% |
| Descent | 2,574 (5) | 614 (1) | 608 (1) | 2.0% |

The climb test contains 118 intervals from one aircraft. It gives little information about variation across aircraft.

| Phase | Interval-weighted MAPE | Aircraft-weighted MAPE |
|---|---:|---:|
| Climb | 9.7% | 9.7% |
| Cruise | 8.3% | 8.3% |
| Descent (experimental) | 11.5% | 11.5% |

[PyTorch](nf-b737-cfm56_7b-osint.pt) · [ONNX](nf-b737-cfm56_7b-osint.onnx) · [Training record](nf-b737-cfm56_7b-osint.run.json) · [Model checks](nf-b737-cfm56_7b-osint.check.json)

## Interpreting coverage

The run record reports the central 98% of training interval midpoints for each input and phase. Temperature can be reconstructed from ISA when a report lacks it. Cruise inputs use zero vertical speed and acceleration. Climb and descent use endpoint differences, which can hide changes in thrust or level segments between reports. Held-out burn is integrated along the observed path where available and from the report endpoints otherwise.

The check record includes the observed shape-constraint violations and the ONNX comparison. The model metadata leaves pointwise cruise error and systematic uncertainty unquantified. [Coverage and inference](../../docs/use.md#coverage)
