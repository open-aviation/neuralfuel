# B789 fuel-flow models

Each ACARS model uses measured fuel burn to learn how much fuel an aircraft needs to maintain steady flight and how much extra it needs to climb or accelerate. Clean climb and cruise are supported within the model’s coverage. Descent is experimental. Below −300 ft/min the model returns a fuel-flow estimate with the coverage label `outside`. [Training method](../../docs/training.md#direct-acars-interval-training)

Training, validation and test sets contain different aircraft. Counts in parentheses are aircraft per phase. Load-sheet share is the fraction of training intervals with a reported zero-fuel weight. The error tables give mean absolute percentage error (MAPE) against measured burn, weighting either each test interval or each test aircraft equally.

## All engines

Load this model with `load("b789", tier="osint")`.

| Phase | Train intervals (aircraft) | Validation intervals (aircraft) | Test intervals (aircraft) | Load-sheet share |
|---|---:|---:|---:|---:|
| Climb | 713 (9) | 153 (2) | 152 (2) | 3.5% |
| Cruise | 2,691 (9) | 616 (2) | 569 (2) | 1.7% |
| Descent | 1,481 (9) | 315 (2) | 318 (2) | 0.9% |

| Phase | Interval-weighted MAPE | Aircraft-weighted MAPE |
|---|---:|---:|
| Climb | 5.7% | 5.7% |
| Cruise | 6.1% | 6.0% |
| Descent (experimental) | 17.0% | 16.9% |

[PyTorch](nf-b789-osint.pt) · [ONNX](nf-b789-osint.onnx) · [Training record](nf-b789-osint.run.json) · [Model checks](nf-b789-osint.check.json)

## Interpreting coverage

The run record reports the central 98% of training interval midpoints for each input and phase. Temperature can be reconstructed from ISA when a report lacks it. Cruise inputs use zero vertical speed and acceleration. Climb and descent use endpoint differences, which can hide changes in thrust or level segments between reports. Held-out burn is integrated along the observed path where available and from the report endpoints otherwise.

The check record includes the observed shape-constraint violations and the ONNX comparison. The model metadata leaves pointwise cruise error and systematic uncertainty unquantified. [Coverage and inference](../../docs/use.md#coverage)
