# B77W fuel-flow models

Each ACARS model uses measured fuel burn to learn how much fuel an aircraft needs to maintain steady flight and how much extra it needs to climb or accelerate. Clean climb and cruise are supported within the model’s coverage. Descent is experimental. Below −300 ft/min the model returns a fuel-flow estimate with the coverage label `outside`. [Training method](../../docs/training.md#direct-acars-interval-training)

Training, validation and test sets contain different aircraft. Counts in parentheses are aircraft per phase. Load-sheet share is the fraction of training intervals with a reported zero-fuel weight. The error tables give mean absolute percentage error (MAPE) against measured burn, weighting either each test interval or each test aircraft equally.

## GE90-115B

Load this model with `load("b77w", tier="osint", engine="ge90_115b")`.

| Phase | Train intervals (aircraft) | Validation intervals (aircraft) | Test intervals (aircraft) | Load-sheet share |
|---|---:|---:|---:|---:|
| Climb | 334 (12) | 72 (2) | 69 (2) | 21.0% |
| Cruise | 6,890 (12) | 1,323 (2) | 1,528 (2) | 8.8% |
| Descent | 1,428 (12) | 294 (2) | 324 (2) | 1.1% |

| Phase | Interval-weighted MAPE | Aircraft-weighted MAPE |
|---|---:|---:|
| Climb | 5.1% | 5.0% |
| Cruise | 5.7% | 5.7% |
| Descent (experimental) | 13.0% | 13.8% |

[PyTorch](nf-b77w-ge90_115b-osint.pt) · [ONNX](nf-b77w-ge90_115b-osint.onnx) · [Training record](nf-b77w-ge90_115b-osint.run.json) · [Model checks](nf-b77w-ge90_115b-osint.check.json)

## Interpreting coverage

The run record reports the central 98% of training interval midpoints for each input and phase. Temperature can be reconstructed from ISA when a report lacks it. Cruise inputs use zero vertical speed and acceleration. Climb and descent use endpoint differences, which can hide changes in thrust or level segments between reports. Held-out burn is integrated along the observed path where available and from the report endpoints otherwise.

The check record includes the observed shape-constraint violations and the ONNX comparison. The model metadata leaves pointwise cruise error and systematic uncertainty unquantified. [Coverage and inference](../../docs/use.md#coverage)
