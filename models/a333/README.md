# A333 fuel-flow models

Each ACARS model uses measured fuel burn to learn how much fuel an aircraft needs to maintain steady flight and how much extra it needs to climb or accelerate. Clean climb and cruise are supported within the model’s coverage. Descent is experimental. Below −300 ft/min the model returns a fuel-flow estimate with the coverage label `outside`. [Training method](../../docs/training.md#direct-acars-interval-training)

Training, validation and test sets contain different aircraft. Counts in parentheses are aircraft per phase. Load-sheet share is the fraction of training intervals with a reported zero-fuel weight. The error tables give mean absolute percentage error (MAPE) against measured burn, weighting either each test interval or each test aircraft equally.

## All engines

Load this model with `load("a333", tier="osint")`.

| Phase | Train intervals (aircraft) | Validation intervals (aircraft) | Test intervals (aircraft) | Load-sheet share |
|---|---:|---:|---:|---:|
| Climb | 1,009 (9) | 249 (2) | 186 (5) | 4.1% |
| Cruise | 4,069 (50) | 791 (10) | 1,172 (10) | 2.2% |
| Descent | 1,289 (17) | 323 (4) | 369 (5) | 1.3% |

| Phase | Interval-weighted MAPE | Aircraft-weighted MAPE |
|---|---:|---:|
| Climb | 9.8% | 6.8% |
| Cruise | 9.4% | 6.8% |
| Descent (experimental) | 25.9% | 35.4% |

[PyTorch](nf-a333-osint.pt) · [ONNX](nf-a333-osint.onnx) · [Training record](nf-a333-osint.run.json) · [Model checks](nf-a333-osint.check.json)

## Interpreting coverage

The run record reports the central 98% of training interval midpoints for each input and phase. Temperature can be reconstructed from ISA when a report lacks it. Cruise inputs use zero vertical speed and acceleration. Climb and descent use endpoint differences, which can hide changes in thrust or level segments between reports. Held-out burn is integrated along the observed path where available and from the report endpoints otherwise.

The check record includes the observed shape-constraint violations and the ONNX comparison. The model metadata leaves pointwise cruise error and systematic uncertainty unquantified. [Coverage and inference](../../docs/use.md#coverage)
