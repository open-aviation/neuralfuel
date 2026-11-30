# A21N fuel-flow models

Each ACARS model uses measured fuel burn to learn how much fuel an aircraft needs to maintain steady flight and how much extra it needs to climb or accelerate. Clean climb and cruise are supported within the model’s coverage. Descent is experimental. Below −300 ft/min the model returns a fuel-flow estimate with the coverage label `outside`. [Training method](../../docs/training.md#direct-acars-interval-training)

Training, validation and test sets contain different aircraft. Counts in parentheses are aircraft per phase. Load-sheet share is the fraction of training intervals with a reported zero-fuel weight. The error tables give mean absolute percentage error (MAPE) against measured burn, weighting either each test interval or each test aircraft equally.

## PW1100G

Load this model with `load("a21n", tier="osint", engine="pw1100g")`.

| Phase | Train intervals (aircraft) | Validation intervals (aircraft) | Test intervals (aircraft) | Load-sheet share |
|---|---:|---:|---:|---:|
| Climb | 2,112 (29) | 452 (7) | 439 (5) | 0.0% |
| Cruise | 4,335 (45) | 1,033 (10) | 1,092 (9) | 0.1% |
| Descent | 1,377 (30) | 325 (7) | 337 (7) | 0.0% |

| Phase | Interval-weighted MAPE | Aircraft-weighted MAPE |
|---|---:|---:|
| Climb | 16.5% | 10.5% |
| Cruise | 10.9% | 8.4% |
| Descent (experimental) | 17.0% | 16.0% |

[PyTorch](nf-a21n-pw1100g-osint.pt) · [ONNX](nf-a21n-pw1100g-osint.onnx) · [Training record](nf-a21n-pw1100g-osint.run.json) · [Model checks](nf-a21n-pw1100g-osint.check.json)

## Interpreting coverage

The run record reports the central 98% of training interval midpoints for each input and phase. Temperature can be reconstructed from ISA when a report lacks it. Cruise inputs use zero vertical speed and acceleration. Climb and descent use endpoint differences, which can hide changes in thrust or level segments between reports. Held-out burn is integrated along the observed path where available and from the report endpoints otherwise.

The check record includes the observed shape-constraint violations and the ONNX comparison. The model metadata leaves pointwise cruise error and systematic uncertainty unquantified. [Coverage and inference](../../docs/use.md#coverage)
