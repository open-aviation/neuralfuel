# B744 fuel-flow models

Each ACARS model uses measured fuel burn to learn how much fuel an aircraft needs to maintain steady flight and how much extra it needs to climb or accelerate. Clean climb and cruise are supported within the model’s coverage. Descent is experimental. Below −300 ft/min the model returns a fuel-flow estimate with the coverage label `outside`. [Training method](../../docs/training.md#direct-acars-interval-training)

Training, validation and test sets contain different aircraft. Counts in parentheses are aircraft per phase. Load-sheet share is the fraction of training intervals with a reported zero-fuel weight. The error tables give mean absolute percentage error (MAPE) against measured burn, weighting either each test interval or each test aircraft equally.

## All engines

Load this model with `load("b744", tier="osint")`.

| Phase | Train intervals (aircraft) | Validation intervals (aircraft) | Test intervals (aircraft) | Load-sheet share |
|---|---:|---:|---:|---:|
| Climb | 25 (2) | 46 (1) | 14 (1) | 0.0% |
| Cruise | 679 (12) | 196 (3) | 378 (3) | 0.0% |
| Descent | 191 (1) | 51 (1) | 97 (1) | 0.0% |

The climb test contains 14 intervals from one aircraft. It gives little information about variation across aircraft.

| Phase | Interval-weighted MAPE | Aircraft-weighted MAPE |
|---|---:|---:|
| Climb | 4.6% | 4.6% |
| Cruise | 11.5% | 490.7% |
| Descent (experimental) | 11.7% | 11.7% |

The 378 cruise test intervals come from only three aircraft. Giving each aircraft equal weight raises cruise error from 11.5% to 490.7%, so the interval average is a poor guide to performance on an individual B744.

[PyTorch](nf-b744-osint.pt) · [ONNX](nf-b744-osint.onnx) · [Training record](nf-b744-osint.run.json) · [Model checks](nf-b744-osint.check.json)

## Interpreting coverage

The run record reports the central 98% of training interval midpoints for each input and phase. Temperature can be reconstructed from ISA when a report lacks it. Cruise inputs use zero vertical speed and acceleration. Climb and descent use endpoint differences, which can hide changes in thrust or level segments between reports. Held-out burn is integrated along the observed path where available and from the report endpoints otherwise.

The check record includes the observed shape-constraint violations and the ONNX comparison. The model metadata leaves pointwise cruise error and systematic uncertainty unquantified. [Coverage and inference](../../docs/use.md#coverage)
