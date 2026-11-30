# A359 fuel-flow models

Each ACARS model uses measured fuel burn to learn how much fuel an aircraft needs to maintain steady flight and how much extra it needs to climb or accelerate. Clean climb and cruise are supported within the model’s coverage. Descent is experimental. Below −300 ft/min the model returns a fuel-flow estimate with the coverage label `outside`. [Training method](../../docs/training.md#direct-acars-interval-training)

Training, validation and test sets contain different aircraft. Counts in parentheses are aircraft per phase. Load-sheet share is the fraction of training intervals with a reported zero-fuel weight. The error tables give mean absolute percentage error (MAPE) against measured burn, weighting either each test interval or each test aircraft equally.

## Trent XWB

Load this model with `load("a359", tier="osint", engine="trent_xwb")`.

| Phase | Train intervals (aircraft) | Validation intervals (aircraft) | Test intervals (aircraft) | Load-sheet share |
|---|---:|---:|---:|---:|
| Climb | 940 (48) | 192 (11) | 205 (11) | 2.3% |
| Cruise | 38,332 (51) | 7,721 (11) | 9,022 (11) | 1.7% |
| Descent | 1,669 (50) | 332 (11) | 389 (11) | 1.9% |

| Phase | Interval-weighted MAPE | Aircraft-weighted MAPE |
|---|---:|---:|
| Climb | 5.7% | 5.6% |
| Cruise | 6.4% | 6.3% |
| Descent (experimental) | 8.5% | 8.6% |

[PyTorch](nf-a359-trent_xwb-osint.pt) · [ONNX](nf-a359-trent_xwb-osint.onnx) · [Training record](nf-a359-trent_xwb-osint.run.json) · [Model checks](nf-a359-trent_xwb-osint.check.json)

## Interpreting coverage

The run record reports the central 98% of training interval midpoints for each input and phase. Temperature can be reconstructed from ISA when a report lacks it. Cruise inputs use zero vertical speed and acceleration. Climb and descent use endpoint differences, which can hide changes in thrust or level segments between reports. Held-out burn is integrated along the observed path where available and from the report endpoints otherwise.

The check record includes the observed shape-constraint violations and the ONNX comparison. The model metadata leaves pointwise cruise error and systematic uncertainty unquantified. [Coverage and inference](../../docs/use.md#coverage)
