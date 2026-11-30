# B738 fuel-flow models

Each ACARS model uses measured fuel burn to learn how much fuel an aircraft needs to maintain steady flight and how much extra it needs to climb or accelerate. Clean climb and cruise are supported within the model’s coverage. Descent is experimental. Below −300 ft/min the model returns a fuel-flow estimate with the coverage label `outside`. [Training method](../../docs/training.md#direct-acars-interval-training)

Training, validation and test sets contain different aircraft. Counts in parentheses are aircraft per phase. Load-sheet share is the fraction of training intervals with a reported zero-fuel weight. The error tables give mean absolute percentage error (MAPE) against measured burn, weighting either each test interval or each test aircraft equally.

## CFM56-7B

Load this model with `load("b738", tier="osint", engine="cfm56_7b")`.

| Phase | Train intervals (aircraft) | Validation intervals (aircraft) | Test intervals (aircraft) | Load-sheet share |
|---|---:|---:|---:|---:|
| Climb | 5,720 (25) | 1,228 (5) | 1,201 (5) | 2.5% |
| Cruise | 4,906 (29) | 1,050 (7) | 1,094 (7) | 1.2% |
| Descent | 12,537 (30) | 2,873 (5) | 2,772 (5) | 2.0% |

| Phase | Interval-weighted MAPE | Aircraft-weighted MAPE |
|---|---:|---:|
| Climb | 8.5% | 8.6% |
| Cruise | 8.9% | 14.8% |
| Descent (experimental) | 16.3% | 16.2% |

[PyTorch](nf-b738-cfm56_7b-osint.pt) · [ONNX](nf-b738-cfm56_7b-osint.onnx) · [Training record](nf-b738-cfm56_7b-osint.run.json) · [Model checks](nf-b738-cfm56_7b-osint.check.json)

## Interpreting coverage

The run record reports the central 98% of training interval midpoints for each input and phase. Temperature can be reconstructed from ISA when a report lacks it. Cruise inputs use zero vertical speed and acceleration. Climb and descent use endpoint differences, which can hide changes in thrust or level segments between reports. Held-out burn is integrated along the observed path where available and from the report endpoints otherwise.

The check record includes the observed shape-constraint violations and the ONNX comparison. The model metadata leaves pointwise cruise error and systematic uncertainty unquantified. [Coverage and inference](../../docs/use.md#coverage)
