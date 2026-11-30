# A20N fuel-flow models

Each ACARS model uses measured fuel burn to learn how much fuel an aircraft needs to maintain steady flight and how much extra it needs to climb or accelerate. Clean climb and cruise are supported within the model’s coverage. Descent is experimental. Below −300 ft/min the model returns a fuel-flow estimate with the coverage label `outside`. [Training method](../../docs/training.md#direct-acars-interval-training)

Training, validation and test sets contain different aircraft. Counts in parentheses are aircraft per phase. Load-sheet share is the fraction of training intervals with a reported zero-fuel weight. The error tables give mean absolute percentage error (MAPE) against measured burn, weighting either each test interval or each test aircraft equally.

## All engines

Load this model with `load("a20n", tier="osint")`.

| Phase | Train intervals (aircraft) | Validation intervals (aircraft) | Test intervals (aircraft) | Load-sheet share |
|---|---:|---:|---:|---:|
| Climb | 27,062 (92) | 5,951 (19) | 5,941 (16) | 2.7% |
| Cruise | 93,979 (118) | 19,910 (20) | 19,577 (22) | 1.0% |
| Descent | 18,278 (99) | 4,149 (25) | 3,844 (21) | 0.1% |

| Phase | Interval-weighted MAPE | Aircraft-weighted MAPE |
|---|---:|---:|
| Climb | 21.4% | 15.0% |
| Cruise | 14.3% | 12.1% |
| Descent (experimental) | 30.3% | 23.2% |

[PyTorch](nf-a20n-osint.pt) · [ONNX](nf-a20n-osint.onnx) · [Training record](nf-a20n-osint.run.json) · [Model checks](nf-a20n-osint.check.json)

## LEAP-1A

Load this model with `load("a20n", tier="osint", engine="leap_1a")`.

| Phase | Train intervals (aircraft) | Validation intervals (aircraft) | Test intervals (aircraft) | Load-sheet share |
|---|---:|---:|---:|---:|
| Climb | 15,756 (61) | 3,495 (12) | 3,441 (12) | 4.1% |
| Cruise | 60,555 (69) | 13,639 (16) | 13,730 (12) | 1.4% |
| Descent | 11,245 (69) | 2,324 (15) | 2,445 (16) | 0.1% |

| Phase | Interval-weighted MAPE | Aircraft-weighted MAPE |
|---|---:|---:|
| Climb | 21.8% | 14.1% |
| Cruise | 8.7% | 10.8% |
| Descent (experimental) | 27.6% | 21.6% |

[PyTorch](nf-a20n-leap_1a-osint.pt) · [ONNX](nf-a20n-leap_1a-osint.onnx) · [Training record](nf-a20n-leap_1a-osint.run.json) · [Model checks](nf-a20n-leap_1a-osint.check.json)

## PW1100G

Load this model with `load("a20n", tier="osint", engine="pw1100g")`.

| Phase | Train intervals (aircraft) | Validation intervals (aircraft) | Test intervals (aircraft) | Load-sheet share |
|---|---:|---:|---:|---:|
| Climb | 8,343 (16) | 1,815 (3) | 1,847 (4) | 0.1% |
| Cruise | 21,718 (27) | 4,278 (5) | 4,036 (6) | 0.1% |
| Descent | 4,947 (17) | 1,086 (4) | 1,109 (4) | 0.1% |

| Phase | Interval-weighted MAPE | Aircraft-weighted MAPE |
|---|---:|---:|
| Climb | 18.2% | 16.0% |
| Cruise | 28.3% | 16.6% |
| Descent (experimental) | 20.4% | 18.3% |

[PyTorch](nf-a20n-pw1100g-osint.pt) · [ONNX](nf-a20n-pw1100g-osint.onnx) · [Training record](nf-a20n-pw1100g-osint.run.json) · [Model checks](nf-a20n-pw1100g-osint.check.json)

## Interpreting coverage

The run record reports the central 98% of training interval midpoints for each input and phase. Temperature can be reconstructed from ISA when a report lacks it. Cruise inputs use zero vertical speed and acceleration. Climb and descent use endpoint differences, which can hide changes in thrust or level segments between reports. Held-out burn is integrated along the observed path where available and from the report endpoints otherwise.

The check record includes the observed shape-constraint violations and the ONNX comparison. The model metadata leaves pointwise cruise error and systematic uncertainty unquantified. [Coverage and inference](../../docs/use.md#coverage)
