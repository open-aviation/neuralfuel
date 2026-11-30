# A20N fuel-flow models

These networks jointly learn steady fuel flow and the fuel cost of gaining energy from measured climb and cruise intervals. A separate response is fitted to descending intervals. They support clean climb and cruise within the published envelope. Descent is experimental. The package reports descent states below −300 ft/min as `outside`. [Training method](../../docs/training.md#direct-acars-interval-training)

### All engines

`load("a20n", tier="osint")` loads the standard fit. The `xs` lookup loads the same compact joint weights.

The splits contain distinct aircraft. The aircraft counts below are per phase. An aircraft may appear in several phases of the same split. Load-sheet share measures how often a reported zero-fuel weight was available in training. The remaining intervals use an estimated zero-fuel weight.

| Phase | Train intervals (aircraft) | Validation intervals (aircraft) | Test intervals (aircraft) | Load-sheet share |
|---|---:|---:|---:|---:|
| Climb | 27,062 (92) | 5,951 (19) | 5,941 (16) | 2.7% |
| Cruise | 93,979 (118) | 19,910 (20) | 19,577 (22) | 1.0% |
| Descent | 18,278 (99) | 4,149 (25) | 3,844 (21) | 0.1% |

The first error gives equal weight to each held-out interval. The second averages errors within each aircraft, then gives each aircraft equal weight. Both are mean absolute percentage errors against measured burn.

| Size | Climb interval / aircraft MAPE | Cruise interval / aircraft MAPE | Experimental descent interval / aircraft MAPE | Weights and records |
|---|---:|---:|---:|---|
| Standard | 21.4% / 15.0% | 14.3% / 12.1% | 30.3% / 23.2% | [PyTorch](nf-a20n-osint.pt), [ONNX](nf-a20n-osint.onnx), [run](nf-a20n-osint.run.json), [checks](nf-a20n-osint.check.json) |
| XS | 21.4% / 15.0% | 14.3% / 12.1% | 30.3% / 23.2% | [PyTorch](nf-a20n-osint-xs.pt), [ONNX](nf-a20n-osint-xs.onnx), [run](nf-a20n-osint-xs.run.json), [checks](nf-a20n-osint-xs.check.json) |

### LEAP-1A

`load("a20n", tier="osint", engine="leap_1a")` loads the standard fit. The `xs` lookup loads the same compact joint weights.

The splits contain distinct aircraft. The aircraft counts below are per phase. An aircraft may appear in several phases of the same split. Load-sheet share measures how often a reported zero-fuel weight was available in training. The remaining intervals use an estimated zero-fuel weight.

| Phase | Train intervals (aircraft) | Validation intervals (aircraft) | Test intervals (aircraft) | Load-sheet share |
|---|---:|---:|---:|---:|
| Climb | 15,756 (61) | 3,495 (12) | 3,441 (12) | 4.1% |
| Cruise | 60,555 (69) | 13,639 (16) | 13,730 (12) | 1.4% |
| Descent | 11,245 (69) | 2,324 (15) | 2,445 (16) | 0.1% |

The first error gives equal weight to each held-out interval. The second averages errors within each aircraft, then gives each aircraft equal weight. Both are mean absolute percentage errors against measured burn.

| Size | Climb interval / aircraft MAPE | Cruise interval / aircraft MAPE | Experimental descent interval / aircraft MAPE | Weights and records |
|---|---:|---:|---:|---|
| Standard | 21.8% / 14.1% | 8.7% / 10.8% | 27.6% / 21.6% | [PyTorch](nf-a20n-leap_1a-osint.pt), [ONNX](nf-a20n-leap_1a-osint.onnx), [run](nf-a20n-leap_1a-osint.run.json), [checks](nf-a20n-leap_1a-osint.check.json) |
| XS | 21.8% / 14.1% | 8.7% / 10.8% | 27.6% / 21.6% | [PyTorch](nf-a20n-leap_1a-osint-xs.pt), [ONNX](nf-a20n-leap_1a-osint-xs.onnx), [run](nf-a20n-leap_1a-osint-xs.run.json), [checks](nf-a20n-leap_1a-osint-xs.check.json) |

### PW1100G

`load("a20n", tier="osint", engine="pw1100g")` loads the standard fit. The `xs` lookup loads the same compact joint weights.

The splits contain distinct aircraft. The aircraft counts below are per phase. An aircraft may appear in several phases of the same split. Load-sheet share measures how often a reported zero-fuel weight was available in training. The remaining intervals use an estimated zero-fuel weight.

| Phase | Train intervals (aircraft) | Validation intervals (aircraft) | Test intervals (aircraft) | Load-sheet share |
|---|---:|---:|---:|---:|
| Climb | 8,343 (16) | 1,815 (3) | 1,847 (4) | 0.1% |
| Cruise | 21,718 (27) | 4,278 (5) | 4,036 (6) | 0.1% |
| Descent | 4,947 (17) | 1,086 (4) | 1,109 (4) | 0.1% |

The first error gives equal weight to each held-out interval. The second averages errors within each aircraft, then gives each aircraft equal weight. Both are mean absolute percentage errors against measured burn.

| Size | Climb interval / aircraft MAPE | Cruise interval / aircraft MAPE | Experimental descent interval / aircraft MAPE | Weights and records |
|---|---:|---:|---:|---|
| Standard | 18.2% / 16.0% | 28.3% / 16.6% | 20.4% / 18.3% | [PyTorch](nf-a20n-pw1100g-osint.pt), [ONNX](nf-a20n-pw1100g-osint.onnx), [run](nf-a20n-pw1100g-osint.run.json), [checks](nf-a20n-pw1100g-osint.check.json) |
| XS | 18.2% / 16.0% | 28.3% / 16.6% | 20.4% / 18.3% | [PyTorch](nf-a20n-pw1100g-osint-xs.pt), [ONNX](nf-a20n-pw1100g-osint-xs.onnx), [run](nf-a20n-pw1100g-osint-xs.run.json), [checks](nf-a20n-pw1100g-osint-xs.check.json) |

### Interpreting coverage

The run record reports the central 98% of training interval midpoints for each input and phase. Temperature can be reconstructed from ISA when a report lacks it. Cruise inputs use zero vertical speed and acceleration. Climb and descent use endpoint differences, which can hide changes in thrust or level segments between reports. Held-out burn is integrated along the observed path where available and from the report endpoints otherwise.

The check record includes the observed shape-constraint violations and the ONNX comparison. The model metadata leaves pointwise cruise error and systematic uncertainty unquantified. [Coverage and inference](../../docs/use.md#coverage)
