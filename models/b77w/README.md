# B77W fuel-flow models

These networks jointly learn steady fuel flow and the fuel cost of gaining energy from measured climb and cruise intervals. A separate response is fitted to descending intervals. They support clean climb and cruise within the published envelope. Descent is experimental. The package reports descent states below −300 ft/min as `outside`. [Training method](../../docs/training.md#direct-acars-interval-training)

### GE90-115B

`load("b77w", tier="osint", engine="ge90_115b")` loads the standard fit. The `xs` lookup loads the same compact joint weights.

The splits contain distinct aircraft. The aircraft counts below are per phase. An aircraft may appear in several phases of the same split. Load-sheet share measures how often a reported zero-fuel weight was available in training. The remaining intervals use an estimated zero-fuel weight.

| Phase | Train intervals (aircraft) | Validation intervals (aircraft) | Test intervals (aircraft) | Load-sheet share |
|---|---:|---:|---:|---:|
| Climb | 334 (12) | 72 (2) | 69 (2) | 21.0% |
| Cruise | 6,890 (12) | 1,323 (2) | 1,528 (2) | 8.8% |
| Descent | 1,428 (12) | 294 (2) | 324 (2) | 1.1% |

The first error gives equal weight to each held-out interval. The second averages errors within each aircraft, then gives each aircraft equal weight. Both are mean absolute percentage errors against measured burn.

| Size | Climb interval / aircraft MAPE | Cruise interval / aircraft MAPE | Experimental descent interval / aircraft MAPE | Weights and records |
|---|---:|---:|---:|---|
| Standard | 5.1% / 5.0% | 5.7% / 5.7% | 13.0% / 13.8% | [PyTorch](nf-b77w-ge90_115b-osint.pt), [ONNX](nf-b77w-ge90_115b-osint.onnx), [run](nf-b77w-ge90_115b-osint.run.json), [checks](nf-b77w-ge90_115b-osint.check.json) |
| XS | 5.1% / 5.0% | 5.7% / 5.7% | 13.0% / 13.8% | [PyTorch](nf-b77w-ge90_115b-osint-xs.pt), [ONNX](nf-b77w-ge90_115b-osint-xs.onnx), [run](nf-b77w-ge90_115b-osint-xs.run.json), [checks](nf-b77w-ge90_115b-osint-xs.check.json) |

### Interpreting coverage

The run record reports the central 98% of training interval midpoints for each input and phase. Temperature can be reconstructed from ISA when a report lacks it. Cruise inputs use zero vertical speed and acceleration. Climb and descent use endpoint differences, which can hide changes in thrust or level segments between reports. Held-out burn is integrated along the observed path where available and from the report endpoints otherwise.

The check record includes the observed shape-constraint violations and the ONNX comparison. The model metadata leaves pointwise cruise error and systematic uncertainty unquantified. [Coverage and inference](../../docs/use.md#coverage)
