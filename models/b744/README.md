# B744 fuel-flow models

These networks jointly learn steady fuel flow and the fuel cost of gaining energy from measured climb and cruise intervals. A separate response is fitted to descending intervals. They support clean climb and cruise within the published envelope. Descent is experimental. The package reports descent states below −300 ft/min as `outside`. [Training method](../../docs/training.md#direct-acars-interval-training)

### All engines

`load("b744", tier="osint")` loads the standard fit. The `xs` lookup loads the same compact joint weights.

The splits contain distinct aircraft. The aircraft counts below are per phase. An aircraft may appear in several phases of the same split. Load-sheet share measures how often a reported zero-fuel weight was available in training. The remaining intervals use an estimated zero-fuel weight.

| Phase | Train intervals (aircraft) | Validation intervals (aircraft) | Test intervals (aircraft) | Load-sheet share |
|---|---:|---:|---:|---:|
| Climb | 25 (2) | 46 (1) | 14 (1) | 0.0% |
| Cruise | 679 (12) | 196 (3) | 378 (3) | 0.0% |
| Descent | 191 (1) | 51 (1) | 97 (1) | 0.0% |

The climb test contains 14 intervals from one aircraft. It gives little information about variation across aircraft.

The first error gives equal weight to each held-out interval. The second averages errors within each aircraft, then gives each aircraft equal weight. Both are mean absolute percentage errors against measured burn.

| Size | Climb interval / aircraft MAPE | Cruise interval / aircraft MAPE | Experimental descent interval / aircraft MAPE | Weights and records |
|---|---:|---:|---:|---|
| Standard | 4.6% / 4.6% | 11.5% / 490.7% | 11.7% / 11.7% | [PyTorch](nf-b744-osint.pt), [ONNX](nf-b744-osint.onnx), [run](nf-b744-osint.run.json), [checks](nf-b744-osint.check.json) |
| XS | 4.6% / 4.6% | 11.5% / 490.7% | 11.7% / 11.7% | [PyTorch](nf-b744-osint-xs.pt), [ONNX](nf-b744-osint-xs.onnx), [run](nf-b744-osint-xs.run.json), [checks](nf-b744-osint-xs.check.json) |

### Interpreting coverage

The run record reports the central 98% of training interval midpoints for each input and phase. Temperature can be reconstructed from ISA when a report lacks it. Cruise inputs use zero vertical speed and acceleration. Climb and descent use endpoint differences, which can hide changes in thrust or level segments between reports. Held-out burn is integrated along the observed path where available and from the report endpoints otherwise.

The check record includes the observed shape-constraint violations and the ONNX comparison. The model metadata leaves pointwise cruise error and systematic uncertainty unquantified. [Coverage and inference](../../docs/use.md#coverage)
