# A319 fuel-flow models

These networks jointly learn steady fuel flow and the fuel cost of gaining energy from measured climb and cruise intervals. A separate response is fitted to descending intervals. They support clean climb and cruise within the published envelope. Descent is experimental. The package reports descent states below −300 ft/min as `outside`. [Training method](../../docs/training.md#direct-acars-interval-training)

### CFM56-5B

`load("a319", tier="osint", engine="cfm56_5b")` loads the standard fit. The `xs` lookup loads the same compact joint weights.

The splits contain distinct aircraft. The aircraft counts below are per phase. An aircraft may appear in several phases of the same split. Load-sheet share measures how often a reported zero-fuel weight was available in training. The remaining intervals use an estimated zero-fuel weight.

| Phase | Train intervals (aircraft) | Validation intervals (aircraft) | Test intervals (aircraft) | Load-sheet share |
|---|---:|---:|---:|---:|
| Climb | 354 (7) | 47 (1) | 40 (1) | 9.3% |
| Cruise | 1,512 (7) | 241 (1) | 178 (1) | 3.6% |
| Descent | 303 (7) | 54 (1) | 43 (1) | 0.0% |

The climb test contains 40 intervals from one aircraft. It gives little information about variation across aircraft.

The first error gives equal weight to each held-out interval. The second averages errors within each aircraft, then gives each aircraft equal weight. Both are mean absolute percentage errors against measured burn.

| Size | Climb interval / aircraft MAPE | Cruise interval / aircraft MAPE | Experimental descent interval / aircraft MAPE | Weights and records |
|---|---:|---:|---:|---|
| Standard | 8.0% / 8.0% | 9.5% / 9.5% | 33.7% / 33.7% | [PyTorch](nf-a319-cfm56_5b-osint.pt), [ONNX](nf-a319-cfm56_5b-osint.onnx), [run](nf-a319-cfm56_5b-osint.run.json), [checks](nf-a319-cfm56_5b-osint.check.json) |
| XS | 8.0% / 8.0% | 9.5% / 9.5% | 33.7% / 33.7% | [PyTorch](nf-a319-cfm56_5b-osint-xs.pt), [ONNX](nf-a319-cfm56_5b-osint-xs.onnx), [run](nf-a319-cfm56_5b-osint-xs.run.json), [checks](nf-a319-cfm56_5b-osint-xs.check.json) |

### Interpreting coverage

The run record reports the central 98% of training interval midpoints for each input and phase. Temperature can be reconstructed from ISA when a report lacks it. Cruise inputs use zero vertical speed and acceleration. Climb and descent use endpoint differences, which can hide changes in thrust or level segments between reports. Held-out burn is integrated along the observed path where available and from the report endpoints otherwise.

The check record includes the observed shape-constraint violations and the ONNX comparison. The model metadata leaves pointwise cruise error and systematic uncertainty unquantified. [Coverage and inference](../../docs/use.md#coverage)
