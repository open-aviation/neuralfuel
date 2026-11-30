# A359 fuel-flow models

These networks jointly learn steady fuel flow and the fuel cost of gaining energy from measured climb and cruise intervals. A separate response is fitted to descending intervals. They support clean climb and cruise within the published envelope. Descent is experimental. The package reports descent states below −300 ft/min as `outside`. [Training method](../../docs/training.md#direct-acars-interval-training)

### Trent XWB

`load("a359", tier="osint", engine="trent_xwb")` loads the standard fit. The `xs` lookup loads the same compact joint weights.

The splits contain distinct aircraft. The aircraft counts below are per phase. An aircraft may appear in several phases of the same split. Load-sheet share measures how often a reported zero-fuel weight was available in training. The remaining intervals use an estimated zero-fuel weight.

| Phase | Train intervals (aircraft) | Validation intervals (aircraft) | Test intervals (aircraft) | Load-sheet share |
|---|---:|---:|---:|---:|
| Climb | 940 (48) | 192 (11) | 205 (11) | 2.3% |
| Cruise | 38,332 (51) | 7,721 (11) | 9,022 (11) | 1.7% |
| Descent | 1,669 (50) | 332 (11) | 389 (11) | 1.9% |

The first error gives equal weight to each held-out interval. The second averages errors within each aircraft, then gives each aircraft equal weight. Both are mean absolute percentage errors against measured burn.

| Size | Climb interval / aircraft MAPE | Cruise interval / aircraft MAPE | Experimental descent interval / aircraft MAPE | Weights and records |
|---|---:|---:|---:|---|
| Standard | 5.7% / 5.6% | 6.4% / 6.3% | 8.5% / 8.6% | [PyTorch](nf-a359-trent_xwb-osint.pt), [ONNX](nf-a359-trent_xwb-osint.onnx), [run](nf-a359-trent_xwb-osint.run.json), [checks](nf-a359-trent_xwb-osint.check.json) |
| XS | 5.7% / 5.6% | 6.4% / 6.3% | 8.5% / 8.6% | [PyTorch](nf-a359-trent_xwb-osint-xs.pt), [ONNX](nf-a359-trent_xwb-osint-xs.onnx), [run](nf-a359-trent_xwb-osint-xs.run.json), [checks](nf-a359-trent_xwb-osint-xs.check.json) |

### Interpreting coverage

The run record reports the central 98% of training interval midpoints for each input and phase. Temperature can be reconstructed from ISA when a report lacks it. Cruise inputs use zero vertical speed and acceleration. Climb and descent use endpoint differences, which can hide changes in thrust or level segments between reports. Held-out burn is integrated along the observed path where available and from the report endpoints otherwise.

The check record includes the observed shape-constraint violations and the ONNX comparison. The model metadata leaves pointwise cruise error and systematic uncertainty unquantified. [Coverage and inference](../../docs/use.md#coverage)
