# A359 fuel-flow models

These networks learn from the measured fuel burn between consecutive ACARS reports. They support clean climb and cruise within the published envelope. Descent is experimental. The package reports descent states below −300 ft/min as `outside`. [Training method](../../docs/training.md#direct-acars-interval-training)

### Trent XWB

`load("a359", tier="osint", engine="trent_xwb")` loads the standard fit. Add `size="xs"` for the smaller network.

The splits contain distinct aircraft. The aircraft counts below are per phase. An aircraft may appear in several phases of the same split. Load-sheet share measures how often a reported zero-fuel weight was available in training. The remaining intervals use an estimated zero-fuel weight.

| Phase | Train intervals (aircraft) | Validation intervals (aircraft) | Test intervals (aircraft) | Load-sheet share |
|---|---:|---:|---:|---:|
| Climb | 940 (48) | 192 (11) | 205 (11) | 2.3% |
| Cruise | 38,332 (51) | 7,721 (11) | 9,022 (11) | 1.7% |
| Descent | 1,669 (50) | 332 (11) | 389 (11) | 1.9% |

Held-out mean absolute percentage error (MAPE) and signed mean percentage error (bias) compare predicted and measured interval burn. Positive bias means excess predicted burn.

| Size | Climb MAPE / bias | Cruise MAPE / bias | Experimental descent MAPE / bias | Weights and records |
|---|---:|---:|---:|---|
| Standard | 5.5% / -0.4% | 6.4% / -0.5% | 8.7% / +1.9% | [PyTorch](nf-a359-trent_xwb-osint.pt), [ONNX](nf-a359-trent_xwb-osint.onnx), [run](nf-a359-trent_xwb-osint.run.json), [checks](nf-a359-trent_xwb-osint.check.json) |
| XS | 5.6% / -0.1% | 6.4% / -0.3% | 8.8% / +1.7% | [PyTorch](nf-a359-trent_xwb-osint-xs.pt), [ONNX](nf-a359-trent_xwb-osint-xs.onnx), [run](nf-a359-trent_xwb-osint-xs.run.json), [checks](nf-a359-trent_xwb-osint-xs.check.json) |

### Interpreting coverage

The run record reports the central 98% of training interval midpoints for each input and phase. Temperature can be reconstructed from ISA when a report lacks it. Cruise inputs use zero vertical speed and acceleration. Climb and descent use endpoint differences, which can hide changes in thrust or level segments between reports. The run record also gives the held-out error when the two energy inputs are set to zero.

The check record includes the observed shape-constraint violations and the ONNX comparison. The model metadata leaves pointwise cruise error and systematic uncertainty unquantified. [Coverage and inference](../../docs/use.md#coverage)
