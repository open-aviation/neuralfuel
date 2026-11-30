# B772 fuel-flow models

These networks learn from the measured fuel burn between consecutive ACARS reports. They support clean climb and cruise within the published envelope. Descent is experimental. The package reports descent states below −300 ft/min as `outside`. [Training method](../../docs/training.md#direct-acars-interval-training)

### All engines

`load("b772", tier="osint")` loads the standard fit. Add `size="xs"` for the smaller network.

The splits contain distinct aircraft. The aircraft counts below are per phase. An aircraft may appear in several phases of the same split. Load-sheet share measures how often a reported zero-fuel weight was available in training. The remaining intervals use an estimated zero-fuel weight.

| Phase | Train intervals (aircraft) | Validation intervals (aircraft) | Test intervals (aircraft) | Load-sheet share |
|---|---:|---:|---:|---:|
| Climb | 2,088 (11) | 467 (2) | 428 (2) | 22.4% |
| Cruise | 8,834 (11) | 1,912 (2) | 1,800 (2) | 9.6% |
| Descent | 2,342 (11) | 490 (2) | 495 (2) | 0.6% |

Held-out mean absolute percentage error (MAPE) and signed mean percentage error (bias) compare predicted and measured interval burn. Positive bias means excess predicted burn.

| Size | Climb MAPE / bias | Cruise MAPE / bias | Experimental descent MAPE / bias | Weights and records |
|---|---:|---:|---:|---|
| Standard | 5.6% / +0.6% | 6.5% / +0.9% | 15.1% / +2.8% | [PyTorch](nf-b772-osint.pt), [ONNX](nf-b772-osint.onnx), [run](nf-b772-osint.run.json), [checks](nf-b772-osint.check.json) |
| XS | 5.7% / +0.5% | 6.5% / +1.0% | 15.6% / +3.7% | [PyTorch](nf-b772-osint-xs.pt), [ONNX](nf-b772-osint-xs.onnx), [run](nf-b772-osint-xs.run.json), [checks](nf-b772-osint-xs.check.json) |

### Interpreting coverage

The run record reports the central 98% of training interval midpoints for each input and phase. Temperature can be reconstructed from ISA when a report lacks it. Cruise inputs use zero vertical speed and acceleration. Climb and descent use endpoint differences, which can hide changes in thrust or level segments between reports. The run record also gives the held-out error when the two energy inputs are set to zero.

The check record includes the observed shape-constraint violations and the ONNX comparison. The model metadata leaves pointwise cruise error and systematic uncertainty unquantified. [Coverage and inference](../../docs/use.md#coverage)
