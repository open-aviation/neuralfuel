# B78X fuel-flow models

These networks learn from the measured fuel burn between consecutive ACARS reports. They support clean climb and cruise within the published envelope. Descent is experimental. The package reports descent states below −300 ft/min as `outside`. [Training method](../../docs/training.md#direct-acars-interval-training)

### All engines

`load("b78x", tier="osint")` loads the standard fit. Add `size="xs"` for the smaller network.

The splits contain distinct aircraft. The aircraft counts below are per phase. An aircraft may appear in several phases of the same split. Load-sheet share measures how often a reported zero-fuel weight was available in training. The remaining intervals use an estimated zero-fuel weight.

| Phase | Train intervals (aircraft) | Validation intervals (aircraft) | Test intervals (aircraft) | Load-sheet share |
|---|---:|---:|---:|---:|
| Climb | 839 (11) | 192 (2) | 172 (2) | 1.8% |
| Cruise | 4,161 (11) | 911 (2) | 898 (2) | 1.2% |
| Descent | 1,791 (11) | 396 (2) | 380 (2) | 0.5% |

Held-out mean absolute percentage error (MAPE) and signed mean percentage error (bias) compare predicted and measured interval burn. Positive bias means excess predicted burn.

| Size | Climb MAPE / bias | Cruise MAPE / bias | Experimental descent MAPE / bias | Weights and records |
|---|---:|---:|---:|---|
| Standard | 7.4% / +1.8% | 6.1% / +0.5% | 17.0% / +3.6% | [PyTorch](nf-b78x-osint.pt), [ONNX](nf-b78x-osint.onnx), [run](nf-b78x-osint.run.json), [checks](nf-b78x-osint.check.json) |
| XS | 7.8% / +1.7% | 6.1% / +0.2% | 17.0% / +2.3% | [PyTorch](nf-b78x-osint-xs.pt), [ONNX](nf-b78x-osint-xs.onnx), [run](nf-b78x-osint-xs.run.json), [checks](nf-b78x-osint-xs.check.json) |

### Interpreting coverage

The run record reports the central 98% of training interval midpoints for each input and phase. Temperature can be reconstructed from ISA when a report lacks it. Cruise inputs use zero vertical speed and acceleration. Climb and descent use endpoint differences, which can hide changes in thrust or level segments between reports. The run record also gives the held-out error when the two energy inputs are set to zero.

The check record includes the observed shape-constraint violations and the ONNX comparison. The model metadata leaves pointwise cruise error and systematic uncertainty unquantified. [Coverage and inference](../../docs/use.md#coverage)
