# A321 fuel-flow models

These networks learn from the measured fuel burn between consecutive ACARS reports. They support clean climb and cruise within the published envelope. Descent is experimental. The package reports descent states below −300 ft/min as `outside`. [Training method](../../docs/training.md#direct-acars-interval-training)

### All engines

`load("a321", tier="osint")` loads the standard fit. Add `size="xs"` for the smaller network.

The splits contain distinct aircraft. The aircraft counts below are per phase. An aircraft may appear in several phases of the same split. Load-sheet share measures how often a reported zero-fuel weight was available in training. The remaining intervals use an estimated zero-fuel weight.

| Phase | Train intervals (aircraft) | Validation intervals (aircraft) | Test intervals (aircraft) | Load-sheet share |
|---|---:|---:|---:|---:|
| Climb | 884 (17) | 234 (4) | 148 (4) | 0.1% |
| Cruise | 2,723 (22) | 569 (4) | 729 (4) | 0.0% |
| Descent | 908 (17) | 212 (4) | 182 (4) | 0.0% |

Held-out mean absolute percentage error (MAPE) and signed mean percentage error (bias) compare predicted and measured interval burn. Positive bias means excess predicted burn.

| Size | Climb MAPE / bias | Cruise MAPE / bias | Experimental descent MAPE / bias | Weights and records |
|---|---:|---:|---:|---|
| Standard | 9.1% / +7.6% | 7.4% / +1.5% | 9.2% / +0.7% | [PyTorch](nf-a321-osint.pt), [ONNX](nf-a321-osint.onnx), [run](nf-a321-osint.run.json), [checks](nf-a321-osint.check.json) |
| XS | 9.6% / +8.0% | 7.3% / +1.0% | 8.9% / +1.5% | [PyTorch](nf-a321-osint-xs.pt), [ONNX](nf-a321-osint-xs.onnx), [run](nf-a321-osint-xs.run.json), [checks](nf-a321-osint-xs.check.json) |

### Interpreting coverage

The run record reports the central 98% of training interval midpoints for each input and phase. Temperature can be reconstructed from ISA when a report lacks it. Cruise inputs use zero vertical speed and acceleration. Climb and descent use endpoint differences, which can hide changes in thrust or level segments between reports. The run record also gives the held-out error when the two energy inputs are set to zero.

The check record includes the observed shape-constraint violations and the ONNX comparison. The model metadata leaves pointwise cruise error and systematic uncertainty unquantified. [Coverage and inference](../../docs/use.md#coverage)
