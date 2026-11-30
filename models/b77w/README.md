# B77W fuel-flow models

These networks learn from the measured fuel burn between consecutive ACARS reports. They support clean climb and cruise within the published envelope. Descent is experimental. The package reports descent states below −300 ft/min as `outside`. [Training method](../../docs/training.md#direct-acars-interval-training)

### GE90-115B

`load("b77w", tier="osint", engine="ge90_115b")` loads the standard fit. Add `size="xs"` for the smaller network.

The splits contain distinct aircraft. The aircraft counts below are per phase. An aircraft may appear in several phases of the same split. Load-sheet share measures how often a reported zero-fuel weight was available in training. The remaining intervals use an estimated zero-fuel weight.

| Phase | Train intervals (aircraft) | Validation intervals (aircraft) | Test intervals (aircraft) | Load-sheet share |
|---|---:|---:|---:|---:|
| Climb | 334 (12) | 72 (2) | 69 (2) | 21.0% |
| Cruise | 6,890 (12) | 1,323 (2) | 1,528 (2) | 8.8% |
| Descent | 1,428 (12) | 294 (2) | 324 (2) | 1.1% |

Held-out mean absolute percentage error (MAPE) and signed mean percentage error (bias) compare predicted and measured interval burn. Positive bias means excess predicted burn.

| Size | Climb MAPE / bias | Cruise MAPE / bias | Experimental descent MAPE / bias | Weights and records |
|---|---:|---:|---:|---|
| Standard | 4.6% / +1.0% | 5.3% / +0.9% | 12.2% / +1.7% | [PyTorch](nf-b77w-ge90_115b-osint.pt), [ONNX](nf-b77w-ge90_115b-osint.onnx), [run](nf-b77w-ge90_115b-osint.run.json), [checks](nf-b77w-ge90_115b-osint.check.json) |
| XS | 4.6% / +0.4% | 5.3% / +1.1% | 13.0% / +3.5% | [PyTorch](nf-b77w-ge90_115b-osint-xs.pt), [ONNX](nf-b77w-ge90_115b-osint-xs.onnx), [run](nf-b77w-ge90_115b-osint-xs.run.json), [checks](nf-b77w-ge90_115b-osint-xs.check.json) |

### Interpreting coverage

The run record reports the central 98% of training interval midpoints for each input and phase. Temperature can be reconstructed from ISA when a report lacks it. Cruise inputs use zero vertical speed and acceleration. Climb and descent use endpoint differences, which can hide changes in thrust or level segments between reports. The run record also gives the held-out error when the two energy inputs are set to zero.

The check record includes the observed shape-constraint violations and the ONNX comparison. The model metadata leaves pointwise cruise error and systematic uncertainty unquantified. [Coverage and inference](../../docs/use.md#coverage)
