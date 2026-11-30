# B739 fuel-flow models

These networks learn from the measured fuel burn between consecutive ACARS reports. They support clean climb and cruise within the published envelope. Descent is experimental. The package reports descent states below −300 ft/min as `outside`. [Training method](../../docs/training.md#direct-acars-interval-training)

### CFM56-7B

`load("b739", tier="osint", engine="cfm56_7b")` loads the standard fit. Add `size="xs"` for the smaller network.

The splits contain distinct aircraft. The aircraft counts below are per phase. An aircraft may appear in several phases of the same split. Load-sheet share measures how often a reported zero-fuel weight was available in training. The remaining intervals use an estimated zero-fuel weight.

| Phase | Train intervals (aircraft) | Validation intervals (aircraft) | Test intervals (aircraft) | Load-sheet share |
|---|---:|---:|---:|---:|
| Climb | 757 (3) | 220 (1) | 215 (1) | 3.3% |
| Cruise | 978 (3) | 297 (1) | 341 (1) | 1.1% |
| Descent | 1,666 (3) | 564 (1) | 527 (1) | 1.6% |

The climb test contains 215 intervals from one aircraft. It gives little information about variation across aircraft.

Held-out mean absolute percentage error (MAPE) and signed mean percentage error (bias) compare predicted and measured interval burn. Positive bias means excess predicted burn.

| Size | Climb MAPE / bias | Cruise MAPE / bias | Experimental descent MAPE / bias | Weights and records |
|---|---:|---:|---:|---|
| Standard | 8.4% / +0.2% | 9.5% / +4.0% | 12.5% / +4.6% | [PyTorch](nf-b739-cfm56_7b-osint.pt), [ONNX](nf-b739-cfm56_7b-osint.onnx), [run](nf-b739-cfm56_7b-osint.run.json), [checks](nf-b739-cfm56_7b-osint.check.json) |
| XS | 8.3% / +0.9% | 10.0% / +5.4% | 12.8% / +5.6% | [PyTorch](nf-b739-cfm56_7b-osint-xs.pt), [ONNX](nf-b739-cfm56_7b-osint-xs.onnx), [run](nf-b739-cfm56_7b-osint-xs.run.json), [checks](nf-b739-cfm56_7b-osint-xs.check.json) |

### Interpreting coverage

The run record reports the central 98% of training interval midpoints for each input and phase. Temperature can be reconstructed from ISA when a report lacks it. Cruise inputs use zero vertical speed and acceleration. Climb and descent use endpoint differences, which can hide changes in thrust or level segments between reports. The run record also gives the held-out error when the two energy inputs are set to zero.

The check record includes the observed shape-constraint violations and the ONNX comparison. The model metadata leaves pointwise cruise error and systematic uncertainty unquantified. [Coverage and inference](../../docs/use.md#coverage)
