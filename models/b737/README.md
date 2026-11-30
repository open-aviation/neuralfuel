# B737 fuel-flow models

These networks learn from the measured fuel burn between consecutive ACARS reports. They support clean climb and cruise within the published envelope. Descent is experimental. The package reports descent states below −300 ft/min as `outside`. [Training method](../../docs/training.md#direct-acars-interval-training)

### CFM56-7B

`load("b737", tier="osint", engine="cfm56_7b")` loads the standard fit. Add `size="xs"` for the smaller network.

The splits contain distinct aircraft. The aircraft counts below are per phase. An aircraft may appear in several phases of the same split. Load-sheet share measures how often a reported zero-fuel weight was available in training. The remaining intervals use an estimated zero-fuel weight.

| Phase | Train intervals (aircraft) | Validation intervals (aircraft) | Test intervals (aircraft) | Load-sheet share |
|---|---:|---:|---:|---:|
| Climb | 501 (5) | 119 (1) | 118 (1) | 3.0% |
| Cruise | 829 (5) | 171 (1) | 166 (1) | 2.2% |
| Descent | 2,574 (5) | 614 (1) | 608 (1) | 2.0% |

The climb test contains 118 intervals from one aircraft. It gives little information about variation across aircraft.

Held-out mean absolute percentage error (MAPE) and signed mean percentage error (bias) compare predicted and measured interval burn. Positive bias means excess predicted burn.

| Size | Climb MAPE / bias | Cruise MAPE / bias | Experimental descent MAPE / bias | Weights and records |
|---|---:|---:|---:|---|
| Standard | 9.5% / -1.5% | 6.7% / +0.6% | 11.8% / +0.5% | [PyTorch](nf-b737-cfm56_7b-osint.pt), [ONNX](nf-b737-cfm56_7b-osint.onnx), [run](nf-b737-cfm56_7b-osint.run.json), [checks](nf-b737-cfm56_7b-osint.check.json) |
| XS | 9.5% / -1.0% | 7.0% / +1.5% | 12.0% / -0.3% | [PyTorch](nf-b737-cfm56_7b-osint-xs.pt), [ONNX](nf-b737-cfm56_7b-osint-xs.onnx), [run](nf-b737-cfm56_7b-osint-xs.run.json), [checks](nf-b737-cfm56_7b-osint-xs.check.json) |

### Interpreting coverage

The run record reports the central 98% of training interval midpoints for each input and phase. Temperature can be reconstructed from ISA when a report lacks it. Cruise inputs use zero vertical speed and acceleration. Climb and descent use endpoint differences, which can hide changes in thrust or level segments between reports. The run record also gives the held-out error when the two energy inputs are set to zero.

The check record includes the observed shape-constraint violations and the ONNX comparison. The model metadata leaves pointwise cruise error and systematic uncertainty unquantified. [Coverage and inference](../../docs/use.md#coverage)
