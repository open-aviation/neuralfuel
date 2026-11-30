# A20N fuel-flow models

These networks learn from the measured fuel burn between consecutive ACARS reports. They support clean climb and cruise within the published envelope. Descent is experimental. The package reports descent states below −300 ft/min as `outside`. [Training method](../../docs/training.md#direct-acars-interval-training)

### All engines

`load("a20n", tier="osint")` loads the standard fit. Add `size="xs"` for the smaller network.

The splits contain distinct aircraft. The aircraft counts below are per phase. An aircraft may appear in several phases of the same split. Load-sheet share measures how often a reported zero-fuel weight was available in training. The remaining intervals use an estimated zero-fuel weight.

| Phase | Train intervals (aircraft) | Validation intervals (aircraft) | Test intervals (aircraft) | Load-sheet share |
|---|---:|---:|---:|---:|
| Climb | 27,062 (92) | 5,951 (19) | 5,941 (16) | 2.7% |
| Cruise | 93,979 (118) | 19,910 (20) | 19,577 (22) | 1.0% |
| Descent | 18,278 (99) | 4,149 (25) | 3,844 (21) | 0.1% |

Held-out mean absolute percentage error (MAPE) and signed mean percentage error (bias) compare predicted and measured interval burn. Positive bias means excess predicted burn.

| Size | Climb MAPE / bias | Cruise MAPE / bias | Experimental descent MAPE / bias | Weights and records |
|---|---:|---:|---:|---|
| Standard | 17.7% / +6.6% | 14.5% / +6.8% | 32.5% / +13.4% | [PyTorch](nf-a20n-osint.pt), [ONNX](nf-a20n-osint.onnx), [run](nf-a20n-osint.run.json), [checks](nf-a20n-osint.check.json) |
| XS | 18.4% / +5.6% | 14.1% / +5.4% | 31.7% / +9.9% | [PyTorch](nf-a20n-osint-xs.pt), [ONNX](nf-a20n-osint-xs.onnx), [run](nf-a20n-osint-xs.run.json), [checks](nf-a20n-osint-xs.check.json) |

### LEAP-1A

`load("a20n", tier="osint", engine="leap_1a")` loads the standard fit. Add `size="xs"` for the smaller network.

The splits contain distinct aircraft. The aircraft counts below are per phase. An aircraft may appear in several phases of the same split. Load-sheet share measures how often a reported zero-fuel weight was available in training. The remaining intervals use an estimated zero-fuel weight.

| Phase | Train intervals (aircraft) | Validation intervals (aircraft) | Test intervals (aircraft) | Load-sheet share |
|---|---:|---:|---:|---:|
| Climb | 15,756 (61) | 3,495 (12) | 3,441 (12) | 4.1% |
| Cruise | 60,555 (69) | 13,639 (16) | 13,730 (12) | 1.4% |
| Descent | 11,245 (69) | 2,324 (15) | 2,445 (16) | 0.1% |

Held-out mean absolute percentage error (MAPE) and signed mean percentage error (bias) compare predicted and measured interval burn. Positive bias means excess predicted burn.

| Size | Climb MAPE / bias | Cruise MAPE / bias | Experimental descent MAPE / bias | Weights and records |
|---|---:|---:|---:|---|
| Standard | 16.3% / +3.1% | 8.4% / +1.8% | 29.4% / +9.6% | [PyTorch](nf-a20n-leap_1a-osint.pt), [ONNX](nf-a20n-leap_1a-osint.onnx), [run](nf-a20n-leap_1a-osint.run.json), [checks](nf-a20n-leap_1a-osint.check.json) |
| XS | 17.5% / +3.0% | 8.4% / +2.0% | 29.4% / +8.6% | [PyTorch](nf-a20n-leap_1a-osint-xs.pt), [ONNX](nf-a20n-leap_1a-osint-xs.onnx), [run](nf-a20n-leap_1a-osint-xs.run.json), [checks](nf-a20n-leap_1a-osint-xs.check.json) |

### PW1100G

`load("a20n", tier="osint", engine="pw1100g")` loads the standard fit. Add `size="xs"` for the smaller network.

The splits contain distinct aircraft. The aircraft counts below are per phase. An aircraft may appear in several phases of the same split. Load-sheet share measures how often a reported zero-fuel weight was available in training. The remaining intervals use an estimated zero-fuel weight.

| Phase | Train intervals (aircraft) | Validation intervals (aircraft) | Test intervals (aircraft) | Load-sheet share |
|---|---:|---:|---:|---:|
| Climb | 8,343 (16) | 1,815 (3) | 1,847 (4) | 0.1% |
| Cruise | 21,718 (27) | 4,278 (5) | 4,036 (6) | 0.1% |
| Descent | 4,947 (17) | 1,086 (4) | 1,109 (4) | 0.1% |

Held-out mean absolute percentage error (MAPE) and signed mean percentage error (bias) compare predicted and measured interval burn. Positive bias means excess predicted burn.

| Size | Climb MAPE / bias | Cruise MAPE / bias | Experimental descent MAPE / bias | Weights and records |
|---|---:|---:|---:|---|
| Standard | 16.5% / +3.2% | 27.9% / +15.2% | 19.0% / -0.3% | [PyTorch](nf-a20n-pw1100g-osint.pt), [ONNX](nf-a20n-pw1100g-osint.onnx), [run](nf-a20n-pw1100g-osint.run.json), [checks](nf-a20n-pw1100g-osint.check.json) |
| XS | 16.8% / +3.8% | 28.1% / +15.0% | 19.0% / -0.6% | [PyTorch](nf-a20n-pw1100g-osint-xs.pt), [ONNX](nf-a20n-pw1100g-osint-xs.onnx), [run](nf-a20n-pw1100g-osint-xs.run.json), [checks](nf-a20n-pw1100g-osint-xs.check.json) |

### Interpreting coverage

The run record reports the central 98% of training interval midpoints for each input and phase. Temperature can be reconstructed from ISA when a report lacks it. Cruise inputs use zero vertical speed and acceleration. Climb and descent use endpoint differences, which can hide changes in thrust or level segments between reports. The run record also gives the held-out error when the two energy inputs are set to zero.

The check record includes the observed shape-constraint violations and the ONNX comparison. The model metadata leaves pointwise cruise error and systematic uncertainty unquantified. [Coverage and inference](../../docs/use.md#coverage)
