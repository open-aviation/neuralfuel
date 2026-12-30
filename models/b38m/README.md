# B38M models

## Default ACARS model

`load("b38m")` selects the pooled 3 × 64 MLP. Use `tier="osint"` to select it explicitly. Supported phases within the model envelope are **cruise**. Descent is experimental.

[PyTorch](nf-b38m-osint.pt) · [ONNX](nf-b38m-osint.onnx) · [Training record](nf-b38m-osint.run.json) · [Physical checks](nf-b38m-osint.check.json)

### Held-out accuracy

| Measurement | Phase | Samples | Aircraft | Mean absolute percentage error | Mean signed percentage error |
|---|---|---:|---:|---:|---:|
| Direct flow | cruise | 26,843 | 315 | 2.01% | +0.20% |
| Interval burn | climb | 16 | 4 | 9.50% | -1.35% |
| Interval burn | cruise | 24 | 3 | 14.16% | +1.50% |
| Interval burn | descent | 12 | 2 | 6.98% | -1.87% |

Whole aircraft were held out across sources. Interval burn measures accumulated fuel use and cannot establish instantaneous flow accuracy. [Training and validation](../../docs/training.md#direct-acars-interval-training)
