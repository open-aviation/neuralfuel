# B78X models

## Default ACARS model

`load("b78x")` selects the pooled 3 × 64 MLP. Use `tier="osint"` to select it explicitly. Supported phases within the model envelope are **climb, cruise**. Descent is experimental.

[PyTorch](nf-b78x-osint.pt) · [ONNX](nf-b78x-osint.onnx) · [Training record](nf-b78x-osint.run.json) · [Physical checks](nf-b78x-osint.check.json)

### Held-out accuracy

| Measurement | Phase | Samples | Aircraft | Mean absolute percentage error | Mean signed percentage error |
|---|---|---:|---:|---:|---:|
| Direct flow | cruise | 538 | 15 | 1.56% | +0.45% |
| Interval burn | climb | 172 | 2 | 6.53% | -0.24% |
| Interval burn | cruise | 898 | 2 | 6.59% | -2.41% |
| Interval burn | descent | 380 | 2 | 15.82% | +1.17% |

Whole aircraft were held out across sources. Interval burn measures accumulated fuel use and cannot establish instantaneous flow accuracy. [Training and validation](../../docs/training.md#direct-acars-interval-training)
