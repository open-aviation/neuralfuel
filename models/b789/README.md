# B789 models

## Default ACARS model

`load("b789")` selects the pooled 3 × 64 MLP. Use `tier="osint"` to select it explicitly. Supported phases within the model envelope are **climb, cruise**. Descent is experimental.

[PyTorch](nf-b789-osint.pt) · [ONNX](nf-b789-osint.onnx) · [Training record](nf-b789-osint.run.json) · [Physical checks](nf-b789-osint.check.json)

### Held-out accuracy

| Measurement | Phase | Samples | Aircraft | Mean absolute percentage error | Mean signed percentage error |
|---|---|---:|---:|---:|---:|
| Direct flow | cruise | 2,268 | 136 | 1.58% | +0.51% |
| Interval burn | climb | 152 | 2 | 5.62% | +0.37% |
| Interval burn | cruise | 569 | 2 | 6.29% | -0.73% |
| Interval burn | descent | 318 | 2 | 13.91% | +3.21% |

Whole aircraft were held out across sources. Interval burn measures accumulated fuel use and cannot establish instantaneous flow accuracy. [Training and validation](../../docs/training.md#direct-acars-interval-training)
