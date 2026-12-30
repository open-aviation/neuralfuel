# B737 models

## Default ACARS model

`load("b737")` selects the pooled 3 × 64 MLP. Use `tier="osint"` to select it explicitly. Supported phases within the model envelope are **climb, cruise**. Descent is experimental.

[PyTorch](nf-b737-osint.pt) · [ONNX](nf-b737-osint.onnx) · [Training record](nf-b737-osint.run.json) · [Physical checks](nf-b737-osint.check.json)

### Held-out accuracy

| Measurement | Phase | Samples | Aircraft | Mean absolute percentage error | Mean signed percentage error |
|---|---|---:|---:|---:|---:|
| Direct flow | cruise | 2,170 | 11 | 2.01% | -1.27% |
| Interval burn | climb | 118 | 1 | 9.38% | -0.75% |
| Interval burn | cruise | 166 | 1 | 6.41% | +0.65% |
| Interval burn | descent | 608 | 1 | 11.16% | +0.44% |

Whole aircraft were held out across sources. Interval burn measures accumulated fuel use and cannot establish instantaneous flow accuracy. [Training and validation](../../docs/training.md#direct-acars-interval-training)
