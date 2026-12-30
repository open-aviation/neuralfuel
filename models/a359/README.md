# A359 models

## Default ACARS model

`load("a359")` selects the pooled 3 × 64 MLP. Use `tier="osint"` to select it explicitly. Supported phases within the model envelope are **climb, cruise**. Descent is experimental.

[PyTorch](nf-a359-osint.pt) · [ONNX](nf-a359-osint.onnx) · [Training record](nf-a359-osint.run.json) · [Physical checks](nf-a359-osint.check.json)

### Held-out accuracy

| Measurement | Phase | Samples | Aircraft | Mean absolute percentage error | Mean signed percentage error |
|---|---|---:|---:|---:|---:|
| Interval burn | climb | 205 | 11 | 5.38% | -0.25% |
| Interval burn | cruise | 9,022 | 11 | 6.33% | -0.65% |
| Interval burn | descent | 389 | 11 | 8.51% | +0.72% |

Whole aircraft were held out across sources. Interval burn measures accumulated fuel use and cannot establish instantaneous flow accuracy. [Training and validation](../../docs/training.md#direct-acars-interval-training)
