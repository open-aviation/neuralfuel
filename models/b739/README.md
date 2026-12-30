# B739 models

## Default ACARS model

`load("b739")` selects the pooled 3 × 64 MLP. Use `tier="osint"` to select it explicitly. Supported phases within the model envelope are **climb, cruise**. Descent is experimental.

[PyTorch](nf-b739-osint.pt) · [ONNX](nf-b739-osint.onnx) · [Training record](nf-b739-osint.run.json) · [Physical checks](nf-b739-osint.check.json)

### Held-out accuracy

| Measurement | Phase | Samples | Aircraft | Mean absolute percentage error | Mean signed percentage error |
|---|---|---:|---:|---:|---:|
| Direct flow | climb | 15 | 8 | 3.82% | -1.80% |
| Direct flow | cruise | 10,975 | 80 | 1.67% | +0.45% |
| Direct flow | descent | 5 | 4 | 41.64% | +17.33% |
| Interval burn | climb | 215 | 1 | 8.42% | +1.23% |
| Interval burn | cruise | 341 | 1 | 9.01% | +1.19% |
| Interval burn | descent | 527 | 1 | 12.01% | +4.50% |

Whole aircraft were held out across sources. Interval burn measures accumulated fuel use and cannot establish instantaneous flow accuracy. [Training and validation](../../docs/training.md#direct-acars-interval-training)
