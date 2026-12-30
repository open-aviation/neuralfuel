# A333 models

## Default ACARS model

`load("a333")` selects the pooled 3 × 64 MLP. Use `tier="osint"` to select it explicitly. Supported phases within the model envelope are **climb, cruise**. Descent is experimental.

[PyTorch](nf-a333-osint.pt) · [ONNX](nf-a333-osint.onnx) · [Training record](nf-a333-osint.run.json) · [Physical checks](nf-a333-osint.check.json)

### Held-out accuracy

| Measurement | Phase | Samples | Aircraft | Mean absolute percentage error | Mean signed percentage error |
|---|---|---:|---:|---:|---:|
| Interval burn | climb | 186 | 5 | 9.17% | -3.46% |
| Interval burn | cruise | 1,172 | 10 | 8.78% | +0.61% |
| Interval burn | descent | 369 | 5 | 25.64% | +7.98% |

Whole aircraft were held out across sources. Interval burn measures accumulated fuel use and cannot establish instantaneous flow accuracy. [Training and validation](../../docs/training.md#direct-acars-interval-training)
