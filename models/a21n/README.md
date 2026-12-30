# A21N models

## Default ACARS model

`load("a21n")` selects the pooled 3 × 64 MLP. Use `tier="osint"` to select it explicitly. Supported phases within the model envelope are **climb, cruise**. Descent is experimental.

[PyTorch](nf-a21n-osint.pt) · [ONNX](nf-a21n-osint.onnx) · [Training record](nf-a21n-osint.run.json) · [Physical checks](nf-a21n-osint.check.json)

### Held-out accuracy

| Measurement | Phase | Samples | Aircraft | Mean absolute percentage error | Mean signed percentage error |
|---|---|---:|---:|---:|---:|
| Interval burn | climb | 606 | 15 | 14.16% | +0.20% |
| Interval burn | cruise | 1,130 | 19 | 12.78% | +4.60% |
| Interval burn | descent | 550 | 17 | 17.90% | +4.71% |

Whole aircraft were held out across sources. Interval burn measures accumulated fuel use and cannot establish instantaneous flow accuracy. [Training and validation](../../docs/training.md#direct-acars-interval-training)
