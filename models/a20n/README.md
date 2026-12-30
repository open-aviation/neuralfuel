# A20N models

## Default ACARS model

`load("a20n")` selects the pooled 3 × 64 MLP. Use `tier="osint"` to select it explicitly. Supported phases within the model envelope are **climb, cruise**. Descent is experimental.

[PyTorch](nf-a20n-osint.pt) · [ONNX](nf-a20n-osint.onnx) · [Training record](nf-a20n-osint.run.json) · [Physical checks](nf-a20n-osint.check.json)

### Held-out accuracy

| Measurement | Phase | Samples | Aircraft | Mean absolute percentage error | Mean signed percentage error |
|---|---|---:|---:|---:|---:|
| Interval burn | climb | 5,941 | 16 | 16.00% | +4.01% |
| Interval burn | cruise | 19,577 | 22 | 13.68% | +2.99% |
| Interval burn | descent | 3,844 | 21 | 29.77% | +6.58% |

Whole aircraft were held out across sources. Interval burn measures accumulated fuel use and cannot establish instantaneous flow accuracy. [Training and validation](../../docs/training.md#direct-acars-interval-training)
