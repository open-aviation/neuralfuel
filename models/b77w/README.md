# B77W models

## Default ACARS model

`load("b77w")` selects the pooled 3 × 64 MLP. Use `tier="osint"` to select it explicitly. Supported phases within the model envelope are **climb, cruise**. Descent is experimental.

[PyTorch](nf-b77w-osint.pt) · [ONNX](nf-b77w-osint.onnx) · [Training record](nf-b77w-osint.run.json) · [Physical checks](nf-b77w-osint.check.json)

### Held-out accuracy

| Measurement | Phase | Samples | Aircraft | Mean absolute percentage error | Mean signed percentage error |
|---|---|---:|---:|---:|---:|
| Interval burn | climb | 69 | 2 | 4.58% | +1.45% |
| Interval burn | cruise | 1,528 | 2 | 5.20% | +1.05% |
| Interval burn | descent | 324 | 2 | 11.30% | +1.22% |

Whole aircraft were held out across sources. Interval burn measures accumulated fuel use and cannot establish instantaneous flow accuracy. [Training and validation](../../docs/training.md#direct-acars-interval-training)
