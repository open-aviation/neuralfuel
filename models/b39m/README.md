# B39M models

## Default ACARS model

`load("b39m")` selects the pooled 3 × 64 MLP. Use `tier="osint"` to select it explicitly. Supported phases within the model envelope are **cruise**. Descent is experimental.

[PyTorch](nf-b39m-osint.pt) · [ONNX](nf-b39m-osint.onnx) · [Training record](nf-b39m-osint.run.json) · [Physical checks](nf-b39m-osint.check.json)

### Held-out accuracy

| Measurement | Phase | Samples | Aircraft | Mean absolute percentage error | Mean signed percentage error |
|---|---|---:|---:|---:|---:|
| Direct flow | cruise | 10,284 | 70 | 1.60% | +0.15% |

Whole aircraft were held out across sources. [Training and validation](../../docs/training.md#direct-acars-interval-training)
