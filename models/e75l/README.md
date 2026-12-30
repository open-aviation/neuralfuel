# E75L models

## Default ACARS model

`load("e75l")` selects the pooled 3 × 64 MLP. Use `tier="osint"` to select it explicitly. Supported phases within the model envelope are **cruise**. Descent is experimental.

[PyTorch](nf-e75l-osint.pt) · [ONNX](nf-e75l-osint.onnx) · [Training record](nf-e75l-osint.run.json) · [Physical checks](nf-e75l-osint.check.json)

### Held-out accuracy

| Measurement | Phase | Samples | Aircraft | Mean absolute percentage error | Mean signed percentage error |
|---|---|---:|---:|---:|---:|
| Direct flow | cruise | 9,601 | 168 | 1.75% | -0.20% |

Whole aircraft were held out across sources. [Training and validation](../../docs/training.md#direct-acars-interval-training)
