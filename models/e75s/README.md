# E75S models

## Default ACARS model

`load("e75s")` selects the pooled 3 × 64 MLP. Use `tier="osint"` to select it explicitly. Supported phases within the model envelope are **cruise**. Descent is experimental.

[PyTorch](nf-e75s-osint.pt) · [ONNX](nf-e75s-osint.onnx) · [Training record](nf-e75s-osint.run.json) · [Physical checks](nf-e75s-osint.check.json)

### Held-out accuracy

| Measurement | Phase | Samples | Aircraft | Mean absolute percentage error | Mean signed percentage error |
|---|---|---:|---:|---:|---:|
| Direct flow | cruise | 342 | 7 | 1.28% | +0.74% |

Whole aircraft were held out across sources. The aircraft settings use E75L geometry. [Training and validation](../../docs/training.md#direct-acars-interval-training)
