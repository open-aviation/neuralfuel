# E195 models

## Default ACARS model

`load("e195")` selects the pooled 3 × 64 MLP. Use `tier="osint"` to select it explicitly. Supported phases within the model envelope are **cruise**. Descent is experimental.

[PyTorch](nf-e195-osint.pt) · [ONNX](nf-e195-osint.onnx) · [Training record](nf-e195-osint.run.json) · [Physical checks](nf-e195-osint.check.json)

### Held-out accuracy

| Measurement | Phase | Samples | Aircraft | Mean absolute percentage error | Mean signed percentage error |
|---|---|---:|---:|---:|---:|
| Direct flow | cruise | 689 | 20 | 1.59% | +0.63% |

Whole aircraft were held out across sources. [Training and validation](../../docs/training.md#direct-acars-interval-training)
