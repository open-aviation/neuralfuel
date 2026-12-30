# B788 models

## Default ACARS model

`load("b788")` selects the pooled 3 × 64 MLP. Use `tier="osint"` to select it explicitly. Supported phases within the model envelope are **cruise**. Descent is experimental.

[PyTorch](nf-b788-osint.pt) · [ONNX](nf-b788-osint.onnx) · [Training record](nf-b788-osint.run.json) · [Physical checks](nf-b788-osint.check.json)

### Held-out accuracy

| Measurement | Phase | Samples | Aircraft | Mean absolute percentage error | Mean signed percentage error |
|---|---|---:|---:|---:|---:|
| Direct flow | cruise | 1,736 | 66 | 1.63% | -0.45% |

Whole aircraft were held out across sources. [Training and validation](../../docs/training.md#direct-acars-interval-training)
