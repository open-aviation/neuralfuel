# B748 models

## Default ACARS model

`load("b748")` selects the pooled 3 × 64 MLP. Use `tier="osint"` to select it explicitly. Supported phases within the model envelope are **cruise**. Descent is experimental.

[PyTorch](nf-b748-osint.pt) · [ONNX](nf-b748-osint.onnx) · [Training record](nf-b748-osint.run.json) · [Physical checks](nf-b748-osint.check.json)

### Held-out accuracy

| Measurement | Phase | Samples | Aircraft | Mean absolute percentage error | Mean signed percentage error |
|---|---|---:|---:|---:|---:|
| Direct flow | cruise | 1,401 | 26 | 0.97% | -0.02% |

Whole aircraft were held out across sources. [Training and validation](../../docs/training.md#direct-acars-interval-training)
