# B752 models

## Default ACARS model

`load("b752")` selects the pooled 3 × 64 MLP. Use `tier="osint"` to select it explicitly. Supported phases within the model envelope are **climb, cruise**. Descent is experimental.

[PyTorch](nf-b752-osint.pt) · [ONNX](nf-b752-osint.onnx) · [Training record](nf-b752-osint.run.json) · [Physical checks](nf-b752-osint.check.json)

### Held-out accuracy

| Measurement | Phase | Samples | Aircraft | Mean absolute percentage error | Mean signed percentage error |
|---|---|---:|---:|---:|---:|
| Direct flow | climb | 887 | 15 | 2.78% | -0.49% |
| Direct flow | cruise | 570 | 18 | 2.73% | -0.14% |
| Direct flow | descent | 603 | 15 | 6.03% | +0.47% |

Whole aircraft were held out across sources. [Training and validation](../../docs/training.md#direct-acars-interval-training)
