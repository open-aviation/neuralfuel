# B763 models

## Default ACARS model

`load("b763")` selects the pooled 3 × 64 MLP. Use `tier="osint"` to select it explicitly. Supported phases within the model envelope are **climb, cruise**. Descent is experimental.

[PyTorch](nf-b763-osint.pt) · [ONNX](nf-b763-osint.onnx) · [Training record](nf-b763-osint.run.json) · [Physical checks](nf-b763-osint.check.json)

### Held-out accuracy

| Measurement | Phase | Samples | Aircraft | Mean absolute percentage error | Mean signed percentage error |
|---|---|---:|---:|---:|---:|
| Direct flow | climb | 248 | 19 | 8.50% | +4.81% |
| Direct flow | cruise | 2,150 | 55 | 3.58% | -0.17% |
| Direct flow | descent | 51 | 14 | 21.30% | +1.99% |
| Direct flow | takeoff | 116 | 40 | 3.02% | +1.12% |

Takeoff is outside the supported phases. Whole aircraft were held out across sources. [Training and validation](../../docs/training.md#direct-acars-interval-training)
