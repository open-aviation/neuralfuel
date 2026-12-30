# B763 models

## Default ACARS model

`load("b763")` selects the pooled 3 × 64 MLP. Use `tier="osint"` to select it explicitly. Supported phases within the model envelope are **climb, cruise**. Descent is experimental.

[PyTorch](nf-b763-osint.pt) · [ONNX](nf-b763-osint.onnx) · [Training record](nf-b763-osint.run.json) · [Physical checks](nf-b763-osint.check.json)

### Held-out accuracy

| Measurement | Phase | Samples | Aircraft | Mean absolute percentage error | Mean signed percentage error |
|---|---|---:|---:|---:|---:|
| Direct flow | climb | 248 | 19 | 8.51% | +4.46% |
| Direct flow | cruise | 1,805 | 47 | 2.29% | -1.16% |
| Direct flow | descent | 51 | 14 | 19.21% | -0.20% |
| Direct flow | takeoff | 116 | 40 | 3.23% | +0.69% |

Takeoff is outside the supported phases. FMC reports marked `CRS` were excluded from all splits. Whole aircraft were held out across sources. [Training and validation](../../docs/training.md#direct-acars-interval-training)
