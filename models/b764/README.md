# B764 models

## Default ACARS model

`load("b764")` selects the pooled 3 × 64 MLP. Use `tier="osint"` to select it explicitly. Supported phases within the model envelope are **cruise**. Descent is experimental.

[PyTorch](nf-b764-osint.pt) · [ONNX](nf-b764-osint.onnx) · [Training record](nf-b764-osint.run.json) · [Physical checks](nf-b764-osint.check.json)

### Held-out accuracy

| Measurement | Phase | Samples | Aircraft | Mean absolute percentage error | Mean signed percentage error |
|---|---|---:|---:|---:|---:|
| Direct flow | climb | 4 | 3 | 7.95% | +7.71% |
| Direct flow | cruise | 28 | 3 | 2.21% | +0.32% |
| Direct flow | descent | 6 | 1 | 57.75% | -57.75% |

FMC reports marked `CRS` were excluded from all splits. Whole aircraft were held out across sources. [Training and validation](../../docs/training.md#direct-acars-interval-training)
