# B739 models

## Default ACARS model

`load("b739")` selects the pooled 3 × 64 MLP. Use `tier="osint"` to select it explicitly. Supported phases within the model envelope are **climb, cruise**. Descent is experimental.

[PyTorch](nf-b739-osint.pt) · [ONNX](nf-b739-osint.onnx) · [Training record](nf-b739-osint.run.json) · [Physical checks](nf-b739-osint.check.json)

### Held-out accuracy

| Measurement | Phase | Samples | Aircraft | Mean absolute percentage error | Mean signed percentage error |
|---|---|---:|---:|---:|---:|
| Direct flow | climb | 15 | 8 | 3.41% | -1.24% |
| Direct flow | cruise | 10,969 | 80 | 1.64% | +0.22% |
| Direct flow | descent | 5 | 4 | 40.48% | +20.10% |
| Interval burn | climb | 215 | 1 | 8.37% | +1.56% |
| Interval burn | cruise | 341 | 1 | 8.97% | +1.11% |
| Interval burn | descent | 527 | 1 | 12.20% | +5.03% |

FMC reports marked `CRS` were excluded from all splits. Whole aircraft were held out across sources. Interval burn measures accumulated fuel use and cannot establish instantaneous flow accuracy. [Training and validation](../../docs/training.md#direct-acars-interval-training)
