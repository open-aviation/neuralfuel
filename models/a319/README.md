# A319 models

## Default ACARS model

`load("a319")` selects the pooled 3 × 64 MLP. Use `tier="osint"` to select it explicitly. Supported phases within the model envelope are **climb, cruise**. Descent is experimental.

[PyTorch](nf-a319-osint.pt) · [ONNX](nf-a319-osint.onnx) · [Training record](nf-a319-osint.run.json) · [Physical checks](nf-a319-osint.check.json)

### Held-out accuracy

| Measurement | Phase | Samples | Aircraft | Mean absolute percentage error | Mean signed percentage error |
|---|---|---:|---:|---:|---:|
| Direct flow | climb | 54 | 1 | 5.93% | +3.51% |
| Direct flow | cruise | 1,590 | 71 | 1.99% | -0.43% |
| Direct flow | descent | 122 | 1 | 14.96% | +9.52% |
| Interval burn | climb | 57 | 2 | 13.78% | +2.57% |
| Interval burn | cruise | 272 | 2 | 8.05% | +1.26% |
| Interval burn | descent | 62 | 2 | 19.69% | -0.10% |

Whole aircraft were held out across sources. Interval burn measures accumulated fuel use and cannot establish instantaneous flow accuracy. [Training and validation](../../docs/training.md#direct-acars-interval-training)
