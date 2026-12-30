# A321 models

## Default ACARS model

`load("a321")` selects the pooled 3 × 64 MLP. Use `tier="osint"` to select it explicitly. Supported phases within the model envelope are **climb, cruise**. Descent is experimental.

[PyTorch](nf-a321-osint.pt) · [ONNX](nf-a321-osint.onnx) · [Training record](nf-a321-osint.run.json) · [Physical checks](nf-a321-osint.check.json)

### Held-out accuracy

| Measurement | Phase | Samples | Aircraft | Mean absolute percentage error | Mean signed percentage error |
|---|---|---:|---:|---:|---:|
| Direct flow | climb | 295 | 12 | 1.49% | -0.35% |
| Direct flow | cruise | 3,703 | 52 | 2.85% | -0.35% |
| Direct flow | descent | 81 | 11 | 14.79% | +4.67% |
| Interval burn | climb | 148 | 4 | 7.24% | +4.22% |
| Interval burn | cruise | 729 | 4 | 7.05% | -0.49% |
| Interval burn | descent | 182 | 4 | 9.20% | -2.93% |

Whole aircraft were held out across sources. Interval burn measures accumulated fuel use and cannot establish instantaneous flow accuracy. [Training and validation](../../docs/training.md#direct-acars-interval-training)
