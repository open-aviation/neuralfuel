# B744 models

## Default ACARS model

`load("b744")` selects the pooled 3 × 64 MLP. Use `tier="osint"` to select it explicitly. Supported phases within the model envelope are **cruise**. Descent is experimental.

[PyTorch](nf-b744-osint.pt) · [ONNX](nf-b744-osint.onnx) · [Training record](nf-b744-osint.run.json) · [Physical checks](nf-b744-osint.check.json)

### Held-out accuracy

| Measurement | Phase | Samples | Aircraft | Mean absolute percentage error | Mean signed percentage error |
|---|---|---:|---:|---:|---:|
| Direct flow | cruise | 94 | 6 | 2.51% | +0.40% |
| Interval burn | climb | 14 | 1 | 4.56% | -2.85% |
| Interval burn | cruise | 378 | 3 | 9.42% | +3.55% |
| Interval burn | descent | 97 | 1 | 12.24% | +0.74% |

Whole aircraft were held out across sources. Interval burn measures accumulated fuel use and cannot establish instantaneous flow accuracy. [Training and validation](../../docs/training.md#direct-acars-interval-training)
