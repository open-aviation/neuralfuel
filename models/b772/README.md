# B772 models

## Default ACARS model

`load("b772")` selects the pooled 3 × 64 MLP. Use `tier="osint"` to select it explicitly. Supported phases within the model envelope are **climb, cruise**. Descent is experimental.

[PyTorch](nf-b772-osint.pt) · [ONNX](nf-b772-osint.onnx) · [Training record](nf-b772-osint.run.json) · [Physical checks](nf-b772-osint.check.json)

### Held-out accuracy

| Measurement | Phase | Samples | Aircraft | Mean absolute percentage error | Mean signed percentage error |
|---|---|---:|---:|---:|---:|
| Direct flow | cruise | 10 | 1 | 1.21% | -0.41% |
| Interval burn | climb | 428 | 2 | 5.52% | +0.37% |
| Interval burn | cruise | 1,800 | 2 | 7.15% | +3.21% |
| Interval burn | descent | 495 | 2 | 14.48% | +1.47% |

Whole aircraft were held out across sources. Interval burn measures accumulated fuel use and cannot establish instantaneous flow accuracy. [Training and validation](../../docs/training.md#direct-acars-interval-training)
