# A339 models

## Default ACARS model

`load("a339")` selects the pooled 3 × 64 MLP. Use `tier="osint"` to select it explicitly. Supported phases within the model envelope are **cruise**. Descent is experimental.

[PyTorch](nf-a339-osint.pt) · [ONNX](nf-a339-osint.onnx) · [Training record](nf-a339-osint.run.json) · [Physical checks](nf-a339-osint.check.json)

### Held-out accuracy

| Measurement | Phase | Samples | Aircraft | Mean absolute percentage error | Mean signed percentage error |
|---|---|---:|---:|---:|---:|
| Interval burn | climb | 17 | 3 | 13.00% | -2.04% |
| Interval burn | cruise | 60 | 3 | 11.98% | +3.83% |
| Interval burn | descent | 37 | 2 | 37.38% | +9.44% |

Whole aircraft were held out across sources. Interval burn measures accumulated fuel use and cannot establish instantaneous flow accuracy. [Training and validation](../../docs/training.md#direct-acars-interval-training)
