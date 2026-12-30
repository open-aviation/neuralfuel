# B37M models

## Default ACARS model

`load("b37m")` selects the pooled 3 × 64 MLP. Use `tier="osint"` to select it explicitly. Supported phases within the model envelope are **cruise**. Descent is experimental.

[PyTorch](nf-b37m-osint.pt) · [ONNX](nf-b37m-osint.onnx) · [Training record](nf-b37m-osint.run.json) · [Physical checks](nf-b37m-osint.check.json)

### Held-out accuracy

| Measurement | Phase | Samples | Aircraft | Mean absolute percentage error | Mean signed percentage error |
|---|---|---:|---:|---:|---:|
| Direct flow | cruise | 44 | 1 | 1.15% | -0.11% |

Groups separated by gaps over 24 hours within each aircraft were held out. An aircraft may recur across splits. [Training and validation](../../docs/training.md#direct-acars-interval-training)
