# E190 models

## Default ACARS model

`load("e190")` selects the pooled 3 × 64 MLP. Use `tier="osint"` to select it explicitly. Supported phases within the model envelope are **cruise**. Descent is experimental.

[PyTorch](nf-e190-osint.pt) · [ONNX](nf-e190-osint.onnx) · [Training record](nf-e190-osint.run.json) · [Physical checks](nf-e190-osint.check.json)

### Held-out accuracy

| Measurement | Phase | Samples | Aircraft | Mean absolute percentage error | Mean signed percentage error |
|---|---|---:|---:|---:|---:|
| Direct flow | cruise | 2,168 | 42 | 1.45% | -0.51% |

Whole aircraft were held out across sources. [Training and validation](../../docs/training.md#direct-acars-interval-training)

## Acropole distilled

Experimental NeuralFuel model for the **CF34-10E5** reference engine. Acropole’s QAR training fleet included the E190. This three-layer network learned from Acropole predictions on synthetic, still-air climb, near-level and descent states. It estimates total aircraft fuel flow in kg/h through the NeuralFuel `fuel_flow` function.

### Load the model

```python
from neuralfuel.model import load

model = load("e190", tier="acropole")
```

[PyTorch weights](nf-e190-acropole.pt) · [ONNX export](nf-e190-acropole.onnx) · [Training and test report](nf-e190-acropole.json)

### Agreement with Acropole

The table gives the sum of absolute fuel-flow differences divided by the sum of Acropole fuel flow (WAPE) on held-out synthetic states. Near-level states have pressure-altitude rates within ±180 ft/min.

| Phase | Test states | WAPE |
|---|---:|---:|
| All phases | 16,384 | 4.44% |
| Climb | 5,305 | 4.58% |
| Near-level | 5,733 | 3.64% |
| Descent | 5,346 | 5.69% |

Accuracy against measured E190 fuel flow has yet to be established.

### Training envelope and physical checks

The sampler covered pressure altitudes from 10,000 to 41,000 ft and masses of approximately 29.7 to 47.8 tonnes. It limited speed to Mach 0.82 and 320 kt calibrated airspeed. Temperature ranged from ISA −12 to ISA +18 K. These bounds describe the synthetic flight states used for distillation.

The model passed the Mach curvature, mass, climb-rate and acceleration checks. The maximum operating Mach constraint applies from 30,000 ft to the ceiling. The high-Mach drag-rise check passed at all 4,209 sampled test states. [Physical constraints and training method](../../docs/acropole.md#which-physical-constraints-do-the-students-obey)
