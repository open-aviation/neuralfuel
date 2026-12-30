# A332 models

## Default ACARS model

`load("a332")` selects the pooled 3 × 64 MLP. Use `tier="osint"` to select it explicitly. Supported phases within the model envelope are **climb, cruise**. Descent is experimental.

[PyTorch](nf-a332-osint.pt) · [ONNX](nf-a332-osint.onnx) · [Training record](nf-a332-osint.run.json) · [Physical checks](nf-a332-osint.check.json)

### Held-out accuracy

| Measurement | Phase | Samples | Aircraft | Mean absolute percentage error | Mean signed percentage error |
|---|---|---:|---:|---:|---:|
| Interval burn | climb | 418 | 2 | 24.88% | +11.96% |
| Interval burn | cruise | 732 | 3 | 21.61% | +7.35% |
| Interval burn | descent | 473 | 3 | 42.96% | +9.22% |

Whole aircraft were held out across sources. Interval burn measures accumulated fuel use and cannot establish instantaneous flow accuracy. [Training and validation](../../docs/training.md#direct-acars-interval-training)

## Acropole distilled

Experimental NeuralFuel model for the **Trent 772** reference engine. Acropole’s QAR training fleet included the A332. This three-layer network learned from Acropole predictions on synthetic, still-air climb, near-level and descent states. It estimates total aircraft fuel flow in kg/h through the NeuralFuel `fuel_flow` function.

### Load the model

```python
from neuralfuel.model import load

model = load("a332", tier="acropole")
```

[PyTorch weights](nf-a332-acropole.pt) · [ONNX export](nf-a332-acropole.onnx) · [Training and test report](nf-a332-acropole.json)

### Agreement with Acropole

The table gives the sum of absolute fuel-flow differences divided by the sum of Acropole fuel flow (WAPE) on held-out synthetic states. Near-level states have pressure-altitude rates within ±180 ft/min.

| Phase | Test states | WAPE |
|---|---:|---:|
| All phases | 16,384 | 6.13% |
| Climb | 5,349 | 6.09% |
| Near-level | 5,679 | 5.71% |
| Descent | 5,356 | 7.45% |

Accuracy against measured A332 fuel flow has yet to be established.

### Training envelope and physical checks

The sampler covered pressure altitudes from 10,000 to 41,500 ft and masses of approximately 136.4 to 230.0 tonnes. It limited speed to Mach 0.86 and 330 kt calibrated airspeed. Temperature ranged from ISA −12 to ISA +18 K. These bounds describe the synthetic flight states used for distillation.

The model passed the Mach curvature, mass, climb-rate and acceleration checks. The maximum operating Mach constraint applies from 30,000 ft to the ceiling. The high-Mach drag-rise check passed at all 5,677 sampled test states. [Physical constraints and training method](../../docs/acropole.md#which-physical-constraints-do-the-students-obey)
