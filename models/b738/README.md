# B738 models

## Default ACARS model

`load("b738")` selects the pooled 3 × 64 MLP. Use `tier="osint"` to select it explicitly. Supported phases within the model envelope are **climb, cruise**. Descent is experimental.

[PyTorch](nf-b738-osint.pt) · [ONNX](nf-b738-osint.onnx) · [Training record](nf-b738-osint.run.json) · [Physical checks](nf-b738-osint.check.json)

### Held-out accuracy

| Measurement | Phase | Samples | Aircraft | Mean absolute percentage error | Mean signed percentage error |
|---|---|---:|---:|---:|---:|
| Direct flow | climb | 9 | 6 | 3.51% | -1.56% |
| Direct flow | cruise | 8,695 | 109 | 1.86% | +0.58% |
| Direct flow | descent | 1 | 1 | 12.47% | +12.47% |
| Direct flow | takeoff | 1 | 1 | 20.63% | +20.63% |
| Interval burn | climb | 1,201 | 5 | 7.35% | -0.27% |
| Interval burn | cruise | 1,094 | 7 | 9.57% | -1.54% |
| Interval burn | descent | 2,772 | 5 | 11.77% | +1.29% |

Takeoff is outside the supported phases. FMC reports marked `CRS` were excluded from all splits. Whole aircraft were held out across sources. Interval burn measures accumulated fuel use and cannot establish instantaneous flow accuracy. [Training and validation](../../docs/training.md#direct-acars-interval-training)

## Acropole distilled

Experimental NeuralFuel model for the **CFM56-7B26E** reference engine. Acropole’s QAR training fleet included the B738. This three-layer network learned from Acropole predictions on synthetic, still-air climb, near-level and descent states. It estimates total aircraft fuel flow in kg/h through the NeuralFuel `fuel_flow` function.

### Load the model

```python
from neuralfuel.model import load

model = load("b738", tier="acropole")
```

[PyTorch weights](nf-b738-acropole.pt) · [ONNX export](nf-b738-acropole.onnx) · [Training and test report](nf-b738-acropole.json)

### Agreement with Acropole

The table gives the sum of absolute fuel-flow differences divided by the sum of Acropole fuel flow (WAPE) on held-out synthetic states. Near-level states have pressure-altitude rates within ±180 ft/min.

| Phase | Test states | WAPE |
|---|---:|---:|
| All phases | 16,384 | 5.54% |
| Climb | 5,355 | 5.66% |
| Near-level | 5,677 | 4.06% |
| Descent | 5,352 | 8.51% |

Accuracy against measured B738 fuel flow has yet to be established.

### Training envelope and physical checks

The sampler covered pressure altitudes from 10,000 to 41,000 ft and masses of approximately 45.2 to 79.0 tonnes. It limited speed to Mach 0.82 and 340 kt calibrated airspeed. Temperature ranged from ISA −12 to ISA +18 K. These bounds describe the synthetic flight states used for distillation.

The model passed the Mach curvature, mass, climb-rate and acceleration checks. The maximum operating Mach constraint applies from 30,000 ft to the ceiling. The high-Mach drag-rise check passed at all 5,321 sampled test states. [Physical constraints and training method](../../docs/acropole.md#which-physical-constraints-do-the-students-obey)
