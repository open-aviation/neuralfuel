# ATR 72-600 (AT76) · Acropole distilled

Experimental NeuralFuel model for the **PW127M-HS568F** reference engine. Acropole’s QAR training fleet included the AT76. This three-layer network learned from Acropole predictions on synthetic, still-air climb, near-level and descent states. It estimates total aircraft fuel flow in kg/h through the NeuralFuel `fuel_flow` function.

## Load the model

```python
from neuralfuel.model import load

model = load("at76", tier="acropole")
```

[PyTorch weights](nf-at76-acropole.pt) · [ONNX export](nf-at76-acropole.onnx) · [Training and test report](nf-at76-acropole.json)

## Agreement with Acropole

The table gives the sum of absolute fuel-flow differences divided by the sum of Acropole fuel flow (WAPE) on held-out synthetic states. Near-level states have pressure-altitude rates within ±180 ft/min.

| Phase | Test states | WAPE |
|---|---:|---:|
| All phases | 16,384 | 3.36% |
| Climb | 5,432 | 3.11% |
| Near-level | 5,474 | 2.84% |
| Descent | 5,478 | 4.37% |

Accuracy against measured AT76 fuel flow has yet to be established.

## Training envelope and physical checks

The sampler covered pressure altitudes from 10,000 to 25,000 ft and masses of approximately 14.2 to 22.8 tonnes. It limited speed to Mach 0.55 and 250 kt calibrated airspeed. Temperature ranged from ISA −12 to ISA +18 K. These bounds describe the synthetic flight states used for distillation.

The model passed the Mach curvature, mass, climb-rate and acceleration checks. The maximum operating Mach constraint applies from 21,250 ft to the ceiling. The high-Mach drag-rise check was inapplicable to this fit. [Physical constraints and training method](../../docs/acropole.md#which-physical-constraints-do-the-students-obey)
