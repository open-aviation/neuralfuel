# Bombardier CRJ700 (CRJ7) · Acropole distilled

Experimental NeuralFuel model for the **CF34-8C5B1** reference engine. Acropole’s QAR training fleet included the CRJ7. This three-layer network learned from Acropole predictions on synthetic, still-air climb, near-level and descent states. It estimates total aircraft fuel flow in kg/h through the NeuralFuel `fuel_flow` function.

## Load the model

```python
from neuralfuel.model import load

model = load("crj7", tier="acropole")
```

[PyTorch weights](nf-crj7-acropole.pt) · [ONNX export](nf-crj7-acropole.onnx) · [Training and test report](nf-crj7-acropole.json)

## Agreement with Acropole

The table gives the sum of absolute fuel-flow differences divided by the sum of Acropole fuel flow (WAPE) on held-out synthetic states. Near-level states have pressure-altitude rates within ±180 ft/min.

| Phase | Test states | WAPE |
|---|---:|---:|
| All phases | 16,384 | 4.79% |
| Climb | 5,315 | 5.01% |
| Near-level | 5,707 | 3.76% |
| Descent | 5,362 | 6.31% |

Accuracy against measured CRJ7 fuel flow has yet to be established.

## Training envelope and physical checks

The sampler covered pressure altitudes from 10,000 to 41,000 ft and masses of approximately 21.5 to 34.0 tonnes. It limited speed to Mach 0.78 and 335 kt calibrated airspeed. Temperature ranged from ISA −12 to ISA +18 K. These bounds describe the synthetic flight states used for distillation.

The model passed the Mach curvature, mass, climb-rate and acceleration checks. The maximum operating Mach constraint applies from 30,000 ft to the ceiling. The high-Mach drag-rise check passed at all 3,700 sampled test states. [Physical constraints and training method](../../docs/acropole.md#which-physical-constraints-do-the-students-obey)
