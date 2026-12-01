# Bombardier CRJ1000 (CRJX) · Acropole distilled

Experimental NeuralFuel model for the **CF34-8C5A1** reference engine. Acropole’s QAR training fleet included the CRJX. This three-layer network learned from Acropole predictions on synthetic, still-air climb, near-level and descent states. It estimates total aircraft fuel flow in kg/h through the NeuralFuel `fuel_flow` function.

## Load the model

```python
from neuralfuel.model import load

model = load("crjx", tier="acropole")
```

[PyTorch weights](nf-crjx-acropole.pt) · [ONNX export](nf-crjx-acropole.onnx) · [Training and test report](nf-crjx-acropole.json)

## Agreement with Acropole

The table gives the sum of absolute fuel-flow differences divided by the sum of Acropole fuel flow (WAPE) on held-out synthetic states. Near-level states have pressure-altitude rates within ±180 ft/min.

| Phase | Test states | WAPE |
|---|---:|---:|
| All phases | 16,384 | 4.24% |
| Climb | 5,304 | 4.65% |
| Near-level | 5,731 | 3.02% |
| Descent | 5,349 | 5.65% |

Accuracy against measured CRJX fuel flow has yet to be established.

## Training envelope and physical checks

The sampler covered pressure altitudes from 10,000 to 41,000 ft and masses of approximately 25.0 to 41.6 tonnes. It limited speed to Mach 0.78 and 310 kt calibrated airspeed (assumed for sampling). Temperature ranged from ISA −12 to ISA +18 K. These bounds describe the synthetic flight states used for distillation.

The model passed the Mach curvature, mass, climb-rate and acceleration checks. The maximum operating Mach constraint applies from 30,000 ft to the ceiling. The high-Mach drag-rise check was inapplicable to this fit. [Physical constraints and training method](../../docs/acropole.md#which-physical-constraints-do-the-students-obey)
