# B738 fuel-flow models

Each ACARS model uses measured fuel burn to learn how much fuel an aircraft needs to maintain steady flight and how much extra it needs to climb or accelerate. Clean climb and cruise are supported within the model’s coverage. Descent is experimental. Below −300 ft/min the model returns a fuel-flow estimate with the coverage label `outside`. [Training method](../../docs/training.md#direct-acars-interval-training)

Training, validation and test sets contain different aircraft. Counts in parentheses are aircraft per phase. Load-sheet share is the fraction of training intervals with a reported zero-fuel weight. The error tables give mean absolute percentage error (MAPE) against measured burn, weighting either each test interval or each test aircraft equally.

## CFM56-7B

Load this model with `load("b738", tier="osint", engine="cfm56_7b")`.

| Phase | Train intervals (aircraft) | Validation intervals (aircraft) | Test intervals (aircraft) | Load-sheet share |
|---|---:|---:|---:|---:|
| Climb | 5,720 (25) | 1,228 (5) | 1,201 (5) | 2.5% |
| Cruise | 4,906 (29) | 1,050 (7) | 1,094 (7) | 1.2% |
| Descent | 12,537 (30) | 2,873 (5) | 2,772 (5) | 2.0% |

| Phase | Interval-weighted MAPE | Aircraft-weighted MAPE |
|---|---:|---:|
| Climb | 8.5% | 8.6% |
| Cruise | 8.9% | 14.8% |
| Descent (experimental) | 16.3% | 16.2% |

[PyTorch](nf-b738-cfm56_7b-osint.pt) · [ONNX](nf-b738-cfm56_7b-osint.onnx) · [Training record](nf-b738-cfm56_7b-osint.run.json) · [Model checks](nf-b738-cfm56_7b-osint.check.json)

## Interpreting coverage

The run record reports the central 98% of training interval midpoints for each input and phase. Temperature can be reconstructed from ISA when a report lacks it. Cruise inputs use zero vertical speed and acceleration. Climb and descent use endpoint differences, which can hide changes in thrust or level segments between reports. Held-out burn is integrated along the observed path where available and from the report endpoints otherwise.

The check record includes the observed shape-constraint violations and the ONNX comparison. The model metadata leaves pointwise cruise error and systematic uncertainty unquantified. [Coverage and inference](../../docs/use.md#coverage)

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
