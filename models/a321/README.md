# A321 models

This folder holds the open-tier neuralfuel models of the Airbus A321, for all engines of the type. They are models of the `open` tier: the shape of the fuel flow comes from physics and the level from fuel totals in public ACARS messages; no flight-recorder data was used. They are valid in climb and cruise, not in descent. The open tier, the accuracy statement and the table of all models are explained in [`../README.md`](../README.md). How to use the models: [`docs/use.md`](../../docs/use.md).

All numbers below come from the files of each model (`.pt`, `.run.json`, `.check.json`), except the evidence and the parts of the accuracy statement, which come from the fit of the level.

`load` gives an `OpenTierWarning` once per file when it takes an open-tier model by default; `tier="open"` loads it without the warning.

## Files

| file | content | load |
|---|---|---|
| `nf-a321-open.pt` | standard size, PyTorch weights with the standardization, the temperature rule, the aircraft settings, the valid envelope, the tier `open`, the accuracy statement and the settings of the grey box | `neuralfuel.model.load("a321")` |
| `nf-a321-open.onnx` | the same network as ONNX; the settings and the accuracy statement are in the metadata | onnxruntime or `neuralfuel.inference.casadi_function("models/a321/nf-a321-open.onnx")` |
| `nf-a321-open.run.json` | run record of the distillation: settings, grey box, envelope, weights hash | JSON |
| `nf-a321-open.check.json` | result of the checks of a model of a new type (`check-model` without `--base`), written by `release-open` | JSON |
| `nf-a321-open-xs.*` | the same four files for the `xs` size | `neuralfuel.model.load("a321", size="xs")` |

```python
from neuralfuel.inference import fuel_flow
from neuralfuel.model import load

model = load("a321")  # OpenTierWarning, once per file
fuel_flow(model, mach=0.778, alt_ft=35000, mass_kg=74000, sat_k=220.8)  # kg/h, ISA +2 K
```

The state of the example is the median flown cruise state of the evidence (Mach, pressure altitude and mass) at the ISA deviation in the middle of the level-flight range of the envelope; it is inside the valid envelope.

The SHA-256 of the weights (`neuralfuel.model.state_hash`) is in `weights_sha256` of the run record:

| model | weights SHA-256 |
|---|---|
| `nf-a321-open` | `477b0a2889c37c4241eece2c29cd12eb0989982d7bcd88f4a18c9c8aa28a6c9e` |
| `nf-a321-open-xs` | `b0e576f36dc1c80184f32edb4baf08c95deb613a68bc77f01f919b6b18297088` |

## Model

| | `nf-a321-open` | `nf-a321-open-xs` |
|---|---|---|
| aircraft type | A321 | A321 |
| engine family | all engines of the type (no engine family) | all engines of the type (no engine family) |
| network | 3 hidden layers of 64 softplus units | 3 hidden layers of 32 softplus units |
| weights | 8,769 | 2,337 |
| temperature rule | fixed, exponent 0.5 | fixed, exponent 0.5 |
| training | distilled from the grey box, 19,500 update steps, seed 0, validation loss 1.83e-05 | distilled from the grey box, 19,500 update steps, seed 0, validation loss 3.2e-05 |

The grey box (see "Grey box" in [`docs/model.md`](../../docs/model.md)) uses the drag model of aerox 0.5 (the drag of this type is the same in aerox 0.7.1) and the engine constants of the CFM56-5B3/3 from the ICAO engine databank table of aerox (2 engines). Its fitted level is +11.4 % on these constants (`teacher.level` 0.1077 in the model file).

Aircraft settings: MMO 0.82, VMO 350 kt, mass 48,500 to 93,500 kg, altitude 10,000 to 39,800 ft, wing area 122.0 m². These are the aerox values of the type. The training used the physical constraints P1 to P3, P6 and P7; the drag-rise term P7 uses the drag model of aerox 0.5.

## Evidence

The level comes from the fuel totals of flights with assumed mass: 2,035 flights of 30 aircraft. No flights with known mass are in the evidence. The mass of the flights with assumed mass comes from a fleet fallback value.

## Accuracy statement

The same for both sizes. The systematic uncertainty is the uncertainty of the fuel-flow level: a bias of the same percentage at every state, which does not average out over many flights. The cruise fuel error is the error of the cruise fuel flow at one state. The meaning of the values is explained in [`../README.md`](../README.md).

| key | value |
|---|---|
| `cruise_fuel_error_pct` | 5.5 |
| `systematic_uncertainty_pct` | 5.3 |
| `valid_phases` | climb, cruise |

The parts of the systematic uncertainty (%, combined as the root of the sum of squares):

| part | % |
|---|---|
| statistical error of the fit | 2.4 |
| mass of the flights | 2.3 |
| temperature | 0.3 |
| fuel totals | 1.2 |
| engine mix | 3.6 |
| fleet (operator groups) | 1.5 |
| half the difference of the two kinds of evidence | 0.0 |
| total | 5.3 |

The cruise fuel error is 5.5 %: the base value of 3.0 % for a level from flights with assumed mass, plus 0.5 points because most messages have no temperature, plus 1 point because the residuals of the fit change with Mach, plus 1 point because the held-out aircraft show a median bias of +8.3 %.

## Checks

Result of `uv run neuralfuel check-model models/a321/<file>.pt` (the checks of a model of a new type, see "Quality check of a model of a new type" in [`docs/federated.md`](../../docs/federated.md)). The deviation from the grey box is 100 |ln F - ln F_grey box| at 200,000 powered states over the type envelope.

| check | `nf-a321-open` | `nf-a321-open-xs` |
|---|---|---|
| deviation from the grey box, mean (%) | 0.15 | 0.21 |
| deviation from the grey box, 99 % quantile (%) | 0.73 | 0.89 |
| largest violation rate of P1 to P3, P6, P7 (%) | 0.01 | 0.11 |
| change of the cruise fuel level against the grey box (%) | 0.05 | 0.03 |
| mean change of the Mach sensitivity against the grey box | 0.002 | 0.020 |
| `check-model` | passed | passed |

## Valid envelope

The envelope is the same for both sizes. It is the envelope of the assumed operation of the settings file, not of measured flight data (1 % to 99 % quantiles of the states of climb and cruise). It has no descent states.

| variable | climb | level (cruise) |
|---|---|---|
| Mach | 0.544 to 0.820 | 0.749 to 0.799 |
| pressure altitude (ft) | 10,265 to 34,789 | 32,063 to 37,929 |
| mass (kg) | 67,808 to 88,273 | 67,814 to 88,267 |
| ISA deviation (K) | -6.0 to 10.8 | -6.0 to 10.8 |

Cruise maxima: W/delta 432.2 t, lift coefficient 0.796.

## Limits

- The mass of the flights comes from a fleet fallback value, not from a reference of the type: the level is less certain than for most other types.
- The model is for all engines of the type. The engine mix gives 3.6 % of the systematic uncertainty, the largest engine term of all open-tier models.
- The statistical error of the level (2.4 %) is the largest of all open-tier models.
- The cruise fuel error of 5.5 % is among the highest of the open-tier models: most messages have no temperature, the residuals of the fit change with Mach, and the held-out aircraft show a median bias of +8.3 %.
- Not valid in descent. The grey box has the ICAO idle fuel flow as its floor, which is too low in flight.
- The shape of the fuel flow (the change with Mach, altitude, mass and energy rate) comes from the grey box: the aerox drag model and one engine law. No flight-recorder data was used. The fuel totals fix only the level.
- Clean configuration only. The models are not valid outside the stored envelope. Check states with `predict(model, x, outside=True)` or `neuralfuel.support.in_envelope`.
