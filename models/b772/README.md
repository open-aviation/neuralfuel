# B772 models

This folder holds the open-tier neuralfuel models of the Boeing 777-200, for all engines of the type. They are models of the `open` tier: the shape of the fuel flow comes from physics and the level from fuel totals in public ACARS messages; no flight-recorder data was used. They are valid in climb and cruise, not in descent. The open tier, the accuracy statement and the table of all models are explained in [`../README.md`](../README.md). How to use the models: [`docs/use.md`](../../docs/use.md).

All numbers below come from the files of each model (`.pt`, `.run.json`, `.check.json`), except the evidence and the parts of the accuracy statement, which come from the fit of the level.

`load` gives an `OpenTierWarning` once per file when it takes an open-tier model by default; `tier="open"` loads it without the warning.

## Files

| file | content | load |
|---|---|---|
| `nf-b772-open.pt` | standard size, PyTorch weights with the standardization, the temperature rule, the aircraft settings, the valid envelope, the tier `open`, the accuracy statement and the settings of the grey box | `neuralfuel.model.load("b772")` |
| `nf-b772-open.onnx` | the same network as ONNX; the settings and the accuracy statement are in the metadata | onnxruntime or `neuralfuel.inference.casadi_function("models/b772/nf-b772-open.onnx")` |
| `nf-b772-open.run.json` | run record of the distillation: settings, grey box, envelope, weights hash | JSON |
| `nf-b772-open.check.json` | result of the checks of a model of a new type (`check-model` without `--base`), written by `release-open` | JSON |
| `nf-b772-open-xs.*` | the same four files for the `xs` size | `neuralfuel.model.load("b772", size="xs")` |

```python
from neuralfuel.inference import fuel_flow
from neuralfuel.model import load

model = load("b772")  # OpenTierWarning, once per file
fuel_flow(model, mach=0.83, alt_ft=33000, mass_kg=256000, sat_k=227.8)  # kg/h, ISA +5 K
```

The state of the example is the median flown cruise state of the evidence (Mach, pressure altitude and mass) at the ISA deviation in the middle of the level-flight range of the envelope; it is inside the valid envelope.

The SHA-256 of the weights (`neuralfuel.model.state_hash`) is in `weights_sha256` of the run record:

| model | weights SHA-256 |
|---|---|
| `nf-b772-open` | `8248d7c8aadd6e08454ed373c0a03f82aa83545ec41e4366585b1227c8ac2b5f` |
| `nf-b772-open-xs` | `0fbf493932e43c324b94dd8905d956767a71e85d033e8c5a4c8b74ecbce9d578` |

## Model

| | `nf-b772-open` | `nf-b772-open-xs` |
|---|---|---|
| aircraft type | B772 | B772 |
| engine family | all engines of the type (no engine family) | all engines of the type (no engine family) |
| network | 3 hidden layers of 64 softplus units | 3 hidden layers of 32 softplus units |
| weights | 8,769 | 2,337 |
| temperature rule | fixed, exponent 0.5 | fixed, exponent 0.5 |
| training | distilled from the grey box, 19,500 update steps, seed 0, validation loss 2.57e-05 | distilled from the grey box, 19,500 update steps, seed 0, validation loss 4.23e-05 |

The grey box (see "Grey box" in [`docs/model.md`](../../docs/model.md)) uses the drag model of aerox 0.7 (the drag of this type is the same in aerox 0.7.1) and the engine constants of the PW4084 from the ICAO engine databank table of aerox (2 engines). Its fitted level is +1.9 % on these constants (`teacher.level` 0.0191 in the model file).

Aircraft settings: MMO 0.87, VMO 330 kt, mass 138,000 to 297,556 kg, altitude 10,000 to 43,100 ft, wing area 427.0 m². These are the aerox values of the type. The training used the physical constraints P1 to P3, P6 and P7; the drag-rise term P7 uses the drag model of aerox 0.7.

## Evidence

The level comes from the fuel totals of flights with known mass: 613 flights of 15 aircraft. The level from the 6,623 flights with assumed mass differs by +0.3 points.

## Accuracy statement

The same for both sizes. The systematic uncertainty is the uncertainty of the fuel-flow level: a bias of the same percentage at every state, which does not average out over many flights. The cruise fuel error is the error of the cruise fuel flow at one state. The meaning of the values is explained in [`../README.md`](../README.md).

| key | value |
|---|---|
| `cruise_fuel_error_pct` | 3.0 |
| `systematic_uncertainty_pct` | 4.3 |
| `valid_phases` | climb, cruise |

The parts of the systematic uncertainty (%, combined as the root of the sum of squares):

| part | % |
|---|---|
| statistical error of the fit | 0.8 |
| mass of the flights | 0.0 |
| temperature | 1.2 |
| fuel totals | 1.2 |
| engine mix | 1.9 |
| fleet (operator groups) | 3.4 |
| half the difference of the two kinds of evidence | 0.0 |
| total | 4.3 |

The cruise fuel error is 3.0 %: the base value of 2.5 % for a level from flights with known mass, plus 0.5 points because most messages have no temperature.

## Checks

Result of `uv run neuralfuel check-model models/b772/<file>.pt` (the checks of a model of a new type, see "Quality check of a model of a new type" in [`docs/federated.md`](../../docs/federated.md)). The deviation from the grey box is 100 |ln F - ln F_grey box| at 200,000 powered states over the type envelope.

| check | `nf-b772-open` | `nf-b772-open-xs` |
|---|---|---|
| deviation from the grey box, mean (%) | 0.22 | 0.18 |
| deviation from the grey box, 99 % quantile (%) | 0.95 | 0.80 |
| largest violation rate of P1 to P3, P6, P7 (%) | 0.01 | 0.23 |
| change of the cruise fuel level against the grey box (%) | 0.01 | 0.00 |
| mean change of the Mach sensitivity against the grey box | 0.052 | 0.035 |
| `check-model` | passed | passed |

## Valid envelope

The envelope is the same for both sizes. It is the envelope of the assumed operation of the settings file, not of measured flight data (1 % to 99 % quantiles of the states of climb and cruise). It has no descent states.

| variable | climb | level (cruise) |
|---|---|---|
| Mach | 0.543 to 0.836 | 0.810 to 0.850 |
| pressure altitude (ft) | 10,244 to 32,806 | 30,074 to 36,927 |
| mass (kg) | 206,310 to 285,820 | 206,363 to 285,867 |
| ISA deviation (K) | -2.2 to 11.5 | -2.2 to 11.5 |

Cruise maxima: W/delta 1,334.4 t, lift coefficient 0.654.

## Limits

- The engine is not known: the model is for all engines of the type.
- The best-range Mach of the grey box is 0.825; the flown Mach is 0.830.
- Not valid in descent. The grey box has the ICAO idle fuel flow as its floor, which is too low in flight.
- The shape of the fuel flow (the change with Mach, altitude, mass and energy rate) comes from the grey box: the aerox drag model and one engine law. No flight-recorder data was used. The fuel totals fix only the level.
- Clean configuration only. The models are not valid outside the stored envelope. Check states with `predict(model, x, outside=True)` or `neuralfuel.support.in_envelope`.
