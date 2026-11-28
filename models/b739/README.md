# B739 CFM56-7B models

This folder holds the open-tier neuralfuel models of the Boeing 737-900 with CFM56-7B engines. They are models of the `open` tier: the shape of the fuel flow comes from physics and the level from fuel totals in public ACARS messages; no flight-recorder data was used. They are valid in climb and cruise, not in descent. The open tier, the accuracy statement and the table of all models are explained in [`../README.md`](../README.md). How to use the models: [`docs/use.md`](../../docs/use.md).

All numbers below come from the files of each model (`.pt`, `.run.json`, `.check.json`), except the evidence and the parts of the accuracy statement, which come from the fit of the level.

`load` gives an `OpenTierWarning` once per file when it takes an open-tier model by default; `tier="open"` loads it without the warning.

## Files

| file | content | load |
|---|---|---|
| `nf-b739-cfm56_7b-open.pt` | standard size, PyTorch weights with the standardization, the temperature rule, the aircraft settings, the valid envelope, the tier `open`, the accuracy statement and the settings of the grey box | `neuralfuel.model.load("b739")` |
| `nf-b739-cfm56_7b-open.onnx` | the same network as ONNX; the settings and the accuracy statement are in the metadata | onnxruntime or `neuralfuel.inference.casadi_function("models/b739/nf-b739-cfm56_7b-open.onnx")` |
| `nf-b739-cfm56_7b-open.run.json` | run record of the distillation: settings, grey box, envelope, weights hash | JSON |
| `nf-b739-cfm56_7b-open.check.json` | result of the checks of a model of a new type (`check-model` without `--base`), written by `release-open` | JSON |
| `nf-b739-cfm56_7b-open-xs.*` | the same four files for the `xs` size | `neuralfuel.model.load("b739", size="xs")` |

```python
from neuralfuel.inference import fuel_flow
from neuralfuel.model import load

model = load("b739")  # OpenTierWarning, once per file
fuel_flow(model, mach=0.79, alt_ft=37000, mass_kg=65000, sat_k=221.7)  # kg/h, ISA +5 K
```

The state of the example is the median flown cruise state of the evidence (Mach, pressure altitude and mass) at the ISA deviation in the middle of the level-flight range of the envelope; it is inside the valid envelope.

The SHA-256 of the weights (`neuralfuel.model.state_hash`) is in `weights_sha256` of the run record:

| model | weights SHA-256 |
|---|---|
| `nf-b739-cfm56_7b-open` | `268590de6ebd3a5196beb12b48e00318457713cd52fee9201074eb8350cc37fc` |
| `nf-b739-cfm56_7b-open-xs` | `9df6570fb2fa0d614aa65eb6e6f7ff9322bc2ec67fc322c92d9f48af3b9ac67c` |

## Model

| | `nf-b739-cfm56_7b-open` | `nf-b739-cfm56_7b-open-xs` |
|---|---|---|
| aircraft type | B739 | B739 |
| engine family | CFM56-7B | CFM56-7B |
| network | 3 hidden layers of 64 softplus units | 3 hidden layers of 32 softplus units |
| weights | 8,769 | 2,337 |
| temperature rule | fixed, exponent 0.5 | fixed, exponent 0.5 |
| training | distilled from the grey box, 19,500 update steps, seed 0, validation loss 1.45e-05 | distilled from the grey box, 19,500 update steps, seed 0, validation loss 2.95e-05 |

The grey box (see "Grey box" in [`docs/model.md`](../../docs/model.md)) uses the drag model of aerox 0.7 (the drag of this type is the same in aerox 0.7.1) and the engine constants of the CFM56-7B26 from the ICAO engine databank table of aerox (2 engines). Its fitted level is +22.0 % on these constants (`teacher.level` 0.1985 in the model file).

Aircraft settings: MMO 0.82, VMO 340 kt, mass 44,600 to 79,015 kg, altitude 10,000 to 41,000 ft, wing area 124.6 m². These are the aerox values of the type. The training used the physical constraints P1 to P3, P6 and P7; the drag-rise term P7 uses the drag model of aerox 0.7.

## Evidence

The level comes from the fuel totals of flights with assumed mass: 1,215 flights of 5 aircraft. The level from the 20 flights with known mass differs by +2.3 points. The mass of the flights with assumed mass comes from a fleet fallback value.

## Accuracy statement

The same for both sizes. The systematic uncertainty is the uncertainty of the fuel-flow level: a bias of the same percentage at every state, which does not average out over many flights. The cruise fuel error is the error of the cruise fuel flow at one state. The meaning of the values is explained in [`../README.md`](../README.md).

| key | value |
|---|---|
| `cruise_fuel_error_pct` | 4.5 |
| `systematic_uncertainty_pct` | 4.2 |
| `valid_phases` | climb, cruise |

The parts of the systematic uncertainty (%, combined as the root of the sum of squares):

| part | % |
|---|---|
| statistical error of the fit | 1.4 |
| mass of the flights | 2.3 |
| temperature | 1.2 |
| fuel totals | 1.2 |
| engine mix | 0.0 |
| fleet (operator groups) | 2.8 |
| half the difference of the two kinds of evidence | 0.0 |
| total | 4.2 |

The cruise fuel error is 4.5 %: the base value of 3.0 % for a level from flights with assumed mass, plus 0.5 points because most messages have no temperature, plus 1 point because the residuals of the fit change with Mach.

## Checks

Result of `uv run neuralfuel check-model models/b739/<file>.pt` (the checks of a model of a new type, see "Quality check of a model of a new type" in [`docs/federated.md`](../../docs/federated.md)). The deviation from the grey box is 100 |ln F - ln F_grey box| at 200,000 powered states over the type envelope.

| check | `nf-b739-cfm56_7b-open` | `nf-b739-cfm56_7b-open-xs` |
|---|---|---|
| deviation from the grey box, mean (%) | 0.15 | 0.21 |
| deviation from the grey box, 99 % quantile (%) | 0.56 | 0.74 |
| largest violation rate of P1 to P3, P6, P7 (%) | 0.00 | 0.10 |
| change of the cruise fuel level against the grey box (%) | 0.00 | 0.00 |
| mean change of the Mach sensitivity against the grey box | 0.041 | 0.016 |
| `check-model` | passed | passed |

## Valid envelope

The envelope is the same for both sizes. It is the envelope of the assumed operation of the settings file, not of measured flight data (1 % to 99 % quantiles of the states of climb and cruise). It has no descent states.

| variable | climb | level (cruise) |
|---|---|---|
| Mach | 0.544 to 0.820 | 0.761 to 0.809 |
| pressure altitude (ft) | 10,286 to 36,772 | 34,063 to 39,932 |
| mass (kg) | 61,378 to 78,807 | 61,389 to 78,813 |
| ISA deviation (K) | -2.2 to 11.5 | -2.2 to 11.5 |

Cruise maxima: W/delta 424.9 t, lift coefficient 0.769.

## Limits

- The mass of the flights comes from a fleet fallback value, not from a reference of the type: the level is less certain than for most other types.
- The evidence is small: 1,215 flights of 5 aircraft.
- Not valid in descent. The grey box has the ICAO idle fuel flow as its floor, which is too low in flight.
- The shape of the fuel flow (the change with Mach, altitude, mass and energy rate) comes from the grey box: the aerox drag model and one engine law. No flight-recorder data was used. The fuel totals fix only the level.
- Clean configuration only. The models are not valid outside the stored envelope. Check states with `predict(model, x, outside=True)` or `neuralfuel.support.in_envelope`.
