# A20N models

This folder holds the open-tier neuralfuel models of the Airbus A320neo with LEAP-1A and PW1100G engines, one model per engine family. With two engine families, `load("a20n")` raises `ValueError`: give `engine="leap_1a"` or `engine="pw1100g"`. They are models of the `open` tier: the shape of the fuel flow comes from physics and the level from fuel totals in public ACARS messages; no flight-recorder data was used. They are valid in climb and cruise, not in descent. The open tier, the accuracy statement and the table of all models are explained in [`../README.md`](../README.md). How to use the models: [`docs/use.md`](../../docs/use.md).

All numbers below come from the files of each model (`.pt`, `.run.json`, `.check.json`), except the evidence and the parts of the accuracy statement, which come from the fit of the level.

`load` gives an `OpenTierWarning` once per file when it takes an open-tier model by default; `tier="open"` loads it without the warning.

## LEAP-1A

### Files

| file | content | load |
|---|---|---|
| `nf-a20n-leap_1a-open.pt` | standard size, PyTorch weights with the standardization, the temperature rule, the aircraft settings, the valid envelope, the tier `open`, the accuracy statement and the settings of the grey box | `neuralfuel.model.load("a20n", engine="leap_1a")` |
| `nf-a20n-leap_1a-open.onnx` | the same network as ONNX; the settings and the accuracy statement are in the metadata | onnxruntime or `neuralfuel.inference.casadi_function("models/a20n/nf-a20n-leap_1a-open.onnx")` |
| `nf-a20n-leap_1a-open.run.json` | run record of the distillation: settings, grey box, envelope, weights hash | JSON |
| `nf-a20n-leap_1a-open.check.json` | result of the checks of a model of a new type (`check-model` without `--base`), written by `release-open` | JSON |
| `nf-a20n-leap_1a-open-xs.*` | the same four files for the `xs` size | `neuralfuel.model.load("a20n", engine="leap_1a", size="xs")` |

```python
from neuralfuel.inference import fuel_flow
from neuralfuel.model import load

model = load("a20n", engine="leap_1a")  # OpenTierWarning, once per file
fuel_flow(model, mach=0.772, alt_ft=37900, mass_kg=65000, sat_k=221.7)  # kg/h, ISA +5 K
```

The state of the example is the median flown cruise state of the evidence (Mach, pressure altitude and mass) at the ISA deviation in the middle of the level-flight range of the envelope; it is inside the valid envelope.

The SHA-256 of the weights (`neuralfuel.model.state_hash`) is in `weights_sha256` of the run record:

| model | weights SHA-256 |
|---|---|
| `nf-a20n-leap_1a-open` | `e561f487672597d19f26d1256ec572bfb28a8dbb88ea0e641c3705f55fef5618` |
| `nf-a20n-leap_1a-open-xs` | `4f7f1c3b728eb6ab3f160f58da2e7690492456804ffbdd78f189e735fd7bbdea` |

### Model

| | `nf-a20n-leap_1a-open` | `nf-a20n-leap_1a-open-xs` |
|---|---|---|
| aircraft type | A20N | A20N |
| engine family | LEAP-1A | LEAP-1A |
| network | 3 hidden layers of 64 softplus units | 3 hidden layers of 32 softplus units |
| weights | 8,769 | 2,337 |
| temperature rule | fixed, exponent 0.5 | fixed, exponent 0.5 |
| training | distilled from the grey box, 19,500 update steps, seed 0, validation loss 1.09e-05 | distilled from the grey box, 19,500 update steps, seed 0, validation loss 3.51e-05 |

The grey box (see "Grey box" in [`docs/model.md`](../../docs/model.md)) uses the drag model of aerox 0.5 (the drag of this type is the same in aerox 0.7.1) and the engine constants of the LEAP-1A26/26E1 from the ICAO engine databank table of aerox (2 engines). Its fitted level is +0.7 % on these constants (`teacher.level` 0.0070 in the model file).

Aircraft settings: MMO 0.82, VMO 350 kt, mass 44,300 to 79,000 kg, altitude 10,000 to 39,800 ft, wing area 122.4 m². These are the aerox values of the type. The training used the physical constraints P1 to P3, P6 and P7; the drag-rise term P7 uses the drag model of aerox 0.5.

### Evidence

The level comes from the fuel totals of flights with known mass: 256 flights of 41 aircraft. The level from the 16,271 flights with assumed mass differs by -1.3 points. The difference is larger than their combined statistical uncertainty, so half of it is in the systematic uncertainty.

### Accuracy statement

The same for both sizes. The systematic uncertainty is the uncertainty of the fuel-flow level: a bias of the same percentage at every state, which does not average out over many flights. The cruise fuel error is the error of the cruise fuel flow at one state. The meaning of the values is explained in [`../README.md`](../README.md).

| key | value |
|---|---|
| `cruise_fuel_error_pct` | 2.5 |
| `systematic_uncertainty_pct` | 2.6 |
| `valid_phases` | climb, cruise |

The parts of the systematic uncertainty (%, combined as the root of the sum of squares):

| part | % |
|---|---|
| statistical error of the fit | 0.5 |
| mass of the flights | 0.0 |
| temperature | 0.1 |
| fuel totals | 1.2 |
| engine mix | 0.0 |
| fleet (operator groups) | 2.2 |
| half the difference of the two kinds of evidence | 0.7 |
| total | 2.6 |

The cruise fuel error is the base value of 2.5 % for a level from flights with known mass.

### Checks

Result of `uv run neuralfuel check-model models/a20n/<file>.pt` (the checks of a model of a new type, see "Quality check of a model of a new type" in [`docs/federated.md`](../../docs/federated.md)). The deviation from the grey box is 100 |ln F - ln F_grey box| at 200,000 powered states over the type envelope.

| check | `nf-a20n-leap_1a-open` | `nf-a20n-leap_1a-open-xs` |
|---|---|---|
| deviation from the grey box, mean (%) | 0.13 | 0.21 |
| deviation from the grey box, 99 % quantile (%) | 0.57 | 0.92 |
| largest violation rate of P1 to P3, P6, P7 (%) | 0.01 | 0.09 |
| change of the cruise fuel level against the grey box (%) | 0.03 | 0.01 |
| mean change of the Mach sensitivity against the grey box | 0.027 | 0.018 |
| `check-model` | passed | passed |

### Valid envelope

The envelope is the same for both sizes. It is the envelope of the assumed operation of the settings file, not of measured flight data (1 % to 99 % quantiles of the states of climb and cruise). It has no descent states.

| variable | climb | level (cruise) |
|---|---|---|
| Mach | 0.544 to 0.820 | 0.762 to 0.808 |
| pressure altitude (ft) | 10,275 to 35,781 | 33,053 to 37,948 |
| mass (kg) | 58,838 to 72,350 | 58,847 to 72,358 |
| ISA deviation (K) | -1.6 to 11.2 | -1.6 to 11.2 |

Cruise maxima: W/delta 354.6 t, lift coefficient 0.686.

### Limits

- Not valid in descent. The grey box has the ICAO idle fuel flow as its floor, which is too low in flight.
- The shape of the fuel flow (the change with Mach, altitude, mass and energy rate) comes from the grey box: the aerox drag model and one engine law. No flight-recorder data was used. The fuel totals fix only the level.
- Clean configuration only. The models are not valid outside the stored envelope. Check states with `predict(model, x, outside=True)` or `neuralfuel.support.in_envelope`.

## PW1100G

### Files

| file | content | load |
|---|---|---|
| `nf-a20n-pw1100g-open.pt` | standard size, PyTorch weights with the standardization, the temperature rule, the aircraft settings, the valid envelope, the tier `open`, the accuracy statement and the settings of the grey box | `neuralfuel.model.load("a20n", engine="pw1100g")` |
| `nf-a20n-pw1100g-open.onnx` | the same network as ONNX; the settings and the accuracy statement are in the metadata | onnxruntime or `neuralfuel.inference.casadi_function("models/a20n/nf-a20n-pw1100g-open.onnx")` |
| `nf-a20n-pw1100g-open.run.json` | run record of the distillation: settings, grey box, envelope, weights hash | JSON |
| `nf-a20n-pw1100g-open.check.json` | result of the checks of a model of a new type (`check-model` without `--base`), written by `release-open` | JSON |
| `nf-a20n-pw1100g-open-xs.*` | the same four files for the `xs` size | `neuralfuel.model.load("a20n", engine="pw1100g", size="xs")` |

```python
from neuralfuel.inference import fuel_flow
from neuralfuel.model import load

model = load("a20n", engine="pw1100g")  # OpenTierWarning, once per file
fuel_flow(model, mach=0.772, alt_ft=37900, mass_kg=65000, sat_k=221.7)  # kg/h, ISA +5 K
```

The state of the example is the median flown cruise state of the evidence (Mach, pressure altitude and mass) at the ISA deviation in the middle of the level-flight range of the envelope; it is inside the valid envelope.

The SHA-256 of the weights (`neuralfuel.model.state_hash`) is in `weights_sha256` of the run record:

| model | weights SHA-256 |
|---|---|
| `nf-a20n-pw1100g-open` | `496f19b2143341a8cfbd6c712ad743407fc5bd9167822a52fe6714a83c95fb44` |
| `nf-a20n-pw1100g-open-xs` | `46fa942005a6df3f163cc6f2cedc3a2215cfc751f6cf7255c04f33e741132f9e` |

### Model

| | `nf-a20n-pw1100g-open` | `nf-a20n-pw1100g-open-xs` |
|---|---|---|
| aircraft type | A20N | A20N |
| engine family | PW1100G | PW1100G |
| network | 3 hidden layers of 64 softplus units | 3 hidden layers of 32 softplus units |
| weights | 8,769 | 2,337 |
| temperature rule | fixed, exponent 0.5 | fixed, exponent 0.5 |
| training | distilled from the grey box, 19,500 update steps, seed 0, validation loss 1.43e-05 | distilled from the grey box, 19,500 update steps, seed 0, validation loss 3.8e-05 |

The grey box (see "Grey box" in [`docs/model.md`](../../docs/model.md)) uses the drag model of aerox 0.5 (the drag of this type is the same in aerox 0.7.1) and the engine constants of the PW1127G-JM from the ICAO engine databank table of aerox (2 engines). Its fitted level is -2.3 % on these constants (`teacher.level` -0.0233 in the model file).

Aircraft settings: MMO 0.82, VMO 350 kt, mass 44,300 to 79,000 kg, altitude 10,000 to 39,800 ft, wing area 122.4 m². These are the aerox values of the type. The training used the physical constraints P1 to P3, P6 and P7; the drag-rise term P7 uses the drag model of aerox 0.5.

### Evidence

The level comes from the fuel totals of flights with assumed mass: 6,578 flights of 38 aircraft. No flights with known mass are in the evidence.

### Accuracy statement

The same for both sizes. The systematic uncertainty is the uncertainty of the fuel-flow level: a bias of the same percentage at every state, which does not average out over many flights. The cruise fuel error is the error of the cruise fuel flow at one state. The meaning of the values is explained in [`../README.md`](../README.md).

| key | value |
|---|---|
| `cruise_fuel_error_pct` | 5.5 |
| `systematic_uncertainty_pct` | 4.4 |
| `valid_phases` | climb, cruise |

The parts of the systematic uncertainty (%, combined as the root of the sum of squares):

| part | % |
|---|---|
| statistical error of the fit | 0.6 |
| mass of the flights | 2.4 |
| temperature | 1.3 |
| fuel totals | 1.2 |
| engine mix | 0.0 |
| fleet (operator groups) | 3.1 |
| half the difference of the two kinds of evidence | 0.0 |
| total | 4.4 |

The cruise fuel error is 5.5 %: the base value of 3.0 % for a level from flights with assumed mass, plus 0.5 points because most messages have no temperature, plus 1 point because the residuals of the fit change with Mach, plus 1 point because the held-out aircraft show a median bias of +6.0 %.

### Checks

Result of `uv run neuralfuel check-model models/a20n/<file>.pt` (the checks of a model of a new type, see "Quality check of a model of a new type" in [`docs/federated.md`](../../docs/federated.md)). The deviation from the grey box is 100 |ln F - ln F_grey box| at 200,000 powered states over the type envelope.

| check | `nf-a20n-pw1100g-open` | `nf-a20n-pw1100g-open-xs` |
|---|---|---|
| deviation from the grey box, mean (%) | 0.14 | 0.23 |
| deviation from the grey box, 99 % quantile (%) | 0.59 | 0.92 |
| largest violation rate of P1 to P3, P6, P7 (%) | 0.00 | 0.15 |
| change of the cruise fuel level against the grey box (%) | 0.03 | 0.05 |
| mean change of the Mach sensitivity against the grey box | 0.010 | 0.004 |
| `check-model` | passed | passed |

### Valid envelope

The envelope is the same for both sizes. It is the envelope of the assumed operation of the settings file, not of measured flight data (1 % to 99 % quantiles of the states of climb and cruise). It has no descent states.

| variable | climb | level (cruise) |
|---|---|---|
| Mach | 0.544 to 0.820 | 0.737 to 0.802 |
| pressure altitude (ft) | 10,296 to 37,764 | 34,061 to 39,739 |
| mass (kg) | 59,036 to 72,353 | 59,045 to 72,361 |
| ISA deviation (K) | -1.6 to 11.2 | -1.6 to 11.2 |

Cruise maxima: W/delta 386.6 t, lift coefficient 0.788.

### Limits

- The cruise fuel error of 5.5 % is among the highest of the open-tier models: most messages have no temperature, the residuals of the fit change with Mach, and the held-out aircraft show a median bias of +6.0 %.
- Not valid in descent. The grey box has the ICAO idle fuel flow as its floor, which is too low in flight.
- The shape of the fuel flow (the change with Mach, altitude, mass and energy rate) comes from the grey box: the aerox drag model and one engine law. No flight-recorder data was used. The fuel totals fix only the level.
- Clean configuration only. The models are not valid outside the stored envelope. Check states with `predict(model, x, outside=True)` or `neuralfuel.support.in_envelope`.
