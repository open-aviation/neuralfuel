# A20N models

This folder holds the OSINT-tier neuralfuel models of the Airbus A320neo with LEAP-1A and PW1100G engines, one model per engine family. With two engine families, `load("a20n")` raises `ValueError`: give `engine="leap_1a"` or `engine="pw1100g"`. They are models of the `osint` tier: the shape of the fuel flow comes from physics and the level from fuel totals in public ACARS messages; no flight-recorder data was used. They are valid in climb and cruise, not in descent. The OSINT tier, the accuracy statement and the table of all models are explained in [`../README.md`](../README.md). How to use the models: [`docs/use.md`](../../docs/use.md).

All numbers below come from the files of each model (`.pt`, `.run.json`, `.check.json`), except the evidence and the parts of the accuracy statement, which come from the fit of the level.

`load` gives an `OsintTierWarning` once per file when it takes an OSINT-tier model by default; `tier="osint"` loads it without the warning.

## LEAP-1A

### Files

| file | content | load |
|---|---|---|
| `nf-a20n-leap_1a-osint.pt` | standard size, PyTorch weights with the standardization, the temperature rule, the aircraft settings, the coverage, the tier `osint`, the accuracy statement and the settings of the grey box | `neuralfuel.model.load("a20n", engine="leap_1a")` |
| `nf-a20n-leap_1a-osint.onnx` | the same network as ONNX; the settings and the accuracy statement are in the metadata | onnxruntime or `neuralfuel.inference.casadi_function("models/a20n/nf-a20n-leap_1a-osint.onnx")` |
| `nf-a20n-leap_1a-osint.run.json` | run record of the distillation: settings, grey box, coverage, box of the assumed operation, weights hash | JSON |
| `nf-a20n-leap_1a-osint.check.json` | result of the checks of a model of a new type (`check-model` without `--base`), written by `release-osint` | JSON |
| `nf-a20n-leap_1a-osint-xs.*` | the same four files for the `xs` size | `neuralfuel.model.load("a20n", engine="leap_1a", size="xs")` |

```python
from neuralfuel.inference import fuel_flow
from neuralfuel.model import load

model = load("a20n", engine="leap_1a")  # OsintTierWarning, once per file
fuel_flow(model, mach=0.772, alt_ft=37900, mass_kg=65000, sat_k=221.7)  # kg/h, ISA +5 K
```

The state of the example is the median flown cruise state of the evidence (Mach, pressure altitude and mass) at the ISA deviation in the middle of the range of the assumed operation; it is inside the data coverage.

The SHA-256 of the weights (`neuralfuel.model.state_hash`) is in `weights_sha256` of the run record:

| model | weights SHA-256 |
|---|---|
| `nf-a20n-leap_1a-osint` | `e561f487672597d19f26d1256ec572bfb28a8dbb88ea0e641c3705f55fef5618` |
| `nf-a20n-leap_1a-osint-xs` | `4f7f1c3b728eb6ab3f160f58da2e7690492456804ffbdd78f189e735fd7bbdea` |

### Model

| | `nf-a20n-leap_1a-osint` | `nf-a20n-leap_1a-osint-xs` |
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

Result of `uv run neuralfuel check-model models/a20n/<file>.pt` (the checks of a model of a new type, see "Quality check of a model of a new type" in [`docs/federated.md`](../../docs/federated.md)). The deviation from the grey box is 100 |ln F - ln F_grey box| at 200,000 powered states over the type envelope. The report-only rows give it in the data coverage and in the whole model coverage (50,000 states each); they have no limits.

| check | `nf-a20n-leap_1a-osint` | `nf-a20n-leap_1a-osint-xs` |
|---|---|---|
| deviation from the grey box, mean (%) | 0.13 | 0.21 |
| deviation from the grey box, 99 % quantile (%) | 0.57 | 0.92 |
| deviation from the grey box in the data coverage, mean (%, report only) | 0.08 | 0.07 |
| deviation from the grey box in the data coverage, 99 % quantile (%, report only) | 0.23 | 0.31 |
| deviation from the grey box in the model coverage, mean (%, report only) | 0.13 | 0.21 |
| deviation from the grey box in the model coverage, 99 % quantile (%, report only) | 0.56 | 0.92 |
| largest violation rate of P1 to P3, P6, P7 (%) | 0.01 | 0.09 |
| change of the cruise fuel level against the grey box (%) | 0.03 | 0.01 |
| mean change of the Mach sensitivity against the grey box | 0.027 | 0.018 |
| `check-model` | passed | passed |

### Data coverage and model coverage

The coverage is the same for both sizes (entry `coverage` of the model file and `neuralfuel_coverage` of the ONNX metadata). The accuracy statement holds in the data coverage. In the model coverage only, the model is physically consistent, but not tested by data: use it with care. See "Coverage" in [`../README.md`](../README.md).

Data coverage, data source fuel totals. The evidence is cruise only: it has no climb and no descent states. The ranges are the 1 % to 99 % quantiles of the run means of about 600 runs, rounded outward. The evidence has a temperature in 90 % of the runs; the ISA range comes from these runs.

| variable | level flight (cruise) |
|---|---|
| Mach | 0.760 to 0.805 |
| pressure altitude (ft) | 32,000 to 39,000 |
| mass (kg) | 57,000 to 77,000 |
| W/delta (t) | 254 to 336 |
| ISA deviation (K) | -3 to +14 |

Cruise maxima (99 % quantiles of the runs): W/delta 336 t, lift coefficient 0.62.

Model coverage, the region of the physical constraints, bounded by the aircraft limits. Climb is here, not in the data coverage.

| variable | range |
|---|---|
| Mach | 0.45 to 0.82 (MMO) |
| CAS (kt) | 180 to 350 (VMO) |
| pressure altitude (ft) | 10,000 to 39,800 |
| mass (kg) | 44,300 to 79,000 |
| ISA deviation (K) | -15 to +25 |
| energy rate eps | -0.005 to 0.08 |
| sin_gamma, acc_in (each) | -0.08 to 0.08 |
| geometric vertical speed (ft/min) | -300 and more (no descent) |

The distillation also used states of an assumed operation of the settings file (`distil_operation` of the run record). They are a training input, not a coverage; the limits of the checks were set on them.

### Limits

- Not valid in descent. The grey box has the ICAO idle fuel flow as its floor, which is too low in flight.
- The shape of the fuel flow (the change with Mach, altitude, mass and energy rate) comes from the grey box: the aerox drag model and one engine law. No flight-recorder data was used. The fuel totals fix only the level.
- Clean configuration only. The accuracy statement holds in the data coverage, which is cruise only. Climb and the other states in the model coverage only are physically consistent, but not tested by data; outside the model coverage the models are not valid. Check states with `predict(model, x, coverage=True)`.

## PW1100G

### Files

| file | content | load |
|---|---|---|
| `nf-a20n-pw1100g-osint.pt` | standard size, PyTorch weights with the standardization, the temperature rule, the aircraft settings, the coverage, the tier `osint`, the accuracy statement and the settings of the grey box | `neuralfuel.model.load("a20n", engine="pw1100g")` |
| `nf-a20n-pw1100g-osint.onnx` | the same network as ONNX; the settings and the accuracy statement are in the metadata | onnxruntime or `neuralfuel.inference.casadi_function("models/a20n/nf-a20n-pw1100g-osint.onnx")` |
| `nf-a20n-pw1100g-osint.run.json` | run record of the distillation: settings, grey box, coverage, box of the assumed operation, weights hash | JSON |
| `nf-a20n-pw1100g-osint.check.json` | result of the checks of a model of a new type (`check-model` without `--base`), written by `release-osint` | JSON |
| `nf-a20n-pw1100g-osint-xs.*` | the same four files for the `xs` size | `neuralfuel.model.load("a20n", engine="pw1100g", size="xs")` |

```python
from neuralfuel.inference import fuel_flow
from neuralfuel.model import load

model = load("a20n", engine="pw1100g")  # OsintTierWarning, once per file
fuel_flow(model, mach=0.772, alt_ft=37900, mass_kg=65000, sat_k=221.7)  # kg/h, ISA +5 K
```

The state of the example is the median flown cruise state of the evidence (Mach, pressure altitude and mass) at the ISA deviation in the middle of the range of the assumed operation; it is inside the data coverage.

The SHA-256 of the weights (`neuralfuel.model.state_hash`) is in `weights_sha256` of the run record:

| model | weights SHA-256 |
|---|---|
| `nf-a20n-pw1100g-osint` | `496f19b2143341a8cfbd6c712ad743407fc5bd9167822a52fe6714a83c95fb44` |
| `nf-a20n-pw1100g-osint-xs` | `46fa942005a6df3f163cc6f2cedc3a2215cfc751f6cf7255c04f33e741132f9e` |

### Model

| | `nf-a20n-pw1100g-osint` | `nf-a20n-pw1100g-osint-xs` |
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

Result of `uv run neuralfuel check-model models/a20n/<file>.pt` (the checks of a model of a new type, see "Quality check of a model of a new type" in [`docs/federated.md`](../../docs/federated.md)). The deviation from the grey box is 100 |ln F - ln F_grey box| at 200,000 powered states over the type envelope. The report-only rows give it in the data coverage and in the whole model coverage (50,000 states each); they have no limits.

| check | `nf-a20n-pw1100g-osint` | `nf-a20n-pw1100g-osint-xs` |
|---|---|---|
| deviation from the grey box, mean (%) | 0.14 | 0.23 |
| deviation from the grey box, 99 % quantile (%) | 0.59 | 0.92 |
| deviation from the grey box in the data coverage, mean (%, report only) | 0.18 | 0.20 |
| deviation from the grey box in the data coverage, 99 % quantile (%, report only) | 0.55 | 0.61 |
| deviation from the grey box in the model coverage, mean (%, report only) | 0.14 | 0.23 |
| deviation from the grey box in the model coverage, 99 % quantile (%, report only) | 0.59 | 0.93 |
| largest violation rate of P1 to P3, P6, P7 (%) | 0.00 | 0.15 |
| change of the cruise fuel level against the grey box (%) | 0.03 | 0.05 |
| mean change of the Mach sensitivity against the grey box | 0.010 | 0.004 |
| `check-model` | passed | passed |

### Data coverage and model coverage

The coverage is the same for both sizes (entry `coverage` of the model file and `neuralfuel_coverage` of the ONNX metadata). The accuracy statement holds in the data coverage. In the model coverage only, the model is physically consistent, but not tested by data: use it with care. See "Coverage" in [`../README.md`](../README.md).

Data coverage, data source fuel totals. The evidence is cruise only: it has no climb and no descent states. The ranges are the 1 % to 99 % quantiles of the run means of about 20,000 runs, rounded outward. The evidence has no temperature (share of runs with a temperature 0.00): the data coverage has no limit of the ISA deviation.

| variable | level flight (cruise) |
|---|---|
| Mach | 0.710 to 0.805 |
| pressure altitude (ft) | 30,500 to 39,500 |
| mass (kg) | 61,000 to 71,000 |
| W/delta (t) | 229 to 345 |
| ISA deviation (K) | no limit (no temperature in the evidence) |

Cruise maxima (99 % quantiles of the runs): W/delta 345 t, lift coefficient 0.67.

Model coverage, the region of the physical constraints, bounded by the aircraft limits. Climb is here, not in the data coverage.

| variable | range |
|---|---|
| Mach | 0.45 to 0.82 (MMO) |
| CAS (kt) | 180 to 350 (VMO) |
| pressure altitude (ft) | 10,000 to 39,800 |
| mass (kg) | 44,300 to 79,000 |
| ISA deviation (K) | -15 to +25 |
| energy rate eps | -0.005 to 0.08 |
| sin_gamma, acc_in (each) | -0.08 to 0.08 |
| geometric vertical speed (ft/min) | -300 and more (no descent) |

The distillation also used states of an assumed operation of the settings file (`distil_operation` of the run record). They are a training input, not a coverage; the limits of the checks were set on them.

### Limits

- The cruise fuel error of 5.5 % is among the highest of the OSINT-tier models: most messages have no temperature, the residuals of the fit change with Mach, and the held-out aircraft show a median bias of +6.0 %.
- Not valid in descent. The grey box has the ICAO idle fuel flow as its floor, which is too low in flight.
- The shape of the fuel flow (the change with Mach, altitude, mass and energy rate) comes from the grey box: the aerox drag model and one engine law. No flight-recorder data was used. The fuel totals fix only the level.
- Clean configuration only. The accuracy statement holds in the data coverage, which is cruise only. Climb and the other states in the model coverage only are physically consistent, but not tested by data; outside the model coverage the models are not valid. Check states with `predict(model, x, coverage=True)`.
