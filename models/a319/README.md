# A319 CFM56-5B models

This folder holds the OSINT-tier neuralfuel models of the Airbus A319 with CFM56-5B engines. They are models of the `osint` tier: the shape of the fuel flow comes from physics and the level from fuel totals in public ACARS messages; no flight-recorder data was used. They are valid in climb and cruise, not in descent. The OSINT tier, the accuracy statement and the table of all models are explained in [`../README.md`](../README.md). How to use the models: [`docs/use.md`](../../docs/use.md).

All numbers below come from the files of each model (`.pt`, `.run.json`, `.check.json`), except the evidence and the parts of the accuracy statement, which come from the fit of the level.

`load` gives an `OsintTierWarning` once per file when it takes an OSINT-tier model by default; `tier="osint"` loads it without the warning.

## Files

| file | content | load |
|---|---|---|
| `nf-a319-cfm56_5b-osint.pt` | standard size, PyTorch weights with the standardization, the temperature rule, the aircraft settings, the coverage, the tier `osint`, the accuracy statement and the settings of the grey box | `neuralfuel.model.load("a319")` |
| `nf-a319-cfm56_5b-osint.onnx` | the same network as ONNX; the settings and the accuracy statement are in the metadata | onnxruntime or `neuralfuel.inference.casadi_function("models/a319/nf-a319-cfm56_5b-osint.onnx")` |
| `nf-a319-cfm56_5b-osint.run.json` | run record of the distillation: settings, grey box, coverage, box of the assumed operation, weights hash | JSON |
| `nf-a319-cfm56_5b-osint.check.json` | result of the checks of a model of a new type (`check-model` without `--base`), written by `release-osint` | JSON |
| `nf-a319-cfm56_5b-osint-xs.*` | the same four files for the `xs` size | `neuralfuel.model.load("a319", size="xs")` |

```python
from neuralfuel.inference import fuel_flow
from neuralfuel.model import load

model = load("a319")  # OsintTierWarning, once per file
fuel_flow(model, mach=0.781, alt_ft=37000, mass_kg=61000, sat_k=220.7)  # kg/h, ISA +4 K
```

The state of the example is the median flown cruise state of the evidence (Mach, pressure altitude and mass) at the ISA deviation in the middle of the range of the assumed operation; it is inside the data coverage.

The SHA-256 of the weights (`neuralfuel.model.state_hash`) is in `weights_sha256` of the run record:

| model | weights SHA-256 |
|---|---|
| `nf-a319-cfm56_5b-osint` | `ce91ca086d97ce5a70d639162111dc513944229bc83e45974db7e977144c0240` |
| `nf-a319-cfm56_5b-osint-xs` | `0f5d259bee5013b8ca7739e35819009e5010491544c15ff345f9f1b1c33637e5` |

## Model

| | `nf-a319-cfm56_5b-osint` | `nf-a319-cfm56_5b-osint-xs` |
|---|---|---|
| aircraft type | A319 | A319 |
| engine family | CFM56-5B | CFM56-5B |
| network | 3 hidden layers of 64 softplus units | 3 hidden layers of 32 softplus units |
| weights | 8,769 | 2,337 |
| temperature rule | fixed, exponent 0.5 | fixed, exponent 0.5 |
| training | distilled from the grey box, 19,500 update steps, seed 0, validation loss 1.32e-05 | distilled from the grey box, 19,500 update steps, seed 0, validation loss 4.08e-05 |

The grey box (see "Grey box" in [`docs/model.md`](../../docs/model.md)) uses the drag model of aerox 0.5 (the drag of this type is the same in aerox 0.7.1) and the engine constants of the CFM56-5B5/P from the ICAO engine databank table of aerox (2 engines). Its fitted level is +20.6 % on these constants (`teacher.level` 0.1870 in the model file).

Aircraft settings: MMO 0.82, VMO 350 kt, mass 40,800 to 76,500 kg, altitude 10,000 to 39,800 ft, wing area 122.0 m². These are the aerox values of the type. The training used the physical constraints P1 to P3, P6 and P7; the drag-rise term P7 uses the drag model of aerox 0.5.

## Evidence

The level comes from the fuel totals of flights with assumed mass: 580 flights of 10 aircraft. The level from the 15 flights with known mass differs by +2.1 points. The mass of the flights with assumed mass comes from a fleet fallback value.

## Accuracy statement

The same for both sizes. The systematic uncertainty is the uncertainty of the fuel-flow level: a bias of the same percentage at every state, which does not average out over many flights. The cruise fuel error is the error of the cruise fuel flow at one state. The meaning of the values is explained in [`../README.md`](../README.md).

| key | value |
|---|---|
| `cruise_fuel_error_pct` | 4.0 |
| `systematic_uncertainty_pct` | 3.7 |
| `valid_phases` | climb, cruise |

The parts of the systematic uncertainty (%, combined as the root of the sum of squares):

| part | % |
|---|---|
| statistical error of the fit | 1.0 |
| mass of the flights | 2.3 |
| temperature | 0.0 |
| fuel totals | 1.2 |
| engine mix | 0.0 |
| fleet (operator groups) | 2.4 |
| half the difference of the two kinds of evidence | 0.0 |
| total | 3.7 |

The cruise fuel error is 4.0 %: the base value of 3.0 % for a level from flights with assumed mass, plus 1 point because the residuals of the fit change with Mach.

## Checks

Result of `uv run neuralfuel check-model models/a319/<file>.pt` (the checks of a model of a new type, see "Quality check of a model of a new type" in [`docs/federated.md`](../../docs/federated.md)). The deviation from the grey box is 100 |ln F - ln F_grey box| at 200,000 powered states over the type envelope. The report-only rows give it in the data coverage and in the whole model coverage (50,000 states each); they have no limits.

| check | `nf-a319-cfm56_5b-osint` | `nf-a319-cfm56_5b-osint-xs` |
|---|---|---|
| deviation from the grey box, mean (%) | 0.12 | 0.22 |
| deviation from the grey box, 99 % quantile (%) | 0.49 | 0.88 |
| deviation from the grey box in the data coverage, mean (%, report only) | 0.12 | 0.12 |
| deviation from the grey box in the data coverage, 99 % quantile (%, report only) | 0.41 | 0.45 |
| deviation from the grey box in the model coverage, mean (%, report only) | 0.12 | 0.22 |
| deviation from the grey box in the model coverage, 99 % quantile (%, report only) | 0.49 | 0.89 |
| largest violation rate of P1 to P3, P6, P7 (%) | 0.01 | 0.17 |
| change of the cruise fuel level against the grey box (%) | 0.01 | 0.00 |
| mean change of the Mach sensitivity against the grey box | 0.020 | 0.015 |
| `check-model` | passed | passed |

## Data coverage and model coverage

The coverage is the same for both sizes (entry `coverage` of the model file and `neuralfuel_coverage` of the ONNX metadata). The accuracy statement holds in the data coverage. In the model coverage only, the model is physically consistent, but not tested by data: use it with care. See "Coverage" in [`../README.md`](../README.md).

Data coverage, data source fuel totals. The evidence is cruise only: it has no climb and no descent states. The ranges are the 1 % to 99 % quantiles of the run means of about 1,200 runs, rounded outward. The evidence has a temperature in 96 % of the runs; the ISA range comes from these runs.

| variable | level flight (cruise) |
|---|---|
| Mach | 0.745 to 0.800 |
| pressure altitude (ft) | 31,000 to 39,000 |
| mass (kg) | 57,000 to 70,000 |
| W/delta (t) | 215 to 335 |
| ISA deviation (K) | -5 to +13 |

Cruise maxima (99 % quantiles of the runs): W/delta 335 t, lift coefficient 0.63.

Model coverage, the region of the physical constraints, bounded by the aircraft limits. Climb is here, not in the data coverage.

| variable | range |
|---|---|
| Mach | 0.45 to 0.82 (MMO) |
| CAS (kt) | 180 to 350 (VMO) |
| pressure altitude (ft) | 10,000 to 39,800 |
| mass (kg) | 40,800 to 76,500 |
| ISA deviation (K) | -15 to +25 |
| energy rate eps | -0.005 to 0.08 |
| sin_gamma, acc_in (each) | -0.08 to 0.08 |
| geometric vertical speed (ft/min) | -300 and more (no descent) |

The distillation also used states of an assumed operation of the settings file (`distil_operation` of the run record). They are a training input, not a coverage; the limits of the checks were set on them.

## Limits

- The mass of the flights comes from a fleet fallback value, not from a reference of the type: the level is less certain than for most other types.
- The evidence is small: 580 flights of 10 aircraft. The level from flights with known mass (15 flights) is 2.1 points higher.
- Not valid in descent. The grey box has the ICAO idle fuel flow as its floor, which is too low in flight.
- The shape of the fuel flow (the change with Mach, altitude, mass and energy rate) comes from the grey box: the aerox drag model and one engine law. No flight-recorder data was used. The fuel totals fix only the level.
- Clean configuration only. The accuracy statement holds in the data coverage, which is cruise only. Climb and the other states in the model coverage only are physically consistent, but not tested by data; outside the model coverage the models are not valid. Check states with `predict(model, x, coverage=True)`.
