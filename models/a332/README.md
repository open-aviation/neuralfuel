# A332 models

This folder holds the OSINT-tier neuralfuel models of the Airbus A330-200, for all engines of the type. They are models of the `osint` tier: the shape of the fuel flow comes from physics and the level from fuel totals in public ACARS messages; no flight-recorder data was used. They are valid in climb and cruise, not in descent. The OSINT tier, the accuracy statement and the table of all models are explained in [`../README.md`](../README.md). How to use the models: [`docs/use.md`](../../docs/use.md).

All numbers below come from the files of each model (`.pt`, `.run.json`, `.check.json`), except the evidence and the parts of the accuracy statement, which come from the fit of the level.

`load` gives an `OsintTierWarning` once per file when it takes an OSINT-tier model by default; `tier="osint"` loads it without the warning.

## Files

| file | content | load |
|---|---|---|
| `nf-a332-osint.pt` | standard size, PyTorch weights with the standardization, the temperature rule, the aircraft settings, the coverage, the tier `osint`, the accuracy statement and the settings of the grey box | `neuralfuel.model.load("a332")` |
| `nf-a332-osint.onnx` | the same network as ONNX; the settings and the accuracy statement are in the metadata | onnxruntime or `neuralfuel.inference.casadi_function("models/a332/nf-a332-osint.onnx")` |
| `nf-a332-osint.run.json` | run record of the distillation: settings, grey box, coverage, box of the assumed operation, weights hash | JSON |
| `nf-a332-osint.check.json` | result of the checks of a model of a new type (`check-model` without `--base`), written by `release-osint` | JSON |
| `nf-a332-osint-xs.*` | the same four files for the `xs` size | `neuralfuel.model.load("a332", size="xs")` |

```python
from neuralfuel.inference import fuel_flow
from neuralfuel.model import load

model = load("a332")  # OsintTierWarning, once per file
fuel_flow(model, mach=0.81, alt_ft=38000, mass_kg=181000, sat_k=221.7)  # kg/h, ISA +5 K
```

The state of the example is the median flown cruise state of the evidence (Mach, pressure altitude and mass) at the ISA deviation in the middle of the range of the assumed operation; it is inside the data coverage.

The SHA-256 of the weights (`neuralfuel.model.state_hash`) is in `weights_sha256` of the run record:

| model | weights SHA-256 |
|---|---|
| `nf-a332-osint` | `9dcbd1f9a4dfaa013f7b523f907ca3c9090b60cc6352c48cf61df8449ae087a8` |
| `nf-a332-osint-xs` | `473a04d2a2daed3539229528b3e204c463290e6cbe2a3dcf5d22c0de57e528f7` |

## Model

| | `nf-a332-osint` | `nf-a332-osint-xs` |
|---|---|---|
| aircraft type | A332 | A332 |
| engine family | all engines of the type (no engine family) | all engines of the type (no engine family) |
| network | 3 hidden layers of 64 softplus units | 3 hidden layers of 32 softplus units |
| weights | 8,769 | 2,337 |
| temperature rule | fixed, exponent 0.5 | fixed, exponent 0.5 |
| training | distilled from the grey box, 19,500 update steps, seed 0, validation loss 3.79e-05 | distilled from the grey box, 19,500 update steps, seed 0, validation loss 5.5e-05 |

The grey box (see "Grey box" in [`docs/model.md`](../../docs/model.md)) uses the drag model of aerox 0.7 (the drag of this type is the same in aerox 0.7.1) and the engine constants of the Trent 772 from the ICAO engine databank table of aerox (2 engines). Its fitted level is +6.2 % on these constants (`teacher.level` 0.0606 in the model file).

Aircraft settings: MMO 0.86, VMO 330 kt, mass 120,200 to 242,000 kg, altitude 10,000 to 41,450 ft, wing area 363.0 m². These are the aerox values of the type. The training used the physical constraints P1 to P3, P6 and P7; the drag-rise term P7 uses the drag model of aerox 0.7.

## Evidence

The level comes from the fuel totals of flights with assumed mass: 2,589 flights of 20 aircraft. The level from the 156 flights with known mass differs by +4.7 points. The difference is larger than their combined statistical uncertainty, so half of it is in the systematic uncertainty.

## Accuracy statement

The same for both sizes. The systematic uncertainty is the uncertainty of the fuel-flow level: a bias of the same percentage at every state, which does not average out over many flights. The cruise fuel error is the error of the cruise fuel flow at one state. The meaning of the values is explained in [`../README.md`](../README.md).

| key | value |
|---|---|
| `cruise_fuel_error_pct` | 5.5 |
| `systematic_uncertainty_pct` | 4.1 |
| `valid_phases` | climb, cruise |

The parts of the systematic uncertainty (%, combined as the root of the sum of squares):

| part | % |
|---|---|
| statistical error of the fit | 0.7 |
| mass of the flights | 1.2 |
| temperature | 1.2 |
| fuel totals | 1.2 |
| engine mix | 1.0 |
| fleet (operator groups) | 2.2 |
| half the difference of the two kinds of evidence | 2.3 |
| total | 4.1 |

The cruise fuel error is 5.5 %: the base value of 3.0 % for a level from flights with assumed mass, plus 0.5 points because most messages have no temperature, plus 1 point because the residuals of the fit change with Mach, plus 1 point because the held-out aircraft show a median bias of -11.2 %.

## Checks

Result of `uv run neuralfuel check-model models/a332/<file>.pt` (the checks of a model of a new type, see "Quality check of a model of a new type" in [`docs/federated.md`](../../docs/federated.md)). The deviation from the grey box is 100 |ln F - ln F_grey box| at 200,000 powered states over the type envelope. The report-only rows give it in the data coverage (49,906 states) and in the whole model coverage (50,000 states); they have no limits. The check draws 50,000 states in the data coverage and does not count the states outside the model coverage.

| check | `nf-a332-osint` | `nf-a332-osint-xs` |
|---|---|---|
| deviation from the grey box, mean (%) | 0.25 | 0.26 |
| deviation from the grey box, 99 % quantile (%) | 0.96 | 1.03 |
| deviation from the grey box in the data coverage, mean (%, report only) | 0.20 | 0.17 |
| deviation from the grey box in the data coverage, 99 % quantile (%, report only) | 0.63 | 0.47 |
| deviation from the grey box in the model coverage, mean (%, report only) | 0.25 | 0.26 |
| deviation from the grey box in the model coverage, 99 % quantile (%, report only) | 0.96 | 1.02 |
| largest violation rate of P1 to P3, P6, P7 (%) | 0.06 | 0.13 |
| change of the cruise fuel level against the grey box (%) | 0.02 | 0.06 |
| mean change of the Mach sensitivity against the grey box | 0.028 | 0.049 |
| `check-model` | passed, warnings: mach_max | passed |

## Data coverage and model coverage

The coverage is the same for both sizes (entry `coverage` of the model file and `neuralfuel_coverage` of the ONNX metadata). The accuracy statement holds in the data coverage. In the model coverage only, the model is physically consistent, but not tested by data: use it with care. See "Coverage" in [`../README.md`](../README.md).

Data coverage, data source fuel totals. The evidence is cruise only: it has no climb and no descent states. The ranges are the 1 % to 99 % quantiles of the run means of about 3,300 runs, rounded outward. The evidence has no temperature (share of runs with a temperature 0.00): the data coverage has no limit of the ISA deviation.

| variable | level flight (cruise) |
|---|---|
| Mach | 0.705 to 0.840 |
| pressure altitude (ft) | 31,000 to 41,500 |
| mass (kg) | 158,000 to 217,000 |
| W/delta (t) | 570 to 1,120 |
| ISA deviation (K) | no limit (no temperature in the evidence) |

Cruise maxima (99 % quantiles of the runs): W/delta 1,120 t, lift coefficient 0.64.

Model coverage, the region of the physical constraints, bounded by the aircraft limits. Climb is here, not in the data coverage.

| variable | range |
|---|---|
| Mach | 0.45 to 0.86 (MMO) |
| CAS (kt) | 180 to 330 (VMO) |
| pressure altitude (ft) | 10,000 to 41,450 |
| mass (kg) | 120,200 to 242,000 |
| ISA deviation (K) | -15 to +25 |
| energy rate eps | -0.005 to 0.08 |
| sin_gamma, acc_in (each) | -0.08 to 0.08 |
| geometric vertical speed (ft/min) | -300 and more (no descent) |

The distillation also used states of an assumed operation of the settings file (`distil_operation` of the run record). They are a training input, not a coverage; the limits of the checks were set on them.

## Limits

- The model is for all engines of the type (mixed engines).
- The two kinds of evidence differ: the level from flights with known mass is 4.7 points above the level from flights with assumed mass, which the model uses. Half of the difference is in the systematic uncertainty. The A333 model has the same problem (3.5 points). The cause is in the mass data, not in the drag model.
- The held-out aircraft show a median bias of -11.2 %. The test set is small, but this is the largest bias of all OSINT-tier models.
- The cruise fuel error of 5.5 % is among the highest of the OSINT-tier models.
- Not valid in descent. The grey box has the ICAO idle fuel flow as its floor, which is too low in flight.
- The shape of the fuel flow (the change with Mach, altitude, mass and energy rate) comes from the grey box: the aerox drag model and one engine law. No flight-recorder data was used. The fuel totals fix only the level.
- Clean configuration only. The accuracy statement holds in the data coverage, which is cruise only. Climb and the other states in the model coverage only are physically consistent, but not tested by data; outside the model coverage the models are not valid. Check states with `predict(model, x, coverage=True)`.
