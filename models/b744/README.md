# B744 models

This folder holds the OSINT-tier neuralfuel models of the Boeing 747-400, for all engines of the type. They are models of the `osint` tier: the shape of the fuel flow comes from physics and the level from fuel totals in public ACARS messages; no flight-recorder data was used. They are valid in climb and cruise, not in descent. The OSINT tier, the accuracy statement and the table of all models are explained in [`../README.md`](../README.md). How to use the models: [`docs/use.md`](../../docs/use.md).

All numbers below come from the files of each model (`.pt`, `.run.json`, `.check.json`), except the evidence and the parts of the accuracy statement, which come from the fit of the level.

`load` gives an `OsintTierWarning` once per file when it takes an OSINT-tier model by default; `tier="osint"` loads it without the warning.

## Files

| file | content | load |
|---|---|---|
| `nf-b744-osint.pt` | standard size, PyTorch weights with the standardization, the temperature rule, the aircraft settings, the coverage, the tier `osint`, the accuracy statement and the settings of the grey box | `neuralfuel.model.load("b744")` |
| `nf-b744-osint.onnx` | the same network as ONNX; the settings and the accuracy statement are in the metadata | onnxruntime or `neuralfuel.inference.casadi_function("models/b744/nf-b744-osint.onnx")` |
| `nf-b744-osint.run.json` | run record of the distillation: settings, grey box, coverage, box of the assumed operation, weights hash | JSON |
| `nf-b744-osint.check.json` | result of the checks of a model of a new type (`check-model` without `--base`), written by `release-osint` | JSON |
| `nf-b744-osint-xs.*` | the same four files for the `xs` size | `neuralfuel.model.load("b744", size="xs")` |

```python
from neuralfuel.inference import fuel_flow
from neuralfuel.model import load

model = load("b744")  # OsintTierWarning, once per file
fuel_flow(model, mach=0.84, alt_ft=36000, mass_kg=268000, sat_k=221.8)  # kg/h, ISA +5 K
```

The state of the example is the median flown cruise state of the evidence (Mach, pressure altitude and mass) at the ISA deviation in the middle of the range of the assumed operation; it is inside the data coverage.

The SHA-256 of the weights (`neuralfuel.model.state_hash`) is in `weights_sha256` of the run record:

| model | weights SHA-256 |
|---|---|
| `nf-b744-osint` | `6caa4935388a4272e8e093ec788e189cb6a300663433e8677277f489bff756ab` |
| `nf-b744-osint-xs` | `d5e2e56174319d59eee9ad3d3b83c44cd9662a89c84c49b17508e798a1c1aa82` |

## Model

| | `nf-b744-osint` | `nf-b744-osint-xs` |
|---|---|---|
| aircraft type | B744 | B744 |
| engine family | all engines of the type (no engine family) | all engines of the type (no engine family) |
| network | 3 hidden layers of 64 softplus units | 3 hidden layers of 32 softplus units |
| weights | 8,769 | 2,337 |
| temperature rule | fixed, exponent 0.5 | fixed, exponent 0.5 |
| training | distilled from the grey box, 19,500 update steps, seed 0, validation loss 9.64e-05 | distilled from the grey box, 19,500 update steps, seed 0, validation loss 0.000133 |

The grey box (see "Grey box" in [`docs/model.md`](../../docs/model.md)) uses the drag model of aerox 0.7 (the drag of this type is the same in aerox 0.7.1) and the engine constants of the CF6-80C2B1F from the ICAO engine databank table of aerox (4 engines). Its fitted level is +10.3 % on these constants (`teacher.level` 0.0982 in the model file).

Aircraft settings: MMO 0.92, VMO 375 kt, mass 181,500 to 396,893 kg, altitude 10,000 to 45,100 ft, wing area 525.0 m². These are the aerox values of the type. The training used the physical constraints P1 to P3, P6 and P7; the drag-rise term P7 uses the drag model of aerox 0.7.

## Evidence

The level comes from the fuel totals of flights with assumed mass: 690 flights of 18 aircraft. No flights with known mass are in the evidence. The mass of the flights with assumed mass comes from a fleet fallback value.

## Accuracy statement

The same for both sizes. The systematic uncertainty is the uncertainty of the fuel-flow level: a bias of the same percentage at every state, which does not average out over many flights. The cruise fuel error is the error of the cruise fuel flow at one state. The meaning of the values is explained in [`../README.md`](../README.md).

| key | value |
|---|---|
| `cruise_fuel_error_pct` | 4.5 |
| `systematic_uncertainty_pct` | 7.7 |
| `valid_phases` | climb, cruise |

The parts of the systematic uncertainty (%, combined as the root of the sum of squares):

| part | % |
|---|---|
| statistical error of the fit | 1.3 |
| mass of the flights | 6.5 |
| temperature | 1.2 |
| fuel totals | 1.2 |
| engine mix | 1.9 |
| fleet (operator groups) | 2.8 |
| half the difference of the two kinds of evidence | 0.0 |
| total | 7.7 |

The cruise fuel error is 4.5 %: the base value of 3.0 % for a level from flights with assumed mass, plus 0.5 points because most messages have no temperature, plus 1 point because the residuals of the fit change with Mach.

## Checks

Result of `uv run neuralfuel check-model models/b744/<file>.pt` (the checks of a model of a new type, see "Quality check of a model of a new type" in [`docs/federated.md`](../../docs/federated.md)). The deviation from the grey box is 100 |ln F - ln F_grey box| at 200,000 powered states over the type envelope. The report-only rows give it in the data coverage and in the whole model coverage (50,000 states each); they have no limits.

| check | `nf-b744-osint` | `nf-b744-osint-xs` |
|---|---|---|
| deviation from the grey box, mean (%) | 0.27 | 0.38 |
| deviation from the grey box, 99 % quantile (%) | 1.35 | 2.15 |
| deviation from the grey box in the data coverage, mean (%, report only) | 0.09 | 0.16 |
| deviation from the grey box in the data coverage, 99 % quantile (%, report only) | 0.25 | 0.57 |
| deviation from the grey box in the model coverage, mean (%, report only) | 0.27 | 0.38 |
| deviation from the grey box in the model coverage, 99 % quantile (%, report only) | 1.29 | 2.15 |
| largest violation rate of P1 to P3, P6, P7 (%) | 0.05 | 0.17 |
| change of the cruise fuel level against the grey box (%) | 0.11 | 0.12 |
| mean change of the Mach sensitivity against the grey box | 0.031 | 0.044 |
| `check-model` | passed, warnings: mach_max | passed, warnings: teacher_p99, mach_max |

## Data coverage and model coverage

The coverage is the same for both sizes (entry `coverage` of the model file and `neuralfuel_coverage` of the ONNX metadata). The accuracy statement holds in the data coverage. In the model coverage only, the model is physically consistent, but not tested by data: use it with care. See "Coverage" in [`../README.md`](../README.md).

Data coverage, data source fuel totals. The evidence is cruise only: it has no climb and no descent states. The ranges are the 1 % to 99 % quantiles of the run means of about 820 runs, rounded outward. The evidence has no temperature (share of runs with a temperature 0.01): the data coverage has no limit of the ISA deviation.

| variable | level flight (cruise) |
|---|---|
| Mach | 0.810 to 0.870 |
| pressure altitude (ft) | 29,000 to 41,000 |
| mass (kg) | 253,000 to 362,000 |
| W/delta (t) | 1,025 to 1,670 |
| ISA deviation (K) | no limit (no temperature in the evidence) |

Cruise maxima (99 % quantiles of the runs): W/delta 1,670 t, lift coefficient 0.63.

Model coverage, the region of the physical constraints, bounded by the aircraft limits. Climb is here, not in the data coverage.

| variable | range |
|---|---|
| Mach | 0.45 to 0.92 (MMO) |
| CAS (kt) | 180 to 375 (VMO) |
| pressure altitude (ft) | 10,000 to 45,100 |
| mass (kg) | 181,500 to 396,893 |
| ISA deviation (K) | -15 to +25 |
| energy rate eps | -0.005 to 0.08 |
| sin_gamma, acc_in (each) | -0.08 to 0.08 |
| geometric vertical speed (ft/min) | -300 and more (no descent) |

The distillation also used states of an assumed operation of the settings file (`distil_operation` of the run record). They are a training input, not a coverage; the limits of the checks were set on them.

## Limits

- Use this model with care. It is the weakest OSINT-tier model.
- The mass of the flights comes from a fleet fallback value, not from a reference of the type. This part of the systematic uncertainty is 6.5 %. The total of 7.7 % is the largest of all OSINT-tier models and near 8 %, the limit above which no model is built.
- The engine is not known: the model is for all engines of the type.
- The residuals of the fit change with Mach, so the cruise fuel error has one extra point.
- The drag shape of the type changed much between aerox 0.5 and 0.7 (aerox 0.7 adds the drag rise near the cruise Mach). The networks follow the steeper grey box less well: the xs size deviates from it by 2.15 % at the 99 % quantile, above the warning limit of 2 %.
- Not valid in descent. The grey box has the ICAO idle fuel flow as its floor, which is too low in flight.
- The shape of the fuel flow (the change with Mach, altitude, mass and energy rate) comes from the grey box: the aerox drag model and one engine law. No flight-recorder data was used. The fuel totals fix only the level.
- Clean configuration only. The accuracy statement holds in the data coverage, which is cruise only. Climb and the other states in the model coverage only are physically consistent, but not tested by data; outside the model coverage the models are not valid. Check states with `predict(model, x, coverage=True)`.
