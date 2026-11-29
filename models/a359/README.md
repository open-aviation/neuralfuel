# A359 Trent XWB models

This folder holds the OSINT-tier neuralfuel models of the Airbus A350-900 with Trent XWB engines. They are models of the `osint` tier: the shape of the fuel flow comes from physics and the level from fuel totals in public ACARS messages; no flight-recorder data was used. They are valid in climb and cruise, not in descent. The OSINT tier, the accuracy statement and the table of all models are explained in [`../README.md`](../README.md). How to use the models: [`docs/use.md`](../../docs/use.md).

All numbers below come from the files of each model (`.pt`, `.run.json`, `.check.json`), except the evidence and the parts of the accuracy statement, which come from the fit of the level.

`load` gives an `OsintTierWarning` once per file when it takes an OSINT-tier model by default; `tier="osint"` loads it without the warning.

## Files

| file | content | load |
|---|---|---|
| `nf-a359-trent_xwb-osint.pt` | standard size, PyTorch weights with the standardization, the temperature rule, the aircraft settings, the coverage, the tier `osint`, the accuracy statement and the settings of the grey box | `neuralfuel.model.load("a359")` |
| `nf-a359-trent_xwb-osint.onnx` | the same network as ONNX; the settings and the accuracy statement are in the metadata | onnxruntime or `neuralfuel.inference.casadi_function("models/a359/nf-a359-trent_xwb-osint.onnx")` |
| `nf-a359-trent_xwb-osint.run.json` | run record of the distillation: settings, grey box, coverage, box of the assumed operation, weights hash | JSON |
| `nf-a359-trent_xwb-osint.check.json` | result of the checks of a model of a new type (`check-model` without `--base`), written by `release-osint` | JSON |
| `nf-a359-trent_xwb-osint-xs.*` | the same four files for the `xs` size | `neuralfuel.model.load("a359", size="xs")` |

```python
from neuralfuel.inference import fuel_flow
from neuralfuel.model import load

model = load("a359")  # OsintTierWarning, once per file
fuel_flow(model, mach=0.85, alt_ft=38000, mass_kg=224000, sat_k=220.7)  # kg/h, ISA +4 K
```

The state of the example is the median flown cruise state of the evidence (Mach, pressure altitude and mass) at the ISA deviation in the middle of the range of the assumed operation; it is inside the data coverage.

The SHA-256 of the weights (`neuralfuel.model.state_hash`) is in `weights_sha256` of the run record:

| model | weights SHA-256 |
|---|---|
| `nf-a359-trent_xwb-osint` | `5a369fcaa11f99f857bef221ce54b0dd6945530622f108a5a190100cbbed6192` |
| `nf-a359-trent_xwb-osint-xs` | `f03a135d66ab4b4cefa806ae22ad0cd2f45c425be50cc1dbf81180eb9172c2d5` |

## Model

| | `nf-a359-trent_xwb-osint` | `nf-a359-trent_xwb-osint-xs` |
|---|---|---|
| aircraft type | A359 | A359 |
| engine family | Trent XWB | Trent XWB |
| network | 3 hidden layers of 64 softplus units | 3 hidden layers of 32 softplus units |
| weights | 8,769 | 2,337 |
| temperature rule | fixed, exponent 0.5 | fixed, exponent 0.5 |
| training | distilled from the grey box, 19,500 update steps, seed 0, validation loss 2.97e-05 | distilled from the grey box, 19,500 update steps, seed 0, validation loss 4.15e-05 |

The grey box (see "Grey box" in [`docs/model.md`](../../docs/model.md)) uses the drag model of aerox 0.7.1 and the engine constants of the Trent XWB-84 from the ICAO engine databank table of aerox (2 engines). Its fitted level is -7.0 % on these constants (`teacher.level` -0.0731 in the model file).

Aircraft settings: MMO 0.89, VMO 340 kt, mass 135,000 to 283,000 kg, altitude 10,000 to 43,100 ft, wing area 442.0 m². These are the aerox values of the type. The training used the physical constraints P1 to P3, P6 and P7; the drag-rise term P7 uses the drag model of aerox 0.7.1.

## Evidence

The level comes from the fuel totals of flights with known mass: 285 flights of 48 aircraft. The level from the 16,116 flights with assumed mass differs by +0.5 points.

## Accuracy statement

The same for both sizes. The systematic uncertainty is the uncertainty of the fuel-flow level: a bias of the same percentage at every state, which does not average out over many flights. The cruise fuel error is the error of the cruise fuel flow at one state. The meaning of the values is explained in [`../README.md`](../README.md).

| key | value |
|---|---|
| `cruise_fuel_error_pct` | 2.5 |
| `systematic_uncertainty_pct` | 2.3 |
| `valid_phases` | climb, cruise |

The parts of the systematic uncertainty (%, combined as the root of the sum of squares):

| part | % |
|---|---|
| statistical error of the fit | 0.5 |
| mass of the flights | 0.0 |
| temperature | 0.0 |
| fuel totals | 1.2 |
| engine mix | 0.0 |
| fleet (operator groups) | 1.9 |
| half the difference of the two kinds of evidence | 0.0 |
| total | 2.3 |

The cruise fuel error is the base value of 2.5 % for a level from flights with known mass.

## Checks

Result of `uv run neuralfuel check-model models/a359/<file>.pt` (the checks of a model of a new type, see "Quality check of a model of a new type" in [`docs/federated.md`](../../docs/federated.md)). The deviation from the grey box is 100 |ln F - ln F_grey box| at 200,000 powered states over the type envelope. The report-only rows give it in the data coverage and in the whole model coverage (50,000 states each); they have no limits.

| check | `nf-a359-trent_xwb-osint` | `nf-a359-trent_xwb-osint-xs` |
|---|---|---|
| deviation from the grey box, mean (%) | 0.21 | 0.23 |
| deviation from the grey box, 99 % quantile (%) | 0.96 | 1.06 |
| deviation from the grey box in the data coverage, mean (%, report only) | 0.15 | 0.09 |
| deviation from the grey box in the data coverage, 99 % quantile (%, report only) | 0.47 | 0.25 |
| deviation from the grey box in the model coverage, mean (%, report only) | 0.21 | 0.22 |
| deviation from the grey box in the model coverage, 99 % quantile (%, report only) | 0.98 | 1.06 |
| largest violation rate of P1 to P3, P6, P7 (%) | 0.01 | 0.09 |
| change of the cruise fuel level against the grey box (%) | 0.01 | 0.01 |
| mean change of the Mach sensitivity against the grey box | 0.118 | 0.094 |
| `check-model` | passed, warnings: mach_mean, best_mach | passed, warnings: mach_mean, best_mach |

`best_mach` warns because its value is above the warning limit of 0.01125 (below the fail limit of 0.01625): the best-range Mach of the model differs from that of the grey box by at most 0.012 (standard) and 0.013 (xs), at the 18 of 20 evaluated cruise grid points where the optimum of the grey box is inside the box of the assumed operation.

## Data coverage and model coverage

The coverage is the same for both sizes (entry `coverage` of the model file and `neuralfuel_coverage` of the ONNX metadata). The accuracy statement holds in the data coverage. In the model coverage only, the model is physically consistent, but not tested by data: use it with care. See "Coverage" in [`../README.md`](../README.md).

Data coverage, data source fuel totals. The evidence is cruise only: it has no climb and no descent states. The ranges are the 1 % to 99 % quantiles of the run means of about 600 runs, rounded outward. The evidence has a temperature in 100 % of the runs; the ISA range comes from these runs.

| variable | level flight (cruise) |
|---|---|
| Mach | 0.835 to 0.860 |
| pressure altitude (ft) | 32,500 to 41,000 |
| mass (kg) | 180,000 to 268,000 |
| W/delta (t) | 875 to 1,185 |
| ISA deviation (K) | -8 to +16 |

Cruise maxima (99 % quantiles of the runs): W/delta 1,185 t, lift coefficient 0.52.

Model coverage, the region of the physical constraints, bounded by the aircraft limits. Climb is here, not in the data coverage.

| variable | range |
|---|---|
| Mach | 0.45 to 0.89 (MMO) |
| CAS (kt) | 180 to 340 (VMO) |
| pressure altitude (ft) | 10,000 to 43,100 |
| mass (kg) | 135,000 to 283,000 |
| ISA deviation (K) | -15 to +25 |
| energy rate eps | -0.005 to 0.08 |
| sin_gamma, acc_in (each) | -0.08 to 0.08 |
| geometric vertical speed (ft/min) | -300 and more (no descent) |

The distillation also used states of an assumed operation of the settings file (`distil_operation` of the run record). They are a training input, not a coverage; the limits of the checks were set on them.

## Limits

- The Mach response agrees with the messages over the flown Mach range. The best-range Mach of the grey box is 0.848; the flown Mach is 0.850. For the flights with assumed mass, the median residual of the fit in each Mach band of 0.01 from Mach 0.81 to 0.86 is between -0.6 % and +1.3 % (with aerox 0.7 it was between -1.1 % and +2.7 %).
- The messages cover only Mach 0.845 to 0.854 (5 % to 95 %), so they cannot test the Mach response away from Mach 0.85. The Mach sensitivity of the grey box at the flown cruise states (d ln F / dM 1.19) is the lowest of the wide-body models (the others have 1.35 to 1.90).
- Not valid in descent. The grey box has the ICAO idle fuel flow as its floor, which is too low in flight.
- The shape of the fuel flow (the change with Mach, altitude, mass and energy rate) comes from the grey box: the aerox drag model and one engine law. No flight-recorder data was used. The fuel totals fix only the level.
- Clean configuration only. The accuracy statement holds in the data coverage, which is cruise only. Climb and the other states in the model coverage only are physically consistent, but not tested by data; outside the model coverage the models are not valid. Check states with `predict(model, x, coverage=True)`.
