# B77W GE90-115B models

This folder holds the OSINT-tier neuralfuel models of the Boeing 777-300ER with GE90-115B engines. They are models of the `osint` tier: the shape of the fuel flow comes from physics and the level from fuel totals in public ACARS messages; no flight-recorder data was used. They are valid in climb and cruise, not in descent. The OSINT tier, the accuracy statement and the table of all models are explained in [`../README.md`](../README.md). How to use the models: [`docs/use.md`](../../docs/use.md).

All numbers below come from the files of each model (`.pt`, `.run.json`, `.check.json`), except the evidence and the parts of the accuracy statement, which come from the fit of the level.

`load` gives an `OsintTierWarning` once per file when it takes an OSINT-tier model by default; `tier="osint"` loads it without the warning.

## Files

| file | content | load |
|---|---|---|
| `nf-b77w-ge90_115b-osint.pt` | standard size, PyTorch weights with the standardization, the temperature rule, the aircraft settings, the coverage, the tier `osint`, the accuracy statement and the settings of the grey box | `neuralfuel.model.load("b77w")` |
| `nf-b77w-ge90_115b-osint.onnx` | the same network as ONNX; the settings and the accuracy statement are in the metadata | onnxruntime or `neuralfuel.inference.casadi_function("models/b77w/nf-b77w-ge90_115b-osint.onnx")` |
| `nf-b77w-ge90_115b-osint.run.json` | run record of the distillation: settings, grey box, coverage, box of the assumed operation, weights hash | JSON |
| `nf-b77w-ge90_115b-osint.check.json` | result of the checks of a model of a new type (`check-model` without `--base`), written by `release-osint` | JSON |
| `nf-b77w-ge90_115b-osint-xs.*` | the same four files for the `xs` size | `neuralfuel.model.load("b77w", size="xs")` |

```python
from neuralfuel.inference import fuel_flow
from neuralfuel.model import load

model = load("b77w")  # OsintTierWarning, once per file
fuel_flow(model, mach=0.83, alt_ft=32000, mass_kg=297000, sat_k=229.8)  # kg/h, ISA +5 K
```

The state of the example is the median flown cruise state of the evidence (Mach, pressure altitude and mass) at the ISA deviation in the middle of the range of the assumed operation; it is inside the data coverage.

The SHA-256 of the weights (`neuralfuel.model.state_hash`) is in `weights_sha256` of the run record:

| model | weights SHA-256 |
|---|---|
| `nf-b77w-ge90_115b-osint` | `e89952c7577acb63d28b1a605ac5a16bb7eb9e9313f605ec14a414ef42cb6ce0` |
| `nf-b77w-ge90_115b-osint-xs` | `57cc5da229c215df822c86e5bbc4de00ab740a0222a5ab707a00a0ff62a7e215` |

## Model

| | `nf-b77w-ge90_115b-osint` | `nf-b77w-ge90_115b-osint-xs` |
|---|---|---|
| aircraft type | B77W | B77W |
| engine family | GE90-115B | GE90-115B |
| network | 3 hidden layers of 64 softplus units | 3 hidden layers of 32 softplus units |
| weights | 8,769 | 2,337 |
| temperature rule | fixed, exponent 0.5 | fixed, exponent 0.5 |
| training | distilled from the grey box, 19,500 update steps, seed 0, validation loss 5.33e-05 | distilled from the grey box, 19,500 update steps, seed 0, validation loss 8.42e-05 |

The grey box (see "Grey box" in [`docs/model.md`](../../docs/model.md)) uses the drag model of aerox 0.7 (the drag of this type is the same in aerox 0.7.1) and the engine constants of the GE90-115B from the ICAO engine databank table of aerox (2 engines). Its fitted level is +1.5 % on these constants (`teacher.level` 0.0149 in the model file).

Aircraft settings: MMO 0.89, VMO 330 kt, mass 167,800 to 351,534 kg, altitude 10,000 to 43,100 ft, wing area 427.0 m². These are the aerox values of the type. The training used the physical constraints P1 to P3, P6 and P7; the drag-rise term P7 uses the drag model of aerox 0.7.

## Evidence

The level comes from the fuel totals of flights with known mass: 484 flights of 16 aircraft. The level from the 5,297 flights with assumed mass differs by +0.6 points. The difference is larger than their combined statistical uncertainty, so half of it is in the systematic uncertainty.

## Accuracy statement

The same for both sizes. The systematic uncertainty is the uncertainty of the fuel-flow level: a bias of the same percentage at every state, which does not average out over many flights. The cruise fuel error is the error of the cruise fuel flow at one state. The meaning of the values is explained in [`../README.md`](../README.md).

| key | value |
|---|---|
| `cruise_fuel_error_pct` | 3.0 |
| `systematic_uncertainty_pct` | 3.9 |
| `valid_phases` | climb, cruise |

The parts of the systematic uncertainty (%, combined as the root of the sum of squares):

| part | % |
|---|---|
| statistical error of the fit | 0.8 |
| mass of the flights | 0.0 |
| temperature | 1.2 |
| fuel totals | 1.2 |
| engine mix | 0.0 |
| fleet (operator groups) | 3.4 |
| half the difference of the two kinds of evidence | 0.3 |
| total | 3.9 |

The cruise fuel error is 3.0 %: the base value of 2.5 % for a level from flights with known mass, plus 0.5 points because most messages have no temperature.

## Checks

Result of `uv run neuralfuel check-model models/b77w/<file>.pt` (the checks of a model of a new type, see "Quality check of a model of a new type" in [`docs/federated.md`](../../docs/federated.md)). The deviation from the grey box is 100 |ln F - ln F_grey box| at 200,000 powered states over the type envelope. The report-only rows give it in the data coverage (47,718 states) and in the whole model coverage (50,000 states); they have no limits. The check draws 50,000 states in the data coverage and does not count the states outside the model coverage.

| check | `nf-b77w-ge90_115b-osint` | `nf-b77w-ge90_115b-osint-xs` |
|---|---|---|
| deviation from the grey box, mean (%) | 0.21 | 0.26 |
| deviation from the grey box, 99 % quantile (%) | 0.87 | 1.08 |
| deviation from the grey box in the data coverage, mean (%, report only) | 0.09 | 0.08 |
| deviation from the grey box in the data coverage, 99 % quantile (%, report only) | 0.26 | 0.20 |
| deviation from the grey box in the model coverage, mean (%, report only) | 0.21 | 0.26 |
| deviation from the grey box in the model coverage, 99 % quantile (%, report only) | 0.88 | 1.10 |
| largest violation rate of P1 to P3, P6, P7 (%) | 0.04 | 0.27 |
| change of the cruise fuel level against the grey box (%) | 0.02 | 0.04 |
| mean change of the Mach sensitivity against the grey box | 0.036 | 0.063 |
| `check-model` | passed | passed |

## Data coverage and model coverage

The coverage is the same for both sizes (entry `coverage` of the model file and `neuralfuel_coverage` of the ONNX metadata). The accuracy statement holds in the data coverage. In the model coverage only, the model is physically consistent, but not tested by data: use it with care. See "Coverage" in [`../README.md`](../README.md).

Data coverage, data source fuel totals. The evidence is cruise only: it has no climb and no descent states. The ranges are the 1 % to 99 % quantiles of the run means of about 530 runs, rounded outward. The evidence has no temperature (share of runs with a temperature 0.00): the data coverage has no limit of the ISA deviation.

| variable | level flight (cruise) |
|---|---|
| Mach | 0.820 to 0.850 |
| pressure altitude (ft) | 28,000 to 36,000 |
| mass (kg) | 233,000 to 340,000 |
| W/delta (t) | 900 to 1,185 |
| ISA deviation (K) | no limit (no temperature in the evidence) |

Cruise maxima (99 % quantiles of the runs): W/delta 1,185 t, lift coefficient 0.56.

Model coverage, the region of the physical constraints, bounded by the aircraft limits. Climb is here, not in the data coverage.

| variable | range |
|---|---|
| Mach | 0.45 to 0.89 (MMO) |
| CAS (kt) | 180 to 330 (VMO) |
| pressure altitude (ft) | 10,000 to 43,100 |
| mass (kg) | 167,800 to 351,534 |
| ISA deviation (K) | -15 to +25 |
| energy rate eps | -0.005 to 0.08 |
| sin_gamma, acc_in (each) | -0.08 to 0.08 |
| geometric vertical speed (ft/min) | -300 and more (no descent) |

The distillation also used states of an assumed operation of the settings file (`distil_operation` of the run record). They are a training input, not a coverage; the limits of the checks were set on them.

## Limits

- The best-range Mach of the grey box is 0.822; the flown Mach is 0.830.
- Not valid in descent. The grey box has the ICAO idle fuel flow as its floor, which is too low in flight.
- The shape of the fuel flow (the change with Mach, altitude, mass and energy rate) comes from the grey box: the aerox drag model and one engine law. No flight-recorder data was used. The fuel totals fix only the level.
- Clean configuration only. The accuracy statement holds in the data coverage, which is cruise only. Climb and the other states in the model coverage only are physically consistent, but not tested by data; outside the model coverage the models are not valid. Check states with `predict(model, x, coverage=True)`.
