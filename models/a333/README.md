# A333 models

This folder holds the OSINT-tier neuralfuel models of the Airbus A330-300, for all engines of the type. They are models of the `osint` tier: the shape of the fuel flow comes from physics and the level from fuel totals in public ACARS messages; no flight-recorder data was used. They are valid in climb and cruise, not in descent. The OSINT tier, the accuracy statement and the table of all models are explained in [`../README.md`](../README.md). How to use the models: [`docs/use.md`](../../docs/use.md).

All numbers below come from the files of each model (`.pt`, `.run.json`, `.check.json`), except the evidence and the parts of the accuracy statement, which come from the fit of the level.

`load` gives an `OsintTierWarning` once per file when it takes an OSINT-tier model by default; `tier="osint"` loads it without the warning.

## Files

| file | content | load |
|---|---|---|
| `nf-a333-osint.pt` | standard size, PyTorch weights with the standardization, the temperature rule, the aircraft settings, the coverage, the tier `osint`, the accuracy statement and the settings of the grey box | `neuralfuel.model.load("a333")` |
| `nf-a333-osint.onnx` | the same network as ONNX; the settings and the accuracy statement are in the metadata | onnxruntime or `neuralfuel.inference.casadi_function("models/a333/nf-a333-osint.onnx")` |
| `nf-a333-osint.run.json` | run record of the distillation: settings, grey box, coverage, box of the assumed operation, weights hash | JSON |
| `nf-a333-osint.check.json` | result of the checks of a model of a new type (`check-model` without `--base`), written by `release-osint` | JSON |
| `nf-a333-osint-xs.*` | the same four files for the `xs` size | `neuralfuel.model.load("a333", size="xs")` |

```python
from neuralfuel.inference import fuel_flow
from neuralfuel.model import load

model = load("a333")  # OsintTierWarning, once per file
fuel_flow(
    model, mach=0.815, alt_ft=37000, mass_kg=185000, sat_k=221.7
)  # kg/h, ISA +5 K
```

The state of the example is the median flown cruise state of the evidence (Mach, pressure altitude and mass) at the ISA deviation in the middle of the range of the assumed operation; it is inside the data coverage.

The SHA-256 of the weights (`neuralfuel.model.state_hash`) is in `weights_sha256` of the run record:

| model | weights SHA-256 |
|---|---|
| `nf-a333-osint` | `73eefc9c2f9a94849d8e3f83a0b1d8aa6c9808316f208e4d03f82cf48b5292e1` |
| `nf-a333-osint-xs` | `1c91fd43bf7c3c39028e05a98f2070cd6c5f8582f75d0f951f1682e409d329b9` |

## Model

| | `nf-a333-osint` | `nf-a333-osint-xs` |
|---|---|---|
| aircraft type | A333 | A333 |
| engine family | all engines of the type (no engine family) | all engines of the type (no engine family) |
| network | 3 hidden layers of 64 softplus units | 3 hidden layers of 32 softplus units |
| weights | 8,769 | 2,337 |
| temperature rule | fixed, exponent 0.5 | fixed, exponent 0.5 |
| training | distilled from the grey box, 19,500 update steps, seed 0, validation loss 4.2e-05 | distilled from the grey box, 19,500 update steps, seed 0, validation loss 5.85e-05 |

The grey box (see "Grey box" in [`docs/model.md`](../../docs/model.md)) uses the drag model of aerox 0.7 (the drag of this type is the same in aerox 0.7.1) and the engine constants of the Trent 772 from the ICAO engine databank table of aerox (2 engines). Its fitted level is +9.6 % on these constants (`teacher.level` 0.0919 in the model file).

Aircraft settings: MMO 0.86, VMO 330 kt, mass 122,780 to 242,000 kg, altitude 10,000 to 41,450 ft, wing area 363.0 m². These are the aerox values of the type. The training used the physical constraints P1 to P3, P6 and P7; the drag-rise term P7 uses the drag model of aerox 0.7.

## Evidence

The level comes from the fuel totals of flights with known mass: 60 flights of 17 aircraft. The level from the 3,717 flights with assumed mass differs by -3.5 points. The difference is larger than their combined statistical uncertainty, so half of it is in the systematic uncertainty.

## Accuracy statement

The same for both sizes. The systematic uncertainty is the uncertainty of the fuel-flow level: a bias of the same percentage at every state, which does not average out over many flights. The cruise fuel error is the error of the cruise fuel flow at one state. The meaning of the values is explained in [`../README.md`](../README.md).

| key | value |
|---|---|
| `cruise_fuel_error_pct` | 3.0 |
| `systematic_uncertainty_pct` | 3.7 |
| `valid_phases` | climb, cruise |

The parts of the systematic uncertainty (%, combined as the root of the sum of squares):

| part | % |
|---|---|
| statistical error of the fit | 0.8 |
| mass of the flights | 0.0 |
| temperature | 1.2 |
| fuel totals | 1.2 |
| engine mix | 0.6 |
| fleet (operator groups) | 2.5 |
| half the difference of the two kinds of evidence | 1.7 |
| total | 3.7 |

The cruise fuel error is 3.0 %: the base value of 2.5 % for a level from flights with known mass, plus 0.5 points because most messages have no temperature.

## Checks

Result of `uv run neuralfuel check-model models/a333/<file>.pt` (the checks of a model of a new type, see "Quality check of a model of a new type" in [`docs/federated.md`](../../docs/federated.md)). The deviation from the grey box is 100 |ln F - ln F_grey box| at 200,000 powered states over the type envelope. The report-only rows give it in the data coverage and in the whole model coverage (50,000 states each); they have no limits.

| check | `nf-a333-osint` | `nf-a333-osint-xs` |
|---|---|---|
| deviation from the grey box, mean (%) | 0.26 | 0.28 |
| deviation from the grey box, 99 % quantile (%) | 1.15 | 1.08 |
| deviation from the grey box in the data coverage, mean (%, report only) | 0.14 | 0.22 |
| deviation from the grey box in the data coverage, 99 % quantile (%, report only) | 0.37 | 0.59 |
| deviation from the grey box in the model coverage, mean (%, report only) | 0.26 | 0.28 |
| deviation from the grey box in the model coverage, 99 % quantile (%, report only) | 1.14 | 1.07 |
| largest violation rate of P1 to P3, P6, P7 (%) | 0.02 | 0.15 |
| change of the cruise fuel level against the grey box (%) | 0.06 | 0.07 |
| mean change of the Mach sensitivity against the grey box | 0.077 | 0.087 |
| `check-model` | passed | passed, warnings: mach_mean |

## Data coverage and model coverage

The coverage is the same for both sizes (entry `coverage` of the model file and `neuralfuel_coverage` of the ONNX metadata). The accuracy statement holds in the data coverage. In the model coverage only, the model is physically consistent, but not tested by data: use it with care. See "Coverage" in [`../README.md`](../README.md).

Data coverage, data source fuel totals. The evidence is cruise only: it has no climb and no descent states. The ranges are the 1 % to 99 % quantiles of the run means of about 80 runs, rounded outward. The evidence has no temperature (share of runs with a temperature 0.00): the data coverage has no limit of the ISA deviation.

| variable | level flight (cruise) |
|---|---|
| Mach | 0.770 to 0.840 |
| pressure altitude (ft) | 32,000 to 40,000 |
| mass (kg) | 148,000 to 217,000 |
| W/delta (t) | 685 to 990 |
| ISA deviation (K) | no limit (no temperature in the evidence) |

Cruise maxima (99 % quantiles of the runs): W/delta 990 t, lift coefficient 0.57.

Model coverage, the region of the physical constraints, bounded by the aircraft limits. Climb is here, not in the data coverage.

| variable | range |
|---|---|
| Mach | 0.45 to 0.86 (MMO) |
| CAS (kt) | 180 to 330 (VMO) |
| pressure altitude (ft) | 10,000 to 41,450 |
| mass (kg) | 122,780 to 242,000 |
| ISA deviation (K) | -15 to +25 |
| energy rate eps | -0.005 to 0.08 |
| sin_gamma, acc_in (each) | -0.08 to 0.08 |
| geometric vertical speed (ft/min) | -300 and more (no descent) |

The distillation also used states of an assumed operation of the settings file (`distil_operation` of the run record). They are a training input, not a coverage; the limits of the checks were set on them.

## Limits

- The model is for all engines of the type (mixed engines).
- The two kinds of evidence differ: the level from flights with known mass, which the model uses, is 3.5 points above the level from flights with assumed mass. Half of the difference is in the systematic uncertainty. The A332 model has the same problem (4.7 points). The cause is in the mass data, not in the drag model.
- The A332 and A333 models use different kinds of evidence, so their levels are not directly comparable.
- Not valid in descent. The grey box has the ICAO idle fuel flow as its floor, which is too low in flight.
- The shape of the fuel flow (the change with Mach, altitude, mass and energy rate) comes from the grey box: the aerox drag model and one engine law. No flight-recorder data was used. The fuel totals fix only the level.
- Clean configuration only. The accuracy statement holds in the data coverage, which is cruise only. Climb and the other states in the model coverage only are physically consistent, but not tested by data; outside the model coverage the models are not valid. Check states with `predict(model, x, coverage=True)`.
