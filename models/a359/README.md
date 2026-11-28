# A359 Trent XWB models

This folder holds the open-tier neuralfuel models of the Airbus A350-900 with Trent XWB engines. They are models of the `open` tier: the shape of the fuel flow comes from physics and the level from fuel totals in public ACARS messages; no flight-recorder data was used. They are valid in climb and cruise, not in descent. The open tier, the accuracy statement and the table of all models are explained in [`../README.md`](../README.md). How to use the models: [`docs/use.md`](../../docs/use.md).

All numbers below come from the files of each model (`.pt`, `.run.json`, `.check.json`), except the evidence and the parts of the accuracy statement, which come from the fit of the level.

`load` gives an `OpenTierWarning` once per file when it takes an open-tier model by default; `tier="open"` loads it without the warning.

## Files

| file | content | load |
|---|---|---|
| `nf-a359-trent_xwb-open.pt` | standard size, PyTorch weights with the standardization, the temperature rule, the aircraft settings, the valid envelope, the tier `open`, the accuracy statement and the settings of the grey box | `neuralfuel.model.load("a359")` |
| `nf-a359-trent_xwb-open.onnx` | the same network as ONNX; the settings and the accuracy statement are in the metadata | onnxruntime or `neuralfuel.inference.casadi_function("models/a359/nf-a359-trent_xwb-open.onnx")` |
| `nf-a359-trent_xwb-open.run.json` | run record of the distillation: settings, grey box, envelope, weights hash | JSON |
| `nf-a359-trent_xwb-open.check.json` | result of the checks of a model of a new type (`check-model` without `--base`), written by `release-open` | JSON |
| `nf-a359-trent_xwb-open-xs.*` | the same four files for the `xs` size | `neuralfuel.model.load("a359", size="xs")` |

```python
from neuralfuel.inference import fuel_flow
from neuralfuel.model import load

model = load("a359")  # OpenTierWarning, once per file
fuel_flow(model, mach=0.85, alt_ft=38000, mass_kg=224000, sat_k=220.7)  # kg/h, ISA +4 K
```

The state of the example is the median flown cruise state of the evidence (Mach, pressure altitude and mass) at the ISA deviation in the middle of the level-flight range of the envelope; it is inside the valid envelope.

The SHA-256 of the weights (`neuralfuel.model.state_hash`) is in `weights_sha256` of the run record:

| model | weights SHA-256 |
|---|---|
| `nf-a359-trent_xwb-open` | `5a369fcaa11f99f857bef221ce54b0dd6945530622f108a5a190100cbbed6192` |
| `nf-a359-trent_xwb-open-xs` | `f03a135d66ab4b4cefa806ae22ad0cd2f45c425be50cc1dbf81180eb9172c2d5` |

## Model

| | `nf-a359-trent_xwb-open` | `nf-a359-trent_xwb-open-xs` |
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

Result of `uv run neuralfuel check-model models/a359/<file>.pt` (the checks of a model of a new type, see "Quality check of a model of a new type" in [`docs/federated.md`](../../docs/federated.md)). The deviation from the grey box is 100 |ln F - ln F_grey box| at 200,000 powered states over the type envelope.

| check | `nf-a359-trent_xwb-open` | `nf-a359-trent_xwb-open-xs` |
|---|---|---|
| deviation from the grey box, mean (%) | 0.21 | 0.23 |
| deviation from the grey box, 99 % quantile (%) | 0.96 | 1.06 |
| largest violation rate of P1 to P3, P6, P7 (%) | 0.01 | 0.09 |
| change of the cruise fuel level against the grey box (%) | 0.01 | 0.01 |
| mean change of the Mach sensitivity against the grey box | 0.118 | 0.094 |
| `check-model` | passed, warnings: mach_mean, best_mach | passed, warnings: mach_mean, best_mach |

`best_mach` warns because its value is above the warning limit of 0.01125 (below the fail limit of 0.01625): the best-range Mach of the model differs from that of the grey box by at most 0.012 (standard) and 0.013 (xs), at the 18 of 20 evaluated cruise grid points where the optimum of the grey box is inside the envelope.

## Valid envelope

The envelope is the same for both sizes. It is the envelope of the assumed operation of the settings file, not of measured flight data (1 % to 99 % quantiles of the states of climb and cruise). It has no descent states.

| variable | climb | level (cruise) |
|---|---|---|
| Mach | 0.544 to 0.890 | 0.835 to 0.864 |
| pressure altitude (ft) | 10,296 to 37,764 | 35,053 to 39,948 |
| mass (kg) | 182,202 to 270,720 | 182,261 to 270,773 |
| ISA deviation (K) | -3.8 to 12.3 | -3.8 to 12.3 |

Cruise maxima: W/delta 1,461.6 t, lift coefficient 0.652.

## Limits

- The Mach response agrees with the messages over the flown Mach range. The best-range Mach of the grey box is 0.848; the flown Mach is 0.850. For the flights with assumed mass, the median residual of the fit in each Mach band of 0.01 from Mach 0.81 to 0.86 is between -0.6 % and +1.3 % (with aerox 0.7 it was between -1.1 % and +2.7 %).
- The messages cover only Mach 0.845 to 0.854 (5 % to 95 %), so they cannot test the Mach response away from Mach 0.85. The Mach sensitivity of the grey box at the flown cruise states (d ln F / dM 1.19) is the lowest of the wide-body models (the others have 1.35 to 1.90).
- Not valid in descent. The grey box has the ICAO idle fuel flow as its floor, which is too low in flight.
- The shape of the fuel flow (the change with Mach, altitude, mass and energy rate) comes from the grey box: the aerox drag model and one engine law. No flight-recorder data was used. The fuel totals fix only the level.
- Clean configuration only. The models are not valid outside the stored envelope. Check states with `predict(model, x, outside=True)` or `neuralfuel.support.in_envelope`.
