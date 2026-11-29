# A320 models

This folder holds the shared neuralfuel models of the A320:

- two `recorder` models with CFM56-5B engines, trained on flight-recorder data: `nf-a320-cfm56_5b` and `nf-a320-cfm56_5b-xs`. `load("a320")` takes the standard size. The sections from "Files" to "Limits" describe these models.
- four `osint` models, made without flight-recorder data: `nf-a320-cfm56_5b-osint` and `nf-a320-v2500-osint`, each in two sizes. `load("a320", tier="osint", engine="cfm56_5b")` or `load("a320", tier="osint", engine="v2500")` takes them without a warning; `load("a320", engine="v2500")` takes the V2500 model with the `OsintTierWarning`, because the folder has no V2500 recorder model. The section "OSINT-tier models" describes them; the OSINT tier is explained in [`../README.md`](../README.md).

For the recorder models, all numbers below come from the run record (`.run.json`) and the validation report (`.validation.json`) of each model, unless stated otherwise. How to use the models: [`docs/use.md`](../../docs/use.md) and [`examples/`](../../examples/README.md). The inputs, the method and the tests are explained in [`docs/model.md`](../../docs/model.md) and [`docs/validation.md`](../../docs/validation.md).

## Files

| file | content | load |
|---|---|---|
| `nf-a320-cfm56_5b.pt` | standard size, PyTorch weights with the standardization, the temperature rule, the aircraft settings and the coverage; tier `recorder` | `neuralfuel.model.load("a320")` |
| `nf-a320-cfm56_5b.onnx` | the same network as ONNX; the aircraft settings and the coverage are in the metadata | `onnxruntime.InferenceSession("models/a320/nf-a320-cfm56_5b.onnx")`, or CasADi: `neuralfuel.inference.casadi_function("models/a320/nf-a320-cfm56_5b.onnx")` |
| `nf-a320-cfm56_5b.run.json` | run record: training settings, data counts, coverage, weights hash | JSON |
| `nf-a320-cfm56_5b.validation.json` | validation report on the test split | JSON |
| `nf-a320-cfm56_5b-xs.*` | the same four files for the `xs` size | `neuralfuel.model.load("a320", size="xs")` |

```python
from neuralfuel.model import load
from neuralfuel.inference import fuel_flow

model = load("a320")  # from the repository root; size="xs" for the small size
fuel_flow(model, mach=0.78, alt_ft=37000, mass_kg=62000, sat_k=225.0)  # kg/h
```

The ONNX file takes the six inputs below. At 37,000 ft pressure altitude the ISA pressure ratio delta is 0.2138 (`neuralfuel.atmos.isa_delta(37000)`); theta is SAT / 288.15 K.

```python
import numpy as np
import onnxruntime as ort

from neuralfuel import atmos

sess = ort.InferenceSession("models/a320/nf-a320-cfm56_5b.onnx")
delta = atmos.isa_delta(37000.0)  # 0.2138
x = np.array(
    [[0.78, np.log(delta), np.log(62000), 0.0, 0.0, np.log(225.0 / atmos.T0)]],
    np.float32,
)
ln_ff = sess.run(None, {"x": x})[0]  # ln of fuel flow in kg/h, shape (1, 1)
np.exp(ln_ff)  # kg/h
```

```python
import casadi as ca

from neuralfuel.inference import casadi_function

f = casadi_function("models/a320/nf-a320-cfm56_5b.onnx")  # needs uv sync --group casadi
xs = ca.MX.sym("x", 1, 6)
fuel = ca.Function("fuel", [xs], [ca.exp(f(xs))])  # kg/h
float(fuel(x))  # at the state x above
```

The SHA-256 of the weights (`neuralfuel.model.state_hash`) is in `weights_sha256` of the run record and in `model.weights_sha256` of the validation report:

| model | weights SHA-256 |
|---|---|
| `nf-a320-cfm56_5b` | `195512e0bd5ec50b2aa1dc92a65dfdc222981f24baa5037d91245665c5ad202e` |
| `nf-a320-cfm56_5b-xs` | `c55a238ac31bae26c669bc58abb4e4159b4df5f1eee55accebe0f573b66ee0ce` |

## Model

| | `nf-a320-cfm56_5b` | `nf-a320-cfm56_5b-xs` |
|---|---|---|
| aircraft type | A320 | A320 |
| engine family | CFM56-5B | CFM56-5B |
| network | 3 hidden layers of 64 softplus units | 3 hidden layers of 32 softplus units |
| weights | 8,769 | 2,337 |
| temperature rule | fixed, exponent 0.5 | fixed, exponent 0.5 |
| training | from scratch, 19,500 update steps, seeds 0, 1, 2; the seed with the lowest validation loss is kept: seed 2 (validation loss 0.001844) | same: seed 0 (validation loss 0.001944) |

Inputs, in this order (array `x` of shape (n, 6)):

| input | definition | unit |
|---|---|---|
| `mach` | Mach number | - |
| `ln_delta` | ln of the ISA pressure ratio at the pressure altitude | - |
| `ln_m` | ln of the mass | mass in kg |
| `sin_gamma` | geometric vertical speed / true airspeed | - |
| `acc_in` | (groundspeed / true airspeed) x (d groundspeed / dt) / g | - |
| `ln_theta` | ln of SAT / 288.15 K | - |

Output: `ln_fuel_flow`, ln of the total fuel flow of both engines in kg/h.

Physical constraints of the training (see "Loss and physical constraints" in [`docs/model.md`](../../docs/model.md)), with the violation rates of the validation report (%). P1 to P3: on the regular constraint grid of the model coverage, all states and inside the training data support; P1 and P2 only at powered states (energy rate eps >= -0.005). P6 and P7: on their own grids (P6 at the MMO; P7 in level flight, a violation is d ln F / dM below d ln D / dM - 0.05):

| constraint | weight | condition | standard: all / inside | xs: all / inside |
|---|---|---|---|---|
| P1 | 0.001 | fuel flow convex in Mach at powered states | 1.56 / 0.00 | 0.00 / 0.00 |
| P2 | 0.001 | fuel flow increases with mass at powered states | 5.80 / 0.00 | 0.01 / 0.00 |
| P3 | 0.001 | fuel flow increases with energy rate | 12.68 / 0.00 | 0.14 / 0.00 |
| P6 | 0.001 | M d ln F / dM >= 1.1 at the MMO, 30,000 ft to the ceiling | 0.00 | 0.00 |
| P7 | 0.01 | in level flight from Mach 0.70 to the MMO, d ln F / dM >= d ln D / dM of the aerox drag model (aerox 0.3, A320) at fixed W/delta, lift coefficient up to 1.1 x 0.678 | 1.35 | 1.80 |

P2 is tested and trained only at powered states. The required thrust is T = D + W eps, so below a limit descent angle (for the A320 at eps of about -0.03 to -0.05) it decreases with mass until the engines reach idle, and the fuel flow measured in descent can decrease with mass. The P2 violations of the earlier models inside the data support were all in this region.

P7 follows from F = TSFC x D in steady level flight: TSFC does not decrease with Mach, so the Mach slope of fuel flow is at least that of drag. The P7 settings, the aerox version and the SHA-256 of the drag-slope table are in the `.pt` file (`constraints.drag_rise`), in the run record (`drag_rise`) and in the validation report (`constraint_settings.drag_rise`). The smallest margin d ln F / dM - d ln D / dM on the P7 grid is -0.35 (standard) and -0.55 (xs); the smallest M d ln F / dM at the MMO is 1.61 and 1.44.

Aircraft settings: MMO 0.82, VMO 350 kt, mass 42,600 to 78,000 kg, altitude 10,000 to 39,800 ft, wing area 122.0 m². These are the aerox values for the A320 with CFM56-5B engines. They are in the `.pt` file (entry `aircraft`), in the ONNX metadata (`neuralfuel_aircraft`), in the run record (`aircraft`) and in the validation report (`model.aircraft`). The wing area is also in every copy of the data coverage (`wing_area_m2`).

## Training data

- 1 Hz flight-recorder data of one A320 dataset with two aircraft.
- Flights split in time order: 875 for training, 109 for validation (early stopping), 110 for the test.
- Clean configuration only: flaps and slats retracted, speed brake retracted, landing gear up and locked, CAS of 180 kt or more. The samples were decoded from the raw recorder parameters with an adapter that is not part of the package: `clean` is True when the flap code is 0 and the CONF 1 bit (slats extended with flaps retracted) is 0, `speedbrake` is True when spoiler 2 is deflected more than 5 deg on both sides, and `gear_down` is True when the landing gear is not up and locked. `prep` removed the speed-brake and gear-down samples.
- The packaged example adapter `example_a320` does not apply these filters: its flap code reads 0 in CONF 1 and it has no speed-brake or gear flags (see [`docs/data.md`](../../docs/data.md), section "Adapters").
- 10 s blocks: 520,973 for training, 67,273 for validation, 69,933 for the test. Steady 300 s cruise windows: 5,866 for training, 874 for validation, 750 for the test.

The data stays with its owner. Only the model files and the aggregate records are shared.

## Data coverage and model coverage

The coverage is the same for both models (entry `coverage` of the model file and `neuralfuel_coverage` of the ONNX metadata). The accuracy of the next section holds in the data coverage. In the model coverage only, the model is physically consistent, but not tested by data: use it with care. See "Coverage" in [`../README.md`](../README.md).

Data coverage, data source training data. Each range is the 1 % to 99 % quantile of the training blocks of the phase. Phases: climb above +300 ft/min and descent below -300 ft/min geometric vertical speed, else level; cruise is level flight above 25,000 ft.

| variable | climb | level | descent |
|---|---|---|---|
| blocks | 106,995 | 338,505 | 75,473 |
| Mach | 0.339 to 0.780 | 0.445 to 0.786 | 0.322 to 0.779 |
| pressure altitude (ft) | 2,773 to 37,647 | 11,059 to 39,014 | 3,063 to 37,471 |
| mass (kg) | 52,189 to 71,160 | 51,982 to 68,807 | 50,294 to 65,590 |
| W/delta (t) | 65.9 to 300.9 | 87.6 to 317.4 | 61.7 to 280.0 |
| ISA deviation (K) | +6.8 to +18.7 | +2.8 to +16.6 | +7.3 to +18.5 |
| sin_gamma | 0.0084 to 0.1368 | -0.0023 to 0.0027 | -0.0947 to -0.0113 |
| acc_in | -0.0288 to 0.0744 | -0.0119 to 0.0119 | -0.0442 to 0.0313 |

Cruise maxima from the 5,866 training windows: W/delta 339.6 t, lift coefficient 0.678.

`predict(model, x, coverage=True)` gives the code `data`, `model` or `outside` of each state. Of the test blocks, 8.0 % are outside the data coverage (climb 6.8 %, level 8.6 %, descent 6.6 %), because the ranges are 1 % to 99 % quantiles. The data coverage takes precedence: the climb and descent blocks below 10,000 ft in the data are `data`, although the constraints do not apply there.

Model coverage, the region of the physical constraints, bounded by the aircraft limits:

| variable | range |
|---|---|
| Mach | 0.45 to 0.82 (MMO) |
| CAS (kt) | 180 to 350 (VMO) |
| pressure altitude (ft) | 10,000 to 39,800 |
| mass (kg) | 42,600 to 78,000 |
| ISA deviation (K) | -15 to +25 |
| energy rate eps | -0.08 to 0.08 |
| sin_gamma, acc_in (each) | -0.08 to 0.08 |

## Accuracy on the test split

Fuel flow of the 10 s blocks, in per cent of the measured value:

| phase | blocks | MAPE standard | rRMSE standard | bias standard | MAPE xs | rRMSE xs | bias xs |
|---|---|---|---|---|---|---|---|
| all | 69,933 | 2.42 | 4.39 | +0.26 | 2.52 | 4.50 | +0.06 |
| climb | 14,678 | 1.26 | 2.02 | +0.17 | 1.60 | 2.40 | -0.24 |
| level | 45,967 | 1.83 | 2.71 | +0.01 | 1.84 | 2.71 | -0.14 |
| descent | 9,288 | 7.18 | 10.12 | +1.62 | 7.34 | 10.34 | +1.48 |
| cruise | 44,689 | 1.76 | 2.44 | +0.00 | 1.77 | 2.46 | -0.16 |

| test | standard | xs |
|---|---|---|
| trip fuel, 110 flights: median absolute error | 0.37 % | 0.40 % |
| trip fuel: mean bias / median bias | +0.07 % / +0.07 % | -0.17 % / -0.21 % |
| steady windows, 750: MAPE / rRMSE / bias | 0.77 % / 0.96 % / +0.10 % | 0.74 % / 0.93 % / -0.05 % |

With surveillance-quality inputs (Mach rounded to 0.004, pressure altitude to 25 ft, groundspeed to 1 kt), the MAPE of all test blocks is 2.53 % (standard) and 2.62 % (xs).

## Cruise Mach sensitivity

s = d ln F / dM at zero energy rate, mean over the cells of W/delta by Mach with at least 30 steady windows (20 cells), from the validation report. W/delta is the mass divided by the ISA pressure ratio, in tonnes. The comparison with OpenAP below uses another definition: the median of s over its grid of cruise states. The Mach of maximum specific air range is computed at the conditions of the best-supported cell of each W/delta.

| W/delta (t) | s standard | s xs | best-range Mach standard | best-range Mach xs |
|---|---|---|---|---|
| 239.9 | 1.461 | 1.671 | 0.745 | 0.728 |
| 270.9 | 1.353 | 1.499 | 0.767 | 0.757 |
| 288.5 | 1.236 | 1.397 | 0.774 | 0.765 |
| 303.2 | 1.242 | 1.379 | 0.778 | 0.769 |
| mean of supported cells | 1.334 | 1.501 | | |

Speed-change pairs (steady windows of one flight, at most 200 ft apart, at least 0.015 Mach apart): on the test and validation splits, 93 pairs of 11 flights, the slope of the predicted against the measured change of ln F is 0.924 (standard) and 0.965 (xs), with a correlation of 0.971 and 0.991. The test split alone has 37 pairs of 6 flights (slope 0.840 and 0.875).

## Comparison with OpenAP

Output of `uv run --group reference neuralfuel compare --model models/a320/<name>.pt` (OpenAP A320). The ratio is model / OpenAP fuel flow on a grid of states inside the model coverage of the model: cruise above 25,000 ft, climb and descent at half the highest and the lowest energy rate of the model coverage. OpenAP sees the pressure, the static temperature, the Mach and the flight-path angle of each state (see "Comparison with reference models" in [`docs/federated.md`](../../docs/federated.md)). The grid uses the ISA deviation in the middle of the model coverage (+5 K). Most of the grid is outside the data coverage, so the ratios describe the model coverage, where the model is not tested by data.

| phase | states | median standard | 5 % to 95 % standard | median xs | 5 % to 95 % xs |
|---|---|---|---|---|---|
| cruise | 2,150 | 0.918 | 0.849 to 1.029 | 0.904 | 0.770 to 1.035 |
| climb | 1,090 | 0.881 | 0.773 to 1.066 | 0.903 | 0.777 to 1.043 |
| descent | 1,090 | 1.309 | 0.884 to 1.459 | 1.253 | 0.882 to 1.411 |

The cruise grid includes the states on the bounds of the model coverage (the lowest and the highest mass of the type).

Cruise Mach sensitivity d ln F / dM, median on the grid: 1.192 (standard) and 1.220 (xs), OpenAP 0.539. The median of the pointwise ratios model / OpenAP is 1.519 (standard) and 1.578 (xs).

Mach of maximum specific air range at ISA +5 K (search from MMO - 0.22 to the MMO; `*`: at the upper bound of the search, the MMO; `_`: at the lower bound of the search; `!`: outside the data coverage of the model, which ends at Mach 0.786 in level flight; `#`: outside the model coverage, which no Mach of this table is). A Mach with `!` is not tested by data; a Mach at a search bound is a limit of the search, not an optimum:

| altitude (ft) | mass (kg) | standard | xs | OpenAP |
|---|---|---|---|---|
| 27,000 | 42,600 | 0.600_! | 0.600_! | 0.606! |
| 27,000 | 60,300 | 0.640 | 0.646 | 0.724 |
| 27,000 | 78,000 | 0.712! | 0.696! | 0.820*! |
| 32,000 | 42,600 | 0.600_! | 0.622! | 0.680! |
| 32,000 | 60,300 | 0.726 | 0.710 | 0.812! |
| 32,000 | 78,000 | 0.756! | 0.734! | 0.820*! |
| 38,000 | 42,600 | 0.722! | 0.714! | 0.784! |
| 38,000 | 60,300 | 0.778 | 0.774 | 0.820*! |
| 38,000 | 78,000 | 0.782! | 0.766! | 0.820*! |

Best-range Mach of the models in level flight at ISA +10 K (search MMO - 0.22 to the MMO, step 0.001; with the fixed temperature rule the result is the same at ISA). These values are not in the validation reports; they come from the model files. `!`: the state is outside the data coverage (`neuralfuel.support.coverage_of` gives `model`); all states of this table are inside the model coverage. On a grid of cruise states from 29,000 to 39,800 ft and 42.6 to 78 t (1,971 states with a lift coefficient at Mach 0.78 not above 1.1 x 0.678), no best-range Mach is above 0.80 for either model.

| mass (t) | altitude (ft) | standard | xs |
|---|---|---|---|
| 56 | 33,000 | 0.722 | 0.708 |
| 56 | 35,000 | 0.747 | 0.734 |
| 56 | 37,000 | 0.763 | 0.758 |
| 56 | 39,000 | 0.775 | 0.779 |
| 56 | 39,800 | 0.779! | 0.787! |
| 62 | 33,000 | 0.743 | 0.726 |
| 62 | 35,000 | 0.762 | 0.747 |
| 62 | 37,000 | 0.774 | 0.766 |
| 62 | 39,000 | 0.783! | 0.783! |
| 62 | 39,800 | 0.786! | 0.789! |
| 68 | 33,000 | 0.755 | 0.735 |
| 68 | 35,000 | 0.769 | 0.751 |
| 68 | 37,000 | 0.779! | 0.766! |
| 68 | 39,000 | 0.786! | 0.779! |
| 68 | 39,800 | 0.788! | 0.784! |

OpenAP is a reference, not the truth. A BADA 4 comparison needs a licensed local BADA copy and is not included here.

## Limits

- Clean configuration only: flaps and slats retracted, speed brake retracted, landing gear up. The models do not cover take-off, approach and landing configurations.
- Descent error is about 7 % (MAPE), much higher than in climb and level flight.
- The temperature exponent 0.5 is provisional. It is fixed, not learned. The temperature test shows no change of the best-range Mach between ISA -20 K and +20 K by construction, and the data coverage covers only ISA deviations of about +3 K to +19 K.
- The models come from one dataset with two aircraft. Other aircraft, engines and operations can differ.
- The high-Mach behaviour above the data Mach limit (0.786 in level flight) comes from the aerox drag model and the assumption that TSFC does not decrease with Mach (constraint P7), not from data. The same holds for the condition P6 at the MMO.
- The accuracy above holds in the data coverage. In the model coverage only, the models are physically consistent, but not tested by data; outside the model coverage they are not valid. Check states with `predict(model, x, coverage=True)`.

## OSINT-tier models

The OSINT-tier models of the A320 have the shape of the fuel flow from physics and the level from fuel totals in public ACARS messages; no flight-recorder data was used. They are valid in climb and cruise, not in descent. With the recorder model in this folder, `load("a320")` and `load("a320", engine="cfm56_5b")` take the recorder model: give `tier="osint"` and the engine family. `load("a320", engine="v2500")` takes the V2500 OSINT-tier model with the `OsintTierWarning`. The numbers below come from the files of each model (`.pt`, `.run.json`, `.check.json`), except the evidence and the parts of the accuracy statement, which come from the fit of the level.

### CFM56-5B, OSINT tier

#### Files

| file | content | load |
|---|---|---|
| `nf-a320-cfm56_5b-osint.pt` | standard size, PyTorch weights with the standardization, the temperature rule, the aircraft settings, the coverage, the tier `osint`, the accuracy statement and the settings of the grey box | `neuralfuel.model.load("a320", tier="osint", engine="cfm56_5b")` |
| `nf-a320-cfm56_5b-osint.onnx` | the same network as ONNX; the settings and the accuracy statement are in the metadata | onnxruntime or `neuralfuel.inference.casadi_function("models/a320/nf-a320-cfm56_5b-osint.onnx")` |
| `nf-a320-cfm56_5b-osint.run.json` | run record of the distillation: settings, grey box, coverage, box of the assumed operation, weights hash | JSON |
| `nf-a320-cfm56_5b-osint.check.json` | result of the checks of a model of a new type (`check-model` without `--base`), written by `release-osint` | JSON |
| `nf-a320-cfm56_5b-osint-xs.*` | the same four files for the `xs` size | `neuralfuel.model.load("a320", tier="osint", engine="cfm56_5b", size="xs")` |

```python
from neuralfuel.inference import fuel_flow
from neuralfuel.model import load

model = load("a320", tier="osint", engine="cfm56_5b")
fuel_flow(model, mach=0.783, alt_ft=35000, mass_kg=65000, sat_k=224.8)  # kg/h, ISA +6 K
```

The state of the example is the median flown cruise state of the evidence (Mach, pressure altitude and mass) at the ISA deviation in the middle of the range of the assumed operation; it is inside the data coverage.

The SHA-256 of the weights (`neuralfuel.model.state_hash`) is in `weights_sha256` of the run record:

| model | weights SHA-256 |
|---|---|
| `nf-a320-cfm56_5b-osint` | `8ba35ef276cd9d9727f02cf14b1ed99ef1d2e40cc04bd8704a1dcf80685598a0` |
| `nf-a320-cfm56_5b-osint-xs` | `a5003033b625c8a45e6147b10f8d9cf9cf5d68f870d75ae4e802aaf10fc440a2` |

#### Model

| | `nf-a320-cfm56_5b-osint` | `nf-a320-cfm56_5b-osint-xs` |
|---|---|---|
| aircraft type | A320 | A320 |
| engine family | CFM56-5B | CFM56-5B |
| network | 3 hidden layers of 64 softplus units | 3 hidden layers of 32 softplus units |
| weights | 8,769 | 2,337 |
| temperature rule | fixed, exponent 0.5 | fixed, exponent 0.5 |
| training | distilled from the grey box, 19,500 update steps, seed 0, validation loss 1.17e-05 | distilled from the grey box, 19,500 update steps, seed 0, validation loss 3.44e-05 |

The grey box (see "Grey box" in [`docs/model.md`](../../docs/model.md)) uses the drag model of aerox 0.5 (the drag of this type is the same in aerox 0.7.1) and the engine constants of the CFM56-5B4 from the ICAO engine databank table of aerox (2 engines). Its fitted level is +20.7 % on these constants (`teacher.level` 0.1881 in the model file).

Aircraft settings: MMO 0.82, VMO 350 kt, mass 42,600 to 78,000 kg, altitude 10,000 to 39,800 ft, wing area 122.0 m². These are the aerox values of the type. The training used the physical constraints P1 to P3, P6 and P7; the drag-rise term P7 uses the drag model of aerox 0.5.

#### Evidence

The level comes from the fuel totals of flights with assumed mass: 15,173 flights of 112 aircraft. The level from the 59 flights with known mass differs by +0.7 points.

#### Accuracy statement

The same for both sizes. The systematic uncertainty is the uncertainty of the fuel-flow level: a bias of the same percentage at every state, which does not average out over many flights. The cruise fuel error is the error of the cruise fuel flow at one state. The meaning of the values is explained in [`../README.md`](../README.md).

| key | value |
|---|---|
| `cruise_fuel_error_pct` | 4.0 |
| `systematic_uncertainty_pct` | 2.9 |
| `valid_phases` | climb, cruise |

The parts of the systematic uncertainty (%, combined as the root of the sum of squares):

| part | % |
|---|---|
| statistical error of the fit | 0.3 |
| mass of the flights | 0.8 |
| temperature | 0.1 |
| fuel totals | 1.2 |
| engine mix | 0.0 |
| fleet (operator groups) | 2.5 |
| half the difference of the two kinds of evidence | 0.0 |
| total | 2.9 |

The cruise fuel error is 4.0 %: the base value of 3.0 % for a level from flights with assumed mass, plus 1 point because the residuals of the fit change with Mach.

#### Checks

Result of `uv run neuralfuel check-model models/a320/<file>.pt` (the checks of a model of a new type, see "Quality check of a model of a new type" in [`docs/federated.md`](../../docs/federated.md)). The deviation from the grey box is 100 |ln F - ln F_grey box| at 200,000 powered states over the type envelope. The report-only rows give it in the data coverage and in the whole model coverage (50,000 states each); they have no limits.

| check | `nf-a320-cfm56_5b-osint` | `nf-a320-cfm56_5b-osint-xs` |
|---|---|---|
| deviation from the grey box, mean (%) | 0.12 | 0.21 |
| deviation from the grey box, 99 % quantile (%) | 0.57 | 0.87 |
| deviation from the grey box in the data coverage, mean (%, report only) | 0.10 | 0.10 |
| deviation from the grey box in the data coverage, 99 % quantile (%, report only) | 0.36 | 0.41 |
| deviation from the grey box in the model coverage, mean (%, report only) | 0.12 | 0.21 |
| deviation from the grey box in the model coverage, 99 % quantile (%, report only) | 0.56 | 0.88 |
| largest violation rate of P1 to P3, P6, P7 (%) | 0.00 | 0.07 |
| change of the cruise fuel level against the grey box (%) | 0.02 | 0.01 |
| mean change of the Mach sensitivity against the grey box | 0.024 | 0.022 |
| `check-model` | passed | passed |

#### Data coverage and model coverage

The coverage is the same for both sizes (entry `coverage` of the model file and `neuralfuel_coverage` of the ONNX metadata). The accuracy statement holds in the data coverage. In the model coverage only, the model is physically consistent, but not tested by data: use it with care. See "Coverage" in [`../README.md`](../README.md).

Data coverage, data source fuel totals. The evidence is cruise only: it has no climb and no descent states. The ranges are the 1 % to 99 % quantiles of the run means of about 32,000 runs, rounded outward. The evidence has a temperature in 96 % of the runs; the ISA range comes from these runs.

| variable | level flight (cruise) |
|---|---|
| Mach | 0.750 to 0.800 |
| pressure altitude (ft) | 31,000 to 39,000 |
| mass (kg) | 60,000 to 73,000 |
| W/delta (t) | 228 to 336 |
| ISA deviation (K) | -3 to +14 |

Cruise maxima (99 % quantiles of the runs): W/delta 336 t, lift coefficient 0.63.

Model coverage, the region of the physical constraints, bounded by the aircraft limits. Climb is here, not in the data coverage.

| variable | range |
|---|---|
| Mach | 0.45 to 0.82 (MMO) |
| CAS (kt) | 180 to 350 (VMO) |
| pressure altitude (ft) | 10,000 to 39,800 |
| mass (kg) | 42,600 to 78,000 |
| ISA deviation (K) | -15 to +25 |
| energy rate eps | -0.005 to 0.08 |
| sin_gamma, acc_in (each) | -0.08 to 0.08 |
| geometric vertical speed (ft/min) | -300 and more (no descent) |

The distillation also used states of an assumed operation of the settings file (`distil_operation` of the run record). They are a training input, not a coverage; the limits of the checks were set on them.

#### Limits

- This folder also holds the recorder model of the A320 with CFM56-5B engines. At the cruise states of the comparison, the fuel flow of the OSINT-tier model is 0.997 times that of the recorder model (with the level from flights with known mass it would be 1.003). This is the only OSINT-tier model with a comparison against flight-recorder data.
- State by state, at 41 cruise states inside the data coverage of both models (level flight, ISA +6 K), the fuel flow of the OSINT-tier model differs from that of the recorder model by -0.35 % on average and from +0.4 % to -2.1 %. The OSINT-tier model is lower at the lower altitudes: the mean difference over the masses is -1.4 % at 33,000 ft, -0.3 % at 35,000 ft and +0.4 % at 38,000 ft. All states are inside the systematic uncertainty of ±2.9 % ([`examples/10_osint_tier.py`](../../examples/10_osint_tier.py)).
- Not valid in descent. The grey box has the ICAO idle fuel flow as its floor, which is too low in flight.
- The shape of the fuel flow (the change with Mach, altitude, mass and energy rate) comes from the grey box: the aerox drag model and one engine law. No flight-recorder data was used. The fuel totals fix only the level.
- Clean configuration only. The accuracy statement holds in the data coverage, which is cruise only. Climb and the other states in the model coverage only are physically consistent, but not tested by data; outside the model coverage the models are not valid. Check states with `predict(model, x, coverage=True)`.

### V2500, OSINT tier

#### Files

| file | content | load |
|---|---|---|
| `nf-a320-v2500-osint.pt` | standard size, PyTorch weights with the standardization, the temperature rule, the aircraft settings, the coverage, the tier `osint`, the accuracy statement and the settings of the grey box | `neuralfuel.model.load("a320", tier="osint", engine="v2500")` |
| `nf-a320-v2500-osint.onnx` | the same network as ONNX; the settings and the accuracy statement are in the metadata | onnxruntime or `neuralfuel.inference.casadi_function("models/a320/nf-a320-v2500-osint.onnx")` |
| `nf-a320-v2500-osint.run.json` | run record of the distillation: settings, grey box, coverage, box of the assumed operation, weights hash | JSON |
| `nf-a320-v2500-osint.check.json` | result of the checks of a model of a new type (`check-model` without `--base`), written by `release-osint` | JSON |
| `nf-a320-v2500-osint-xs.*` | the same four files for the `xs` size | `neuralfuel.model.load("a320", tier="osint", engine="v2500", size="xs")` |

```python
from neuralfuel.inference import fuel_flow
from neuralfuel.model import load

model = load("a320", tier="osint", engine="v2500")
fuel_flow(model, mach=0.783, alt_ft=35000, mass_kg=65000, sat_k=224.8)  # kg/h, ISA +6 K
```

The state of the example is the median flown cruise state of the evidence (Mach, pressure altitude and mass) at the ISA deviation in the middle of the range of the assumed operation; it is inside the data coverage.

The SHA-256 of the weights (`neuralfuel.model.state_hash`) is in `weights_sha256` of the run record:

| model | weights SHA-256 |
|---|---|
| `nf-a320-v2500-osint` | `0e61068cc62f2b34dacb03efc13af24764306ccf451dfd7b8cc7c8240f73b402` |
| `nf-a320-v2500-osint-xs` | `c8026f9642ffd11a0526c9c707f10d2bc5c7ae60aa0c276175abc48b8ba52618` |

#### Model

| | `nf-a320-v2500-osint` | `nf-a320-v2500-osint-xs` |
|---|---|---|
| aircraft type | A320 | A320 |
| engine family | V2500 | V2500 |
| network | 3 hidden layers of 64 softplus units | 3 hidden layers of 32 softplus units |
| weights | 8,769 | 2,337 |
| temperature rule | fixed, exponent 0.5 | fixed, exponent 0.5 |
| training | distilled from the grey box, 19,500 update steps, seed 0, validation loss 1.08e-05 | distilled from the grey box, 19,500 update steps, seed 0, validation loss 2.51e-05 |

The grey box (see "Grey box" in [`docs/model.md`](../../docs/model.md)) uses the drag model of aerox 0.5 (the drag of this type is the same in aerox 0.7.1) and the engine constants of the V2527-A5 from the ICAO engine databank table of aerox (2 engines). Its fitted level is +18.4 % on these constants (`teacher.level` 0.1687 in the model file).

Aircraft settings: MMO 0.82, VMO 350 kt, mass 42,600 to 78,000 kg, altitude 10,000 to 39,800 ft, wing area 122.0 m². These are the aerox values of the type. The training used the physical constraints P1 to P3, P6 and P7; the drag-rise term P7 uses the drag model of aerox 0.5.

#### Evidence

The level comes from the fuel totals of flights with assumed mass: 7,868 flights of 63 aircraft. No flights with known mass are in the evidence.

#### Accuracy statement

The same for both sizes. The systematic uncertainty is the uncertainty of the fuel-flow level: a bias of the same percentage at every state, which does not average out over many flights. The cruise fuel error is the error of the cruise fuel flow at one state. The meaning of the values is explained in [`../README.md`](../README.md).

| key | value |
|---|---|
| `cruise_fuel_error_pct` | 3.5 |
| `systematic_uncertainty_pct` | 3.8 |
| `valid_phases` | climb, cruise |

The parts of the systematic uncertainty (%, combined as the root of the sum of squares):

| part | % |
|---|---|
| statistical error of the fit | 0.4 |
| mass of the flights | 1.4 |
| temperature | 1.7 |
| fuel totals | 1.2 |
| engine mix | 0.0 |
| fleet (operator groups) | 2.8 |
| half the difference of the two kinds of evidence | 0.0 |
| total | 3.8 |

The cruise fuel error is 3.5 %: the base value of 3.0 % for a level from flights with assumed mass, plus 0.5 points because most messages have no temperature.

#### Checks

Result of `uv run neuralfuel check-model models/a320/<file>.pt` (the checks of a model of a new type, see "Quality check of a model of a new type" in [`docs/federated.md`](../../docs/federated.md)). The deviation from the grey box is 100 |ln F - ln F_grey box| at 200,000 powered states over the type envelope. The report-only rows give it in the data coverage and in the whole model coverage (50,000 states each); they have no limits.

| check | `nf-a320-v2500-osint` | `nf-a320-v2500-osint-xs` |
|---|---|---|
| deviation from the grey box, mean (%) | 0.14 | 0.22 |
| deviation from the grey box, 99 % quantile (%) | 0.65 | 0.96 |
| deviation from the grey box in the data coverage, mean (%, report only) | 0.11 | 0.13 |
| deviation from the grey box in the data coverage, 99 % quantile (%, report only) | 0.36 | 0.35 |
| deviation from the grey box in the model coverage, mean (%, report only) | 0.14 | 0.23 |
| deviation from the grey box in the model coverage, 99 % quantile (%, report only) | 0.65 | 0.95 |
| largest violation rate of P1 to P3, P6, P7 (%) | 0.00 | 0.02 |
| change of the cruise fuel level against the grey box (%) | 0.03 | 0.03 |
| mean change of the Mach sensitivity against the grey box | 0.008 | 0.009 |
| `check-model` | passed | passed |

#### Data coverage and model coverage

The coverage is the same for both sizes (entry `coverage` of the model file and `neuralfuel_coverage` of the ONNX metadata). The accuracy statement holds in the data coverage. In the model coverage only, the model is physically consistent, but not tested by data: use it with care. See "Coverage" in [`../README.md`](../README.md).

Data coverage, data source fuel totals. The evidence is cruise only: it has no climb and no descent states. The ranges are the 1 % to 99 % quantiles of the run means of about 14,000 runs, rounded outward. The evidence has no temperature (share of runs with a temperature 0.03): the data coverage has no limit of the ISA deviation.

| variable | level flight (cruise) |
|---|---|
| Mach | 0.695 to 0.805 |
| pressure altitude (ft) | 29,500 to 39,500 |
| mass (kg) | 59,000 to 70,000 |
| W/delta (t) | 208 to 335 |
| ISA deviation (K) | no limit (no temperature in the evidence) |

Cruise maxima (99 % quantiles of the runs): W/delta 335 t, lift coefficient 0.66.

Model coverage, the region of the physical constraints, bounded by the aircraft limits. Climb is here, not in the data coverage.

| variable | range |
|---|---|
| Mach | 0.45 to 0.82 (MMO) |
| CAS (kt) | 180 to 350 (VMO) |
| pressure altitude (ft) | 10,000 to 39,800 |
| mass (kg) | 42,600 to 78,000 |
| ISA deviation (K) | -15 to +25 |
| energy rate eps | -0.005 to 0.08 |
| sin_gamma, acc_in (each) | -0.08 to 0.08 |
| geometric vertical speed (ft/min) | -300 and more (no descent) |

The distillation also used states of an assumed operation of the settings file (`distil_operation` of the run record). They are a training input, not a coverage; the limits of the checks were set on them.

#### Limits

- At the cruise states of the comparison, the fuel flow of this model is 0.979 times that of the A320 CFM56-5B recorder model of this folder. The engines differ, so this ratio is not an error of the model.
- Not valid in descent. The grey box has the ICAO idle fuel flow as its floor, which is too low in flight.
- The shape of the fuel flow (the change with Mach, altitude, mass and energy rate) comes from the grey box: the aerox drag model and one engine law. No flight-recorder data was used. The fuel totals fix only the level.
- Clean configuration only. The accuracy statement holds in the data coverage, which is cruise only. Climb and the other states in the model coverage only are physically consistent, but not tested by data; outside the model coverage the models are not valid. Check states with `predict(model, x, coverage=True)`.
