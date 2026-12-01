# A320 models

This folder holds the shared neuralfuel models of the A320:

- `load("a320")` selects the CFM56-5B recorder model. The sections from “Files” to “Limits” describe this fit.
- Three ACARS models (`osint`) cover all engines together, CFM56-5B and V2500. Use `load("a320", tier="osint")` for the pooled model, or add `engine="cfm56_5b"` or `engine="v2500"` for a specific family. [ACARS model files and results](#osint-tier-models)

For the recorder model, all numbers below come from the run record (`.run.json`) and the validation report (`.validation.json`), unless stated otherwise. How to use the models: [`docs/use.md`](../../docs/use.md) and [`examples/`](../../examples/README.md). The inputs, the method and the tests are explained in [`docs/model.md`](../../docs/model.md) and [`docs/validation.md`](../../docs/validation.md).

## Files

| file | content | load |
|---|---|---|
| `nf-a320-cfm56_5b.pt` | standard size, PyTorch weights with the standardization, the temperature rule, the aircraft settings and the coverage; tier `recorder` | `neuralfuel.model.load("a320")` |
| `nf-a320-cfm56_5b.onnx` | the same network as ONNX; the aircraft settings and the coverage are in the metadata | `onnxruntime.InferenceSession("models/a320/nf-a320-cfm56_5b.onnx")`, or CasADi: `neuralfuel.inference.casadi_function("models/a320/nf-a320-cfm56_5b.onnx")` |
| `nf-a320-cfm56_5b.run.json` | run record: training settings, data counts, coverage, weights hash | JSON |
| `nf-a320-cfm56_5b.validation.json` | validation report on the test split | JSON |

```python
from neuralfuel.model import load
from neuralfuel.inference import fuel_flow

model = load("a320")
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
state = ca.MX.sym("x", 1, 6)
fuel = ca.Function("fuel", [state], [ca.exp(f(state))])  # kg/h
float(fuel(x))  # at the state x above
```

The SHA-256 of the weights (`neuralfuel.model.state_hash`) is in `weights_sha256` of the run record and in `model.weights_sha256` of the validation report:

| model | weights SHA-256 |
|---|---|
| `nf-a320-cfm56_5b` | `195512e0bd5ec50b2aa1dc92a65dfdc222981f24baa5037d91245665c5ad202e` |

## Model

| | `nf-a320-cfm56_5b` |
|---|---|
| aircraft type | A320 |
| engine family | CFM56-5B |
| network | 3 hidden layers of 64 softplus units |
| weights | 8,769 |
| temperature rule | fixed, exponent 0.5 |
| training | from scratch, 19,500 update steps, seeds 0, 1, 2; the seed with the lowest validation loss is kept: seed 2 (validation loss 0.001844) |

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

| constraint | weight | condition | violations: all / inside |
|---|---|---|---|
| P1 | 0.001 | fuel flow convex in Mach at powered states | 1.56 / 0.00 |
| P2 | 0.001 | fuel flow increases with mass at powered states | 5.80 / 0.00 |
| P3 | 0.001 | fuel flow increases with energy rate | 12.68 / 0.00 |
| P6 | 0.001 | M d ln F / dM >= 1.1 at the MMO, 30,000 ft to the ceiling | 0.00 |
| P7 | 0.01 | in level flight from Mach 0.70 to the MMO, d ln F / dM >= d ln D / dM of the aerox drag model (aerox 0.3, A320) at fixed W/delta, lift coefficient up to 1.1 x 0.678 | 1.35 |

P2 is tested and trained only at powered states. The required thrust is T = D + W eps, so below a limit descent angle (for the A320 at eps of about -0.03 to -0.05) it decreases with mass until the engines reach idle, and the fuel flow measured in descent can decrease with mass.

P7 follows from F = TSFC x D in steady level flight: TSFC does not decrease with Mach, so the Mach slope of fuel flow is at least that of drag. The P7 settings, the aerox version and the SHA-256 of the drag-slope table are in the `.pt` file (`constraints.drag_rise`), in the run record (`drag_rise`) and in the validation report (`constraint_settings.drag_rise`). The smallest margin d ln F / dM - d ln D / dM on the P7 grid is -0.35; the smallest M d ln F / dM at the MMO is 1.61.

Aircraft settings: MMO 0.82, VMO 350 kt, mass 42,600 to 78,000 kg, altitude 10,000 to 39,800 ft, wing area 122.0 m². These are the aerox values for the A320 with CFM56-5B engines. They are in the `.pt` file (entry `aircraft`), in the ONNX metadata (`neuralfuel_aircraft`), in the run record (`aircraft`) and in the validation report (`model.aircraft`). The wing area is also in every copy of the data coverage (`wing_area_m2`).

## Training data

- 1 Hz flight-recorder data of one A320 dataset with two aircraft.
- Flights split in time order: 875 for training, 109 for validation (early stopping), 110 for the test.
- Clean configuration only: flaps and slats retracted, speed brake retracted, landing gear up and locked, CAS of 180 kt or more. The samples were decoded from the raw recorder parameters with an adapter that is not part of the package: `clean` is True when the flap code is 0 and the CONF 1 bit (slats extended with flaps retracted) is 0, `speedbrake` is True when spoiler 2 is deflected more than 5 deg on both sides, and `gear_down` is True when the landing gear is not up and locked. `prep` removed the speed-brake and gear-down samples.
- The packaged example adapter `example_a320` does not apply these filters: its flap code reads 0 in CONF 1 and it has no speed-brake or gear flags (see [`docs/data.md`](../../docs/data.md), section "Adapters").
- 10 s blocks: 520,973 for training, 67,273 for validation, 69,933 for the test. Steady 300 s cruise windows: 5,866 for training, 874 for validation, 750 for the test.

The data stays with its owner. Only the model files and the aggregate records are shared.

## Data coverage and model coverage

Both the checkpoint (`coverage`) and the ONNX metadata (`neuralfuel_coverage`) record the coverage. The accuracy of the next section holds in the data coverage. In the model coverage only, the model is physically consistent, but not tested by data: use it with care. See "Coverage" in [`../README.md`](../README.md).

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

| phase | blocks | MAPE | rRMSE | bias |
|---|---|---|---|---|
| all | 69,933 | 2.42 | 4.39 | +0.26 |
| climb | 14,678 | 1.26 | 2.02 | +0.17 |
| level | 45,967 | 1.83 | 2.71 | +0.01 |
| descent | 9,288 | 7.18 | 10.12 | +1.62 |
| cruise | 44,689 | 1.76 | 2.44 | +0.00 |

| test | Recorder |
|---|---|
| trip fuel, 110 flights: median absolute error | 0.37 % |
| trip fuel: mean bias / median bias | +0.07 % / +0.07 % |
| steady windows, 750: MAPE / rRMSE / bias | 0.77 % / 0.96 % / +0.10 % |

With surveillance-quality inputs (Mach rounded to 0.004, pressure altitude to 25 ft, groundspeed to 1 kt), the MAPE of all test blocks is 2.53 %.

## Cruise Mach sensitivity

s = d ln F / dM at zero energy rate, mean over the cells of W/delta by Mach with at least 30 steady windows (20 cells), from the validation report. W/delta is the mass divided by the ISA pressure ratio, in tonnes. The comparison with AeroX below uses another definition: the median of s over its grid of cruise states. The Mach of maximum specific air range is computed at the conditions of the best-supported cell of each W/delta.

| W/delta (t) | s | best-range Mach |
|---|---|---|
| 239.9 | 1.461 | 0.745 |
| 270.9 | 1.353 | 0.767 |
| 288.5 | 1.236 | 0.774 |
| 303.2 | 1.242 | 0.778 |
| mean of supported cells | 1.334 | |

Speed-change pairs (steady windows of one flight, at most 200 ft apart, at least 0.015 Mach apart): on the test and validation splits, 93 pairs of 11 flights, the slope of the predicted against the measured change of ln F is 0.924, with a correlation of 0.971. The test split alone has 37 pairs of 6 flights (slope 0.840).

## Comparison with AeroX

The recorder network is evaluated against the AeroX 0.8 CFM56-5B calibration on the same grid at ISA +5 K, with constant speed at each state. A ratio above 1 means NeuralFuel predicts higher total fuel flow. The grid samples the model envelope. For accuracy against measured flow, see [recorder test errors](#accuracy-on-the-test-split).

```sh
uv run neuralfuel compare --model models/a320/nf-a320-cfm56_5b.pt
```

| Phase | Grid states | Within recorder data coverage | Median ratio | 5th–95th percentile |
|---|---:|---:|---:|---:|
| Cruise | 2,150 | 229 | 1.035 | 0.990–1.125 |
| Climb | 1,090 | 0 | 1.004 | 0.816–1.152 |
| Descent | 1,090 | 0 | 1.532 | 1.172–1.802 |

Median cruise Mach sensitivity (d ln F / dM) is 1.192 for the recorder model and 1.075 for AeroX. The median of the pointwise NeuralFuel/AeroX sensitivity ratios is 1.085.

The table gives the Mach number with the highest specific air range at ISA +5 K. A dagger (†) marks a result outside the recorder data coverage. An asterisk (*) marks a search bound, where the grid cannot establish an interior optimum.

| Altitude (ft) | Mass (kg) | Recorder | AeroX |
|---:|---:|---:|---:|
| 27,000 | 42,600 | 0.600\*† | 0.600\*† |
| 27,000 | 60,300 | 0.640 | 0.658 |
| 27,000 | 78,000 | 0.712† | 0.752† |
| 32,000 | 42,600 | 0.600\*† | 0.614† |
| 32,000 | 60,300 | 0.726 | 0.740 |
| 32,000 | 78,000 | 0.756† | 0.778† |
| 38,000 | 42,600 | 0.722† | 0.710† |
| 38,000 | 60,300 | 0.778 | 0.778 |
| 38,000 | 78,000 | 0.782† | 0.784† |

Best-range Mach of the recorder model in level flight at ISA +10 K (search MMO - 0.22 to the MMO, step 0.001; with the fixed temperature rule the result is the same at ISA). These values are not in the validation report; they come from the recorder checkpoint. `!`: the state is outside the data coverage (`neuralfuel.support.coverage_of` gives `model`); all states of this table are inside the model coverage. On a grid of cruise states from 29,000 to 39,800 ft and 42.6 to 78 t (1,971 states with a lift coefficient at Mach 0.78 not above 1.1 x 0.678), no best-range Mach is above 0.80.

| mass (t) | altitude (ft) | Recorder |
|---|---|---|
| 56 | 33,000 | 0.722 |
| 56 | 35,000 | 0.747 |
| 56 | 37,000 | 0.763 |
| 56 | 39,000 | 0.775 |
| 56 | 39,800 | 0.779! |
| 62 | 33,000 | 0.743 |
| 62 | 35,000 | 0.762 |
| 62 | 37,000 | 0.774 |
| 62 | 39,000 | 0.783! |
| 62 | 39,800 | 0.786! |
| 68 | 33,000 | 0.755 |
| 68 | 35,000 | 0.769 |
| 68 | 37,000 | 0.779! |
| 68 | 39,000 | 0.786! |
| 68 | 39,800 | 0.788! |

## Limits

- Clean configuration only: flaps and slats retracted, speed brake retracted, landing gear up. The model does not cover take-off, approach and landing configurations.
- Descent error is about 7 % (MAPE), much higher than in climb and level flight.
- The temperature exponent 0.5 is provisional. It is fixed, not learned. The temperature test shows no change of the best-range Mach between ISA -20 K and +20 K by construction, and the data coverage covers only ISA deviations of about +3 K to +19 K.
- The model comes from one dataset with two aircraft. Other aircraft, engines and operations can differ.
- The high-Mach behaviour above the data Mach limit (0.786 in level flight) comes from the aerox drag model and the assumption that TSFC does not decrease with Mach (constraint P7), not from data. The same holds for the condition P6 at the MMO.
- The accuracy above holds in the data coverage. In the model coverage only, the model follows the physical constraints but lacks validation against data; predictions outside model coverage are extrapolations. Check states with `predict(model, x, coverage=True)`.

## OSINT-tier models

Each ACARS model uses measured fuel burn to learn how much fuel an aircraft needs to maintain steady flight and how much extra it needs to climb or accelerate. Clean climb and cruise are supported within the model’s coverage. Descent is experimental. Below −300 ft/min the model returns a fuel-flow estimate with the coverage label `outside`. [Training method](../../docs/training.md#direct-acars-interval-training)

Training, validation and test sets contain different aircraft. Counts in parentheses are aircraft per phase. Load-sheet share is the fraction of training intervals with a reported zero-fuel weight. The error tables give mean absolute percentage error (MAPE) against measured burn, weighting either each test interval or each test aircraft equally.

### All engines

Load this model with `load("a320", tier="osint")`.

| Phase | Train intervals (aircraft) | Validation intervals (aircraft) | Test intervals (aircraft) | Load-sheet share |
|---|---:|---:|---:|---:|
| Climb | 20,627 (111) | 4,362 (25) | 4,190 (19) | 1.2% |
| Cruise | 57,927 (135) | 12,283 (27) | 12,659 (27) | 0.3% |
| Descent | 11,977 (113) | 2,636 (28) | 2,531 (24) | 0.0% |

| Phase | Interval-weighted MAPE | Aircraft-weighted MAPE |
|---|---:|---:|
| Climb | 14.1% | 11.1% |
| Cruise | 11.6% | 9.0% |
| Descent (experimental) | 26.7% | 20.6% |

[PyTorch](nf-a320-osint.pt) · [ONNX](nf-a320-osint.onnx) · [Training record](nf-a320-osint.run.json) · [Model checks](nf-a320-osint.check.json)

### CFM56-5B

Load this model with `load("a320", tier="osint", engine="cfm56_5b")`.

| Phase | Train intervals (aircraft) | Validation intervals (aircraft) | Test intervals (aircraft) | Load-sheet share |
|---|---:|---:|---:|---:|
| Climb | 9,257 (78) | 2,193 (15) | 1,919 (14) | 2.4% |
| Cruise | 36,238 (79) | 8,213 (16) | 7,522 (17) | 0.4% |
| Descent | 5,459 (83) | 1,231 (19) | 1,098 (15) | 0.0% |

| Phase | Interval-weighted MAPE | Aircraft-weighted MAPE |
|---|---:|---:|
| Climb | 14.7% | 11.7% |
| Cruise | 12.1% | 10.8% |
| Descent (experimental) | 30.8% | 32.2% |

[PyTorch](nf-a320-cfm56_5b-osint.pt) · [ONNX](nf-a320-cfm56_5b-osint.onnx) · [Training record](nf-a320-cfm56_5b-osint.run.json) · [Model checks](nf-a320-cfm56_5b-osint.check.json)

### V2500

Load this model with `load("a320", tier="osint", engine="v2500")`.

| Phase | Train intervals (aircraft) | Validation intervals (aircraft) | Test intervals (aircraft) | Load-sheet share |
|---|---:|---:|---:|---:|
| Climb | 10,052 (26) | 2,275 (5) | 2,097 (4) | 0.0% |
| Cruise | 17,640 (45) | 3,924 (9) | 3,601 (9) | 0.0% |
| Descent | 6,026 (26) | 1,347 (5) | 1,191 (4) | 0.0% |

| Phase | Interval-weighted MAPE | Aircraft-weighted MAPE |
|---|---:|---:|
| Climb | 17.5% | 15.9% |
| Cruise | 16.1% | 10.8% |
| Descent (experimental) | 19.9% | 17.3% |

[PyTorch](nf-a320-v2500-osint.pt) · [ONNX](nf-a320-v2500-osint.onnx) · [Training record](nf-a320-v2500-osint.run.json) · [Model checks](nf-a320-v2500-osint.check.json)

### Independent A320 CFM56-5B recorder comparison

All models below were evaluated on the same clean-flight recorder test blocks at or above 10,000 ft. Climb has 12,669 blocks, cruise 44,689 and descent 7,170. The table gives pointwise MAPE over all selected blocks, including those outside the ACARS coverage. The ACARS models used no recorder labels for fitting.

| Model | Climb | Cruise | Descent |
|---|---:|---:|---:|
| Joint ACARS | 6.30% | 1.96% | 22.81% |
| Conventional direct MLP, standard | 8.10% | 2.94% | 38.35% |
| [AeroX 0.8 cruise-calibrated correction factor](https://github.com/open-aviation/aerox/blob/main/docs/fuel.md) | 1.98% | 2.13% | 42.96% |
| Recorder standard | 1.23% | 1.76% | 7.03% |

The joint ACARS fit uses seed 41. Descent remains experimental despite the improvement on these two recorder aircraft.

### Interpreting coverage

The run record reports the central 98% of training interval midpoints for each input and phase. Temperature can be reconstructed from ISA when a report lacks it. Cruise inputs use zero vertical speed and acceleration. Climb and descent use endpoint differences, which can hide changes in thrust or level segments between reports. Held-out burn is integrated along the observed path where available and from the report endpoints otherwise.

The check record includes the observed shape-constraint violations and the ONNX comparison. The model metadata leaves pointwise cruise error and systematic uncertainty unquantified. [Coverage and inference](../../docs/use.md#coverage)

## Acropole distilled

Experimental NeuralFuel model for the **CFM56-5B4/P** reference engine. Acropole’s QAR training fleet included the A320. This three-layer network learned from Acropole predictions on synthetic, still-air climb, near-level and descent states. It estimates total aircraft fuel flow in kg/h through the NeuralFuel `fuel_flow` function.

### Load the model

```python
from neuralfuel.model import load

model = load("a320", tier="acropole")
```

[PyTorch weights](nf-a320-acropole.pt) · [ONNX export](nf-a320-acropole.onnx) · [Training and test report](nf-a320-acropole.json)

### Agreement with Acropole

The table gives the sum of absolute fuel-flow differences divided by the sum of Acropole fuel flow (WAPE) on held-out synthetic states. Near-level states have pressure-altitude rates within ±180 ft/min.

| Phase | Test states | WAPE |
|---|---:|---:|
| All phases | 16,384 | 5.81% |
| Climb | 5,375 | 6.06% |
| Near-level | 5,647 | 4.29% |
| Descent | 5,362 | 8.43% |

On 110 A320 CFM56-5B flights, mean absolute percentage error against recorder measurements was **2.59% in climb, 3.72% in cruise and 14.59% in descent**. The comparison uses clean-flight blocks at or above 10,000 ft. Overlap with Acropole’s original training flights is unknown. [Measured-flight results](acropole-validation.md)

### Training envelope and physical checks

The sampler covered pressure altitudes from 10,000 to 41,100 ft and masses of approximately 47.1 to 78.0 tonnes. It limited speed to Mach 0.82 and 350 kt calibrated airspeed. Temperature ranged from ISA −12 to ISA +18 K. These bounds describe the synthetic flight states used for distillation.

The model passed the Mach curvature, mass, climb-rate and acceleration checks. The maximum operating Mach constraint applies from 30,000 ft to the ceiling. The high-Mach drag-rise check passed at all 5,663 sampled test states. [Physical constraints and training method](../../docs/acropole.md#which-physical-constraints-do-the-students-obey)
