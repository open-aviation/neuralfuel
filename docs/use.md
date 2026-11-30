# Use a model

This page shows how to use a model in Python, with ONNX and in CasADi, how to build the inputs from ADS-B or Mode S data, and how a tool should use the coverage of a model: the data coverage and the model coverage. The inputs and their units are in [model.md](model.md). Each section links to a runnable script in [`examples/`](../examples/README.md).

The Python snippets on this page run from the repository root in one Python session, in the order of the page (`uv run --group casadi python`).

## Python

`fuel_flow` takes flight conditions. `sin_gamma` is the geometric vertical speed divided by the true airspeed, and `acc_in` is (groundspeed / true airspeed) x (d groundspeed / dt) / g; both are 0 by default (steady level flight in still air). The arguments broadcast, so arrays give arrays.

```python
import numpy as np

from neuralfuel import atmos
from neuralfuel.inference import fuel_flow, predict
from neuralfuel.model import load

model = load("a320")  # or the path "models/a320/nf-a320-cfm56_5b.pt"
fuel_flow(model, mach=0.78, alt_ft=37000, mass_kg=62000, sat_k=225.0)  # kg/h, cruise
fuel_flow(
    model, mach=0.70, alt_ft=25000, mass_kg=65000, sat_k=250.0, sin_gamma=0.05
)  # climb

# the six inputs: Mach, ln delta, ln mass, sin_gamma, acc_in, ln theta
alt_ft, sat_k = 37000.0, 225.0
ln_delta = np.log(atmos.isa_delta(alt_ft))  # ISA pressure ratio at pressure altitude
ln_theta = np.log(sat_k / atmos.T0)  # theta = SAT / 288.15 K
x = np.array([[0.78, ln_delta, np.log(62000.0), 0.0, 0.0, ln_theta]])
ff, code = predict(model, x, coverage=True)  # kg/h and 'data', 'model' or 'outside'
```

`predict` also takes a DataFrame with the input columns. Example: [`examples/01_predict.py`](../examples/01_predict.py).

## Load a model

`neuralfuel.model.load(name, tier=None, engine=None, size=None, models=None, device="cpu")` takes the path of a model file or an ICAO type designator.

- A path of an existing file loads that file. `tier`, `engine` and `size` are then checks: a given value that differs from the file raises `ValueError`.
- Another name is a type designator, case-insensitive (`"a320"`, `"A320"`). `load` reads the metadata of the files `<models folder>/<type>/*.pt` and chooses one by it, not by the file name.

The models folder is the argument `models`, else the environment variable `NEURALFUEL_MODELS`, else the shared models. The package holds the shared models as `neuralfuel/models`. In a clone (an editable install) they are the folder `models/` of the repository. The folder does not depend on the current working directory. A models folder that does not exist raises `FileNotFoundError`.

The choice by type:

| argument | `None` | a value |
|---|---|---|
| `tier` | the `recorder` model; if the type (with `engine` given: that engine family) has none, the `osint` model with an `OsintTierWarning` | `"recorder"` or `"osint"`, no warning |
| `engine` | the only engine family of the chosen tier and size; with several, the model for all engines of the type (the file has no engine family); `ValueError` if the tier and size have no such model | an engine family such as `"cfm56_5b"`, or `""` for the model for all engines of the type |
| `size` | `"standard"` | `"standard"` or `"xs"` |

`load` chooses in this order: the engine family (if given), the tier, the size, then the engine family among the models of that tier and size.

The **main model** of a type is the model that `load("<type>")` gives with the default arguments.

A tier, engine family or size that the type does not have raises `ValueError` with the list of the available models. `load` does not fall back to another tier, engine family or size.

`neuralfuel.OsintTierWarning` is a `UserWarning`. `load` gives it once per model file (if a warnings filter turns it into an error, each such `load` raises it), with the estimated cruise fuel error, the systematic uncertainty (the uncertainty of the fuel-flow level) and the valid phases from the file (see "Tiers" in [model.md](model.md)):

```text
only an OSINT-tier model is available for TYPE ENGINE (FILE): estimated cruise fuel error unmeasured, systematic uncertainty not given, valid phases: climb, cruise; not valid: descent. Give tier='osint' to load it without this warning.
```

`model.tier` and `model.accuracy` hold the tier and the accuracy statement of a loaded model. `neuralfuel.model.list_models(models=None, type_=None)` lists the type, engine family, tier, size, accuracy statement, data source of the data coverage and path of every model in the folder; `uv run neuralfuel models` prints the same list.

```python
from neuralfuel.model import list_models

xs = load("a320", engine="cfm56_5b", size="xs")  # the recorder model
v2500 = load("a320", tier="osint", engine="v2500")  # an OSINT-tier model, no warning
[(m["engine"], m["tier"], m["size"]) for m in list_models(type_="a320")]
```

For shared OSINT models, `size="xs"` and `size="standard"` select the same compact joint fit. The two recorder sizes have different weights.

The shared models are `recorder` models of the A320 with CFM56-5B engines and `osint` models of 16 types: A319, A320 (CFM56-5B, V2500 and all engines), A20N (LEAP-1A, PW1100G and all engines), A321, A21N, A332, A333, A359, B737, B738, B739, B744, B772, B77W, B789 and B78X. All have the sizes standard and xs. The A320 folder has both tiers, so `load("a320")` and `load("a320", engine="cfm56_5b")` take the recorder model: the main model of the A320 is the recorder model for CFM56-5B engines. With `tier="osint"`, `load("a320", tier="osint")` takes the OSINT-tier model for all engines and `load("a320", tier="osint", engine="cfm56_5b")` the CFM56-5B OSINT-tier model. The folder has no V2500 recorder model, so `load("a320", engine="v2500")` takes the V2500 OSINT-tier model with the `OsintTierWarning`. The A20N has OSINT-tier models of two engine families and one for all engines, so `load("a20n")` takes the model for all engines; `engine="leap_1a"` or `engine="pw1100g"` takes the model of one engine family. For the other types `load("<type>")` takes the only OSINT-tier model of the type: the model of its engine family, or the model for all engines. These calls give the `OsintTierWarning`. Use the model of the engine family when the engine is known. The level of a model for all engines depends on the engine mix of its evidence. The accuracy statement and the limits of each model are in [`models/README.md`](../models/README.md) and in the model card of its folder.

The example prints cruise fuel flow and coverage for four ACARS models. For the A320 CFM56-5B it compares cruise predictions within both models’ data coverage, then varies the energy rate from descent through climb at constant speed. In the difference panels, positive values mean the ACARS model predicts more fuel flow than the recorder model. Dotted lines mark extrapolation. The model card reports errors against measured flow. [Runnable example](../examples/10_osint_tier.py) · [Comparison figure](img/osint_tier.png) · [A320 validation](../models/a320/README.md#independent-a320-cfm56-5b-recorder-comparison)

## Cruise performance

Specific air range (SAR) is true airspeed / fuel flow. [`examples/02_cruise_performance.py`](../examples/02_cruise_performance.py) computes it against Mach for the A320 recorder model at three masses and three altitudes, and the altitude of the largest SAR against mass. It uses level flight at ISA +10 K; with the fixed temperature rule, SAR at a fixed Mach does not depend on the temperature.

![Specific air range against Mach of the A320 recorder model at 31,000, 35,000 and 37,000 ft for 56, 62 and 68 t. Each curve is solid inside the data coverage and thin dashed inside the model coverage only, up to the MMO of 0.82, which a vertical line marks. A circle marks the largest specific air range of each curve. At 37,000 ft and 68 t the whole curve is dashed.](img/sar_mach.png)

Solid lines are inside the data coverage, thin dashed lines inside the model coverage only. At 37,000 ft and 68 t no state is in the data coverage: W/delta is 318.0 t, above the 99 % quantile of the level-flight blocks (317.4 t). The dashed parts are physically consistent, but no data tests them.

![Pressure altitude of the largest specific air range against mass. One line is the best altitude inside the data coverage, one the best altitude inside the model coverage. Horizontal lines mark the altitude limit of the data coverage (39,014 ft) and of the model coverage (39,800 ft); a sloped dashed line marks the W/delta limit of the data coverage (317 t).](img/best_altitude.png)

Inside the data coverage, the best state lies on a limit of the data coverage: the altitude limit of level flight for the light masses and the W/delta limit for the heavy masses. Its Mach (0.766 to 0.782) is below the Mach limit of level flight in the data (0.786). Inside the model coverage the best altitude is 500 to 1,500 ft higher, at the top of the search grid (39,500 ft) for the light masses. There the model is physically consistent, but not tested by data; above Mach 0.786 the shape of the curves comes from the drag-rise term P7 (aerox drag model and the assumption on TSFC), not from data. The figures come from `uv run --group examples examples/02_cruise_performance.py --plot --out-dir docs/img`.

## Inputs from ADS-B or Mode S data

Train on data where airspeed, temperature and mass are accurate, such as recorder data. Apply the trained model to ADS-B or Mode S data with `neuralfuel.inference.surveillance_inputs`. It builds the same six inputs from:

- the sample time (s), sorted within each track (for example at 1 s or 4 s steps);
- the barometric (pressure) altitude (ft);
- the groundspeed (kt);
- one airspeed: `cas_kt`, `tas_kt` or `mach`;
- the static air temperature (K), for example from a weather model;
- the mass (kg), an estimate;
- optionally a track label `track_id`.

The time step comes from the time differences inside each track (`neuralfuel.inference.track_segments`): a new segment starts at a new track, at a gap and at a change of the step, so tracks at different steps are each used at their own step. The vertical speed and the groundspeed rate come from a Savitzky-Golay filter (order 2) of about 21 s (`window_s`) inside each segment, at the step of the segment. Samples in segments shorter than the filter give NaN. The track angle and the reported vertical rate are not used.

```python
from neuralfuel.inference import surveillance_inputs

t = np.arange(0.0, 120.0, 4.0)  # s
alt = 30000.0 + 25.0 * t  # ft, climb at 1500 ft/min
xs = surveillance_inputs(
    t,
    alt,
    gs_kt=420.0,
    mass_kg=64000.0,
    sat_k=atmos.isa_temperature(alt) + 10.0,
    mach=0.74,
)
fuel_flow_kgh = predict(model, xs)
```

Do not train on surveillance-quality inputs. The surveillance-input test of the validation report shows the effect of Mode S resolution on the accuracy (see [validation.md](validation.md)). A trajectory with a mass update along the flight and the trip fuel: [`examples/03_trajectory_fuel.py`](../examples/03_trajectory_fuel.py).

## ONNX

The `.onnx` file takes the input `x`, float32 of shape (n, 6), in the order of the inputs, ln theta included, for every temperature rule. It returns `ln_fuel_flow`, shape (n, 1), ln of the fuel flow in kg/h. The graph applies the temperature rule inside and has no Squeeze node. The metadata entries hold JSON: `neuralfuel_aircraft` the aircraft settings, `neuralfuel_coverage` the coverage (see "Coverage" below), `neuralfuel_tier` the tier and `neuralfuel_accuracy` the accuracy statement (only for a model that has one). A file without `neuralfuel_tier` is a `recorder` model. At 37,000 ft pressure altitude the ISA pressure ratio delta is 0.2138 (`neuralfuel.atmos.isa_delta(37000)`).

```python
import json

import onnxruntime as ort

sess = ort.InferenceSession("models/a320/nf-a320-cfm56_5b.onnx")
delta = atmos.isa_delta(37000.0)  # 0.2138
x32 = np.array(
    [[0.78, np.log(delta), np.log(62000), 0.0, 0.0, np.log(225.0 / atmos.T0)]],
    np.float32,
)
ln_ff = sess.run(None, {"x": x32})[0]  # ln of fuel flow in kg/h, shape (1, 1)
np.exp(ln_ff)  # kg/h

meta = sess.get_modelmeta().custom_metadata_map
aircraft = json.loads(meta["neuralfuel_aircraft"])
coverage = json.loads(meta["neuralfuel_coverage"])
```

With neuralfuel installed, `neuralfuel.inference.onnx_metadata(path)` returns the four entries (`tier` is `recorder` for a file without it). A script with only `onnxruntime` and `numpy`, without torch and neuralfuel, including the ISA pressure ratio and the coverage test: [`examples/04_onnx_without_torch.py`](../examples/04_onnx_without_torch.py).

## CasADi

`neuralfuel.inference.casadi_function(onnx_file)` imports the exported ONNX file into CasADi as a symbolic function of the six inputs (1, 6) to ln of fuel flow (1, 1). It reads the file without external data and raises ValueError for a graph with tensors in an external file, before CasADi reads the graph; the files of `export_onnx` are self-contained. The CasADi importer has no Softplus and no Squeeze operator: the export has no Squeeze node, and the function rewrites Softplus as log(1 + exp(x)) before the import. `export --casadi` writes this form into the file for other importers without Softplus; `casadi_function` does not need it. The form is smooth for an optimizer, but exp overflows in float32 above about 88.7: the export with `--casadi` is refused when the largest hidden pre-activation at states inside the model coverage is above 80 (`MAX_PREACTIVATION`). These states (`neuralfuel.inference.guard_inputs`) are still-air states, states with sin_gamma and acc_in drawn separately, and states with sin_gamma and acc_in of opposite extremes, because the network takes them as two inputs. The shipped models stay below 31. The batch dimension is 1; use `Function.map` for many states. `expand=True` converts the graph to scalar expressions (SX); for these dense layers the matrix graph (MX, the default) evaluated faster in the tests of the package.

CasADi is not a dependency of the package; it is in the optional dependency group `casadi` (`uv sync --group casadi`).

```python
import casadi as ca

from neuralfuel.inference import casadi_function

f = casadi_function("models/a320/nf-a320-cfm56_5b.onnx")  # x (1, 6) -> ln fuel flow
xs_sym = ca.MX.sym("x", 1, 6)
fuel = ca.Function("fuel", [xs_sym], [ca.exp(f(xs_sym))])
float(fuel(x))  # kg/h at the state x above
```

`neuralfuel.inference.casadi_check(model, onnx_file, x)` compares the import with PyTorch (float64) at the states `x`: the largest differences of ln F, its gradient and its Hessian, and the CasADi evaluation time per state.

The test of the import is skipped when CasADi is not installed:

```sh
uv run --group casadi pytest tests/test_casadi.py
```

[`examples/05_casadi_optimize.py`](../examples/05_casadi_optimize.py) runs this check on 1,000 random states inside the model coverage (`--states`) and then finds the Mach and altitude of maximum specific air range at a given mass with IPOPT. The bounds come from the model coverage in the ONNX metadata: the Mach and CAS ranges, and the altitude range from 25,000 ft up. It first checks the fixed inputs (mass, ISA deviation, zero energy rate) against the model coverage; a mass outside it gives no optimum. For each optimum it prints whether it is inside the data coverage. With `--model run/model.pt --onnx run/model.onnx` it uses another model.

## Coverage

Each model file stores its coverage (`model.coverage`, `neuralfuel.support`): two regions of flight states.

- **Data coverage**: the region supported by measurements. The accuracy statement of the model (cruise fuel error, systematic uncertainty) refers to this region.
- **Model coverage**: the region where the physics supports the model. The physical constraints of the training hold there, and the aircraft limits bound it. The model is physically consistent there, but no data tests it.

`coverage_of(coverage, x)` gives one code per state:

| code | meaning | what it means for a user |
|---|---|---|
| `data` | inside the data coverage | the accuracy statement holds |
| `model` | inside the model coverage only | physically consistent, not tested by data: use with care and report it |
| `outside` | outside both | the model still returns a number, but nothing supports it |

The rule depends on the data source of the data coverage. For a recorder model (`training data`), the data coverage takes precedence: a state inside the data coverage is `data` also where the constraints do not apply, for example a climb below 10,000 ft in its training data. For an OSINT-tier model (`ACARS intervals` or legacy `fuel totals`), a state is `data` only if it is also inside the model coverage. Legacy fuel totals come from level cruise and set no limit of sin_gamma and acc_in in level flight, so the model coverage bounds them. A state inside the data coverage but outside the model coverage is `outside`.

The coverage is stored in the model file, the run record, the validation report and the ONNX metadata (`neuralfuel_coverage`, JSON), so a tool such as a trajectory optimizer can read it without the package. It holds:

- `data`: the data coverage, or null. For all blocks and per phase (climb, level, descent): the number of blocks and the range from the 1 % to the 99 % quantile of Mach, pressure altitude, mass, W/delta, ISA deviation, sin_gamma and acc_in. For the cruise: the largest W/delta and the largest lift coefficient CL = 2 m g / (gamma p0 delta M² S), with gamma = 1.4 and S the wing area of the aircraft settings (only with a wing area). The phase rule: climb above +300 ft/min and descent below -300 ft/min geometric vertical speed, else level; cruise is level flight above 25,000 ft.
- `data_source`: `training data` for a recorder model (the training split), `fuel totals` for a legacy distilled model (the cruise fuel totals used to fit its level). For fuel totals the box has the number of runs (`runs`, rounded down) and the share of runs with a measured temperature (`share_with_temperature`), the counts of a phase are runs, and the cruise maxima are 99 % quantiles. The shipped direct fits use `ACARS intervals`. Their counts and ranges describe the training interval midpoints in each phase. Descent observations are retained in the run record, and the supported model coverage excludes descent.
- `model`: the model coverage, a range `[low, high]` of Mach (from 0.45 to the MMO), CAS (from 180 kt to the VMO), pressure altitude and mass (the ranges of the aircraft settings), ISA deviation (-15 to +25 K), energy rate eps = sin_gamma + acc_in (-0.08 to 0.08; for an OSINT-tier model from -0.005, because descent remains experimental) and each of sin_gamma and acc_in (the eps range extended to 0, -0.08 to 0.08: the network takes them as two inputs, so each is bounded). `min_vs_fpm` is the lowest geometric vertical speed: -300 ft/min for an OSINT-tier model, so that its model coverage has no descent, and null (no limit) for a recorder model. `support.model_region` derives it from the aircraft settings and the constraint settings of the model, the same region as the collocation states of the constraints.

A state is inside the data coverage if every variable lies inside the range of the phase of the state, and in cruise W/delta and CL are not above the cruise maxima. A variable without a range sets no limit: the ISA deviation of fuel totals without temperatures. A state with an input that is not finite (NaN or infinite) is `outside`. The ranges are 1 % to 99 % quantiles per variable, so several per cent of the training blocks themselves are outside. `predict(model, x, coverage=True)` returns the fuel flow and the code of each state. For a recorder model, the code `data` can be given to a state outside the model coverage (the data coverage takes precedence). For an OSINT-tier model, a state with the code `data` is always inside the model coverage. For the bounds of a search or an optimizer, use `neuralfuel.support.in_model_coverage(model.coverage, x)`: True for the states inside the model coverage, whatever their code.

```python
from neuralfuel.inference import onnx_metadata
from neuralfuel.support import coverage_of

ff, code = predict(model, x, coverage=True)
coverage = onnx_metadata("models/a320/nf-a320-cfm56_5b.onnx")["coverage"]
coverage_of(coverage, x)  # array(['data'], ...)
```

For a model that was continued from shared weights, the data coverage is the union of the data coverage of the shared model and that of the local training data (per phase the lowest minimum and the highest maximum); the run record also holds the local data coverage alone (`local_data_coverage`). The union is a box per phase, so it can span gaps between the joined boxes. Its block and window counts are sums, which over rounds of aggregation count training exposures, not unique observations. The bounds are inclusive with a relative tolerance of 1e-9 (`BOX_RTOL`), so that a state on a bound stays inside after the log and exp transforms of the inputs. A cruise limit without a value means no limit: the union has no limit if one of its boxes has level blocks above the cruise altitude and no limit. Boxes with other quantiles, another phase rule or another wing area are not joined, and a data coverage from fuel totals is not joined with another one: a model with a data coverage from fuel totals is not continued on flight data, and contributions with different data sources are not merged.

How a tool should use the coverage:

- In fuel estimation, report the shares of states in the data coverage, in the model coverage only and outside with the result, as [`examples/03_trajectory_fuel.py`](../examples/03_trajectory_fuel.py) does.
- In an optimizer, use the model coverage as bounds, and tell whether the optimum is inside the data coverage, as [`examples/05_casadi_optimize.py`](../examples/05_casadi_optimize.py) does. An optimum outside the data coverage is physically consistent, but no data tests it.
- Use the coverage of the model file or of its ONNX metadata, not the ranges of the model card, which can belong to an older model.

## Private local offsets

Private local offsets (see "Private local correction" in [federated.md](federated.md)), after `uv run neuralfuel local-fit prep --model models/a320/nf-a320-cfm56_5b.pt --out work/private/offsets.json` on the prepared data of the quick start:

```python
from neuralfuel.local import offsets_for, read_offsets

offsets = offsets_for(read_offsets("work/private/offsets.json"), "all")
ff_local = predict(model, x, offsets=offsets)  # "all": the data has no tail column
```

Example with two aircraft: [`examples/08_local_offsets.py`](../examples/08_local_offsets.py).

## Comparison with OpenAP

[`examples/09_compare_openap.py`](../examples/09_compare_openap.py) compares the A320 recorder model with the OpenAP fuel model on a small grid (dependency group `reference`). The full comparison is `neuralfuel compare` (see [federated.md](federated.md) and [cli.md](cli.md)).
