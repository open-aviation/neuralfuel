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

model = load("a320", tier="osint")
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
| `tier` | pooled ACARS first, then recorder, then engine-specific ACARS. Implicit ACARS selection emits an `OsintTierWarning`. | `"recorder"`, `"osint"` or `"acropole"` |
| `engine` | the only engine family of the chosen tier and size; with several, the model for all engines of the type (the file has no engine family); `ValueError` if the tier and size have no such model | an engine family such as `"cfm56_5b"`, or `""` for the model for all engines of the type |
| `size` | the shared architecture for the selected tier | `"standard"` for recorder and ACARS, `"custom"` for the packaged Acropole architecture |

`load` chooses in this order: the engine family (if given), the tier, the size, then the engine family among the models of that tier and size.

The **main model** of a type is the model that `load("<type>")` gives with the default arguments.

A tier, engine family or size that the type does not have raises `ValueError` with the list of the available models. `load` does not fall back to another tier, engine family or size.

`neuralfuel.OsintTierWarning` is a `UserWarning`. `load` gives it once per model file (if a warnings filter turns it into an error, each such `load` raises it), with the estimated cruise fuel error, the systematic uncertainty (the uncertainty of the fuel-flow level) and the valid phases from the file (see "Tiers" in [model.md](model.md)):

```text
using the OSINT-tier model for TYPE ENGINE (FILE): estimated cruise fuel error unmeasured, systematic uncertainty not given, valid phases: climb, cruise; not valid: descent. Give tier='osint' to load it without this warning.
```

`model.tier` and `model.accuracy` hold the tier and the accuracy statement of a loaded model. `neuralfuel.model.list_models(models=None, type_=None)` lists the type, engine family, tier, size, accuracy statement, data source of the data coverage and path of every model in the folder; `uv run neuralfuel models` prints the same list.

```python
from neuralfuel.model import list_models

recorder = load("a320", tier="recorder")  # CFM56-5B recorder model
acars = load("a320", tier="osint")
[(m["engine"], m["tier"], m["size"]) for m in list_models(type_="a320")]
```

Select experimental distilled models explicitly with `tier="acropole"`. The [30 default models](../models/README.md) each pool engine families. Engine-specific ACARS checkpoints have been retired. For the A320 CFM56-5B recorder fit, use `tier="recorder"`.

The [ACARS example](../examples/10_osint_tier.py) compares pooled A320 predictions with the CFM56-5B recorder fit. [Comparison figure](img/osint_tier.png)

## Cruise performance

Specific air range (SAR) is true airspeed divided by total fuel flow. The [cruise example](../examples/02_cruise_performance.py) evaluates the pooled A320 ACARS model in level flight at ISA +10 K. It samples Mach 0.600 to 0.820 in steps of 0.002.

![Specific air range at 31,000, 35,000 and 37,000 ft for masses of 56, 62 and 68 tonnes. Circles mark the grid maxima.](img/sar_mach.png)

Solid lines show states within data coverage. Dashed lines show extrapolation within the model envelope. All nine maxima lie at Mach 0.600, the lower grid boundary, outside data coverage. **This sweep cannot identify a recommended cruise speed.** At fixed temperature, SAR is proportional to Mach divided by fuel flow. It increases when a 1% increase in Mach raises fuel flow by less than 1%. The pooled model predicts a larger increase throughout this sweep. The constraint at maximum operating Mach only checks the high-speed end.

For an engine-specific comparison, run `uv run examples/02_cruise_performance.py --tier recorder`. At 35,000 ft and 62 t, the CFM56-5B recorder model peaks at Mach 0.762. The two models predict nearly identical fuel flow at Mach 0.76 but differ in how quickly it changes with speed.

![Altitude of maximum sampled specific air range by mass, with separate searches inside data coverage and the full model envelope.](img/best_altitude.png)

The altitude search samples 25,000 to 39,500 ft in 500 ft steps. At 52 t no sampled state falls within data coverage. From 54 to 64 t the maximum within data coverage occurs at 39,000 ft. It falls to 38,500 ft at 66 t and 37,500 ft at 68 t as the mass divided by pressure ratio approaches its 332.4 t limit. All these points are at Mach 0.676.

Extending the search to the full model envelope gives 39,500 ft and Mach 0.604 at every sampled mass. These predictions are extrapolations at the highest sampled altitude.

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
inputs = surveillance_inputs(
    t,
    alt,
    gs_kt=420.0,
    mass_kg=64000.0,
    sat_k=atmos.isa_temperature(alt) + 10.0,
    mach=0.74,
)
fuel_flow_kgh = predict(model, inputs)
```

Do not train on surveillance-quality inputs. The surveillance-input test of the validation report shows the effect of Mode S resolution on the accuracy (see [validation.md](validation.md)). The full trajectory example uses the recorder model to include descent and updates mass as fuel burns in [`examples/03_trajectory_fuel.py`](../examples/03_trajectory_fuel.py).

## ONNX

The `.onnx` file takes the input `x`, float32 of shape (n, 6), in the order of the inputs, ln theta included, for every temperature rule. It returns `ln_fuel_flow`, shape (n, 1), ln of the fuel flow in kg/h. The graph applies the temperature rule inside and has no Squeeze node. The metadata entries hold JSON: `neuralfuel_aircraft` the aircraft settings, `neuralfuel_coverage` the coverage (see "Coverage" below), `neuralfuel_tier` the tier and `neuralfuel_accuracy` the accuracy statement (only for a model that has one). A file without `neuralfuel_tier` is a `recorder` model. At 37,000 ft pressure altitude the ISA pressure ratio delta is 0.2138 (`neuralfuel.atmos.isa_delta(37000)`).

```python
import json

import onnxruntime as ort

sess = ort.InferenceSession("models/a320/nf-a320-osint.onnx")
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

`neuralfuel.inference.casadi_function(onnx_file)` imports the exported ONNX file into CasADi as a symbolic function of the six inputs (1, 6) to ln of fuel flow (1, 1). It reads the file without external data and raises ValueError for a graph with tensors in an external file, before CasADi reads the graph; the files of `export_onnx` are self-contained. The CasADi importer has no Softplus and no Squeeze operator: the export has no Squeeze node, and the function rewrites Softplus as log(1 + exp(x)) before the import. `export --casadi` writes this form into the file for other importers without Softplus; `casadi_function` does not need it. The form is smooth for an optimizer, but exp overflows in float32 above about 88.7: the export with `--casadi` is refused when the largest hidden pre-activation at states inside the model coverage is above 80 (`MAX_PREACTIVATION`). These states (`neuralfuel.inference.guard_inputs`) are still-air states, states with sin_gamma and acc_in drawn separately, and states with sin_gamma and acc_in of opposite extremes, because the network takes them as two inputs. The batch dimension is 1; use `Function.map` for many states. `expand=True` converts the graph to scalar expressions (SX); for these dense layers the matrix graph (MX, the default) evaluated faster in the tests of the package.

CasADi is not a dependency of the package; it is in the optional dependency group `casadi` (`uv sync --group casadi`).

```python
import casadi as ca

from neuralfuel.inference import casadi_function

f = casadi_function("models/a320/nf-a320-osint.onnx")  # x (1, 6) -> ln fuel flow
state_sym = ca.MX.sym("x", 1, 6)
fuel = ca.Function("fuel", [state_sym], [ca.exp(f(state_sym))])
float(fuel(x))  # kg/h at the state x above
```

`neuralfuel.inference.casadi_check(model, onnx_file, x)` compares the import with PyTorch (float64) at the states `x`: the largest differences of ln F, its gradient and its Hessian, and the CasADi evaluation time per state.

The test of the import is skipped when CasADi is not installed:

```sh
uv run --group casadi pytest tests/test_casadi.py
```

[`examples/05_casadi_optimize.py`](../examples/05_casadi_optimize.py) runs this check on 1,000 random states inside the model coverage (`--states`) and then finds the Mach and altitude of maximum specific air range at a given mass with IPOPT. The bounds come from the model coverage in the ONNX metadata: the Mach and CAS ranges, and the altitude range from 25,000 ft up. It first checks the fixed inputs (mass, ISA deviation, zero energy rate) against the model coverage; a mass outside it gives no optimum. For each optimum it prints whether it is inside the data coverage. With `--model run/model.pt --onnx run/model.onnx` it uses another model.

## Coverage

Recorder and ACARS models provide coverage labels. Acropole model cards and JSON reports describe their synthetic sampling envelopes. Those checkpoints have no measured coverage metadata, so use the default `coverage=False` for their predictions.

Each model file stores its coverage (`model.coverage`, `neuralfuel.support`): two regions of flight states.

- **Data coverage**: the region supported by measurements. The accuracy statement of the model (cruise fuel error, systematic uncertainty) refers to this region.
- **Model coverage**: the envelope defined by the aircraft limits and training settings. Training penalizes physical violations at sampled states. The checks cannot guarantee consistent behavior everywhere within the envelope.

`coverage_of(coverage, x)` gives one code per state:

| code | meaning | what it means for a user |
|---|---|---|
| `data` | within the measured ranges for this phase and tier | consult the model card for the errors measured in this region |
| `model` | inside the model coverage only | extrapolation within the model envelope. Report it separately |
| `outside` | outside the supported region for this tier | treat the prediction as extrapolation |

For recorder models, measured coverage takes precedence. A climb below 10,000 ft can receive `data` if it falls within the recorder training ranges. For ACARS models, `data` requires both a match to the measured ranges and a state inside the model envelope. Any ACARS state outside that envelope receives `outside`.

The coverage is stored in the model file, the run record, the validation report and the ONNX metadata (`neuralfuel_coverage`, JSON), so a tool such as a trajectory optimizer can read it without the package. It holds:

- `data`: the data coverage, or null. For all blocks and per phase (climb, level, descent): the number of blocks and the range from the 1 % to the 99 % quantile of Mach, pressure altitude, mass, W/delta, ISA deviation, sin_gamma and acc_in. For the cruise: the largest W/delta and the largest lift coefficient CL = 2 m g / (gamma p0 delta M² S), with gamma = 1.4 and S the wing area of the aircraft settings (only with a wing area). The phase rule: climb above +300 ft/min and descent below -300 ft/min geometric vertical speed, else level; cruise is level flight above 25,000 ft.
- `data_source` is `training data` for recorder and snapshot-based fits, including mixed fits. Interval-only fits use `ACARS intervals`. Use the run record for source details.
- `model`: the model coverage, a range `[low, high]` of Mach (from 0.45 to the MMO), CAS (from 180 kt to the VMO), pressure altitude and mass (the ranges of the aircraft settings), ISA deviation (-15 to +25 K), energy rate eps = sin_gamma + acc_in (-0.08 to 0.08; for an OSINT-tier model from -0.005, because descent remains experimental) and each of sin_gamma and acc_in (the eps range extended to 0, -0.08 to 0.08: the network takes them as two inputs, so each is bounded). `min_vs_fpm` is the lowest geometric vertical speed: -300 ft/min for an OSINT-tier model, so that its model coverage has no descent, and null (no limit) for a recorder model. `support.model_region` derives it from the aircraft settings and the constraint settings of the model, the same region as the collocation states of the constraints.

A state is inside the data coverage if every variable lies inside the range of the phase of the state, and in cruise W/delta and CL are not above the cruise maxima. A variable without a recorded range sets no limit. A state with an input that is not finite (NaN or infinite) is `outside`. The ranges are 1 % to 99 % quantiles per variable, so several per cent of the training blocks themselves are outside. `predict(model, x, coverage=True)` returns the fuel flow and the code of each state. For a recorder model, the code `data` can be given to a state outside the model coverage (the data coverage takes precedence). For an OSINT-tier model, a state with the code `data` is always inside the model coverage. For the bounds of a search or an optimizer, use `neuralfuel.support.in_model_coverage(model.coverage, x)`: True for the states inside the model coverage, whatever their code.

```python
from neuralfuel.inference import onnx_metadata
from neuralfuel.support import coverage_of

ff, code = predict(model, x, coverage=True)
coverage = onnx_metadata("models/a320/nf-a320-osint.onnx")["coverage"]
coverage_of(coverage, x)  # array(['data'], ...)
```

For a model that was continued from shared weights, the data coverage is the union of the data coverage of the shared model and that of the local training data (per phase the lowest minimum and the highest maximum); the run record also holds the local data coverage alone (`local_data_coverage`). The union is a box per phase, so it can span gaps between the joined boxes. Its block and window counts are sums, which over rounds of aggregation count training exposures, not unique observations. The bounds are inclusive with a relative tolerance of 1e-9 (`BOX_RTOL`), so that a state on a bound stays inside after the log and exp transforms of the inputs. A cruise limit without a value means no limit: the union has no limit if one of its boxes has level blocks above the cruise altitude and no limit. Merging coverage requires matching quantiles, phase rules, wing areas and data sources.

How a tool should use the coverage:

- In fuel estimation, report the shares of states in the data coverage, in the model coverage only and outside with the result, as [`examples/03_trajectory_fuel.py`](../examples/03_trajectory_fuel.py) does.
- In an optimizer, use the model coverage as bounds, and tell whether the optimum is inside the data coverage, as [`examples/05_casadi_optimize.py`](../examples/05_casadi_optimize.py) does. Treat an optimum outside data coverage as extrapolation.
- Read coverage bounds directly from the checkpoint or its ONNX metadata.

## Private local offsets

Private local offsets (see "Private local correction" in [federated.md](federated.md)), after `uv run neuralfuel local-fit prep --model models/a320/nf-a320-cfm56_5b.pt --out work/private/offsets.json` on the prepared data of the quick start:

```python
from neuralfuel.local import offsets_for, read_offsets

offsets = offsets_for(read_offsets("work/private/offsets.json"), "all")
ff_local = predict(recorder, x, offsets=offsets)  # "all": the data has no tail column
```

Example with two aircraft: [`examples/08_local_offsets.py`](../examples/08_local_offsets.py).

## Comparison with AeroX

[`examples/09_compare_aerox.py`](../examples/09_compare_aerox.py) compares the A320 recorder model with the AeroX CFM56-5B fuel model on a small grid of climb, cruise and descent states. The full comparison is `neuralfuel compare` (see [federated.md](federated.md) and [cli.md](cli.md)).
