# Aircraft fuel-flow models

NeuralFuel predicts **total fuel flow across all engines, in kg/h**, for an aircraft in clean flight with flaps, slats, speed brakes and landing gear retracted. Choose the aircraft and engine family first. The model tier tells you which measurements support its predictions.

## Tiers

| Shared model | Training measurements | Supported phases |
|---|---|---|
| `recorder` · A320 with CFM56-5B engines | Fuel flow measured on board, averaged over 10-second blocks and steady cruise windows | Climb, cruise and descent within the documented coverage |
| `osint` · 20 configurations across 16 aircraft types | Fuel consumed between public ACARS reports | Climb and cruise within the documented coverage. Descent estimates are experimental. |

For the A320, the following selectors give three different fits. An explicit engine family matters when comparing the ACARS and recorder models on the same aircraft. [Model catalogue](../models/README.md)

```python
from neuralfuel.model import load

recorder = load("a320")  # CFM56-5B recorder fit
acars = load("a320", tier="osint", engine="cfm56_5b")  # CFM56-5B ACARS fit
pooled = load("a320", tier="osint")  # ACARS fit across engines
```

## Inputs and output

All networks and ONNX exports take the same six features in this order. The raw output is the **natural logarithm** of total fuel flow in kg/h. The Python functions `fuel_flow` and `predict` return kg/h directly. [Inference examples](use.md#python)

| Feature | Value supplied to the network |
|---|---|
| `mach` | Mach number |
| `ln_delta` | ln(p / 101325 Pa), using ISA pressure at the pressure altitude |
| `ln_m` | Natural log of the numerical mass in kg |
| `sin_gamma` | Geometric vertical speed divided by true airspeed, using the same speed units |
| `acc_in` | (Groundspeed / true airspeed) × (rate of change of groundspeed) / g, with g = 9.80665 m/s² |
| `ln_theta` | ln(SAT / 288.15 K), where SAT is static air temperature in kelvin |

For example, `fuel_flow(acars, mach=0.78, alt_ft=37000, mass_kg=62000, sat_k=225.0)` supplies a steady, level state. It converts 37,000 ft pressure altitude to a pressure ratio of about 0.2138 and sets both energy-rate inputs to zero.

Recorder training requires accurate on-board airspeed, temperature and mass. When preparing recorder data, NeuralFuel estimates geometric vertical speed from pressure-altitude rate multiplied by SAT / ISA temperature. It uses a 21-second, second-order Savitzky–Golay filter within continuous segments for derivatives. Apply the same speed and temperature conventions when building features from surveillance data. [Data preparation](data.md) · [ADS-B and Mode S inputs](use.md#inputs-from-ads-b-or-mode-s-data)

## Network and sizes

![A. Five flight inputs feed the recorder MLP. Temperature supplies a separate correction. Five sketches show the recorder training penalties. B. The ACARS neural network corrects the drag-based fuel estimate used in climb, cruise and descent.](img/model.png)

### Recorder network

In panel A, five inputs feed the recorder MLP: Mach number, log pressure ratio, log mass, geometric vertical speed divided by true airspeed, and the inertial acceleration term. The model standardizes these inputs and passes them through three hidden layers of softplus units. It restores the output scale, adds the fixed temperature correction (0.5 × ln θ), and returns log fuel flow. The standard and XS models are trained independently.

| Size | Units per hidden layer | Fitted parameters |
|---|---:|---:|
| `standard` | 64 | 8,769 |
| `xs` | 32 | 2,337 |

### Direct ACARS network

**The neural network in panel B corrects the fuel flow estimated from drag.** Its two inputs are Mach and the log of mass divided by pressure ratio. They feed a hidden layer of 12 tanh units and one output. The model adds this correction to its estimate of log fuel flow. This gives the fuel flow for holding altitude and speed.

Cruise and climb measurements tell the model how much fuel it takes to hold steady flight and how much extra fuel it takes to climb or accelerate. Training starts with cruise, then fits both quantities using cruise and climb together. Descent training keeps that fit fixed and uses measured descent burn to learn how far fuel flow drops as the aircraft loses energy. The training target in each case is the fuel burned between ACARS reports. [Direct ACARS interval training](training.md#direct-acars-interval-training)

At every flight state, the model runs the same small network and then adjusts steady-flight fuel flow according to the energy rate, `ε = sin_gamma + acc_in`.

| Energy rate | How the network computes flow |
|---|---|
| **Zero** | Returns the steady-flight estimate at this Mach, pressure, mass and temperature. |
| **Positive** | Adds the fuel cost of supplying extra thrust, with thrust demand proportional to mass × g × ε. At constant speed, climbing costs fuel because the aircraft gains potential energy. Acceleration also raises demand. |
| **Negative** | Starts from the same steady estimate and reduces flow toward a fitted idle floor as energy loss increases. In a constant-speed descent, gravity supplies part of the power needed to overcome drag. |

A descending aircraft that accelerates can have ε close to zero. Its predicted fuel flow can therefore be close to steady-flight flow even though the report labels the aircraft as descending. Each aircraft and engine configuration has one 81-parameter model (`joint-energy-v1`). The `standard` and `xs` entries load the same weights. [Phase validation](validation.md#interval-trained-phase-models)

### Temperature rule

Both shared architectures scale fuel flow with the square root of the temperature ratio θ = SAT / 288.15 K when the other five inputs are held fixed. At fixed Mach, true airspeed also scales with √θ. Specific air range (true airspeed divided by fuel flow) and the Mach that maximizes it are therefore independent of temperature under this rule.

For recorder training, `temperature="fixed"` uses a constant exponent (default 0.5), `"learn"` fits the exponent, and `"free"` feeds log temperature into the network. The shared A320 recorder fit uses the fixed rule because the training observations cover a narrow temperature range at each altitude. Its temperature sensitivity remains provisional. [A320 model card](../models/a320/README.md)

## Coverage

Use `predict(model, x, coverage=True)` to get a coverage label for each prediction. Two regions determine the label. **Data coverage** describes the range of training measurements by phase. For the direct ACARS fits it describes interval midpoints. **Model coverage** describes the envelope defined by the aircraft limits and physical constraint settings.

| Label | Interpretation |
|---|---|
| `data` | The state lies in the measured region. Recorder data take precedence, including below the constraint envelope. ACARS states must also be inside the model envelope. |
| `model` | The state is inside the model envelope only. Its predicted flow depends on how the fit extrapolates beyond the measured region. |
| `outside` | The model returns a value beyond its supported coverage. |

The default phase rule uses geometric vertical speed. Above +300 ft/min is climb, below −300 ft/min is descent, and the range between is level flight. Level flight above 25,000 ft counts as cruise. The shared ACARS model envelope extends down to ε = −0.005 and excludes vertical speeds below −300 ft/min. The model cards still report descent errors so users can judge the experimental response. [Coverage rules](use.md#coverage)

### Reading accuracy

ACARS model cards report errors on **interval-average flow** for aircraft held out of training and checkpoint selection. Two predictions can give the same burn over an interval while assigning different flow to a climb, level-off or descent within it. For the A320 CFM56-5B, a separate comparison uses independent recorder measurements on ten-second blocks above 10,000 ft. The recorder dataset covers two aircraft. [A320 recorder comparison](../models/a320/README.md#independent-a320-cfm56-5b-recorder-comparison)

Each OSINT checkpoint carries an `accuracy` statement with `valid_phases`, `cruise_fuel_error_pct` (estimated pointwise cruise error) and `systematic_uncertainty_pct` (uncertainty in the fuel-flow level). Both numeric fields are null for the direct fleet because interval measurements alone cannot quantify them. A recorder checkpoint may have a null accuracy statement. Its validation report and model card give the measured errors.

## Loss and physical constraints

The following defaults apply to **recorder training**. The direct ACARS model has its own interval loss and physical checks. Recorder training minimizes errors in log fuel flow on 10-second blocks (weight 1) and steady 300-second cruise windows (weight 0.1). The windows help identify the dependence on speed. The usual budget is 19,500 update steps. When training continues from existing recorder weights, a separate penalty (weight 10) keeps predictions close to the base network outside the local training region. [Training settings](training.md#settings) · [Protection against forgetting](federated.md#protection-against-forgetting)

The shape penalties act on sampled states. In the table, F is total flow, f = ln F, M is Mach and D is drag. Each penalty measures the squared violation of its condition. The validation report gives observed violation rates. [Constraint tests](validation.md#tests)

| Term | Default weight | Condition |
|---|---:|---|
| P1 · `mach_convexity` | 0.001 | F is convex in Mach at powered states (ε ≥ −0.005). |
| P2 · `mass_monotone` | 0.001 | F increases with mass at powered states. In a steep descent, greater mass can reduce required thrust. |
| P3 · `energy_monotone` | 0.001 | F increases with ε across the sampled range. |
| P6 · `range_boundary` | 0.001 | At maximum operating Mach (MMO) in level cruise, M × ∂f/∂M ≥ 1.1, so specific air range is already decreasing. |
| P7 · `drag_rise` | 0.01 | In high-Mach level flight, ∂f/∂M ≥ ∂ln D/∂M at fixed mass and pressure altitude. This assumes thrust-specific fuel consumption does not fall with Mach there. |

P1–P3 use 4,096 random still-air states per step by default. Mach ranges from 0.45 to MMO, calibrated airspeed from 180 kt to VMO, ε from −0.08 to +0.08, and temperature from ISA −15 K to ISA +25 K. P6 samples at MMO from 30,000 ft up to the aircraft altitude limit.

P7 uses a separate sample of level states from Mach 0.70 to MMO, up to 1.1 times the largest cruise-window lift coefficient. Its drag slope comes from an AeroX wave-drag table at ISA temperature, interpolated in Mach, lift coefficient and log pressure ratio. When the aircraft geometry or cruise evidence is insufficient, the run records the reason in `drag_rise_note`. A continuation or merge that uses a stored P7 table verifies its hash before training. [Training implementation](../src/neuralfuel/losses.py) · [Drag table](../src/neuralfuel/drag.py)

## Aircraft-type settings

Each checkpoint stores its aircraft type, engine family and training envelope. For a new fit, AeroX supplies defaults where available. The Mach and calibrated-airspeed limits come from MMO and VMO. Mass runs from operating empty weight to maximum take-off weight. The default altitude range starts at 10,000 ft and ends at the aircraft ceiling. Wing area, when available, converts mass and dynamic pressure to a lift coefficient. For cruise comparisons at fixed Mach, the useful load variable is mass in tonnes divided by pressure ratio, written W/δ in the model cards.

For example, the A320 CFM56-5B checkpoints store MMO 0.82, VMO 350 kt, mass 42,600–78,000 kg, altitude 10,000–39,800 ft and wing area 122.0 m². The lower altitude is a constraint-sampling choice. A recorder fit can have measured coverage below it. New fits accept missing values and overrides through `--set aircraft.<field>=...`. A loaded checkpoint uses its stored values. [Aircraft settings](../src/neuralfuel/aircraft.py)

## File names

PyTorch checkpoints use `nf-<type>[-<engine family>][-osint][-xs].pt`. ONNX exports use the same stem. For example, `nf-a320-cfm56_5b-xs.pt` is the XS recorder fit and `nf-a320-cfm56_5b-osint-xs.pt` is the XS entry for the engine-specific ACARS fit. The loader reads the aircraft, engine, tier and size from file metadata. It accepts a type designator or a path to a `neuralfuel-weights-1` file. [Model selection](use.md#load-a-model)

The weights file carries the constants needed for inference. Shared files also carry aircraft settings and coverage. A custom network built with `FuelFlowNet.from_data` can be saved before training supplies this metadata. Validation then needs an aircraft type if the file omits it.

## Grey box

AeroX provides the cruise-calibrated grey-box baseline used in the model cards. For the A320 CFM56-5B comparison, select `build_fuel_model("A320", engine_family="cfm56_5b")` in AeroX and multiply its kg/s result by 3,600 to compare with NeuralFuel in kg/h. [AeroX fuel model](https://github.com/open-aviation/aerox/blob/main/docs/fuel.md)

Archived distilled checkpoints run directly from their neural weights. NeuralFuel preserves their original teacher settings on load, save and ONNX export (`neuralfuel_teacher`). To reproduce the historical teacher-based training or validation, use revision `82d2164` and an AeroX checkout containing the fuel module. From the NeuralFuel repository root, the following runs the historical CLI using a temporary copy of that revision.

```sh
archive_dir=$(mktemp -d)
git archive 82d2164 src models | tar -x -C "$archive_dir"
PYTHONPATH="$archive_dir/src:/path/to/aerox/src" .venv/bin/neuralfuel release-osint --help
```
