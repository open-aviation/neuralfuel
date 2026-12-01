# Acropole fuel-flow students

DGAC’s Acropole predicts fuel flow from a trajectory. It uses a single neural network trained on Quick Access Recorder (QAR) data and a table of aircraft characteristics to serve 29 types. NeuralFuel distils the eight types that Acropole marks as represented in its QAR training data (`TRAIN_ON = 1`): **A320, A332, AT76, B738, CRJ7, CRJX, E170 and E190**. Each student learns from synthetic flight states scored with the reference engine for that type. For the other 21 types, Acropole transfers its fit using aircraft and engine parameters. Distilling those predictions would carry the transfer assumptions into NeuralFuel without adding measured fuel data. [Acropole release](https://github.com/DGAC/Acropole/tree/b317584a63ded4a26325e951323c9ba36348a7f9) · [Aircraft and reference engines](https://github.com/DGAC/Acropole/blob/b317584a63ded4a26325e951323c9ba36348a7f9/src/acropole/data/aircraft_params.csv)

## Results

The three-layer model agreed more closely with Acropole on validation states for all eight types. Median disagreement fell from 7.15% with one hidden layer to 5.00% with three. On the separate synthetic test set, we report the sum of absolute fuel-flow differences divided by the sum of Acropole fuel flow (WAPE).

| Aircraft | All phases | Climb | Near-level | Descent |
|---|---:|---:|---:|---:|
| [A320](../models/a320/README.md#acropole-distilled) | 5.81% | 6.06% | 4.29% | 8.43% |
| [A332](../models/a332/README.md#acropole-distilled) | 6.13% | 6.09% | 5.71% | 7.45% |
| [AT76](../models/at76/README.md) | 3.36% | 3.11% | 2.84% | 4.37% |
| [B738](../models/b738/README.md#acropole-distilled) | 5.54% | 5.66% | 4.06% | 8.51% |
| [CRJ7](../models/crj7/README.md) | 4.79% | 5.01% | 3.76% | 6.31% |
| [CRJX](../models/crjx/README.md) | 4.24% | 4.65% | 3.02% | 5.65% |
| [E170](../models/e170/README.md) | 5.03% | 5.12% | 4.24% | 6.43% |
| [E190](../models/e190/README.md) | 4.44% | 4.58% | 3.64% | 5.69% |
| **Median** | **4.91%** | **5.07%** | **3.91%** | **6.37%** |

Against **measured fuel flow on 110 A320 CFM56-5B flights**, the student’s mean absolute percentage error was **2.59% in climb, 3.72% in cruise and 14.59% in descent**. The existing NeuralFuel recorder model achieved 1.23%, 1.76% and 7.03%. On Acropole’s public A320 example, the student’s descent error reached 17.40%, while Acropole with observed trajectory inputs achieved 7.19%. The other seven students have only been evaluated against Acropole predictions. [Measured comparisons and sample counts](../models/a320/acropole-validation.md)

All eight students passed the curvature, mass, energy and MMO checks. The drag-rise check passed at all 28,725 random high-Mach level-flight test states and all 268,687 feasible points on a second grid spanning the boundaries for the six applicable types. ONNX and PyTorch fuel-flow outputs agreed to within 0.0002% relative difference on the export checks.

## Load a student

Use `tier="acropole"` to select a distilled model from the installed package. Each aircraft directory contains PyTorch weights, an ONNX graph and a JSON report. Both formats accept the [six NeuralFuel inputs](model.md#inputs-and-output) and return log total fuel flow in kg/h. Student inference requires only NeuralFuel or ONNX Runtime. [Experimental weights and reports](../models/README.md)

```python
from neuralfuel.model import load
from neuralfuel.inference import fuel_flow

student = load("A320", tier="acropole")
cruise_kg_h = fuel_flow(student, mach=0.76, alt_ft=34000, mass_kg=62000, sat_k=230)
```

## How the training states map to Acropole

Acropole takes groundspeed, true airspeed, vertical rate and the rates of change of speed and pressure altitude. The NeuralFuel interface combines some of this motion into two energy inputs. To give each synthetic state a single target, we assumed still air. Groundspeed equals true airspeed, and both speed derivatives equal the NeuralFuel acceleration input multiplied by gravity. The trainer converts Mach to true airspeed using the sampled static temperature, converts geometric climb rate back to pressure-altitude rate, and supplies aircraft mass explicitly. It converts Acropole’s total kg/s to total kg/h once. Wind gradients can produce different Acropole predictions for trajectories that look identical to a six-input student. [Acropole estimator](https://github.com/DGAC/Acropole/blob/b317584a63ded4a26325e951323c9ba36348a7f9/src/acropole/estimator.py)

Each type has 65,536 training states and a separate set of 4,096 validation states. Sampling starts at 10,000 ft and ends at the published ceiling, with temperatures from ISA −12 to ISA +18 K. Mass ranges from 10% to 100% of the way from operating empty weight to maximum takeoff weight. Speed stays below MMO and the CAS cap, with a level-flight lift coefficient of at most 0.85 and TAS of at least 200 kt. Where AeroX lacks a VMO, the study uses a CAS cap of 310 kt for jets or 220 kt for turboprops. These caps are recorded in the per-type JSON.

The sampler gives similar weight to near-level flight, climb and descent. Near-level pressure rates lie within ±180 ft/min. Climb and descent use 300–3,200 ft/min in magnitude for jets and 300–1,800 ft/min for turboprops, subject to a flight-path sine limit of ±0.09. Acceleration ranges up to ±0.007 g in near-level flight and ±0.020 g in climb and descent. These ranges describe synthetic inputs. Measured-data coverage is reported separately for the A320.

## Which physical constraints do the students obey?

At fixed Mach, pressure, temperature and flight-path angle, a larger mass cannot reduce predicted flow. Raising either the flight-path angle or acceleration also cannot reduce flow. During fitting we restrict the signs of the weights through the network so these relationships hold between the sampled points. Units that depend on Mach combine with positive weights to give a convex log fuel-flow curve against Mach. The output is positive and follows NeuralFuel’s fixed square-root temperature rule. These are assumptions about clean flight. In idle descent in particular, a real aircraft can dissipate energy with configuration changes the inputs do not describe.

At maximum operating Mach (MMO), the model enforces a lower bound of 1.1 on the level-flight elasticity of fuel flow to speed, so flying faster there reduces specific air range. For jets the bound holds from 30,000 ft to the ceiling. For turboprops it starts at 85% of ceiling. The trainer bounds the derivative over the whole mass and pressure interval. Where AeroX supplies a wave-drag model, a second condition requires the level-flight log fuel-flow slope to meet the log drag slope from Mach 0.70 to MMO. We test this condition on independent sampled states. The other types retain the MMO condition.

We fit a one-hidden-layer network with 96 units and a three-hidden-layer network with 64 units per layer. The latter gets two additional paths for the upper-speed corrections. For each type we select the candidate with the smaller validation fuel-flow error among those that pass the validation drag check. We then score the selected checkpoint on 16,384 new synthetic states and compare its ONNX output with PyTorch. The JSON next to each checkpoint records both candidates’ validation results and the selected model’s test errors.

## Reproduce the experiment

From the repository root, use the pinned teacher as a training-only dependency. The trainer verifies the SHA-256 hashes of the released ONNX model and the aircraft table. Use a fresh output directory to keep the existing models for comparison. [Training code](../tools/distill_acropole.py) · [Acropole’s AGPL-3.0 license](https://github.com/DGAC/Acropole/blob/b317584a63ded4a26325e951323c9ba36348a7f9/LICENSE)

```bash
git clone https://github.com/DGAC/Acropole.git /tmp/Acropole
git -C /tmp/Acropole checkout b317584a63ded4a26325e951323c9ba36348a7f9
uv run --with /tmp/Acropole python tools/distill_acropole.py --out work/acropole/models
uv run --with /tmp/Acropole python tools/evaluate_acropole.py \
    --student work/acropole/models/a320/nf-a320-acropole.pt \
    --public-example /tmp/Acropole/examples/example_flight.csv \
    --out work/acropole/public-a320.json
```

Add `--types A320` to fit just the A320. To repeat the measured comparison on your own A320 CFM56-5B flights, give the evaluator `--blocks /path/to/blocks.parquet` in place of `--public-example`. It selects the prepared test split and writes aggregate statistics.
