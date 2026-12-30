# neuralfuel

neuralfuel provides open-source neural fuel models for 33 aircraft types. It also supports federated learning of these models.

Detailed flight data with fuel measurements, such as quick access recorder (QAR) data, can be difficult to share for privacy reasons. A small neural network trained on those data can often be shared.

The models estimate total fuel flow from Mach number, pressure altitude, aircraft mass, energy-rate variables and static air temperature. Training uses physical constraints. The [model guide](docs/model.md) describes the inputs, networks and constraints.

## Install

The package includes PyTorch and ONNX models. In a Python 3.12 or newer environment, install with pip or add NeuralFuel to a uv project.

```sh
pip install neuralfuel
# or
uv add neuralfuel
```

Run `neuralfuel models` to list the installed models. To try the command without adding the package to your project, run `uvx neuralfuel models`.

## Estimate fuel flow

For an A320, `load("a320")` selects the pooled ACARS model. This example estimates fuel flow in steady, level cruise at Mach 0.78, 37,000 ft, 62 tonnes and a static air temperature of 225 K.

```python
from neuralfuel.inference import fuel_flow
from neuralfuel.model import load

a320 = load("a320", tier="osint")
flow_kgh = fuel_flow(a320, mach=0.78, alt_ft=37000, mass_kg=62000, sat_k=225.0)
```

Calling `load(type_code)` selects the pooled ACARS model and emits an `OsintTierWarning` once per file. Use `tier="osint"` to select it explicitly. The A320 recorder model remains available with `load("a320", tier="recorder")`. [Model selection and inputs](docs/use.md)

## Models

The package includes **39 models for 33 aircraft types**.

- **ACARS** (`osint`) provides one default MLP per type for 30 types. It pools engines and learns from measured flow, changes in fuel on board, or both. Cruise is supported across the fleet. Check each model card for climb support. Descent is experimental.
- **Recorder** (`recorder`) provides an A320 CFM56-5B fit for clean climb, cruise and descent.
- **Acropole distilled** (`acropole`) provides eight experimental fits. AT76, CRJ7 and CRJX require explicit selection of this tier.

The ACARS and recorder models share an architecture and have independent weights. [Model guide](docs/model.md) · [Training method](docs/training.md#direct-acars-interval-training)

![Five standardized inputs feed a 3 × 64 Softplus MLP. A separate temperature term adjusts log fuel flow. Four constraints apply to ACARS and the recorder adds drag rise.](docs/img/model.png)

### Supported aircraft types

Each default model pools engine families for one aircraft type. The [catalogue](models/README.md) lists supported phases and physical checks.

- **Direct flow** is the rate of fuel consumption reported by the aircraft at a particular moment, expressed in kg/h.
- **Interval burn** is the drop in fuel on board between two reports, expressed in kg. It tells us how much fuel the aircraft used over that period, but the rate can vary within it.
- **Both** means the model learns from both kinds of measurement.

| ACARS measurements | Aircraft types |
|---|---|
| Direct flow (12) | [B37M](models/b37m/README.md), [B39M](models/b39m/README.md), [B748](models/b748/README.md), [B752](models/b752/README.md), [B763](models/b763/README.md), [B764](models/b764/README.md), [B788](models/b788/README.md), [E170](models/e170/README.md), [E190](models/e190/README.md), [E195](models/e195/README.md), [E75L](models/e75l/README.md), [E75S](models/e75s/README.md) |
| Interval burn (7) | [A20N](models/a20n/README.md), [A21N](models/a21n/README.md), [A332](models/a332/README.md), [A333](models/a333/README.md), [A339](models/a339/README.md), [A359](models/a359/README.md), [B77W](models/b77w/README.md) |
| Both (11) | [A319](models/a319/README.md), [A320](models/a320/README.md), [A321](models/a321/README.md), [B38M](models/b38m/README.md), [B737](models/b737/README.md), [B738](models/b738/README.md), [B739](models/b739/README.md), [B744](models/b744/README.md), [B772](models/b772/README.md), [B789](models/b789/README.md), [B78X](models/b78x/README.md) |

## Accuracy and coverage

We compare predicted fuel flow with direct ACARS measurements held out from training. Each measurement counts equally within its flight phase.

![Mean absolute percentage error for direct fuel flow by phase, with the number of observations and aircraft types.](docs/img/fleet_accuracy.png)

**Descent is experimental.** Climb and descent have direct measurements for only eight aircraft types each. See the [validation results](docs/validation.md#interval-trained-phase-models) for the full breakdown and the [A320 recorder results](models/a320/README.md#recorder-model) for the separate QAR model.

For recorder and ACARS models, use `predict(model, x, coverage=True)` to check a prediction. It labels each input as `data` (within training-data coverage), `model` (within the model envelope only), or `outside`. [Coverage definitions](docs/use.md#coverage)

## Physical constraints

The default MLPs penalize non-convex fuel flow against Mach, decreasing flow with mass or energy demand, and increasing specific air range at maximum operating Mach. The recorder model also penalizes insufficient drag rise at high Mach. [Physical constraints](docs/model.md)

![Pooled A320 specific air range by Mach at three altitudes and masses. Circles mark the largest sampled values.](docs/img/sar_mach.png)

All nine curves reach their largest sampled value at Mach 0.60, the lower search limit and outside measured coverage. The pooled model predicts fuel flow rising faster than airspeed throughout this sweep, so it cannot establish a best-range speed. For the A320 CFM56-5B, try `uv run examples/02_cruise_performance.py --tier recorder`. See the [cruise example](docs/use.md#cruise-performance).

## Comparing the A320 models

The pooled ACARS model and the CFM56-5B recorder fit predict different responses to speed and climb rate. These curves compare predictions. See the [A320 card](models/a320/README.md) for measured errors on each dataset and the [comparison example](examples/10_osint_tier.py) to regenerate the figure.

![A320 pooled ACARS and recorder predictions across Mach, altitude and climb rate.](docs/img/osint_tier.png)

## Examples and documentation

Clone the repository to run the examples or train a model with synthetic data. [Examples](examples/README.md) · [Training quick start](docs/quickstart.md) · [Documentation index](docs/index.md)

```sh
git clone https://github.com/open-aviation/neuralfuel
cd neuralfuel
uv sync
uv run examples/01_predict.py
```

## Contributing to the federated model training

**Quick access recorder (QAR) data is our priority for new contributions.** ACARS already gives us cruise estimates for 30 aircraft types. QAR records fuel flow, airspeed, mass and vertical motion together throughout a flight. Those measurements can improve how the models respond to speed changes and help us validate climb and descent.

Use your QAR data to continue training a compatible recorder model or train one for a new aircraft type or engine family. You share the weights, an ONNX export, the run record, an aggregate validation report and a manifest. The raw flight data stays with you. Maintainers check each contribution before combining compatible models into the next shared model. [Federated training workflow and quality checks](docs/federated.md)

To contribute a model trained on your own data, see [CONTRIBUTING.md](CONTRIBUTING.md).

### Contributing with an AI coding agent

The agent instructions give the complete workflow with exact commands. [AGENTS.md](AGENTS.md)

> Read AGENTS.md. Then write an adapter for my data file, check it, train a model and prepare a contribution.

The agent works from two commands that summarize your data locally. It can write and correct the adapter without reading individual flight records.

- `neuralfuel profile` reports column names, types, missing fractions and value ranges for measurement columns.
- `neuralfuel check` checks the converted measurements against physical limits. When a value is out of range, the report names the column so the agent can check its units and scale factor.

Every command supports `--json` and uses fixed exit codes.

## Licence

NeuralFuel is licensed under GPL-3.0-only. [Licence text](LICENSE)
