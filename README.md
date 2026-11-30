# neuralfuel

neuralfuel is a tool for federated learning of neural aircraft fuel-flow models.

Detailed flight data with fuel information (such as QAR data) is hard to share for privacy reasons, but a small neural network model can often be shared.

The models calculate the total fuel flow from Mach number, pressure altitude, mass, energy-rate variables and static air temperature. The training uses physical constraints. The inputs, the network and the constraints are described in [docs/model.md](docs/model.md).

![A. Five flight inputs feed the recorder MLP. Temperature supplies a separate correction. Five sketches show the recorder training penalties. B. The ACARS neural network corrects the drag-based fuel estimate used in climb, cruise and descent.](docs/img/model.png)

## Install

```sh
uv pip install neuralfuel
uv run neuralfuel --help
```

This installs the library, the command `neuralfuel` and the shared models. `uv run neuralfuel models` lists the models.

To run the examples or to contribute a model, clone the repository (https://github.com/open-aviation/neuralfuel). The examples and the documentation are only there:

```sh
git clone https://github.com/open-aviation/neuralfuel
cd neuralfuel
uv sync
```

The quick start with synthetic data is in [docs/quickstart.md](docs/quickstart.md).

## Shared models

The shared models come with the package. In the repository they are in the folder [`models/`](models/README.md), one folder per aircraft type (lower-case ICAO type code), each with a model card.

The models come in two tiers:

- `recorder`: trained on flight-recorder data. The A320 with CFM56-5B engines has such models.
- `osint` (open-source intelligence) networks learn fuel flow directly from the fuel consumed between public ACARS reports. All 16 types support clean climb and cruise within their documented coverage. Descent estimates are experimental.

The cruise-calibrated grey-box baseline is available in AeroX. It estimates flow from drag and engine data in kg/s. NeuralFuel returns kg/h from its trained networks, including archived distilled checkpoints. [AeroX fuel model](https://github.com/open-aviation/aerox/blob/main/docs/fuel.md)

### Supported models

| Family | Aircraft with direct ACARS models |
|---|---|
| Airbus | [A319](models/a319/README.md), [A320](models/a320/README.md), [A321](models/a321/README.md), [A20N](models/a20n/README.md), [A21N](models/a21n/README.md), [A332](models/a332/README.md), [A333](models/a333/README.md), [A359](models/a359/README.md) |
| Boeing | [B737](models/b737/README.md), [B738](models/b738/README.md), [B739](models/b739/README.md), [B744](models/b744/README.md), [B772](models/b772/README.md), [B77W](models/b77w/README.md), [B789](models/b789/README.md), [B78X](models/b78x/README.md) |

Each OSINT fit jointly learns climb and cruise. Its standard and XS catalogue entries use identical compact weights. The model cards report climb, cruise and experimental descent errors against measured interval burn on held-out aircraft. The A320 CFM56-5B also has recorder models that support descent. For data with matched surveillance, the direct trainer can learn from fuel consumed along an observed flight path. [Engine variants and evidence](models/README.md) · [Trajectory-based training](docs/training.md#training-with-a-measured-trajectory)

Accuracy of the standard A320 recorder model on the test flights, which were not used in the training:

![Left: predicted against measured fuel flow of the test blocks, MAPE 2.42 % in all phases and 1.76 % in cruise. Right: trip fuel error of 110 test flights, mean +0.07 %, standard deviation 0.56 %.](docs/img/accuracy.png)

## Use a neuralfuel model

`load` takes an ICAO type code and finds the model among the shared models of the package. `load("a320")` gives the A320 recorder model, the main model of the A320. The engine families, the sizes, the tiers and the use of your own models folder are explained in [docs/use.md](docs/use.md).

```python
from neuralfuel.model import load
from neuralfuel.inference import fuel_flow

model = load("a320")
fuel_flow(model, mach=0.78, alt_ft=37000, mass_kg=62000, sat_k=225.0)  # kg/h
```

The model is smooth and obeys the physical constraints, so it can also give performance quantities such as the specific air range ([`examples/02_cruise_performance.py`](examples/02_cruise_performance.py)):

![Specific air range of the A320 recorder model against Mach for three altitudes and three masses. Each curve is solid inside the data coverage and thin dashed inside the model coverage only, up to the MMO of 0.82.](docs/img/sar_mach.png)

The model gives a fuel flow at every state, also outside its data coverage. `predict(model, x, coverage=True)` also labels each state: inside the data coverage, inside the model coverage only, or outside both (see "Coverage" in [docs/use.md](docs/use.md)).

Most types have only OSINT-tier models. For such a type, `load` gives an `OsintTierWarning` with the accuracy statement of the model:

```python
from neuralfuel.model import load
from neuralfuel.inference import fuel_flow

model = load("b738")  # OsintTierWarning with the accuracy statement, once per file
model = load("b738", tier="osint")  # the same model, no warning
fuel_flow(model, mach=0.79, alt_ft=38500, mass_kg=61000, sat_k=221.7)  # kg/h
model.accuracy  # cruise_fuel_error_pct, systematic_uncertainty_pct, valid_phases

neo = load("a20n")  # A20N, the model for all engines (LEAP-1A and PW1100G)
leap = load("a20n", engine="leap_1a")  # the model for one engine family
```

On A320 CFM56-5B recorder test flights at or above 10,000 ft, the standard ACARS model averaged 6.30% absolute error in climb, 1.96% in cruise and 22.81% in descent. The default recorder model averaged 1.23%, 1.76% and 7.03% on the same blocks. Aircraft cards report held-out interval-burn errors across the fleet. [A320 model card](models/a320/README.md)

![A320 CFM56-5B ACARS and recorder predictions in cruise and across constant-speed descent and climb. At Mach 0.76, 34,000 ft and 62 tonnes the curves agree closely in level flight and diverge in steep climb and descent. Line styles show coverage.](docs/img/osint_tier.png)

## Contributing to the federated model training

A user can continue the training of a public shared model on local data and share only the model weights, the run record and an aggregate validation report; the raw data stays with the user. neuralfuel combines the contributions of users into the next shared model without revealing any flight data. The workflow and the quality check of a contribution are described in [docs/federated.md](docs/federated.md).

![One federated round: users train on private data and share only the model weights, the run record and the validation report](docs/img/federated_round.png)

To contribute a model trained on your own data, see [`CONTRIBUTING.md`](CONTRIBUTING.md).

### Contributing with an AI coding agent

The file [`AGENTS.md`](AGENTS.md) gives an AI coding agent the complete workflow with exact commands. You can ask an agent to do the work:

> Read AGENTS.md. Then write an adapter for my data file, check it, train a model and prepare a contribution.

The agent does not read your data. It works from two commands that print summaries only, never rows, identifiers, dates or positions:

- `neuralfuel profile` reports the column names, types, missing fractions and value ranges of the measurement columns.
- `neuralfuel check` tests the converted data against physics. A wrong unit or scale factor gives an error that names the column.

With these two commands the agent can write and correct the adapter that converts your file format to the neuralfuel schema, which is the hardest step for a new user. Every command has a `--json` output and fixed exit codes.

## Documentation

The documentation starts at [docs/index.md](docs/index.md).

## Licence

GPL-3.0-only, see [`LICENSE`](LICENSE).
