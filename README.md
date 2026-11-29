# neuralfuel

neuralfuel is a tool for federated learning of neural aircraft fuel-flow models.

Detailed flight data with fuel information (such as QAR data) is hard to share for privacy reasons, but a small neural network model can often be shared.

The models calculate the total fuel flow from Mach number, pressure altitude, mass, energy-rate variables and static air temperature. The training uses physical constraints. The inputs, the network and the constraints are described in [docs/model.md](docs/model.md).

![The six inputs, the network, the fixed temperature rule and the physical constraints of the model](docs/img/model.png)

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
- `osint`: made without flight-recorder data. OSINT stands for open-source intelligence: the level of these models comes from fuel totals in public ACARS messages. The shape of the fuel flow comes from physics (the aerox drag model and one engine law). These models are valid in climb and cruise, not in descent.

### Supported models

| type | engine | tier | valid phases | cruise fuel error % | systematic uncertainty % | model card |
|---|---|---|---|---|---|---|
| A319 | CFM56-5B | osint | climb, cruise | 4.0 | 3.7 | [`models/a319/`](models/a319/README.md) |
| A320 | CFM56-5B | recorder | climb, cruise, descent | 1.8 | - | [`models/a320/`](models/a320/README.md) |
| A320 | CFM56-5B | osint | climb, cruise | 4.0 | 2.9 | [`models/a320/`](models/a320/README.md) |
| A320 | V2500 | osint | climb, cruise | 3.5 | 3.8 | [`models/a320/`](models/a320/README.md) |
| A20N | LEAP-1A | osint | climb, cruise | 2.5 | 2.6 | [`models/a20n/`](models/a20n/README.md) |
| A20N | PW1100G | osint | climb, cruise | 5.5 | 4.4 | [`models/a20n/`](models/a20n/README.md) |
| A321 | all | osint | climb, cruise | 5.5 | 5.3 | [`models/a321/`](models/a321/README.md) |
| A21N | PW1100G | osint | climb, cruise | 3.5 | 4.0 | [`models/a21n/`](models/a21n/README.md) |
| A332 | all | osint | climb, cruise | 5.5 | 4.1 | [`models/a332/`](models/a332/README.md) |
| A333 | all | osint | climb, cruise | 3.0 | 3.7 | [`models/a333/`](models/a333/README.md) |
| A359 | Trent XWB | osint | climb, cruise | 2.5 | 2.3 | [`models/a359/`](models/a359/README.md) |
| B737 | CFM56-7B | osint | climb, cruise | 3.5 | 5.3 | [`models/b737/`](models/b737/README.md) |
| B738 | CFM56-7B | osint | climb, cruise | 3.0 | 3.9 | [`models/b738/`](models/b738/README.md) |
| B739 | CFM56-7B | osint | climb, cruise | 4.5 | 4.2 | [`models/b739/`](models/b739/README.md) |
| B744 | all | osint | climb, cruise | 4.5 | 7.7 | [`models/b744/`](models/b744/README.md) |
| B772 | all | osint | climb, cruise | 3.0 | 4.3 | [`models/b772/`](models/b772/README.md) |
| B77W | GE90-115B | osint | climb, cruise | 3.0 | 3.9 | [`models/b77w/`](models/b77w/README.md) |
| B789 | all | osint | climb, cruise | 3.5 | 4.4 | [`models/b789/`](models/b789/README.md) |
| B78X | all | osint | climb, cruise | 3.5 | 3.9 | [`models/b78x/`](models/b78x/README.md) |

- Engine "all": the model is for all engines of the type.
- Cruise fuel error: the error of the cruise fuel flow at one state. It is measured on test flights for the recorder model and estimated for an OSINT-tier model.
- Systematic uncertainty: the estimated bias of an OSINT-tier model, the same percentage at every state. It does not average out over many flights.
- Each model has a **data coverage** (the region supported by measurements, where the accuracy numbers hold) and a **model coverage** (the region up to the aircraft limits where the physical constraints hold, not tested by data). For the OSINT-tier models the data coverage is cruise only.
- Each model has a standard size and a small size (`xs`).

The accuracy numbers of the OSINT-tier models are partly assumptions. [`models/README.md`](models/README.md) explains the numbers, the coverage and the limits of the models. Read the model card before you use an OSINT-tier model: the B744 model must be used with care.

Accuracy of the standard A320 recorder model on the test flights, which were not used in the training:

![Left: predicted against measured fuel flow of the test blocks, MAPE 2.42 % in all phases and 1.76 % in cruise. Right: trip fuel error of 110 test flights, mean +0.07 %, standard deviation 0.56 %.](docs/img/accuracy.png)

## Use a neuralfuel model

`load` takes an ICAO type code and finds the model among the shared models of the package. `load("a320")` gives the A320 recorder model. The engine families, the sizes, the tiers and the use of your own models folder are explained in [docs/use.md](docs/use.md).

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

neo = load("a20n", engine="leap_1a")  # a type with two engine families
```

The A320 with CFM56-5B engines has both a recorder model and an OSINT-tier model, so here the two can be compared. At 41 cruise states inside the data coverage of both models, the fuel flow of the OSINT-tier model is 0.35 % lower on average, and from 2.1 % lower to 0.4 % higher state by state. This is inside its systematic uncertainty of 2.9 %. The other OSINT-tier models have no such test ([`examples/10_osint_tier.py`](examples/10_osint_tier.py)):

![Left: fuel flow against Mach at 35,000 ft and 65 t for the A320 recorder model and the A320 OSINT-tier model, solid inside the data coverage and thin dashed inside the model coverage only, with the band of the systematic uncertainty of the OSINT-tier model. Right: the difference of the OSINT-tier model from the recorder model against Mach, one line for each altitude from 33,000 to 38,000 ft, all inside the band of plus and minus 2.9 %.](docs/img/osint_tier.png)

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
