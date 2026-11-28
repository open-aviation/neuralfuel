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

This installs the library and the command `neuralfuel`. The shared models (`models/`), the examples and the documentation are in the repository (https://github.com/open-aviation/neuralfuel), not in the PyPI package. To get them, clone the repository instead:

```sh
git clone https://github.com/open-aviation/neuralfuel
cd neuralfuel
uv sync
```

The quick start with synthetic data is in [docs/quickstart.md](docs/quickstart.md).

## Shared models

The folder [`models/`](models/README.md) holds the shared models, one folder per aircraft type (lower-case ICAO type code).

The models come in two tiers:

- `recorder`: trained on flight-recorder data. The A320 with CFM56-5B engines has such models.
- `open`: made without flight-recorder data. The shape of the fuel flow comes from physics (the aerox drag model and one engine law), the level from fuel totals in public ACARS messages. These models are valid in climb and cruise, not in descent.

### Supported models

| type | engine | tier | valid phases | cruise fuel error % | systematic uncertainty % | model card |
|---|---|---|---|---|---|---|
| A319 | CFM56-5B | open | climb, cruise | 4.0 | 3.7 | [`models/a319/`](models/a319/README.md) |
| A320 | CFM56-5B | recorder | climb, cruise, descent | 1.8 | - | [`models/a320/`](models/a320/README.md) |
| A320 | CFM56-5B | open | climb, cruise | 4.0 | 2.9 | [`models/a320/`](models/a320/README.md) |
| A320 | V2500 | open | climb, cruise | 3.5 | 3.8 | [`models/a320/`](models/a320/README.md) |
| A20N | LEAP-1A | open | climb, cruise | 2.5 | 2.6 | [`models/a20n/`](models/a20n/README.md) |
| A20N | PW1100G | open | climb, cruise | 5.5 | 4.4 | [`models/a20n/`](models/a20n/README.md) |
| A321 | all | open | climb, cruise | 5.5 | 5.3 | [`models/a321/`](models/a321/README.md) |
| A21N | PW1100G | open | climb, cruise | 3.5 | 4.0 | [`models/a21n/`](models/a21n/README.md) |
| A332 | all | open | climb, cruise | 5.5 | 4.1 | [`models/a332/`](models/a332/README.md) |
| A333 | all | open | climb, cruise | 3.0 | 3.7 | [`models/a333/`](models/a333/README.md) |
| A359 | Trent XWB | open | climb, cruise | 2.5 | 2.3 | [`models/a359/`](models/a359/README.md) |
| B737 | CFM56-7B | open | climb, cruise | 3.5 | 5.3 | [`models/b737/`](models/b737/README.md) |
| B738 | CFM56-7B | open | climb, cruise | 3.0 | 3.9 | [`models/b738/`](models/b738/README.md) |
| B739 | CFM56-7B | open | climb, cruise | 4.5 | 4.2 | [`models/b739/`](models/b739/README.md) |
| B744 | all | open | climb, cruise | 4.5 | 7.7 | [`models/b744/`](models/b744/README.md) |
| B772 | all | open | climb, cruise | 3.0 | 4.3 | [`models/b772/`](models/b772/README.md) |
| B77W | GE90-115B | open | climb, cruise | 3.0 | 3.9 | [`models/b77w/`](models/b77w/README.md) |
| B789 | all | open | climb, cruise | 3.5 | 4.4 | [`models/b789/`](models/b789/README.md) |
| B78X | all | open | climb, cruise | 3.5 | 3.9 | [`models/b78x/`](models/b78x/README.md) |

- Engine "all": the model is for all engines of the type.
- Cruise fuel error: for the recorder model, the mean error on test flights. For an open-tier model, the estimated error of the cruise fuel flow at one state. It includes the scatter between aircraft and between states, which partly averages out over many flights.
- Systematic uncertainty: an open-tier model has a shape from physics (how the fuel flow changes with Mach, altitude, mass and energy rate) and a level (one scale factor for all states, fitted to public ACARS messages). The systematic uncertainty is the estimated uncertainty of this scale factor, in per cent. It is a bias: the same percentage at every state, in climb, in cruise and in the trip fuel. It does not average out over many flights, and it does not include errors of the shape.
- Both numbers of the open-tier models are partly assumptions. The only test against recorder data is the A320 with CFM56-5B engines, where the fuel flow of the open-tier model is 0.3 % lower than that of the recorder model on average over the cruise states inside both valid envelopes, and from 1.9 % lower to 0.4 % higher state by state. [`models/README.md`](models/README.md) explains which parts are assumed.
- Each model has a standard size and a small size (`xs`).

Each model card gives the evidence, the valid envelope and the limits of its models. Read the card before you use an open-tier model: some models have known limits, and the B744 model must be used with care. The table with a note for each model and the explanation of the accuracy numbers is in [`models/README.md`](models/README.md).

Accuracy of the standard A320 recorder model on the test flights, which were not used in the training:

![Left: predicted against measured fuel flow of 69,933 test blocks of 10 s, close to the diagonal, MAPE 2.42 % in all phases and 1.76 % in cruise. Right: histogram of the trip fuel error of 110 test flights, mean +0.07 %, standard deviation 0.56 %, all within -1.8 to +1.5 %.](docs/img/accuracy.png)

## Use a neuralfuel model

You can use the A320 recorder model to estimate fuel flow as follows. The example needs a clone of the repository and runs from the repository root: `load("a320")` finds the recorder model in the folder `models/a320/` (see [docs/use.md](docs/use.md) for the other folders, the engine families, the sizes and the model tiers). For a type with only open-tier models, such as `load("b738")`, `load` gives an `OpenTierWarning` with the accuracy statement of the model.

```python
from neuralfuel.model import load
from neuralfuel.inference import fuel_flow

model = load("a320")
fuel_flow(model, mach=0.78, alt_ft=37000, mass_kg=62000, sat_k=225.0)  # kg/h
```

The model is smooth and obeys the physical constraints, so it can also give performance quantities such as the specific air range ([`examples/02_cruise_performance.py`](examples/02_cruise_performance.py)):

![Specific air range of the A320 recorder model against Mach at 31,000, 35,000 and 37,000 ft for 56, 62 and 68 t. A circle marks the largest specific air range of each curve; the parts outside the valid envelope are dotted.](docs/img/sar_mach.png)

Most types have only open-tier models. The shape of their fuel flow comes from physics and the level from fuel totals in public ACARS messages. They are valid in climb and cruise, not in descent. The types, engine families and accuracy numbers are in the table [Supported models](#supported-models) and in [`models/README.md`](models/README.md).

```python
from neuralfuel.model import load
from neuralfuel.inference import fuel_flow

model = load("b738")  # OpenTierWarning with the accuracy statement, once per file
model = load("b738", tier="open")  # the same model, no warning
fuel_flow(model, mach=0.79, alt_ft=38500, mass_kg=61000, sat_k=221.7)  # kg/h
model.accuracy  # cruise_fuel_error_pct, systematic_uncertainty_pct, valid_phases

neo = load("a20n", engine="leap_1a")  # a type with two engine families
```

The systematic uncertainty is an estimated bias of the same percentage at every state. The A320 with CFM56-5B engines has both a recorder model and an open-tier model, so here the open-tier model can be compared with a model trained on flight-recorder data. At 44 cruise states inside both valid envelopes, the fuel flow of the open-tier model is 0.3 % lower on average, and from 1.9 % lower to 0.4 % higher state by state. The open-tier model is lower at the lower altitudes. This is inside its systematic uncertainty of 2.9 %. The recorder model itself has a cruise fuel error of 1.8 %. The other open-tier models have no such test ([`examples/10_open_tier.py`](examples/10_open_tier.py)):

![Two panels for the A320 with CFM56-5B engines in level flight. Left: fuel flow against Mach at 35,000 ft and 65 t for the recorder model and the open-tier model. Each curve is drawn only inside the valid envelope of its model. A dot marks each end at the Mach limit of an envelope: the recorder model is valid to Mach 0.785, the open-tier model from Mach 0.755 to 0.800. A dashed vertical line marks the MMO of 0.82. The open-tier curve has a band of plus and minus 2.9 percent, its estimated systematic uncertainty. Right: the difference of the open-tier model from the recorder model against Mach, in the Mach range where both models are valid, one line for each altitude from 33,500 to 37,500 ft, each the mean over the masses at that altitude. The open-tier model is lower at the lower altitudes: on average 1.2 percent lower at 33,500 ft and 0.3 percent higher at 37,500 ft. Over the 44 cruise states inside both envelopes the differences are from minus 1.9 to plus 0.4 percent, mean minus 0.3 percent, all inside the band of plus and minus 2.9 percent.](docs/img/open_tier.png)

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
