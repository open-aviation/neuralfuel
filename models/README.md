# Shared models

One folder per aircraft type. The folder name is the ICAO type code in lower case. Each folder has a model card (`README.md`) with the files, the settings, the evidence, the checks, the data coverage, the model coverage and the limits of its models.

## Models

| folder | engine family | tier | sizes | cruise fuel error % | systematic uncertainty % | valid phases | notes |
|---|---|---|---|---|---|---|---|
| [`a20n/`](a20n/README.md) | LEAP-1A | osint | standard, xs | 2.5 | 2.6 | climb, cruise | known mass |
| [`a20n/`](a20n/README.md) | PW1100G | osint | standard, xs | 5.5 | 4.4 | climb, cruise | assumed mass; held-out bias +6.0 % |
| [`a21n/`](a21n/README.md) | PW1100G | osint | standard, xs | 3.5 | 4.0 | climb, cruise | assumed mass, fleet fallback |
| [`a319/`](a319/README.md) | CFM56-5B | osint | standard, xs | 4.0 | 3.7 | climb, cruise | assumed mass, fleet fallback; 10 aircraft |
| [`a320/`](a320/README.md) | CFM56-5B | recorder | standard, xs | 1.8 (test) | - | climb, cruise, descent | flight-recorder data of two aircraft; descent error about 7 % |
| [`a320/`](a320/README.md) | CFM56-5B | osint | standard, xs | 4.0 | 2.9 | climb, cruise | assumed mass; 0.997 x the recorder model |
| [`a320/`](a320/README.md) | V2500 | osint | standard, xs | 3.5 | 3.8 | climb, cruise | assumed mass |
| [`a321/`](a321/README.md) | all | osint | standard, xs | 5.5 | 5.3 | climb, cruise | all engines; assumed mass, fleet fallback |
| [`a332/`](a332/README.md) | all | osint | standard, xs | 5.5 | 4.1 | climb, cruise | mixed engines; evidence differs by 4.7 points; held-out bias -11.2 % |
| [`a333/`](a333/README.md) | all | osint | standard, xs | 3.0 | 3.7 | climb, cruise | mixed engines; evidence differs by 3.5 points |
| [`a359/`](a359/README.md) | Trent XWB | osint | standard, xs | 2.5 | 2.3 | climb, cruise | known mass; Mach response tested only near 0.85 |
| [`b737/`](b737/README.md) | CFM56-7B | osint | standard, xs | 3.5 | 5.3 | climb, cruise | assumed mass, fleet fallback; evidence differs by 4.6 points |
| [`b738/`](b738/README.md) | CFM56-7B | osint | standard, xs | 3.0 | 3.9 | climb, cruise | known mass; one operator group |
| [`b739/`](b739/README.md) | CFM56-7B | osint | standard, xs | 4.5 | 4.2 | climb, cruise | assumed mass, fleet fallback; 5 aircraft |
| [`b744/`](b744/README.md) | all | osint | standard, xs | 4.5 | 7.7 | climb, cruise | engine not known; assumed mass, fleet fallback; use with care |
| [`b772/`](b772/README.md) | all | osint | standard, xs | 3.0 | 4.3 | climb, cruise | engine not known; known mass |
| [`b77w/`](b77w/README.md) | GE90-115B | osint | standard, xs | 3.0 | 3.9 | climb, cruise | known mass |
| [`b789/`](b789/README.md) | all | osint | standard, xs | 3.5 | 4.4 | climb, cruise | engine not known; assumed mass |
| [`b78x/`](b78x/README.md) | all | osint | standard, xs | 3.5 | 3.9 | climb, cruise | engine not known; assumed mass |

"all" in the engine column: the model is for all engines of the type (the file has no engine family). For the recorder model, the cruise fuel error column gives the cruise MAPE of its test split (1.76 % standard, 1.77 % xs); it has no accuracy statement in the file. For the OSINT-tier models the numbers are the accuracy statement of the files, the same for both sizes. `uv run neuralfuel models` prints the same list from the metadata of the files, with the data source of the data coverage of each model.

## Coverage

Each model has two regions of flight states. Both are stored in the model file and in the ONNX metadata (see "Coverage" in [`docs/use.md`](../docs/use.md)).

- **Data coverage**: the region supported by measurements. The accuracy statement (cruise fuel error and systematic uncertainty) refers to this region. For the recorder model it is the region of its training data. For an OSINT-tier model it is the region of the cruise fuel totals that its level was fitted to.
- **Model coverage**: the region where the physics supports the model. The physical constraints of the training hold there, and the aircraft limits bound it: Mach up to the MMO, CAS up to the VMO, the mass and altitude ranges of the type. It is the same definition for both tiers.

A state inside the model coverage only is physically consistent, but no data tests it. Use such a state with care, and report the share of such states with a result. `predict(model, x, coverage=True)` gives the code `data`, `model` or `outside` of each state. For an OSINT-tier model a state is `data` only if it is also inside the model coverage, because the cruise fuel totals do not limit the vertical speed and the acceleration in level flight.

For the shipped OSINT-tier models the data coverage is cruise only. The fuel totals come from cruise, so climb and descent have no data. Climb is a valid phase of these models because it is inside the model coverage (physics), but no data tests it. Most OSINT-tier models have no temperature in their evidence: their data coverage then has no limit of the ISA deviation. The data coverage of the OSINT-tier models is published as aggregates of many runs: each bound is the 1 % or 99 % quantile of the run means, rounded outward (Mach to 0.005, altitude to 500 ft, mass to 1 t, W/delta to 1 t for a narrow body and 5 t for a wide body, ISA deviation to 1 K), and the number of runs is rounded down to two significant digits.

## OSINT tier

A model of the `osint` tier is made without flight-recorder data. The shape of the fuel flow (the change with Mach, altitude, mass and energy rate) comes from physics: a grey box with the drag model of aerox and one engine law with the engine constants of the ICAO engine databank (see "Grey box" in [`docs/model.md`](../docs/model.md)). The models were made with three versions of aerox: seven with aerox 0.5, eight with aerox 0.7 and three (A359, B789, B78X) with aerox 0.7.1. The drag of the types of the older models is the same in aerox 0.7.1. Each model card states the aerox version of its model. The level of the fuel flow (one factor for all states) is fitted to the fuel totals in public ACARS messages. The network is then distilled from the grey box with `neuralfuel release-osint` (see [`docs/training.md`](../docs/training.md)).

An OSINT-tier model is valid in climb and cruise. It is not valid in descent: the grey box has the ICAO idle fuel flow as its floor, which is too low in flight. Its model coverage has no descent: no state with a geometric vertical speed below -300 ft/min (`min_vs_fpm`), and an energy rate from -0.005. Its data coverage is the region of the cruise fuel totals of its level; climb is inside its model coverage only. The distillation used states of an assumed operation (the run record keeps their box as `distil_operation`); they are a training input, not a coverage.

`neuralfuel.model.load` takes the recorder model of a type (of the engine family, if `engine` is given) if there is one. Otherwise it takes the OSINT-tier model and gives an `OsintTierWarning` once per file, with the accuracy statement: for example `load("b738")`, or `load("a320", engine="v2500")`, because this folder has no V2500 recorder model. A type with OSINT-tier models of two engine families needs `engine=...`: `load("a20n")` raises `ValueError`. `tier="osint"` loads an OSINT-tier model without the warning.

An OSINT-tier model has a shape and a level:

- The shape is how the fuel flow changes with Mach, altitude, mass and energy rate. It comes from physics.
- The level is one scale factor for all states. It is fitted to the fuel totals in public ACARS messages.

The accuracy statement of each OSINT-tier model has two numbers:

- **Systematic uncertainty**: the estimated uncertainty of the level, in per cent. It is a bias. An error of the level changes the fuel flow by the same percentage at every state, in climb and in cruise, and it changes the trip fuel by the same percentage. It does not average out over many flights. It does not include errors of the shape, for example a wrong response to Mach; the model card describes the known errors of the shape. The systematic uncertainty is the root of the sum of squares of the statistical error of the fit and the uncertainties from the mass of the flights, the temperature, the fuel totals, the engine mix and the fleet, plus half the difference of the two kinds of evidence where they disagree.
- **Cruise fuel error**: the estimated error of the cruise fuel flow at one state, in per cent. It includes the scatter between aircraft and between states. This part of the error partly averages out over many flights. The value comes from a rule: 2.5 % for a level from flights with known mass, 3.0 % from flights with assumed mass, plus 0.5 points where most messages have no temperature, plus 1 point where the residuals of the fit change with Mach, and plus 1 point where held-out aircraft show a median bias above 3 %.

Some parts of these numbers are assumptions, not measurements:

- The base values of the cruise fuel error (2.5 % and 3.0 %) come from a test on A320 recorder data that was reduced to reports like those in the messages. The rule assumes that these values also apply to the other types.
- The term for the fleet fallback value of the mass, the term for an unknown engine and the added points of the cruise rule are assumed values.
- The only test against recorder data is the A320 with CFM56-5B engines. There, the fuel flow of the OSINT-tier model is 0.35 % lower than that of the recorder model on average over the cruise states inside the data coverage of both models, and from 2.1 % lower to 0.4 % higher state by state.

The evidence of a level is of two kinds:

- **flights with known mass**: the messages give the mass of the flight;
- **flights with assumed mass**: the mass comes from a reference value of the fleet or the type. For the A21N, A321, A319, B739, B737 and B744 no such reference was available, so a fleet fallback value is used. The levels of these models are the least certain; the B744 has a systematic uncertainty of 7.7 % and must be used with care.

Each model card gives the kind of evidence, the numbers of flights and aircraft, and the parts of the systematic uncertainty. Further limits of the OSINT-tier models: the A332 and A333 models are for mixed engines, and their two kinds of evidence differ by 3.5 to 4.7 points; the engine is not known for the B772, B789, B78X and B744 models; the B738 evidence comes from one operator group; the messages test the Mach response of the A359 model only near Mach 0.85.

## Files

For each model, the folder has these files:

| File | Content |
|---|---|
| `.pt` | The model: weights, standardization, temperature rule, aircraft settings, coverage (data coverage, its data source and model coverage), tier and accuracy statement, and for an OSINT-tier model the settings of the grey box. Training continues from this file (not from an OSINT-tier model: a first model from flight data for such a type is trained from scratch). |
| `.onnx` | The same network for use without PyTorch (onnxruntime, CasADi). Made from the `.pt` with `neuralfuel export` or `release-osint`. |
| `.run.json` | Training record (a model trained directly, for example with `neuralfuel release`, or distilled with `neuralfuel release-osint`). |
| `.validation.json` | Validation report (a model trained directly on flight data). |
| `.check.json` | Result of the checks of a model of a new type (an OSINT-tier model, written by `neuralfuel release-osint`). Its report-only rows (status `info`) give the deviation from the grey box over the data coverage and over the whole model coverage. |
| `.merge.json` | Merge record (a merged model, written by `neuralfuel merge`): the method, the hashes of the base and of the contributions, the coverage of the merged model and the quality check against the base. |

A model has one of three layouts:

- trained directly: `.pt`, `.onnx`, `.run.json`, `.validation.json`;
- OSINT tier: `.pt`, `.onnx`, `.run.json`, `.check.json`. An OSINT-tier model has no validation report from data;
- merged: `.pt`, `.onnx`, `.merge.json`. A merged model has no validation report from data; the users validate it on their own data.

`tests/test_shared_models.py` checks that the weights hash of each `.pt` equals `weights_sha256` of its `.run.json` or, without one, of its `.merge.json`, and fails when a model has neither. `tests/test_tiers.py` checks the list of the models in this folder and their accuracy statements.

File names: `nf-<type>-<engine family>.pt` for the standard size, and the same name with `-xs` for the small size. A model for all engines of a type has no engine part: `nf-<type>.pt`. A model of the `osint` tier (made from open data) has `-osint` before the size part: `nf-<type>-<engine family>-osint.pt` and `nf-<type>-<engine family>-osint-xs.pt`. The tiers are explained in [`docs/model.md`](../docs/model.md). A file without a tier, such as the A320 recorder files, is a `recorder` model.

The package on PyPI holds this folder as `neuralfuel/models`. `neuralfuel.model.load("a320")` loads a model of this folder by its type designator, and `uv run neuralfuel models` lists the models with their engine family, tier, size and accuracy statement. Both read the type, the engine family, the tier and the size from the metadata of each file, not from its name (see [`docs/use.md`](../docs/use.md)).

The file names and the two sizes are explained in [`docs/model.md`](../docs/model.md), the use of the files in [`docs/use.md`](../docs/use.md). The maintainers publish a new shared model as described in [`docs/federated.md`](../docs/federated.md), section "Workflow for a maintainer".
