# Training

The commands below assume that `local.toml` names the data file and the adapter (see [data.md](data.md)). With the synthetic data of the quick start, add the data file and `--adapter synthetic` to `prep`, as in [quickstart.md](quickstart.md). The examples use the folders `work/prep` and `work/run`; `work/` is in `.gitignore`.

## Prepare

```sh
uv run neuralfuel check
uv run neuralfuel prep --out work/prep
```

`prep` writes the 10 s blocks, the steady windows and the split by flight (see "Preparation" in [data.md](data.md)). The output gives the counts per split. `prep.json` records the preparation settings; `train`, `release`, `validate` and `local-fit` read them, so keep it in the folder.

## Train from scratch

For a new aircraft type, or the first model of a type, give the aircraft type and, for an engine-specific model, the engine family:

```sh
uv run neuralfuel train work/prep --out work/run --seed 0 --aircraft a320 --engine cfm56_5b
```

`--size xs` trains the small size (3 hidden layers of 32). The default aircraft settings come from the aerox library. For a type that aerox does not have, or a value that aerox does not have, give the aircraft settings with `--set`; a value given with `--set` also overrides the aerox value (see "Aircraft-type settings" in [model.md](model.md)). `aircraft.wing_area_m2` is optional; without it the data coverage has no lift coefficient.

A model from scratch has no base model. `check-model` without `--base` runs the checks of a model of a new type on it (see "Quality check of a model of a new type" in [federated.md](federated.md)).

## Continue from a shared model

A contribution continues the training of the shared model of the aircraft type and engine family:

```sh
uv run neuralfuel train work/prep --init models/a320/nf-a320-cfm56_5b.pt --out work/run
```

The standardization constants, the temperature rule, the aircraft settings and the constraint settings of the shared model are kept, so the models of different users stay compatible. `--aircraft` and `--engine` are ignored with `--init`. The training protects the shared model against forgetting (see [federated.md](federated.md)). The first output line gives the hash of the base model and the protection setting. `--no-protect` switches the protection off; do not use it for a contribution. If the run record has a `protection.warning`, the given model file has no data coverage. `--init` refuses every OSINT-tier model (exit code 2), with or without a data coverage: a first model from flight data for such a type is trained from scratch (path B in `AGENTS.md`). The training rebuilds the drag-slope table of P7 from the stored settings with the installed aerox. If the rebuilt table does not have the stored SHA-256, the drag table of the shared model cannot be reproduced: the training stops with exit code 2, and the message names the aerox version of the model and the installed aerox version. Install the aerox version of the model in that case. A model with P7 settings and no stored SHA-256 also stops the training with exit code 2.

The data coverage of a continued model is the union of the data coverage of the shared model and the data coverage of the local training data. The run record also holds the local data coverage alone (`local_data_coverage`, the declared region). A model continued from a file without a data coverage gets only the local data coverage. The model coverage comes from the aircraft and constraint settings, which the continued model keeps (see "Coverage" in [model.md](model.md)).

## Training budget

The budget is a number of update steps (default 19,500, batch 4,096). This is the number that the full A320 dataset (875 training flights) gets in about 150 passes (128 steps per pass). A fixed number of passes undertrains a small dataset, because it gets few updates; with a fixed number of steps, a small dataset gets as many updates as a large one. Do not lower the budget for a small dataset.

- The optimizer is AdamW (learning rate 0.002, weight decay 1e-6).
- The learning rate follows a cosine from 0.002 to 0.00002 over the steps.
- The validation loss (mean squared error of ln fuel flow on the validation blocks) is computed every 130 steps (`eval_every`).
- Training stops early after 3,900 steps without a better validation loss (`patience_steps`, option `--patience-steps`).
- The model with the lowest validation loss is kept.

The older budget in passes over the data is available with `--epochs` (and `--patience` in passes, default 30); run records written with it have `budget` `epochs`.

A short step count (for example `--steps 2000`) is allowed only to test the workflow, for example on the synthetic data. Never use it for a contribution or a release. Run times are in [quickstart.md](quickstart.md).

## Settings

`train` and `release` take these options (all options: [cli.md](cli.md)):

| option | default | meaning |
|---|---|---|
| `--seed` | 0 | random seed (`release`: `--seeds`) |
| `--size` | `standard` | `standard` or `xs` (`release`: `--sizes`) |
| `--aircraft`, `--engine` | `a320`, none | aircraft type and engine family; ignored with `--init` |
| `--steps` | 19500 | budget in update steps |
| `--patience-steps` | 3900 | early stopping |
| `--device` | `auto` | `auto` uses the GPU if there is one; `cpu`, `cuda` or `cuda:N` |
| `--threads` | 4 | CPU threads |
| `--set KEY=VALUE` | | any field of `TrainConfig` (`src/neuralfuel/train.py`) or of its `loss` (`LossConfig`, `src/neuralfuel/losses.py`) and `aircraft` entries |

The drag-rise term P7 (see "Loss and physical constraints" in [model.md](model.md)) is on by default for a type with an aerox drag model with wave drag. Its settings:

| setting | default | meaning |
|---|---|---|
| `loss.drag_rise` | 0.01 | weight; 0 switches the term off |
| `loss.drag_rise_mach_min` | 0.70 | lowest Mach of the P7 states; the highest is the MMO |
| `loss.drag_rise_cl_factor` | 1.1 | upper lift coefficient of the P7 states, as a factor on the largest lift coefficient of the cruise windows |

For a type where P7 is not available (aerox does not have the type, its drag model has no wave drag, no wing area, or no cruise lift coefficient in the data coverage), the training runs without P7 and says so: a log line, a note in the `notes` of the command output and `drag_rise: null` with the reason in `drag_rise_note` of the run record. An explicit `--set loss.drag_rise=<positive>` gives the same note and no error, because the default weight is already positive.

Examples of `--set`: `--set loss.window=0.1`, `--set lr=0.001`, `--set temperature=free`, `--set aircraft.mmo=0.86`. A list value is written as `[a,b]`. The value must have the type of the setting (a number for a number, `true` or `false` for a flag); an unknown name, a wrong type or a value out of range (for example `eval_every=0`) stops the command with exit code 2 before the training. With `--init`, do not change the temperature rule, the aircraft settings or the constraint settings: they come from the given model.

The training stops with exit code 2 at the first non-finite training or validation loss, with the step and the loss terms in the message. A non-finite loss comes from non-finite inputs or targets in the prepared data.

A constant input (for example a fixed mass in the data) gets the standardization SD 1, also when its SD is not exactly 0 because of rounding: an SD below 1e-9 times the magnitude of the input counts as 0 (`CONSTANT_RTOL` in `neuralfuel.model`).

## Run record

`train` writes `model.pt` and the run record `run.json` into the run folder. The run record holds:

- `config`: all training settings;
- `init` and `init_weights_sha256`: from scratch, or the weights hash of the base model;
- `protection`: the teacher weight, the number of protection points, the number inside the shared data coverage, the share inside the local data coverage, and a `warning` when the base has no data coverage;
- `features`, `temperature`, `theta_exp`, `aircraft`, `size`, `n_params`;
- counts: `n_train_blocks`, `n_val_blocks`, `n_train_windows`, `n_val_windows`, and `n_aircraft` (distinct `tail` labels, 1 without a `tail` column);
- the budget: `budget`, `steps_per_epoch`, `best_step`, `steps_run`, `best_epoch`, `epochs_run`;
- losses: `val_loss`, `train_loss`, `val_window_loss`;
- `run_time_s`, `device` (`cpu` or `cuda`, without a product name or an index), `torch`, `python`, `neuralfuel_version`;
- `coverage` (the coverage of the model: data coverage, data source and model coverage) and `local_data_coverage` (the data coverage of the local training data);
- `prep`: the preparation settings of `prep.json` (block length, phase thresholds, window settings);
- `weights_sha256`: the hash of the weights (`neuralfuel.model.state_hash`);
- `drag_rise`: the P7 settings, the aerox version, the grid of the drag-slope table and the SHA-256 of its values; null when the training ran without P7, with the reason in `drag_rise_note`;
- `history`: the validation loss and the mean loss terms at each evaluation.

The run record has no flight identifiers, dates, positions or aircraft labels. Its format (the allowed keys) is `RUN_RECORD` in `src/neuralfuel/train.py`. `model.pt` holds the weights, the standardization, the temperature rule, the aircraft settings, the constraint settings (`constraints`: the region of the collocation states and the limits of P1 to P6 of the training, and the P7 settings when the training used P7), the coverage and the weights hashes in its meta entry.

## Validate and export

```sh
uv run neuralfuel validate work/prep --model work/run/model.pt --out work/run/validation.json
uv run neuralfuel export --model work/run/model.pt --out work/run/model.onnx
```

The validation report is described in [validation.md](validation.md). `export` writes the ONNX file and compares it with PyTorch on 1,000 random inputs; it exits with code 1 if the largest relative difference of the fuel flow is 1e-4 or more, or not finite.

## Both sizes: release

To train and validate both sizes in one call and write the files under their release names:

```sh
uv run neuralfuel release work/prep --out work/models --aircraft a320 --engine cfm56_5b --seeds 0,1,2
```

For each size (`--sizes`, default `standard,xs`) it trains one model per seed, keeps the one with the lowest validation loss, validates it on the test split and exports it to ONNX. The size comes only from `--sizes`: `--set hidden=...` and `--set layers=...` are refused, and the file name and the size label come from the trained network. It writes `nf-a320-cfm56_5b.pt`, `.onnx`, `.run.json` and `.validation.json`, and the same four files for `nf-a320-cfm56_5b-xs`. The run record also holds the validation loss of each seed (`seed_val_losses`). Do not write to `models/`: that folder holds the shared models.

`release` also sets the tier and the accuracy statement of each model (see "Tiers" in [model.md](model.md)). By default the tier is `recorder`, the cruise fuel error is the cruise MAPE of the test split, the systematic uncertainty is not given and the model is valid in climb, cruise and descent. For a model made from open data, give the tier and its numbers:

```sh
uv run neuralfuel release work/prep --out work/models --aircraft a320 --engine cfm56_5b --tier osint --cruise-fuel-error-pct 3 --systematic-uncertainty-pct 2
```

The files are then named `nf-a320-cfm56_5b-osint` and `nf-a320-cfm56_5b-osint-xs`, and the models are valid in climb and cruise (`--valid-phases` changes this).

### Speed

One training is one process. On a CPU it gains from up to about 8 threads (`--threads`, default 4). Measured for 1,000 update steps on the A320 dataset: 64 s with 1 thread, 26 s with 4, 21 s with 8, 22 s with 16, and 10 s on a GPU.

The trainings of `release` are independent. `--jobs N` runs N of them at the same time, one process each. The number of CPU cores in use is about `--jobs` x `--threads`. The models are the same as with `--jobs 1`. Measured for 4 trainings of 1,000 steps: 96 s with `--jobs 1` and 50 s with `--jobs 4` on a CPU (4 threads each), and 27 s with `--jobs 4` on a GPU. These times include validation and export.

```sh
uv run neuralfuel release work/prep --out work/models --aircraft a320 --engine cfm56_5b --seeds 0,1,2 --jobs 6
```

## Direct ACARS interval training

The shared OSINT fits use measured ACARS interval burn. After initializing the steady-flight surface on cruise observations, climb and cruise losses can update both that surface and the fuel cost of gaining energy. A bounded neural correction adjusts the drag-based estimate. Where available, the training recipe uses engine databank priors. The powered fit integrates eight representative states along matched trajectories or uses three-point Simpson integration over endpoints. Full-batch L-BFGS fits a panel of up to 3,072 sampled intervals per phase. Each of the 20 configurations retains seed 41, which passed the physical checks for every configuration.

A second stage freezes the powered fit. Twelve configurations fit a negative-energy response on predominantly descending trajectories from at least three training aircraft and 30 intervals. The other eight use a regularized symmetric loss on descent intervals, including endpoints when trajectories are unavailable. Each run record identifies the descent fit. Both OSINT size names use the same checkpoint. [Model architecture](model.md#network-and-sizes)

### Conventional MLP comparison

The following trainer fits the earlier direct MLP architecture to the same curated dataset. From a source checkout, fit the comparison networks to a separate destination, then check the weights and export ONNX.

```sh
uv run tools/train_acars.py --intervals "$ACARS_INTERVALS" --out work/interval-models
uv run tools/check_acars.py work/interval-models
```

The input is the curated `cruise_intervals` parquet dataset, including its non-cruise rows. The trainer uses the timing, fuel-unit and mass screens. Cruise intervals pass the curated use flag. Moving intervals span 3–20 minutes above 10,000 ft at both ends, with mean vertical speed magnitude 300–4,500 ft/min and mean flow between 0.08 and 4 times the type median. Fuel quantity and time differences give the interval burn and duration. Mass uses load sheets where available and a fleet reference otherwise.

For each type/engine and size the trainer initializes a new network, integrates flow at the start, midpoint and end of each interval with Simpson weights, and fits the log of measured mean flow with Huber loss. The endpoint changes give mean vertical speed and a still-air estimate of acceleration. Equal-sized minibatches from climb, cruise and descent keep cruise from overwhelming the vertical phases. Validation aircraft select the checkpoint over 19,500 updates. Separate test aircraft supply the phase errors in the run record.

The inputs for flight-path angle and acceleration share a first-layer weight and scale. Finite-difference penalties encourage convex fuel flow versus Mach in powered flight, increasing flow with mass and energy, and decreasing specific range at MMO. A soft lower bound limits implausibly low flow in steep descent using the lower tail of the training descent measurements. The standard B744 fit uses a larger Mach curvature margin to pass the same quality check as the other models. The network has no teacher. Use `--control` with a separate output folder to reproduce the standard A320 fit with untied inputs and no descent floor. The A320 control showed that these penalties alone leave substantial pointwise descent error. Descent predictions are experimental.

### Training with a measured trajectory

If you can match an interval to a time-resolved trajectory, pass a local track cache to the direct trainer. Each label still represents the change in measured total fuel quantity. The network predicts fuel flow at points along the path and the loss compares their time average with measured burn divided by elapsed time. This permits training without instantaneous fuel-flow labels.

```sh
uv run tools/train_acars.py --intervals "$ACARS_INTERVALS" --tracks "$ACARS_TRACKS" --out work/tracked-models
uv run tools/check_acars.py work/tracked-models
```

The local cache contains two aligned files.

| File | Contents |
|---|---|
| `frame.parquet` | One row per tracked interval. Include its unique curated `interval_id`, `airframe_id`, aircraft `type` and elapsed `dt_min` from the same fuel dataset. |
| `x.npy` | A finite float32 array of shape `(intervals, time points, 6)`. Each row contains equal-duration midpoint samples in the package's prepared feature order. See [model inputs](model.md). |

The trainer checks the identifiers, aircraft and durations before pairing a trajectory with a fuel label. Use a vetted track with verified altitude, airspeed, time and fuel units. When the number of nodes is divisible by eight, training samples one point in each of eight equal-time strata. Validation and test use every point. Intervals without a track use the endpoint calculation. The eligible interval population, phase sampling and whole-aircraft partitions follow the same rules as the endpoint trainer. The run record lists matched counts by split and phase and reports both observation methods on identical matched test intervals. Keep the cache local.

In a controlled A320 CFM56-5B experiment, training on five-minute measured fuel totals with the full trajectory gave 6.73% mean absolute error in observed descent fuel per flight on the opposite recorder aircraft. Using endpoint-reconstructed trajectories gave 7.97%. Instantaneous descent errors were 12.39% and 14.51%, respectively. This comparison used two aircraft and high-altitude clean flight. See [interpreting phase validation](validation.md#interval-trained-phase-models).

## OSINT-tier model from a grey box: release-osint

The shared fleet uses [direct ACARS interval training](#direct-acars-interval-training). To reproduce an older distilled network, `release-osint` loads the teacher calibration from its TOML settings and evaluates it with AeroX. This workflow and teacher-based validation require `aerox.models.fuel`. If your installed AeroX lacks that module, run the command with a local AeroX checkout that contains it:

```sh
uv run --with-editable /path/to/aerox neuralfuel release-osint a320-osint.toml --out work/osint --seeds 0,1,2
```

`release-osint` reads the settings file, distils the grey box into both sizes (`--sizes`, default `standard,xs`), one network per seed, keeps the one with the lowest validation loss per size, runs the checks of a model of a new type (see [federated.md](federated.md)) and exports it to ONNX. It writes `nf-<type>[-<engine family>]-osint[-xs]` `.pt`, `.onnx`, `.run.json` and `.check.json` (the result of the checks). Do not write to `models/`.

### Settings file

The settings file is TOML with five tables:

```toml
[aircraft]
type = "a320"
engine = "cfm56_5b"

[teacher]
engine = "CFM56-5B4"
level = 0.2168
mach_exp = 0.47
thrust_exp = 0.0
drag_scale = 1.0

[operation]
mass_kg = [50000, 72000]
dT_isa_k = [-5, 20]
climb = { alt_ft = [10000, 37000], cas_kt = 300, sin_gamma = [0.01, 0.07] }
descent = { alt_ft = [10000, 37000], cas_kt = 290, sin_gamma = [-0.07, -0.01] }
cruise = { alt_ft = [31000, 39000], mach = [0.74, 0.80], cl = [0.35, 0.70] }

[accuracy]
cruise_fuel_error_pct = 3.0
systematic_uncertainty_pct = 2.0
valid_phases = ["climb", "cruise"]

[data_coverage]
quantiles = [0.01, 0.99]
runs = 1200
share_with_temperature = 0.1
cruise = { max_wd_t = 340, max_cl = 0.65 }

[data_coverage.level]
mach = [0.75, 0.80]
alt_ft = [31000, 39000]
mass_kg = [56000, 72000]
wd_t = [220, 340]
```

| table | key | meaning |
|---|---|---|
| `aircraft` | `type`, `engine` | aircraft type and engine family; the aircraft settings come from aerox (see "Aircraft-type settings" in [model.md](model.md)) |
| `aircraft` | `mmo`, `vmo_kt`, `mass_kg`, `alt_ft`, `wing_area_m2` | optional values that override the aerox values |
| `teacher` | `level` | the fitted level of the grey box (required) |
| `teacher` | `engine` | name of the engine in the ICAO engine databank table of aerox; gives the engine constants |
| `teacher` | `mach_exp`, `thrust_exp`, `drag_scale` | parameters of the grey box (defaults 0.47, 0, 1) |
| `teacher` | `n_engines`, `tsfc_cruise`, `cruise_thrust_n`, `cruise_mach`, `cruise_alt_ft`, `idle_ff_kgs` | engine constants that override the aerox values; required where aerox does not have them |
| `operation` | `mass_kg`, `dT_isa_k` | mass and ISA-deviation ranges of the assumed operation |
| `operation` | `climb`, `descent` | altitude range, CAS (defaults 300 and 290 kt) and sin_gamma range (defaults 0.01 to 0.07 and -0.07 to -0.01); `descent` is optional |
| `operation` | `cruise` | altitude, Mach and lift-coefficient ranges of the cruise states |
| `accuracy` | `cruise_fuel_error_pct`, `systematic_uncertainty_pct`, `valid_phases` | the accuracy statement (see "Tiers" in [model.md](model.md)); `valid_phases` defaults to climb and cruise |
| `data_coverage` | `quantiles` | the quantiles of the ranges, [low, high] from 0 to 1, for example [0.01, 0.99] |
| `data_coverage` | `runs` | the number of runs (flights with fuel totals) of the evidence, an integer of 1 or more with at most two significant digits (rounded down) |
| `data_coverage` | `level` | the ranges of the run means in level flight: `mach`, `alt_ft`, `mass_kg`, `wd_t` (W/delta, t) and, if the evidence has temperatures, `dT_isa_k` (optional) |
| `data_coverage` | `share_with_temperature` | the share of runs with a measured temperature, from 0 to 1 |
| `data_coverage` | `cruise` | `max_wd_t` and `max_cl`: the high quantile of W/delta and of the lift coefficient of the runs |

The table `data_coverage` gives the data coverage of the model (data source `fuel totals`): the region of the evidence of the level, cruise only. The model gets it as the level range, with no climb and no descent and no range of sin_gamma and acc_in. Without `dT_isa_k` the ISA deviation has no limit in the data coverage. Values out of range (for example a Mach above 1, a share above 1, a negative lift coefficient) and unknown keys are bad input (exit code 2). The values are published, so they must be rounded: each value is a multiple of its increment (Mach 0.005, altitude 500 ft, mass 1,000 kg, W/delta and `max_wd_t` 1 t, ISA deviation 1 K, `share_with_temperature` and `max_cl` 0.01), and `runs` has at most two significant digits. A value that does not follow this rule is bad input (exit code 2), so that an exact count or an unrounded bound cannot be published by mistake. Ranges that do not fit together (for example a mass range and a W/delta range that no altitude of the altitude range joins) are bad input too: before the training, `release-osint` draws states from the data coverage and stops with exit code 2 if it cannot, so no model file is written.

A value of the wrong type is bad input (exit code 2) with a message that names the key: a number given as a string or as `true` or `false`, an engine name that is not a string, and a phase of `operation` that is not a table.

The grey box is described in "Grey box" in [model.md](model.md). The assumed operation replaces the training data: 60,000 states of climb, descent and cruise (`neuralfuel.greybox.operation_blocks`) give a part of the distillation pool, the lift-coefficient bound of P7 and the standardization constants of the network. Their fuel flow is that of the grey box; they are not a data term. The assumed operation is a training input only, not a coverage: the run record keeps its box as `distil_operation`.

### Distillation

The distillation (`neuralfuel.train.distil`) has no data term. Per update step the loss is:

- the teacher term: the mean squared difference of ln fuel flow between the network and the grey box on 16,384 states of a fixed pool, only at states where the grey box is powered (its powered branch is above its idle floor);
- the floor term: mean of max(0, f_floor - f)² on 4,096 of the other pool states, with f_floor the idle floor of the grey box and a slope of 0.5 in eps below `loss.eps_powered`, so that a network on the floor still has f_eps > 0;
- the constraint terms P1 to P3, P6 and P7 with the weights of `loss`, multiplied by 333 (P1, P2, P6, P7) and by 3,000 (P3), and with training margins: f_ln m >= 0.05 (P2), f_eps >= 0.2 (P3), M f_M >= p6_min + 0.2 (P6) and f_M >= g + 0.1 (P7). The stored constraint settings keep the limits of `LossConfig`.

The pool holds 2^21 states, fixed for the run: 40 % collocation states over the type envelope with eps from -0.08 to 0.15, 20 % the same from 1,000 ft to the lowest altitude of the type with Mach from 0.25, and 40 % inside the box of the assumed operation, in equal parts per phase. The energy rate of the collocation states is split at random into sin_gamma and acc_in (acc_in uniform from -0.03 to 0.03), because the grey box depends only on their sum. The optimizer is AdamW with the learning rate 0.002, the cosine schedule of `train` and the weight decay 1e-4. The budget is 19,500 update steps; the network of the last step is kept. The validation loss is the teacher term on 65,536 other states drawn in the same way.

Before the pool is split into the two terms, the outputs of the teacher are checked on the whole pool and on the validation states: a fuel flow that is not finite and positive (ln F NaN or infinite, also in the powered branch or the floor of `parts`) at any state stops the distillation with exit code 2 and the number of these states. A teacher without `parts` is then powered at every state.

The settings of the distillation are in `DistilConfig` (`src/neuralfuel/train.py`). Give them with `--set distil.KEY=VALUE`; other `--set` values go to `TrainConfig` (for example `--set weight_decay=0.0001`). `--set hidden`, `--set layers` and `--set aircraft.*` are refused.

| setting | default | meaning |
|---|---|---|
| `distil.teacher`, `distil.floor` | 1, 1 | weights of the teacher and the floor terms |
| `distil.floor_slope` | 0.5 | slope of the floor in eps below `loss.eps_powered` |
| `distil.constraint_scale` | 333 | factor on the weights of P1, P2, P6 and P7 |
| `distil.energy_scale` | 3000 | factor on the weight of P3 |
| `distil.margin_mass`, `distil.margin_energy`, `distil.margin_range`, `distil.margin_drag_rise` | 0.05, 0.2, 0.2, 0.1 | training margins of P2, P3, P6 and P7 |
| `distil.pool` | 2097152 | states of the pool |
| `distil.teacher_batch`, `distil.floor_batch` | 16384, 4096 | states per step of the two terms |
| `distil.pool_eps`, `distil.pool_acc_in` | [-0.08, 0.15], 0.03 | energy rate and acc_in of the collocation parts of the pool |
| `distil.low_alt_ft`, `distil.low_mach_min` | 1000, 0.25 | lowest altitude and Mach of the low-altitude part |
| `distil.n_val` | 65536 | validation states |

On the A320 with CFM56-5B engines, with a grey-box level fitted to fuel totals, the standard size deviates from the grey box by 0.17 % on average and by 0.67 % at the 99 % quantile at powered states over the type envelope; the xs size by 0.27 to 0.39 % and 1.1 to 1.8 % (three seeds). Both have no violation of P1, P2, P6 and P7 on the constraint grid. One distillation takes about 5 minutes on a GPU.

### Model and run record

The model has the tier `osint`, the accuracy statement of the settings file and the settings of the grey box (`teacher`, also in the ONNX metadata entry `neuralfuel_teacher`). The run record holds them too, and in addition `distillation` (the settings of `DistilConfig`), `pool` (the numbers of pool states at the teacher term, at the floor and of the validation) and `init` `distilled from a teacher`. Its `coverage` and `local_data_coverage` hold the data coverage of the settings file, and `distil_operation` holds the box of the assumed operation. The model coverage of an OSINT-tier model has the energy rate from `eps_powered` up (the part of the eps range of the constraint settings above it) and no descent: no state with a geometric vertical speed below -300 ft/min (`min_vs_fpm`). The grey box is not valid in descent (its idle floor is the ICAO idle fuel flow, which is too low in flight), so `valid_phases` holds climb and cruise by default. For these legacy distilled models, measured fuel totals establish cruise coverage, while climb coverage comes from the teacher physics. The current direct models report held-out interval errors for both climb and cruise.

The checks of the new model (`.check.json`, see "Quality check of a model of a new type" in [federated.md](federated.md)) use the box of the assumed operation for their limits, as before. Report-only rows (status `info`) give the deviation from the grey box and the cruise-grid checks over the data coverage and over the whole model coverage.

### Python

```python
from neuralfuel import greybox
from neuralfuel.train import DistilConfig, distil, distil_config

st = greybox.read_settings("a320-osint.toml")
teacher = greybox.GreyBox(st["teacher"], st["aircraft"])
blocks, windows = greybox.operation_blocks(st["operation"], teacher, st["aircraft"])
cfg = distil_config(aircraft=st["aircraft"])
model, rec = distil(
    teacher,
    blocks,
    windows,
    st["accuracy"],
    cfg,
    DistilConfig(),
    data=st["data_coverage"],
)
```

## Python

The same steps in Python, on synthetic data: [`examples/06_train_synthetic.py`](../examples/06_train_synthetic.py). The functions are `neuralfuel.prep.prepare`, `neuralfuel.train.train` and `write_run`, `neuralfuel.validate.validate` and `neuralfuel.inference.export_onnx`.
