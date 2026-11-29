"""Training loop: AdamW, cosine learning rate, early stopping on the validation blocks.

The training budget is a number of update steps (default 19,500, the number that the
full A320 dataset gets in about 150 passes at batch 4096), so a small dataset gets as
many updates as a large one. The cosine schedule runs over the steps, the validation
loss is computed every `eval_every` steps and training stops early after
`patience_steps` steps without a better validation loss. The older budget in passes
over the data (epochs) is kept for the run records written with it: `max_epochs`
replaces the step settings by max_epochs passes, with the schedule stepped once per
pass, validation after each pass and `patience` in passes.

Protection against forgetting: when training continues from given weights (`init`),
a frozen copy of these weights is the teacher of the loss term `teacher`
(neuralfuel.losses): outside the data coverage of the local training data the new
model must stay close to the given model. The term uses a fixed set of points (half
over the model coverage, half inside the data coverage of the given model) and a batch
of n_colloc of them per step, drawn with a separate random generator, so the other
random numbers are those of a run without protection. Weight 0 (`loss.teacher=0`)
switches the protection off.

Training stops with ValueError at the first non-finite training or validation loss.

Distillation (`distil`): a new network learns a callable teacher, for example the grey
box of neuralfuel.greybox, without flight data. The loss is the teacher term on a
fixed pool of states (only where the teacher is powered, above its idle floor), a
one-sided idle-floor term at the other pool states and the constraint terms with
larger weights and training margins (DistilConfig). The model is of the 'osint' tier.
The states of the assumed operation that build the pool are a training input only:
the run record keeps their box as 'distil_operation', never as a coverage.

RUN_RECORD is the format of the run record (the keys that `train` writes, for
neuralfuel.privacy.allowed). `check_config` tells whether the settings of a
TrainConfig are in range.
"""

import copy
import dataclasses
import math
import platform
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import __version__
from .aircraft import SIZES, Aircraft, aircraft, size_of
from .drag import Unavailable
from .greybox import TEACHER
from .losses import (
    DRAG_RISE,
    SHAPE_TERMS,
    LossConfig,
    constraint_settings,
    drag_rise_penalty,
    drag_rise_setup,
    drag_rise_states,
    envelope,
    range_boundary_penalty,
    sample_collocation,
    set_constraints,
    shape_penalties,
    teacher_penalty,
    teacher_points,
    teacher_weights,
)
from .model import (
    ACCURACY,
    MAX_HIDDEN,
    MAX_LAYERS,
    TEMPERATURE_RULES,
    TIERS,
    FuelFlowNet,
    save,
    state_hash,
)
from .prep import FEATURES, PrepConfig
from .privacy import (
    CODE,
    CODE_OR_EMPTY,
    NUM,
    NUM_KEY,
    SHA256,
    VERSION,
    Text,
    dumps,
    enum,
    number_text,
    settings_spec,
)
from .support import (
    COVERAGE,
    DATA,
    data_coverage,
    data_problems,
    make_coverage,
    model_region,
    random_inputs,
    union_data,
)


@dataclass
class TrainConfig:
    seed: int = 0
    max_steps: int = 19500  # budget in update steps
    patience_steps: int = 3900  # early stopping: steps without a better val loss
    eval_every: int = 130  # steps between validation losses
    max_epochs: int | None = None  # budget in passes instead of steps (older runs)
    patience: int | None = None  # with max_epochs: patience in passes (default 30)
    lr: float = 2e-3
    batch: int = 4096
    weight_decay: float = 1e-6
    hidden: int = 64  # 64: size 'standard', 32: size 'xs' (neuralfuel.aircraft)
    layers: int = 3
    temperature: str = "fixed"  # fixed, learn or free (see neuralfuel.model)
    theta_exp: float = 0.5  # exponent c of theta (fixed, or start value of learn)
    aircraft: Aircraft = field(default_factory=lambda: aircraft("a320"))
    device: str = "auto"
    threads: int = 4
    loss: LossConfig = field(default_factory=LossConfig)


# the weights of the loss terms (LossConfig): finite and 0 or more
LOSS_WEIGHTS = (
    "points",
    "window",
    *SHAPE_TERMS,
    "range_boundary",
    "drag_rise",
    "teacher",
)


def check_config(cfg: TrainConfig) -> None:
    """Raise ValueError for a setting out of range."""
    for k in ("max_steps", "patience_steps", "eval_every", "batch", "threads"):
        v = getattr(cfg, k)
        if not isinstance(v, int) or isinstance(v, bool) or v < 1:
            raise ValueError(f"{k} must be an integer of 1 or more, got {v!r}")
    for k in ("max_epochs", "patience"):
        v = getattr(cfg, k)
        if v is not None and (not isinstance(v, int) or isinstance(v, bool) or v < 1):
            raise ValueError(f"{k} must be an integer of 1 or more, got {v!r}")
    if not 1 <= cfg.hidden <= MAX_HIDDEN or not 1 <= cfg.layers <= MAX_LAYERS:
        raise ValueError(
            f"hidden must be 1 to {MAX_HIDDEN} and layers 1 to {MAX_LAYERS}, got "
            f"{cfg.hidden} and {cfg.layers}"
        )
    if cfg.temperature not in TEMPERATURE_RULES:
        raise ValueError(f"temperature must be one of {TEMPERATURE_RULES}")
    if not (math.isfinite(cfg.lr) and cfg.lr >= 0 and cfg.weight_decay >= 0):
        raise ValueError("lr and weight_decay must be 0 or more")
    lc = cfg.loss
    for k in ("n_window_batch", "n_colloc", "n_teacher_points"):
        if getattr(lc, k) < 1:
            raise ValueError(f"loss.{k} must be 1 or more")
    for f in dataclasses.fields(lc):
        v = getattr(lc, f.name)
        vals = v if isinstance(v, tuple) else (v,)
        if not all(math.isfinite(float(x)) for x in vals):
            raise ValueError(f"loss.{f.name} must be finite")
        if f.name in ("eps", "dT_isa") and not (len(v) == 2 and v[0] < v[1]):
            raise ValueError(f"loss.{f.name} must be (low, high)")
    for k in LOSS_WEIGHTS:
        if getattr(lc, k) < 0:  # a negative weight reverses the term
            raise ValueError(f"loss.{k} must be 0 or more, got {getattr(lc, k)!r}")
    if lc.min_cas_kt >= cfg.aircraft.vmo_kt or lc.mach_min >= cfg.aircraft.mmo:
        raise ValueError(
            "loss.min_cas_kt and loss.mach_min must be below aircraft.vmo_kt and "
            "aircraft.mmo"
        )


INIT_TEXT = (
    "from scratch",
    "continued from given weights",
    "distilled from a teacher",
)
NO_DATA_WARNING = (
    "the given weights have no data coverage; the protection uses only points over "
    "the model coverage"
)


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def budget(cfg: TrainConfig, steps_per_epoch: int):
    """(total steps, validation interval, patience in steps, schedule length,
    steps per schedule unit) of the step or the epoch budget."""
    if cfg.max_epochs is not None:
        pat = 30 if cfg.patience is None else cfg.patience
        spe = steps_per_epoch
        return cfg.max_epochs * spe, spe, pat * spe, cfg.max_epochs, spe
    return cfg.max_steps, cfg.eval_every, cfg.patience_steps, cfg.max_steps, 1


def train(
    blocks,
    windows,
    cfg: TrainConfig | None = None,
    init=None,
    log=print,
    phase_rule=None,
    log_style="data",
    prep_config=None,
):
    """Train on the 'train' rows, stop early on the 'val' rows.

    blocks, windows: tables from neuralfuel.prep.prepare (column 'split').
    init: a FuelFlowNet to continue from. Training works on a copy; init is not
    changed. Its standardization constants, its temperature rule and its aircraft
    settings are kept (cfg.temperature, cfg.theta_exp and cfg.aircraft are set from
    it; a file without aircraft settings gets cfg.aircraft), so several sites that
    continue from the same weights share the same constants. The constraint settings
    of init (FuelFlowNet.constraints) also replace those of cfg.loss, including the
    settings of the drag-rise term P7 (weight, Mach band, CL bound and table grid):
    a continued model has P7 exactly when init has stored P7 settings.
    The table rebuilt from them must have the stored table_sha256; otherwise
    ValueError (another aerox version gives other values). A continued model keeps
    the tier and the accuracy statement of init; a model from scratch has the tier
    'recorder' and no accuracy statement (neuralfuel.model).
    P7 (from scratch: cfg.loss.drag_rise > 0, on by default): the table of the aerox
    drag slope is built once (neuralfuel.drag) and the term uses its own random
    generator, so the other random numbers are those of a run without it. The model
    stores the P7 settings in constraints['drag_rise'] and the run record in
    'drag_rise'. When P7 is not available for the type (drag.Unavailable: no aerox
    drag model with wave drag, no wing area, no cruise CL in the data coverage), or its
    weight is 0, the training runs without it: the run record then has
    'drag_rise': None and the reason in 'drag_rise_note', and the log says so.
    With init and cfg.loss.teacher > 0, a frozen copy of init is the teacher of the
    protection term (see the module docstring).
    phase_rule: the phase settings {'level_fpm', 'cruise_alt_ft'} of the preparation
    that made the blocks (the 'config' of prep.json). With None, the defaults of
    PrepConfig are used; give the settings when prep ran with other values.
    prep_config: the PrepConfig of the preparation (the 'config' of prep.json); the run
    record keeps it as 'prep', and its phase settings are the default of phase_rule.
    The coverage of the returned model (model.coverage, neuralfuel.support) has the
    data coverage of the 'train' blocks and windows of this run, with these phase
    settings, the data source 'training data' and the model coverage of the aircraft
    and constraint settings (support.model_region). A continued model gets the union
    of the data coverage of init and that of the local data; the run record also
    holds the local data coverage alone ('local_data_coverage'). ValueError for an
    init of the tier 'osint': a first model from flight data for such a type is
    trained from scratch.
    log_style: 'data' prints the epoch (passes over the local data) in the progress
    lines; 'points' (the student of neuralfuel.aggregate.combine) leaves it out.
    Returns (model on the CPU, run record).
    """
    cfg = cfg or TrainConfig()
    if prep_config is not None and phase_rule is None:
        phase_rule = {
            "level_fpm": prep_config.level_fpm,
            "cruise_alt_ft": prep_config.cruise_alt_ft,
        }
    check_config(cfg)
    torch.set_num_threads(cfg.threads)
    device = pick_device(cfg.device)
    lc = cfg.loss
    tr, va = blocks[blocks.split == "train"], blocks[blocks.split == "val"]
    if len(tr) == 0 or len(va) == 0:
        raise ValueError("training needs blocks in the 'train' and 'val' splits")
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    teacher = None
    if init is not None and lc.teacher > 0:
        teacher = copy.deepcopy(init).cpu().eval()
    init_hash = state_hash(init) if init is not None else None
    init_cov = (init.coverage if init is not None else None) or {}
    if init is not None and init.tier == "osint":
        raise ValueError(
            "the given model is an OSINT-tier model: a first model from flight data "
            "for this type is trained from scratch (without --init; path B in "
            "AGENTS.md)"
        )
    init_data = copy.deepcopy(init_cov.get("data"))
    if init is None:
        ac = cfg.aircraft.check()
        model = FuelFlowNet.from_data(
            tr, cfg.hidden, cfg.layers, cfg.temperature, cfg.theta_exp, ac
        )
    else:
        model = copy.deepcopy(init)
        cfg.temperature = model.temperature
        if model.temperature != "free":
            cfg.theta_exp = model.exponent()
        if model.aircraft is None:
            model.aircraft = cfg.aircraft.check()
        cfg.aircraft = model.aircraft
        cfg.hidden, cfg.layers = model.hidden, model.layers
        set_constraints(lc, model.constraints)
    stored_drag = ((init.constraints or {}) if init is not None else {}).get(
        "drag_rise"
    )
    model.constraints = constraint_settings(lc)
    ac = model.aircraft
    env = envelope(ac, lc)
    model = model.to(device)

    def tens(d, cols):
        return torch.tensor(
            d[cols].to_numpy(dtype=float), dtype=torch.float32, device=device
        )

    xtr, ytr = tens(tr, FEATURES), tens(tr, "ln_ff")
    xva, yva = tens(va, FEATURES), tens(va, "ln_ff")
    wtr, wva = windows[windows.split == "train"], windows[windows.split == "val"]
    use_w = lc.window > 0 and len(wtr) > 0
    xw, yw = tens(wtr, FEATURES), tens(wtr, "ln_ff")
    xwv, ywv = tens(wva, FEATURES), tens(wva, "ln_ff")
    use_shape = any(getattr(lc, k) > 0 for k in SHAPE_TERMS)
    pc = PrepConfig()
    rule = {"level_fpm": pc.level_fpm, "cruise_alt_ft": pc.cruise_alt_ft}
    rule.update({k: float(v) for k, v in (phase_rule or {}).items() if k in rule})
    local_env = data_coverage(tr, wtr, ac.wing_area_m2, **rule)
    drag, drag_note = None, None  # P7: (settings, table on the device, generator)
    if stored_drag:
        settings, table = drag_rise_setup(ac, lc, None, stored_drag)
    elif init is not None:
        drag_note = "the given model has no P7 settings"
    elif lc.drag_rise == 0:
        drag_note = "loss.drag_rise is 0"
    else:
        try:
            settings, table = drag_rise_setup(ac, lc, local_env)
        except Unavailable as e:
            drag_note = str(e)
    if drag_note is None:
        model.constraints["drag_rise"] = settings
        gen3 = torch.Generator(device=device)
        gen3.manual_seed(7000 + cfg.seed)
        drag = (settings, torch.tensor(table, dtype=torch.float32, device=device), gen3)
    prot, prot_rec = None, {"teacher_weight": 0.0}
    if teacher is not None:
        prot, prot_rec = protection(teacher, init_data, local_env, ac, lc, device)
        gen2 = torch.Generator(device=device)
        gen2.manual_seed(5000 + cfg.seed)
    if init is not None and log_style == "data":
        log(
            f"continued from the model {init_hash[:12]}: protection against "
            f"forgetting {'on' if prot is not None else 'off'} (teacher weight "
            f"{prot_rec['teacher_weight']:g})"
        )
    if drag_note is not None:
        log(f"drag-rise term P7 off: {drag_note}")
    if log_style == "data":
        log(
            "columns: step = update steps, epoch = passes over the local training "
            "data, val = mean squared error of ln fuel flow on the validation blocks, "
            "best = lowest val so far"
        )
    else:
        log(
            "columns: step = update steps, val = mean squared error of ln fuel flow "
            "against the targets on the validation points, best = lowest val so far"
        )
    gen = torch.Generator(device=device)
    gen.manual_seed(1000 + cfg.seed)
    n = len(xtr)
    spe = math.ceil(n / cfg.batch)
    total, every, patience, t_max, unit = budget(cfg, spe)
    lr_min = 0.01

    def lr_factor(k):  # cosine from 1 to lr_min over t_max schedule units
        t = min(k // unit, t_max)
        return lr_min + (1 - lr_min) * 0.5 * (1 + math.cos(math.pi * t / t_max))

    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    best, best_state, best_step, hist = float("inf"), None, 0, []
    step, tot, n_tot, done = 0, {}, 0, False
    t0 = time.time()
    while not done:
        model.train()
        perm = torch.randperm(n, device=device, generator=gen)
        for i in range(spe):
            idx = perm[i * cfg.batch : (i + 1) * cfg.batch]
            loss_d = F.mse_loss(model(xtr[idx]), ytr[idx])
            loss = lc.points * loss_d
            terms = {"points": loss_d}
            if use_w:
                j = torch.randint(
                    len(xw), (lc.n_window_batch,), generator=gen, device=device
                )
                terms["window"] = F.mse_loss(model(xw[j]), yw[j])
                loss = loss + lc.window * terms["window"]
            if use_shape:
                p = sample_collocation(lc.n_colloc, gen, device, env)
                for k, v in shape_penalties(model, p, lc).items():
                    terms[k] = v
                    loss = loss + getattr(lc, k) * v
            if lc.range_boundary > 0:
                terms["range_boundary"] = range_boundary_penalty(
                    model, lc.n_colloc, gen, device, lc, ac
                )
                loss = loss + lc.range_boundary * terms["range_boundary"]
            if drag is not None:
                q = drag_rise_states(
                    lc.n_colloc, drag[2], device, ac, lc, drag[0]["cl_max"]
                )
                terms["drag_rise"] = drag_rise_penalty(
                    model, q, drag[1], drag[0], ac.wing_area_m2
                )
                loss = loss + lc.drag_rise * terms["drag_rise"]
            if prot is not None:
                j = torch.randint(
                    len(prot[0]), (lc.n_colloc,), generator=gen2, device=device
                )
                terms["teacher"] = teacher_penalty(
                    model, prot[0][j], prot[1][j], prot[2][j]
                )
                loss = loss + lc.teacher * terms["teacher"]
            if not math.isfinite(loss.item()):
                bad = [k for k, v in terms.items() if not math.isfinite(v.item())]
                raise ValueError(
                    f"non-finite training loss at update step {step + 1} (terms: "
                    f"{', '.join(bad) or 'total'}); check the prepared data for "
                    "non-finite inputs or targets"
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            for k, v in terms.items():
                tot[k] = tot.get(k, 0.0) + v.item()
            n_tot += 1
            if step % every and step < total:
                continue
            model.eval()
            with torch.no_grad():
                val = F.mse_loss(model(xva), yva).item()
            if not math.isfinite(val):
                raise ValueError(
                    f"non-finite validation loss at update step {step}; check the "
                    "'val' blocks of the prepared data"
                )
            model.train()
            hist.append(
                {
                    "step": step,
                    "epoch": step / spe,
                    "val": val,
                    **{k: v / n_tot for k, v in tot.items()},
                }
            )
            tot, n_tot = {}, 0
            if model.temperature == "learn":
                hist[-1]["theta_exp"] = model.exponent()
            if val < best:
                best, best_step = val, step
                best_state = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
            if len(hist) % 10 == 1 or step >= total:
                ep = f" epoch {step / spe:7.1f}" if log_style == "data" else ""
                log(f"step {step:6d}{ep} val {val:.6f} best {best:.6f}")
            if step >= total or step - best_step >= patience:
                done = True
                break
    run_time = time.time() - t0
    model.load_state_dict(best_state)
    model.eval()
    model.coverage = make_coverage(
        local_env if init is None else union_data(init_data, local_env),
        "training data",
        model_region(ac, lc, model.tier),
    )
    config = asdict(cfg)
    config["device"] = cfg.device.split(":")[0]  # auto, cpu or cuda, no index
    rec = {
        "neuralfuel_version": __version__,
        "config": config,
        "init": INIT_TEXT[init is not None],
        "init_weights_sha256": init_hash,
        "protection": prot_rec,
        "features": list(FEATURES),
        "temperature": model.temperature,
        "theta_exp": model.exponent(),
        "aircraft": ac.as_dict(),
        "tier": model.tier,
        "accuracy": model.accuracy,
        "size": size_of(model.hidden, model.layers),
        "n_params": sum(p.numel() for p in model.parameters()),
        "n_train_blocks": len(tr),
        "n_aircraft": int(tr["tail"].nunique()) if "tail" in tr else 1,
        "n_val_blocks": len(va),
        "n_train_windows": len(wtr),
        "n_val_windows": len(wva),
        "budget": "epochs" if cfg.max_epochs is not None else "steps",
        "steps_per_epoch": spe,
        "val_loss": best,
        "best_step": best_step,
        "steps_run": step,
        "best_epoch": best_step / spe,
        "epochs_run": step / spe,
        "run_time_s": run_time,
        "device": device.type,  # the category only: no product name, no index
        "torch": torch.__version__,
        "python": platform.python_version(),
        "coverage": model.coverage,
        "local_data_coverage": local_env,
        "prep": asdict(prep_config) if prep_config is not None else None,
    }
    rec["drag_rise"] = drag[0] if drag is not None else None
    if drag_note is not None:
        rec["drag_rise_note"] = drag_note
    with torch.no_grad():
        rec["train_loss"] = F.mse_loss(model(xtr), ytr).item()
        if len(xwv):
            rec["val_window_loss"] = F.mse_loss(model(xwv), ywv).item()
    model = model.cpu()
    rec["weights_sha256"] = state_hash(model)
    rec["history"] = hist
    return model, rec


def protection(teacher, shared_data, local_data, ac, lc, device):
    """Points x, weights w and teacher outputs f of the protection term (tensors on
    the device), and its part of the run record."""
    rec = {
        "teacher_weight": lc.teacher,
        "points": lc.n_teacher_points,
        "points_in_shared_data_coverage": 0,
        "warning": None,
    }
    if shared_data is None:
        rec["warning"] = NO_DATA_WARNING
    x = teacher_points(ac, lc, shared_data, fill=model_region(ac, lc))
    if shared_data is not None:
        rec["points_in_shared_data_coverage"] = len(x) - len(x) // 2
    w = teacher_weights(x, local_data)
    rec["share_inside_local_data_coverage"] = float(1.0 - w.mean())
    xt = torch.tensor(x, dtype=torch.float32, device=device)
    teacher = teacher.to(device)
    with torch.no_grad():
        f = torch.cat([teacher(xt[i : i + 65536]) for i in range(0, len(xt), 65536)])
    teacher.cpu()
    wt = torch.tensor(w, dtype=torch.float32, device=device)
    return (xt, wt, f), rec


@dataclass
class DistilConfig:
    """Settings of the distillation mode (`distil`). The constraint weights of
    TrainConfig.loss are multiplied by constraint_scale (P1, P2, P6, P7) and
    energy_scale (P3); the margins move the limits of the hinge terms in training only
    (the stored constraint settings keep the limits of LossConfig)."""

    teacher: float = 1.0  # weight of the teacher term
    floor: float = 1.0  # weight of the idle-floor term
    floor_slope: float = 0.5  # slope of the floor in eps below loss.eps_powered
    constraint_scale: float = 333.0  # factor on the weights of P1, P2, P6 and P7
    energy_scale: float = 3000.0  # factor on the weight of P3
    margin_mass: float = 0.05  # P2 in training: f_ln m >= margin_mass
    margin_energy: float = 0.2  # P3 in training: f_eps >= margin_energy
    margin_range: float = 0.2  # P6 in training: M f_M >= p6_min + margin_range
    margin_drag_rise: float = 0.1  # P7 in training: f_M >= g + margin_drag_rise
    pool: int = 2**21  # states of the fixed teacher pool
    teacher_batch: int = 16384  # pool states of the teacher term per step
    floor_batch: int = 4096  # pool states of the floor term per step
    pool_eps: tuple = (-0.08, 0.15)  # energy rate of the collocation parts
    pool_acc_in: float = 0.03  # acc_in uniform in +-pool_acc_in (collocation parts)
    low_alt_ft: float = 1000.0  # lowest altitude of the low-altitude part
    low_mach_min: float = 0.25  # lowest Mach of the low-altitude part
    n_val: int = 65536  # validation states (drawn as the pool, another seed)


DISTIL_WEIGHT_DECAY = (
    1e-4  # weight decay of the distillation (TrainConfig default 1e-6)
)
# shares of the pool: collocation states over the type envelope, the same from
# low_alt_ft to the lowest altitude of the type; the rest is inside the box of the
# assumed operation
POOL_SHARES = (0.4, 0.2)


def distil_config(**kw) -> TrainConfig:
    """TrainConfig with the defaults of the distillation (weight decay 1e-4)."""
    return TrainConfig(**{"weight_decay": DISTIL_WEIGHT_DECAY, **kw})


def check_distil_config(d: DistilConfig) -> None:
    """Raise ValueError for a setting of the distillation out of range."""
    for k in ("pool", "teacher_batch", "floor_batch", "n_val"):
        v = getattr(d, k)
        if not isinstance(v, int) or isinstance(v, bool) or v < 1:
            raise ValueError(f"distil.{k} must be an integer of 1 or more, got {v!r}")
    for f in dataclasses.fields(d):
        v = getattr(d, f.name)
        vals = v if isinstance(v, tuple) else (v,)
        if not all(math.isfinite(float(x)) for x in vals):
            raise ValueError(f"distil.{f.name} must be finite")
        if f.name != "pool_eps" and any(x < 0 for x in vals):
            raise ValueError(f"distil.{f.name} must be 0 or more")
    if not (len(d.pool_eps) == 2 and d.pool_eps[0] < d.pool_eps[1]):
        raise ValueError("distil.pool_eps must be (low, high)")


def distil_pool(n, ac, lc, env, d: DistilConfig, seed):
    """n model inputs (n, 6), float64: POOL_SHARES[0] collocation states over the
    type envelope with eps in d.pool_eps, POOL_SHARES[1] the same from d.low_alt_ft
    to the lowest altitude of the type with Mach from d.low_mach_min (left out if the
    type starts below d.low_alt_ft), and the rest inside the box env of the assumed
    operation (support.data_coverage of its states), in equal parts per phase with
    blocks (support.random_inputs). The energy rate of the
    collocation states is split into sin_gamma and acc_in, acc_in uniform in
    +-d.pool_acc_in."""
    gen = torch.Generator().manual_seed(seed)
    e = envelope(ac, lc)
    e.eps = tuple(d.pool_eps)
    n1, n2 = int(POOL_SHARES[0] * n), int(POOL_SHARES[1] * n)
    parts = [sample_collocation(n1, gen, "cpu", e, torch.float64).numpy()]
    if d.low_alt_ft < ac.alt_ft[0] and n2:
        e2 = envelope(ac, lc)
        e2.eps = tuple(d.pool_eps)
        e2.alt_ft = (d.low_alt_ft, ac.alt_ft[0])
        e2.mach = (d.low_mach_min, ac.mmo)
        parts.append(sample_collocation(n2, gen, "cpu", e2, torch.float64).numpy())
    p = np.concatenate(parts)
    acc = np.random.default_rng(seed).uniform(-d.pool_acc_in, d.pool_acc_in, len(p))
    x = np.column_stack([p[:, 0], p[:, 1], p[:, 2], p[:, 3] - acc, acc, p[:, 4]])
    phases = [
        ph
        for ph in ("climb", "level", "descent")
        if (env["phases"].get(ph) or {}).get("blocks")
    ]
    n3 = n - len(x)
    xs = [
        random_inputs(
            env, n3 // len(phases) + (k == 0) * (n3 % len(phases)), seed + k, ph
        )
        for k, ph in enumerate(phases)
    ]
    return np.concatenate([x, *xs])


def teacher_targets(teacher, x, lc, d: DistilConfig, chunk=1 << 18):
    """(ln F of the teacher, powered flag, ln F of the floor) at the inputs x, in
    float64. A teacher with a method `parts` (neuralfuel.greybox.GreyBox) is powered
    where its powered branch is above its idle floor; the floor has the slope
    d.floor_slope in eps below lc.eps_powered. Another teacher is powered everywhere.
    ValueError if ln F (or a branch of `parts`) is not finite at a state: the fuel
    flow of the teacher must be finite and positive at every state of the pool."""
    t64 = copy.deepcopy(teacher).cpu().double().eval()
    xt = torch.as_tensor(np.asarray(x, dtype=float))
    f, pw, fl, n_bad = [], [], [], 0
    with torch.no_grad():
        for i in range(0, len(xt), chunk):
            xi = xt[i : i + chunk]
            if hasattr(t64, "parts"):
                a, p, q = t64.parts(xi)
                bad = ~(torch.isfinite(a) & torch.isfinite(p) & torch.isfinite(q))
                powered = p > q
            else:  # powered everywhere
                a = t64(xi)
                bad = ~torch.isfinite(a)
                powered = torch.ones_like(bad)
                q = torch.full_like(a, -math.inf)
            eps = xi[:, 3] + xi[:, 4]
            f.append(a)
            pw.append(powered)
            fl.append(q + d.floor_slope * torch.clamp(eps - lc.eps_powered, max=0.0))
            n_bad += int(bad.sum())
    if n_bad:
        raise ValueError(
            f"the teacher gives a fuel flow that is not finite and positive (ln F NaN "
            f"or infinite) at {n_bad} of {len(xt)} states of the pool"
        )
    return torch.cat(f), torch.cat(pw), torch.cat(fl)


def distil(
    teacher,
    blocks,
    windows,
    accuracy,
    cfg: TrainConfig | None = None,
    dcfg: DistilConfig | None = None,
    log=print,
    phase_rule=None,
    data=None,
):
    """Distil the callable teacher into a new network of the 'osint' tier.

    teacher: a torch module with the six inputs of the network (for example
    neuralfuel.greybox.GreyBox); its settings (attribute `teacher`) are stored in the
    model (FuelFlowNet.teacher) and the run record.
    blocks, windows: states with the columns of neuralfuel.prep and ln_ff, for
    example of an assumed operation (neuralfuel.greybox.operation_blocks). They give
    the standardization, a part of the pool (their box, with phase_rule or the
    defaults of PrepConfig, kept in the run record as 'distil_operation') and the
    lift-coefficient bound of P7; they are not a data term and not a coverage.
    data: the data coverage of the evidence of the level (neuralfuel.support, for
    example the 'data_coverage' of greybox.read_settings), or None; ValueError for a
    data coverage that support.data_problems refuses and, before the training, for
    one in which support.random_inputs cannot draw states (ranges that do not fit
    together, for example a mass range and a W/delta range that no altitude of the
    altitude range joins). The model gets
    the coverage with this data coverage, the data source 'fuel totals' and the model
    coverage of the tier 'osint' (support.model_region).
    accuracy: the accuracy statement of the model (neuralfuel.model.ACCURACY).
    cfg: TrainConfig (default distil_config(): weight decay 1e-4): seed, max_steps,
    lr, weight_decay, size, temperature rule, aircraft, device, threads and the
    constraint settings and weights of cfg.loss. The point, window and protection
    weights of cfg.loss, patience_steps and the epoch budget are not used.
    dcfg: DistilConfig.

    Loss per step (no data term):
      d.teacher x mean (f - f_teacher)^2 on d.teacher_batch powered pool states
      + d.floor x mean max(0, f_floor - f)^2 on d.floor_batch other pool states
      + d.constraint_scale x (P1 + P2 + P6 + P7 terms of cfg.loss)
      + d.energy_scale x (P3 term of cfg.loss)
    with the margins of dcfg on P2, P3, P6 and P7. The pool (distil_pool) and its
    teacher values are fixed for the run. The schedule is that of `train` over
    max_steps steps; the model of the last step is kept. The validation loss is the
    teacher term on d.n_val powered validation states. Returns (model on the CPU,
    run record).
    """
    from .model import accuracy_problems

    cfg = cfg or distil_config()
    dcfg = dcfg or DistilConfig()
    check_config(cfg)
    check_distil_config(dcfg)
    problems = accuracy_problems("osint", accuracy)
    if data is not None:
        problems += data_problems(data)
    if problems:
        raise ValueError("; ".join(problems))
    torch.set_num_threads(cfg.threads)
    device = pick_device(cfg.device)
    lc = cfg.loss
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    ac = cfg.aircraft.check()
    region = model_region(ac, lc, "osint")
    if data is not None:  # the checks of the model draw states from it
        try:
            random_inputs(data, 1000, 0, "all", fill=region)
        except ValueError as e:
            raise ValueError(
                f"the data coverage cannot be sampled ({e}): its ranges do not fit "
                "together"
            ) from e
    settings_t = getattr(teacher, "teacher", None)
    if settings_t is not None and settings_t.get("type") != ac.type:
        raise ValueError(
            f"the teacher is of the type '{settings_t.get('type')}', the aircraft "
            f"settings of the type '{ac.type}'"
        )
    model = FuelFlowNet.from_data(
        blocks, cfg.hidden, cfg.layers, cfg.temperature, cfg.theta_exp, ac
    )
    model.tier, model.accuracy, model.teacher = "osint", accuracy, settings_t
    pc = PrepConfig()
    rule = {"level_fpm": pc.level_fpm, "cruise_alt_ft": pc.cruise_alt_ft}
    rule.update({k: float(v) for k, v in (phase_rule or {}).items() if k in rule})
    env = data_coverage(blocks, windows, ac.wing_area_m2, **rule)
    model.constraints = constraint_settings(lc)
    drag, drag_note = None, None
    if lc.drag_rise == 0:
        drag_note = "loss.drag_rise is 0"
    else:
        try:
            settings, table = drag_rise_setup(ac, lc, env)
        except Unavailable as e:
            drag_note = str(e)
    if drag_note is None:
        model.constraints["drag_rise"] = settings
        gen3 = torch.Generator(device=device)
        gen3.manual_seed(7000 + cfg.seed)
        drag = (settings, torch.tensor(table, dtype=torch.float32, device=device), gen3)
    else:
        log(f"drag-rise term P7 off: {drag_note}")
    t0 = time.time()
    xp = distil_pool(dcfg.pool, ac, lc, env, dcfg, 100 + cfg.seed)
    ft, pw, fl = teacher_targets(teacher, xp, lc, dcfg)
    xv = distil_pool(dcfg.n_val, ac, lc, env, dcfg, 200 + cfg.seed)
    fvt, pwv, _ = teacher_targets(teacher, xv, lc, dcfg)
    xp = torch.as_tensor(xp)
    xv = torch.as_tensor(xv)

    def dev(t):
        return t.float().to(device)

    xt, ftt, xf, flf = dev(xp[pw]), dev(ft[pw]), dev(xp[~pw]), dev(fl[~pw])
    xvt, fvt = dev(xv[pwv]), dev(fvt[pwv])
    pool_rec = {
        "states": len(xp),
        "teacher_states": int(pw.sum()),
        "floor_states": int((~pw).sum()),
        "validation_states": int(pwv.sum()),
    }
    if len(xt) == 0 or len(xvt) == 0:
        raise ValueError("the teacher is not powered at any state of the pool")
    log(
        f"distillation: {pool_rec['teacher_states']} powered pool states (teacher "
        f"term), {pool_rec['floor_states']} at the idle floor; columns: step = update "
        "steps, val = mean squared error of ln fuel flow against the teacher on the "
        "validation states"
    )
    model = model.to(device)
    cenv = envelope(ac, lc)
    gen = torch.Generator(device=device)
    gen.manual_seed(1000 + cfg.seed)
    gent = torch.Generator(device=device)
    gent.manual_seed(5000 + cfg.seed)
    total, every = cfg.max_steps, cfg.eval_every
    lr_min = 0.01

    def lr_factor(k):  # cosine from 1 to lr_min over the steps (as `train`)
        t = min(k, total)
        return lr_min + (1 - lr_min) * 0.5 * (1 + math.cos(math.pi * t / total))

    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    use_shape = any(getattr(lc, k) > 0 for k in SHAPE_TERMS)
    hist, tot, n_tot, val = [], {}, 0, float("nan")
    for step in range(1, total + 1):
        model.train()
        j = torch.randint(len(xt), (dcfg.teacher_batch,), generator=gent, device=device)
        terms = {"teacher": F.mse_loss(model(xt[j]), ftt[j])}
        loss = dcfg.teacher * terms["teacher"]
        if len(xf) and dcfg.floor > 0:
            k = torch.randint(
                len(xf), (dcfg.floor_batch,), generator=gent, device=device
            )
            terms["floor"] = (F.relu(flf[k] - model(xf[k])) ** 2).mean()
            loss = loss + dcfg.floor * terms["floor"]
        if use_shape:
            p = sample_collocation(lc.n_colloc, gen, device, cenv)
            sp = shape_penalties(model, p, lc, dcfg.margin_mass, dcfg.margin_energy)
            for k, v in sp.items():
                terms[k] = v
                scale = (
                    dcfg.energy_scale
                    if k == "energy_monotone"
                    else dcfg.constraint_scale
                )
                loss = loss + scale * getattr(lc, k) * v
        if lc.range_boundary > 0:
            terms["range_boundary"] = range_boundary_penalty(
                model, lc.n_colloc, gen, device, lc, ac, dcfg.margin_range
            )
            loss = (
                loss
                + dcfg.constraint_scale * lc.range_boundary * (terms["range_boundary"])
            )
        if drag is not None:
            q = drag_rise_states(
                lc.n_colloc, drag[2], device, ac, lc, drag[0]["cl_max"]
            )
            terms["drag_rise"] = drag_rise_penalty(
                model, q, drag[1], drag[0], ac.wing_area_m2, dcfg.margin_drag_rise
            )
            loss = loss + dcfg.constraint_scale * lc.drag_rise * terms["drag_rise"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        for k, v in terms.items():
            tot[k] = tot.get(k, 0.0) + v.detach()
        n_tot += 1
        if step % every and step < total:
            continue
        mean = {k: (v / n_tot).item() for k, v in tot.items()}
        model.eval()
        with torch.no_grad():
            val = F.mse_loss(model(xvt), fvt).item()
        if not all(math.isfinite(v) for v in (val, *mean.values())):
            bad = [k for k, v in mean.items() if not math.isfinite(v)]
            raise ValueError(
                f"non-finite loss up to update step {step} (terms: "
                f"{', '.join(bad) or 'validation'})"
            )
        hist.append({"step": step, "val": val, **mean})
        tot, n_tot = {}, 0
        if len(hist) % 10 == 1 or step >= total:
            log(f"step {step:6d} val {val:.3e}")
    run_time = time.time() - t0
    model.eval()
    model.coverage = make_coverage(data, "fuel totals", region)
    config = asdict(cfg)
    config["device"] = cfg.device.split(":")[0]
    rec = {
        "neuralfuel_version": __version__,
        "config": config,
        "distillation": asdict(dcfg),
        "teacher": settings_t,
        "init": INIT_TEXT[2],
        "init_weights_sha256": None,
        "protection": {"teacher_weight": 0.0},
        "features": list(FEATURES),
        "temperature": model.temperature,
        "theta_exp": model.exponent(),
        "aircraft": ac.as_dict(),
        "tier": model.tier,
        "accuracy": model.accuracy,
        "size": size_of(model.hidden, model.layers),
        "n_params": sum(p.numel() for p in model.parameters()),
        "n_train_blocks": len(blocks),
        "n_train_windows": len(windows),
        "pool": pool_rec,
        "budget": "steps",
        "val_loss": val,
        "best_step": total,
        "steps_run": total,
        "run_time_s": run_time,
        "device": device.type,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "coverage": model.coverage,
        "local_data_coverage": model.coverage["data"],
        "distil_operation": env,
        "prep": None,
        "drag_rise": drag[0] if drag is not None else None,
    }
    if drag_note is not None:
        rec["drag_rise_note"] = drag_note
    model = model.cpu()
    rec["weights_sha256"] = state_hash(model)
    rec["history"] = hist
    return model, rec


def write_run(model, rec, out_dir):
    """Write model.pt and run.json into out_dir."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = {
        "weights_sha256": rec["weights_sha256"],
        "init_weights_sha256": rec.get("init_weights_sha256"),
    }
    save(model, out / "model.pt", meta=meta)
    (out / "run.json").write_text(dumps(rec))
    return out / "model.pt", out / "run.json"


# the strings of the settings dataclasses (format of neuralfuel.privacy.allowed)
SETTING_TEXTS = {
    "temperature": enum(*TEMPERATURE_RULES),
    "device": enum("auto", "cpu", "cuda"),
    "type": CODE,
    "engine": CODE_OR_EMPTY,
}
AIRCRAFT = settings_spec(Aircraft, SETTING_TEXTS)
# the notes of a training without P7 (train, losses.drag_rise_setup,
# drag.aerox_drag_model); a note of another form (for example with the text of an
# aerox error) is not shared
_TYPE = r"'[a-z0-9_]{1,16}'"
DRAG_RISE_NOTE = Text(
    "|".join(
        (
            enum(
                "the given model has no P7 settings",
                "loss.drag_rise is 0",
                "the aircraft settings have no wing area",
                "the data coverage has no largest lift coefficient of the cruise "
                "windows (no steady cruise windows)",
            ).pattern,
            f"aerox has no type {_TYPE}",
            f"the aerox drag model of {_TYPE} has no wave drag",
            f"aerox has no wing area for {_TYPE}",
            number_text(
                "the Mach band is empty: loss.drag_rise_mach_min ({}) is not below "
                "aircraft.mmo ({})"
            ).pattern,
        )
    )
)
HISTORY_TERMS = (
    "points",
    "window",
    *SHAPE_TERMS,
    "range_boundary",
    "drag_rise",
    "teacher",
    "floor",
)
# the keys of the run record (format of neuralfuel.privacy.allowed); 'seed_val_losses'
# is added by 'release'
RUN_RECORD = {
    "neuralfuel_version": VERSION,
    "config": settings_spec(TrainConfig, SETTING_TEXTS),
    "init": enum(*INIT_TEXT),
    "init_weights_sha256": SHA256,
    "protection": {
        "teacher_weight": NUM,
        "points": NUM,
        "points_in_shared_data_coverage": NUM,
        "warning": enum(NO_DATA_WARNING),
        "share_inside_local_data_coverage": NUM,
    },
    "features": [enum(*FEATURES)],
    "temperature": enum(*TEMPERATURE_RULES),
    "theta_exp": NUM,
    "aircraft": AIRCRAFT,
    "tier": enum(*TIERS),
    "accuracy": ACCURACY,
    "size": enum(*SIZES, "custom"),
    "n_params": NUM,
    "n_train_blocks": NUM,
    "n_aircraft": NUM,
    "n_val_blocks": NUM,
    "n_train_windows": NUM,
    "n_val_windows": NUM,
    "budget": enum("steps", "epochs"),
    "steps_per_epoch": NUM,
    "val_loss": NUM,
    "best_step": NUM,
    "steps_run": NUM,
    "best_epoch": NUM,
    "epochs_run": NUM,
    "run_time_s": NUM,
    "device": enum("cpu", "cuda"),
    "torch": VERSION,
    "python": VERSION,
    "coverage": COVERAGE,
    "local_data_coverage": DATA,
    "distil_operation": DATA,
    "prep": settings_spec(PrepConfig),
    "train_loss": NUM,
    "val_window_loss": NUM,
    "weights_sha256": SHA256,
    "drag_rise": DRAG_RISE,
    "drag_rise_note": DRAG_RISE_NOTE,
    "history": [
        {"step": NUM, "epoch": NUM, "val": NUM, "theta_exp": NUM}
        | dict.fromkeys(HISTORY_TERMS, NUM)
    ],
    "seed_val_losses": {NUM_KEY: NUM},
    # distillation (distil)
    "distillation": settings_spec(DistilConfig),
    "teacher": TEACHER,
    "pool": dict.fromkeys(
        ("states", "teacher_states", "floor_states", "validation_states"), NUM
    ),
}
