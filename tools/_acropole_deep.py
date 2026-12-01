"""Constrained three-layer softplus student for teacher distillation."""

import math

import torch
from torch.nn import functional as F

from neuralfuel.atmos import isa_delta
from neuralfuel.model import FuelFlowNet


def mach_slope_deep(model, x):
    """d log(flow)/d Mach for a batch, differentiable with respect to the weights."""
    z = (x[:, :5] - model.x_mean) / model.x_std
    slope = None
    for layer in model.net[:-1:2]:
        z = layer(z)
        if slope is None:
            slope = layer.weight[:, 0] / model.x_std[0]
        else:
            slope = F.linear(slope, layer.weight)
        slope = torch.sigmoid(z) * slope
        z = F.softplus(z)
    return model.y_std * F.linear(slope, model.net[-1].weight).squeeze(-1)


@torch.no_grad()
def project_deep(model):
    """Project the weights so flow increases with mass and both energy inputs.

    Only the positive, Mach-dependent group receives Mach in the first layer.
    Later layers take nonnegative combinations of these neurons; Mach-independent
    terms can be added with either sign. Log-flow stays convex in Mach.
    """
    layers = model.net[::2]
    first = layers[0].weight
    width = first.shape[0]
    mach_group = width // 2
    falling = 3 * width // 4
    sign = torch.ones(width, device=first.device)
    sign[falling:] = -1
    w = first[:, 2:5]
    w.copy_((w * sign[:, None]).clamp_min(0) * sign[:, None])
    first[mach_group:, 0].zero_()
    for layer in layers[1:-1]:
        signs = sign[:, None] * sign[None, :]
        w = layer.weight
        w.copy_((w * signs).clamp_min(0) * signs)
        w[mach_group:, :mach_group].zero_()
    last = layers[-1].weight
    last.copy_((last * sign).clamp_min(0) * sign)


@torch.no_grad()
def with_extra_paths(model):
    """Add two inactive paths to a fitted MLP, preserving the original predictions."""
    n = model.hidden
    wider = FuelFlowNet(
        model.x_mean,
        model.x_std,
        model.y_mean,
        model.y_std,
        n + 2,
        3,
        aircraft=model.aircraft,
    )
    wider.tier = model.tier
    for new, old in zip(wider.net[::2], model.net[::2], strict=True):
        new.weight.zero_()
        new.bias.zero_()
        h, w = old.weight.shape
        new.weight[:h, :w].copy_(old.weight)
        new.bias[:h].copy_(old.bias)
    return wider


@torch.no_grad()
def add_mach_term(model, index, center, delta_slope):
    """Add a softplus with the given slope at its center and zero lower asymptote."""
    if delta_slope <= 0:
        return
    layers = model.net[::2]
    k = 150.0
    layers[0].weight[index].zero_()
    layers[0].weight[index, 0] = k * model.x_std[0]
    layers[0].bias[index] = k * (model.x_mean[0] - center)
    low = torch.tensor(0.0)
    at_center = F.softplus(low)
    center_slope = k / 2
    for layer in layers[1:-1]:
        layer.weight[index, index] = 1.0
        layer.bias[index] = 8.0
        low = F.softplus(low + 8)
        center_slope *= torch.sigmoid(at_center + 8).item()
        at_center = F.softplus(at_center + 8)
    amplitude = delta_slope / (model.y_std * center_slope)
    layers[-1].weight[0, index] = amplitude
    layers[-1].bias.sub_(amplitude * low)


def mmo_states(x, ac, lower_alt):
    p = x.clone()
    p[:, 0] = ac.mmo
    p[:, 1] = torch.linspace(
        math.log(isa_delta(lower_alt)), math.log(isa_delta(ac.alt_ft[1])), len(p)
    )
    p[:, 3:5] = 0
    return p


def linear_interval(low, high, weight, bias=None):
    """Range of a linear transformation on an axis-aligned box."""
    pos, neg = weight.clamp_min(0), weight.clamp_max(0)
    return F.linear(low, pos, bias) + F.linear(high, neg), F.linear(
        high, pos, bias
    ) + F.linear(low, neg)


@torch.no_grad()
def certified_mmo_slope(model, lower_alt):
    """Bound the level-flight derivative at MMO over mass and pressure."""
    ac = model.aircraft
    # Keep every corner combination. SAT does not affect the Mach derivative.
    pressure = torch.linspace(
        math.log(isa_delta(ac.alt_ft[1])),
        math.log(isa_delta(lower_alt)),
        33,
        dtype=torch.float64,
    )
    mass = torch.linspace(
        math.log(ac.mass_kg[0]), math.log(ac.mass_kg[1]), 33, dtype=torch.float64
    )

    def grid(p, m):
        pp, mm = torch.meshgrid(p, m, indexing="ij")
        z = torch.zeros(pp.numel(), 5, dtype=torch.float64)
        z[:, 0] = ac.mmo
        z[:, 1], z[:, 2] = pp.flatten(), mm.flatten()
        return (z - model.x_mean.double()) / model.x_std.double()

    low, high = grid(pressure[:-1], mass[:-1]), grid(pressure[1:], mass[1:])
    dlow = torch.zeros_like(low)
    dlow[:, 0] = 1.0 / model.x_std[0].double()
    dhigh = dlow.clone()
    for layer in model.net[:-1:2]:
        w = layer.weight.double()
        low, high = linear_interval(low, high, w, layer.bias.double())
        dlow, dhigh = linear_interval(dlow, dhigh, w)
        slo, shi = torch.sigmoid(low), torch.sigmoid(high)
        # Sigmoid is positive everywhere.
        dlow, dhigh = (
            torch.where(dlow >= 0, dlow * slo, dlow * shi),
            torch.where(dhigh >= 0, dhigh * shi, dhigh * slo),
        )
        low, high = F.softplus(low), F.softplus(high)
    dlow, _ = linear_interval(dlow, dhigh, model.net[-1].weight.double())
    return float(dlow.min() * model.y_std.double())


def _training_slope(model, x, grad=True):
    x = x.detach().requires_grad_()
    return torch.autograd.grad(model(x).sum(), x, create_graph=grad)[0][:, 0]


def fit_deep(ac, train, steps, drag_points):
    """Fit a deep student and return its network and lower altitude for P6."""

    x, y = train[:2]
    z = y - 0.5 * x[:, 5]
    model = FuelFlowNet(
        x[:, :5].mean(0), x[:, :5].std(0), z.mean(), z.std(), 64, 3, aircraft=ac
    )
    model.tier = "acropole"
    project_deep(model)
    lower_alt = min(30000.0, 0.85 * ac.alt_ft[1])
    p6 = mmo_states(x, ac, lower_alt)
    dr = drag_points
    opt = torch.optim.Adam(model.parameters(), lr=0.004)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0002)
    hard = None
    for step in range(steps):
        ix = torch.randint(len(x), (512,))
        loss = F.mse_loss(model(x[ix]), y[ix])
        if step % 2 == 0:
            s = F.relu(1.40 - _training_slope(model, p6[ix[:64]]) * ac.mmo).square()
            loss = loss + 0.015 * (s.mean() + s.topk(4).values.mean())
            if dr is not None:
                p, g = dr
                idx = torch.randint(len(p), (96,))
                if step % 150 == 0 or hard is None:
                    hard = (
                        (g - _training_slope(model, p, False).detach())
                        .topk(min(128, len(p)))
                        .indices
                    )
                idx[-24:] = hard[torch.randint(len(hard), (24,))]
                s = F.relu(g[idx] + 0.22 - _training_slope(model, p[idx])).square()
                loss = loss + 0.012 * (s.mean() + s.topk(6).values.mean())
        opt.zero_grad()
        loss.backward()
        opt.step()
        project_deep(model)
        sched.step()
    unit = model.hidden
    model = with_extra_paths(model)
    if dr is not None:
        p, g = dr
        with torch.no_grad():
            deficit = float((g - mach_slope_deep(model, p)).max()) + 0.12
        # The correction derivative increases with Mach and checks the lower end
        # of the drag-rise band. The trained-on points are distinct from the audit.
        add_mach_term(model, unit, 0.70, deficit)
    certified = certified_mmo_slope(model, lower_alt)
    add_mach_term(model, unit + 1, ac.mmo, 1.102 / ac.mmo - certified)
    if certified_mmo_slope(model, lower_alt) * ac.mmo < 1.0999:
        raise ValueError(f"{ac.type}: MMO elasticity bound failed")
    return model, lower_alt
