"""The fuel-flow network.

Inputs (in this order): Mach, ln delta, ln mass (kg), sin_gamma, acc_in, ln theta,
with delta the ISA pressure ratio at pressure altitude and theta = SAT / 288.15 K.
Output: ln(total fuel flow in kg/h). The fixed standardization constants of inputs
and output are buffers of the model, so they travel with the weights.

Temperature rule (setting `temperature`):
  fixed  ln F = c ln theta + g(M, ln delta, ln m, sin_gamma, acc_in), c = theta_exp
         (default 0.5), not trained;
  learn  the same with c a trained parameter that starts at theta_exp;
  free   ln F = g(all six inputs), ln theta is a network input.
All settings take the same six inputs.

The model also holds the aircraft-type settings (`aircraft`, neuralfuel.aircraft:
type, engine family and the aircraft limits of the constraints), the coverage
(`coverage`, neuralfuel.support: the data coverage, where measurements support the
model, its data source, and the model coverage, where the physical constraints hold)
and the settings of the physical constraints that the training used (`constraints`,
CONSTRAINT_SETTINGS of neuralfuel.losses.LossConfig: the region of the collocation
states and the limits of P1 to P6, and the P7 settings in 'drag_rise' when the
training used P7), so that the validation and the quality check test
the constraints that the model was trained with. `train` sets all three. A network
made in code (for example FuelFlowNet.from_data) has `coverage` and `constraints`
None, and `aircraft` None unless it is given; `save` and `load` keep these None
values. Without `constraints`, the validation and the quality check use the defaults
of LossConfig.

"""

import numpy as np
import torch
from torch import nn

from .aircraft import Aircraft, size_of
from .prep import FEATURES

TEMPERATURE_RULES = ("fixed", "learn", "free")
# a spread of an input below this share of its magnitude is a constant input
CONSTANT_RTOL = 1e-9
assert FEATURES[-1] == "ln_theta"


class FuelFlowNet(nn.Module):
    """MLP (by default 3 hidden layers of 64 softplus units) on standardized inputs.

    For 'fixed' and 'learn', x_mean and x_std hold the constants of the first five
    inputs and y_mean, y_std those of ln F - theta_exp ln theta.
    """

    def __init__(
        self,
        x_mean,
        x_std,
        y_mean,
        y_std,
        hidden=64,
        layers=3,
        temperature="fixed",
        theta_exp=0.5,
        aircraft: Aircraft | None = None,
    ):
        super().__init__()
        self.aircraft = aircraft
        self.coverage = None  # coverage (dict, neuralfuel.support) or None
        self.constraints = None  # constraint settings (dict) of the training or None
        self.tier = "recorder"  # one of TIERS
        self.accuracy = None  # accuracy statement (dict, ACCURACY) or None
        if temperature not in TEMPERATURE_RULES:
            raise ValueError(
                f"temperature must be one of {TEMPERATURE_RULES}, got '{temperature}'"
            )
        self.features = list(FEATURES)
        self.hidden, self.layers = hidden, layers
        self.temperature = temperature
        n_in = len(self.features) - (temperature != "free")
        mods, width = [], n_in
        for _ in range(layers):
            mods += [nn.Linear(width, hidden), nn.Softplus()]
            width = hidden
        mods.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*mods)
        for name, v in [
            ("x_mean", x_mean),
            ("x_std", x_std),
            ("y_mean", y_mean),
            ("y_std", y_std),
        ]:
            self.register_buffer(name, torch.as_tensor(v, dtype=torch.float32))
        c = torch.tensor(float(theta_exp))
        if temperature == "learn":
            self.theta_exp = nn.Parameter(c)
        elif temperature == "fixed":
            self.register_buffer("theta_exp", c)

    @classmethod
    def from_data(
        cls,
        blocks,
        hidden=64,
        layers=3,
        temperature="fixed",
        theta_exp=0.5,
        aircraft=None,
    ):
        """New network with standardization constants from the training blocks."""
        x = blocks[FEATURES].to_numpy(dtype=float)
        y = blocks["ln_ff"].to_numpy(dtype=float)
        if temperature != "free":
            y = y - theta_exp * x[:, -1]
            x = x[:, :-1]
        mean, sd = x.mean(0), x.std(0)
        # a constant input (also one with a spread from rounding only) stays finite
        # after standardization
        sd[sd <= CONSTANT_RTOL * np.maximum(np.abs(mean), 1.0)] = 1.0
        return cls(
            mean,
            sd,
            y.mean(),
            y.std(),
            hidden,
            layers,
            temperature,
            theta_exp,
            aircraft,
        )

    @property
    def size(self):
        """'standard' or 'custom' (see neuralfuel.aircraft.SIZES)."""
        return size_of(self.hidden, self.layers)

    def exponent(self):
        """The temperature exponent c (float), None for the 'free' setting."""
        return None if self.temperature == "free" else float(self.theta_exp.detach())

    def forward(self, x):
        """x: (..., 6) inputs -> ln fuel flow (kg/h), shape (...)."""
        if self.temperature == "free":
            z = self.net((x - self.x_mean) / self.x_std)
            return self.y_mean + self.y_std * z.squeeze(-1)
        z = self.net((x[..., :-1] - self.x_mean) / self.x_std)
        return self.theta_exp * x[..., -1] + (self.y_mean + self.y_std * z.squeeze(-1))

    def ln_ff_state(self, p):
        """ln fuel flow at flight states p = (M, ln delta, ln m, eps, ln theta).

        Still air: the energy rate eps is realized by the flight-path angle, so
        sin_gamma = eps and acc_in = 0.
        """
        m, lnd, lnm, eps, lnth = p.unbind(-1)
        return self.forward(
            torch.stack([m, lnd, lnm, eps, torch.zeros_like(eps), lnth], -1)
        )
