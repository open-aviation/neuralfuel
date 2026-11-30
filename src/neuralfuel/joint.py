"""Structured ACARS fuel flow with a jointly learned cruise and climb response."""

import torch
from torch import nn
from torch.nn import functional as F

from .aircraft import SIZES
from .atmos import G0
from .model import FuelFlowNet


def _softplus(x):
    # Keep the exporter and symbolic import finite even on steep descent nodes.
    if torch.onnx.is_in_onnx_export():
        return torch.where(x > 20, x, (1 + x.clamp_max(20).exp()).log())
    return F.softplus(x)


class JointFuelFlowNet(FuelFlowNet):
    """One compact fit per ACARS configuration. Older files may carry an XS label."""

    architecture = "joint-energy-v1"
    geometry = (
        "profile",
        "induced",
        "mach",
        "log_load",
        "log_theta",
        "amplitude",
        "mmo",
    )
    coefficients = (
        "a",
        "b",
        "level",
        "power",
        "idle",
        "idle_exp",
        "mexp",
        "idle_adjust",
    )

    def __init__(self, size, aircraft):
        if size not in SIZES:
            raise ValueError("Unknown joint model size")
        super().__init__(
            torch.zeros(5),
            torch.ones(5),
            0.0,
            1.0,
            hidden=12,
            layers=1,
            aircraft=aircraft,
        )
        self.catalogue_size = size
        self.net = nn.Sequential(nn.Linear(2, 12), nn.Tanh(), nn.Linear(12, 1))
        for name in self.geometry + ("rim", "logmass", "log_idle"):
            self.register_buffer(name, torch.zeros(()))
        for name in self.coefficients:
            setattr(self, name, nn.Parameter(torch.zeros(())))
        self.coef = nn.Parameter(torch.zeros(4, 6))
        self.register_buffer("knots", torch.zeros(7))
        self.register_buffer("rates", torch.zeros(6))
        self.register_buffer("_inputs", torch.eye(6), persistent=False)
        self.register_buffer(
            "_differences", torch.eye(7)[:, :-1] - torch.eye(7)[:, 1:], persistent=False
        )
        self.register_buffer("_sum", torch.ones(6, 1), persistent=False)

    @property
    def size(self):
        return self.catalogue_size

    def log_flow_column(self, x):
        """Return (..., 1), including the column dimension used for ONNX inference."""
        mach, log_pressure, log_mass, gamma, accel, log_temp = [
            x @ self._inputs[:, i : i + 1] for i in range(6)
        ]
        energy = gamma + accel
        logmach = mach.log()
        # Steady-flight profile and induced drag plus a bounded neural correction.
        features = torch.cat(
            (
                (mach - self.mach) / 0.025,
                (log_mass - log_pressure - self.log_load) / 0.16,
            ),
            -1,
        )
        residual = self.amplitude * self.net(features).tanh()
        profile = self.profile + 2 * logmach
        induced = self.induced + 2 * (log_mass - log_pressure - logmach) + self.a
        # The drag terms have a bounded exponential range over the aircraft envelope.
        drag = (profile.exp() + induced.exp()).log()
        level = (
            self.level
            + (
                log_pressure
                + 0.5 * log_temp
                + drag
                + (0.5 + self.b) * (logmach - self.mach.log())
            )
            + residual
        )
        rim = 0.02 * self.rim * _softplus((mach - self.mmo) / 0.01)
        # A gain in altitude or speed requires additional thrust.
        flow = level.exp()
        cost = (
            self.power.exp()
            * (0.5 * (log_temp - self.log_theta)).exp()
            * (mach / self.mach).pow(self.mexp.tanh())
        )
        thrust = log_mass.exp() * G0 * energy
        idle = (
            self.idle + self.idle_exp.sigmoid() * log_pressure + 0.5 * log_temp
        ).exp()
        width = 0.08 * flow
        neutral = idle + width * _softplus((flow - idle) / width)
        powered = (
            level
            + (idle + width * _softplus((flow + cost * thrust - idle) / width)).log()
            - neutral.log()
            + rim
        )
        log_steady_flow = level + rim
        # Integrate the fitted negative-energy response towards the idle floor.
        z = torch.cat(
            (
                mach * 0 + 1,
                ((mach - 0.76) / 0.1).tanh(),
                ((log_pressure + 1.20) / 0.40).tanh(),
                (
                    (log_mass - self.logmass - 0.40 * (log_pressure + 1.20)) / 0.18
                ).tanh(),
            ),
            -1,
        )
        rate = self.rates * (1.6 * ((z @ self.coef) / 1.6).tanh()).exp()
        depth = (-energy).clamp_min(0)
        steps = 0.0015 * (
            _softplus((depth - self.knots) / 0.0015) - _softplus(-self.knots / 0.0015)
        )
        decay = ((steps @ self._differences) * rate) @ self._sum
        fraction = (
            (
                self.log_idle
                + 0.5 * (log_pressure + log_temp)
                - log_steady_flow
                + 1.4 * self.idle_adjust.tanh()
            )
            .exp()
            .clamp_max(0.82)
        )
        descending = (
            log_steady_flow + (fraction + (1 - fraction) * (-decay).exp()).log()
        )
        return torch.where(energy < 0, descending, powered)

    def forward(self, x):
        return self.log_flow_column(x).squeeze(-1)
