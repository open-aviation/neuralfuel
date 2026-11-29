# Run: uv run --group casadi examples/05_casadi_optimize.py
r"""Import the A320 recorder model into CasADi and solve a small optimization.

The ONNX model becomes a symbolic CasADi function (neuralfuel.inference.
casadi_function). The script finds the Mach and the pressure altitude of maximum
specific air range (true airspeed / fuel flow) in steady level flight at a given mass,
with IPOPT. The bounds come from the model coverage in the ONNX metadata (entry
neuralfuel_coverage): the Mach and CAS ranges, and the altitude range from the cruise
altitude CRUISE_ALT_FT up. The model there is physically consistent, not tested by
data. The fixed inputs (mass, ISA deviation, zero energy rate) are checked against
the model coverage first; a mass outside it gives no optimum. For each optimum the
script tells whether it is inside the data coverage, where the accuracy statement
holds. The result is compared with a grid search with the PyTorch model.

The first part checks the import: it draws --states random states inside the model
coverage and prints the largest differences of ln fuel flow, its gradient and its
Hessian between CasADi and PyTorch in float64, and the CasADi evaluation time per
state of the function and of the gradient with the Hessian
(neuralfuel.inference.casadi_check). --expand checks the SX form.

Run from the repository root:

    uv run --group casadi examples/05_casadi_optimize.py
    uv run --group casadi examples/05_casadi_optimize.py \
        --model run/model.pt --onnx run/model.onnx

Run time: about 5 seconds.
"""

import argparse

import casadi as ca
import numpy as np

from neuralfuel import atmos
from neuralfuel.inference import casadi_check, casadi_function, onnx_metadata, predict
from neuralfuel.model import load
from neuralfuel.support import coverage_of, in_model_coverage, random_model_inputs

DT_ISA = 10.0  # K; with the fixed temperature rule the optimum does not depend on it
CRUISE_ALT_FT = 25000.0  # lowest altitude of the search


def isa_delta_ca(h_ft):
    """ISA pressure ratio as a CasADi expression of pressure altitude (ft)."""
    h = h_ft * atmos.FT
    low = (1 - atmos.LAPSE * h / atmos.T0) ** atmos.EXP_P
    high = atmos.DELTA_TROP * ca.exp(
        -atmos.G0 * (h - atmos.H_TROP) / (atmos.R_GAS * atmos.T_TROP)
    )
    return ca.if_else(h <= atmos.H_TROP, low, high)


def isa_temperature_ca(h_ft):
    return ca.fmax(atmos.T0 - atmos.LAPSE * h_ft * atmos.FT, atmos.T_TROP)


def cas_kt_ca(mach, delta):
    """CAS (kt) as a CasADi expression of Mach and the pressure ratio."""
    qc = delta * ((1 + 0.2 * mach**2) ** 3.5 - 1)
    return atmos.A0 * ca.sqrt(5 * ((qc + 1) ** (2 / 7) - 1)) / atmos.KT


def fixed_inputs_inside(cov, mass_kg):
    """True if the fixed inputs (mass, ISA deviation DT_ISA, level flight at constant
    speed: eps, sin_gamma and acc_in 0) lie inside the model coverage."""
    reg = cov["model"]
    fixed = (("mass_kg", mass_kg), ("dT_isa_k", DT_ISA))
    fixed += tuple((k, 0.0) for k in ("eps", "sin_gamma", "acc_in"))
    return all(reg[k][0] <= v <= reg[k][1] for k, v in fixed)


def level_inputs(mach, alt_ft, mass_kg):
    """(n, 6) model inputs of steady level flight at ISA + DT_ISA."""
    mach, alt_ft = np.atleast_1d(mach), np.atleast_1d(alt_ft)
    sat = atmos.isa_temperature(alt_ft) + DT_ISA
    z = np.zeros(len(mach))
    return np.column_stack(
        [mach, np.log(atmos.isa_delta(alt_ft)), np.full(len(mach), np.log(mass_kg))]
        + [z, z, np.log(sat / atmos.T0)]
    )


def best_range(f, cov, mass_kg):
    """(Mach, altitude ft, SAR in NM per 1000 kg, IPOPT status, coverage code of the
    optimum) at mass_kg, with the bounds of the model coverage; NaN and the status
    'outside the model coverage' if the fixed inputs are outside it."""
    if not fixed_inputs_inside(cov, mass_kg):
        return np.nan, np.nan, np.nan, "outside the model coverage", "outside"
    reg = cov["model"]
    opti = ca.Opti()
    mach = opti.variable()
    h = opti.variable()  # pressure altitude, ft
    delta = isa_delta_ca(h)
    sat = isa_temperature_ca(h) + DT_ISA
    x = ca.horzcat(
        mach, ca.log(delta), np.log(mass_kg), 0, 0, ca.log(sat / atmos.T0)
    )  # level flight: sin_gamma = acc_in = 0
    ff = ca.exp(f(x))  # kg/h
    tas_kt = mach * ca.sqrt(atmos.GAMMA * atmos.R_GAS * sat) / atmos.KT
    sar = 1000 * tas_kt / ff
    opti.minimize(-sar)
    lo = max(reg["alt_ft"][0], CRUISE_ALT_FT)
    opti.subject_to(opti.bounded(reg["mach"][0], mach, reg["mach"][1]))
    opti.subject_to(opti.bounded(lo, h, reg["alt_ft"][1]))
    opti.subject_to(
        opti.bounded(reg["cas_kt"][0], cas_kt_ca(mach, delta), reg["cas_kt"][1])
    )
    opti.set_initial(mach, 0.72)
    opti.set_initial(h, 30000.0)
    # bound_relax_factor 0: the solution keeps the bounds exactly
    ipopt = {"print_level": 0, "sb": "yes", "bound_relax_factor": 0.0}
    opti.solver("ipopt", {"print_time": False}, ipopt)
    sol = opti.solve()
    status = sol.stats()["return_status"]
    m, hh = float(sol.value(mach)), float(sol.value(h))
    code = str(coverage_of(cov, level_inputs(m, hh, mass_kg))[0])
    return m, hh, float(sol.value(sar)), status, code


def grid_best(model, mass_kg, cov):
    """Largest SAR on a grid (Mach step 0.001, altitude step 50 ft) inside the model
    coverage (in_model_coverage: the bounds of the optimizer, whatever the coverage
    code), with the PyTorch model; and the coverage code of that state."""
    reg = cov["model"]
    lo = max(reg["alt_ft"][0], CRUISE_ALT_FT)
    M, H = np.meshgrid(
        np.arange(0.60, reg["mach"][1], 0.001), np.arange(lo, reg["alt_ft"][1], 50.0)
    )
    M, H = M.ravel(), H.ravel()
    x = level_inputs(M, H, mass_kg)
    ff, code = predict(model, x, coverage=True)
    sat = atmos.isa_temperature(H) + DT_ISA
    sar = np.where(
        in_model_coverage(cov, x),
        1000 * M * atmos.sound_speed(sat) / atmos.KT / ff,
        -np.inf,
    )
    i = int(np.argmax(sar))
    return M[i], H[i], sar[i], str(code[i])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="models/a320/nf-a320-cfm56_5b.pt")
    ap.add_argument("--onnx", default="models/a320/nf-a320-cfm56_5b.onnx")
    ap.add_argument("--states", type=int, default=1000, help="states of the check")
    ap.add_argument("--seed", type=int, default=0, help="seed of the check states")
    ap.add_argument("--expand", action="store_true", help="check as SX expressions")
    args = ap.parse_args()

    model = load(args.model)
    cov = onnx_metadata(args.onnx)["coverage"]
    if cov is None:
        ap.error("the ONNX file has no coverage (export it with neuralfuel export)")
    x = random_model_inputs(cov["model"], args.states, seed=args.seed)
    c = casadi_check(model, args.onnx, x, expand=args.expand)
    print(f"CasADi import against PyTorch (float64), {c['states']} states:")
    for k in ("ln_ff", "gradient", "hessian"):
        print(f"  largest difference of {k:9s} {c[f'max_abs_diff_{k}']:.2e}")
    print(
        f"  CasADi time per state: function {1e6 * c['time_per_function_eval_s']:.1f} "
        f"us, gradient and Hessian {1e6 * c['time_per_hessian_eval_s']:.1f} us"
    )

    f = casadi_function(args.onnx)
    print(f"\nmaximum specific air range, level flight, ISA {DT_ISA:+.0f} K")
    print(
        f"  {'mass kg':>8s} | {'Mach':>6s} {'alt ft':>7s} {'SAR':>6s} {'IPOPT':>16s} "
        f"{'coverage':>8s} | grid: {'Mach':>6s} {'alt ft':>7s} {'SAR':>6s}"
    )
    for mass in (56000.0, 62000.0, 68000.0):
        m, h, s, status, code = best_range(f, cov, mass)
        gm, gh, gs, _ = grid_best(model, mass, cov)
        print(
            f"  {mass:8.0f} | {m:6.3f} {h:7.0f} {s:6.1f} {status:>16s} {code:>8s} | "
            f"      {gm:6.3f} {gh:7.0f} {gs:6.1f}"
        )
    print(
        "  SAR in NM per 1000 kg. The bounds come from the model coverage. coverage:\n"
        "  'data' = the optimum is inside the data coverage (the accuracy statement\n"
        "  holds); 'model' = inside the model coverage only (physically consistent,\n"
        "  not tested by data)"
    )


if __name__ == "__main__":
    main()
