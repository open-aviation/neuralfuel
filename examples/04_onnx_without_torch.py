# Run: uv run examples/04_onnx_without_torch.py
"""Use the pooled A320 ACARS model with onnxruntime and numpy only.

This script imports neither torch nor neuralfuel. It shows what a tool in another
environment needs: the ISA pressure ratio, the order of the six inputs, the output
(ln of fuel flow in kg/h), and the aircraft settings and the coverage from the ONNX
metadata (entry neuralfuel_coverage). The coverage test below follows
neuralfuel.support.coverage_of. 'data' indicates data coverage, 'model' indicates
extrapolation within the model envelope and 'outside' indicates an unsupported state.

Run from the repository root:

    uv run examples/04_onnx_without_torch.py

Run time: about one second.
"""

import json
import math

import numpy as np
import onnxruntime as ort

ONNX = "models/a320/nf-a320-osint.onnx"

# ISA constants (the values of neuralfuel.atmos)
T0, P0, G0, R, GAMMA = 288.15, 101325.0, 9.80665, 287.05287, 1.4
LAPSE, H_TROP, T_TROP, FT = 0.0065, 11000.0, 216.65, 0.3048
EXP = G0 / (LAPSE * R)
DELTA_TROP = (T_TROP / T0) ** EXP


def isa_delta(alt_ft):
    """ISA pressure ratio p / p0 at pressure altitude (ft)."""
    h = np.asarray(alt_ft, dtype=float) * FT
    low = (1 - LAPSE * np.minimum(h, H_TROP) / T0) ** EXP
    high = DELTA_TROP * np.exp(-G0 * (h - H_TROP) / (R * T_TROP))
    return np.where(h <= H_TROP, low, high)


def isa_temperature(alt_ft):
    h = np.asarray(alt_ft, dtype=float) * FT
    return np.where(h <= H_TROP, T0 - LAPSE * h, T_TROP)


def model_inputs(mach, alt_ft, mass_kg, sat_k, vs_fpm=0.0, acc_in=0.0):
    """(n, 6) float32: Mach, ln delta, ln mass, sin_gamma, acc_in, ln theta."""
    mach, alt_ft, mass_kg, sat_k, vs_fpm, acc_in = np.broadcast_arrays(
        *(
            np.asarray(v, dtype=float)
            for v in (mach, alt_ft, mass_kg, sat_k, vs_fpm, acc_in)
        )
    )
    tas_ms = mach * np.sqrt(GAMMA * R * sat_k)
    sin_gamma = vs_fpm * FT / 60.0 / tas_ms
    x = np.stack(
        [
            mach,
            np.log(isa_delta(alt_ft)),
            np.log(mass_kg),
            sin_gamma,
            acc_in,
            np.log(sat_k / T0),
        ],
        axis=-1,
    )
    return x.reshape(-1, 6).astype(np.float32)


def cas_kt(mach, alt_ft):
    """Calibrated airspeed (kt) from Mach and pressure altitude."""
    a0 = math.sqrt(GAMMA * R * T0)
    qc = isa_delta(alt_ft) * ((1 + 0.2 * mach**2) ** 3.5 - 1)
    return a0 * np.sqrt(5 * ((qc + 1) ** (2 / 7) - 1)) / 0.514444


def coverage_of(cov, mach, alt_ft, mass_kg, sat_k, vs_fpm=0.0, acc_in=0.0):
    """'data', 'model' or 'outside' for each state (as neuralfuel.support.coverage_of,
    which also allows a relative tolerance of 1e-9 at the bounds)."""
    mach, alt_ft, mass_kg, sat_k, vs_fpm, acc_in = (
        np.ravel(v).astype(float)
        for v in np.broadcast_arrays(mach, alt_ft, mass_kg, sat_k, vs_fpm, acc_in)
    )
    delta = isa_delta(alt_ft)
    tas_ms = mach * np.sqrt(GAMMA * R * sat_k)
    s = {
        "mach": mach,
        "alt_ft": alt_ft,
        "mass_kg": mass_kg,
        "wd_t": mass_kg / delta / 1000.0,  # W/delta: mass / pressure ratio, in t
        "dT_isa_k": sat_k - isa_temperature(alt_ft),
        "sin_gamma": vs_fpm * FT / 60.0 / tas_ms,
        "acc_in": acc_in,
    }
    s["eps"] = s["sin_gamma"] + acc_in  # energy rate
    s["cas_kt"] = cas_kt(mach, alt_ft)
    # the model coverage: the region where the physical constraints hold; a range of
    # each variable and, for an OSINT-tier model, the lowest vertical speed (no
    # descent; None: no limit)
    reg = cov["model"]
    finite = np.isfinite(np.column_stack(list(s.values()))).all(axis=1)
    in_model = finite.copy()  # a state with a non-finite input is outside
    for k in ("mach", "cas_kt", "alt_ft", "mass_kg", "dT_isa_k", "eps", "sin_gamma"):
        lo, hi = reg[k]
        in_model &= (s[k] >= lo) & (s[k] <= hi)
    lo, hi = reg["acc_in"]
    in_model &= (s["acc_in"] >= lo) & (s["acc_in"] <= hi)
    if reg["min_vs_fpm"] is not None:
        in_model &= vs_fpm >= reg["min_vs_fpm"]
    out = np.where(in_model, "model", "outside")
    data = cov["data"]  # the data coverage: a box per phase, or None
    if data is None:
        return out
    rule = data["phase_rule"]
    lim = rule["level_fpm"]
    phase = np.where(vs_fpm > lim, "climb", np.where(vs_fpm < -lim, "descent", "level"))
    ok = np.zeros(len(mach), bool)
    for p in ("climb", "level", "descent"):
        box, sel = data["phases"].get(p), phase == p
        if not box or not box["blocks"] or not sel.any():
            continue
        inside = finite[sel]
        for k in ("mach", "alt_ft", "mass_kg", "wd_t", "dT_isa_k", "sin_gamma"):
            if box[k] is not None:  # None: no limit of this variable
                lo, hi = box[k]
                inside &= (s[k][sel] >= lo) & (s[k][sel] <= hi)
        if box["acc_in"] is not None:
            lo, hi = box["acc_in"]
            inside &= (s["acc_in"][sel] >= lo) & (s["acc_in"][sel] <= hi)
        ok[sel] = inside
    cruise = (phase == "level") & (alt_ft > rule["cruise_alt_ft"])
    cr = data["cruise"]
    if cr["max_wd_t"] is not None:
        ok &= ~cruise | (s["wd_t"] <= cr["max_wd_t"])
    if cr["max_cl"] is not None and data.get("wing_area_m2"):
        cl = 2 * mass_kg * G0 / (GAMMA * P0 * delta * mach**2 * data["wing_area_m2"])
        ok &= ~cruise | (cl <= cr["max_cl"])
    if (
        cov["data_source"] in ("fuel totals", "ACARS intervals")
        or cov["model"].get("min_vs_fpm") is not None
    ):
        ok &= in_model  # the fuel totals do not limit sin_gamma and acc_in
    # training data: the data coverage takes precedence
    return np.where(ok, "data", out)


def main():
    sess = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"])
    meta = sess.get_modelmeta().custom_metadata_map
    aircraft = json.loads(meta["neuralfuel_aircraft"])
    cov = json.loads(meta["neuralfuel_coverage"])
    inp, out = sess.get_inputs()[0], sess.get_outputs()[0]
    print(f"{ONNX}")
    print(f"  input  '{inp.name}' {inp.shape} {inp.type}")
    print(f"  output '{out.name}' {out.shape} {out.type}")
    print(f"  metadata keys: {sorted(meta)}")
    print(
        f"  aircraft: type {aircraft['type']}, engine {aircraft['engine']}, MMO "
        f"{aircraft['mmo']}, VMO {aircraft['vmo_kt']} kt, mass {aircraft['mass_kg']} "
        f"kg, altitude {aircraft['alt_ft']} ft"
    )
    lv, reg = cov["data"]["phases"]["level"], cov["model"]
    print(
        f"  data coverage ({cov['data_source']}), level flight: Mach "
        f"{lv['mach'][0]:.3f} to {lv['mach'][1]:.3f}, altitude {lv['alt_ft'][0]:.0f} "
        f"to {lv['alt_ft'][1]:.0f} ft, ISA deviation {lv['dT_isa_k'][0]:+.1f} to "
        f"{lv['dT_isa_k'][1]:+.1f} K"
    )
    print(
        f"  model coverage: Mach {reg['mach'][0]:.2f} to {reg['mach'][1]:.2f}, CAS "
        f"{reg['cas_kt'][0]:.0f} to {reg['cas_kt'][1]:.0f} kt, altitude "
        f"{reg['alt_ft'][0]:.0f} to {reg['alt_ft'][1]:.0f} ft, ISA deviation "
        f"{reg['dT_isa_k'][0]:+.0f} to {reg['dT_isa_k'][1]:+.0f} K"
    )

    # cruise at 37,000 ft, ISA +10 K, three masses; and one climb state
    states = [
        (0.78, 37000.0, 56000.0, float(isa_temperature(37000.0)) + 10.0, 0.0),
        (0.78, 37000.0, 62000.0, float(isa_temperature(37000.0)) + 10.0, 0.0),
        (0.78, 37000.0, 72000.0, float(isa_temperature(37000.0)) + 10.0, 0.0),
        (0.70, 25000.0, 65000.0, float(isa_temperature(25000.0)) + 12.0, 1500.0),
    ]
    m, a, w, t, v = (np.array(c) for c in zip(*states, strict=True))
    x = model_inputs(m, a, w, t, v)
    ln_ff = sess.run(None, {inp.name: x})[0][:, 0]
    code = coverage_of(cov, m, a, w, t, v)
    print(
        f"\n  {'Mach':>5s} {'alt ft':>7s} {'mass kg':>8s} {'vs ft/min':>9s} "
        f"{'kg/h':>6s}  coverage"
    )
    for row, f, c in zip(states, np.exp(ln_ff), code, strict=True):
        print(
            f"  {row[0]:5.2f} {row[1]:7.0f} {row[2]:8.0f} {row[4]:9.0f} {f:6.0f}  {c}"
        )
    print(f"\nISA pressure ratio at 37,000 ft: {math.exp(x[0, 1]):.4f}")


if __name__ == "__main__":
    main()
