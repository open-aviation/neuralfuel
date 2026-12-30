# Run: uv run examples/09_compare_aerox.py
"""Compare the A320 CFM56-5B recorder model with the AeroX fuel calibration.

Print total flow in kg/h, the NeuralFuel/AeroX ratio and the recorder coverage
for cruise, climb and descent at ISA +10 K. The ratio measures the difference
between predictions at the same state.

For the full grid, run:
    uv run neuralfuel compare --model models/a320/nf-a320-cfm56_5b.pt
"""

import numpy as np

from neuralfuel.inference import predict
from neuralfuel.model import load
from neuralfuel.reference import aerox_reference, model_inputs

MODEL = "a320"  # type designator: the model in models/a320/ (neuralfuel.model.load)
DT_ISA = 10.0  # K


def main():
    model = load(MODEL, tier="recorder")
    ref = aerox_reference(model.aircraft.type, model.aircraft.engine)
    rows = []  # (phase, Mach, altitude ft, mass kg, vertical speed ft/min)
    for alt in (31000.0, 35000.0, 37000.0):
        for mass in (56000.0, 62000.0, 68000.0):
            rows.append(("cruise", 0.78, alt, mass, 0.0))
    for alt, mach in ((15000.0, 0.55), (25000.0, 0.70), (33000.0, 0.76)):
        rows.append(("climb", mach, alt, 64000.0, 1500.0))
        rows.append(("descent", mach, alt, 60000.0, -2000.0))
    phase, mach, alt, mass, vs = (np.array(c) for c in zip(*rows, strict=True))
    dT = np.full(len(rows), DT_ISA)

    x = model_inputs(mach, alt, mass, dT, vs)  # still air, no acceleration
    ff, code = predict(model, x, coverage=True)
    ff_ref = ref(mach, alt, mass, dT, vs)

    print(f"A320 {model.aircraft.engine} recorder / AeroX, ISA {DT_ISA:+.0f} K")
    print(
        f"  {'phase':8s} {'Mach':>5s} {'alt ft':>7s} {'mass kg':>8s} {'vs ft/min':>9s} "
        f"{'model':>6s} {'AeroX':>6s} {'ratio':>6s}  coverage"
    )
    for i, r in enumerate(rows):
        print(
            f"  {r[0]:8s} {r[1]:5.2f} {r[2]:7.0f} {r[3]:8.0f} {r[4]:9.0f} "
            f"{ff[i]:6.0f} {ff_ref[i]:6.0f} {ff[i] / ff_ref[i]:6.3f}  {code[i]}"
        )
    print("  fuel flow in kg/h; ratio = model / AeroX")
    for p in ("cruise", "climb", "descent"):
        sel = (phase == p) & (code == "data")
        if sel.any():
            r = ff[sel] / ff_ref[sel]
            print(
                f"  {p:8s} median ratio inside the data coverage {np.median(r):.3f} "
                f"({sel.sum()} states)"
            )


if __name__ == "__main__":
    main()
