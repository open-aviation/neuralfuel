"""Score an A320 distilled checkpoint on held-out clean-flight recorder blocks.

The inputs to the two Acropole comparisons differ. The projected reference sees
only the student's six inputs. The trajectory reference also sees recorded
groundspeed and changes in pressure altitude, groundspeed and TAS between
adjacent ten-second blocks. Only aggregate statistics leave this script.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from acropole import FuelEstimator
from aerox.models import build_fuel_model

from neuralfuel import atmos
from neuralfuel.model import load
from neuralfuel.prep import FEATURES

PHASES = ("climb", "cruise", "descent")
EXPERIMENT = Path(__file__).resolve().parent
BLOCK_SECONDS = 10


def nn_flow(model, x):
    with torch.inference_mode():
        return model(torch.from_numpy(x.astype(np.float32))).exp().numpy()


def projected_teacher(teacher, x):
    """Apply the six-input still-air assumption used to label synthetic states."""
    mach, log_delta, log_mass, slope, acceleration, log_theta = x.T
    sat = atmos.T0 * np.exp(log_theta)
    alt = atmos.alt_from_delta(np.exp(log_delta))
    tas = mach * atmos.sound_speed(sat)
    pressure_fps = slope * tas * atmos.isa_temperature(alt) / (atmos.FT * sat)
    speed_rate = acceleration * atmos.G0 / atmos.KT
    return 3600 * teacher.estimate(
        groundspeed=tas / atmos.KT,
        altitude=alt,
        vertical_rate=60 * pressure_fps,
        airspeed=tas / atmos.KT,
        mass=np.exp(log_mass),
        d_altitude=pressure_fps,
        d_groundspeed=speed_rate,
        d_airspeed=speed_rate,
    )


def in_a320_sampling_envelope(x, aircraft):
    """Check the A320 synthetic envelope, including acceleration for each phase."""
    if aircraft.type.lower() != "a320":
        raise ValueError("This recorder test requires the A320 student")
    mach, log_delta, log_mass, slope, acceleration, log_theta = x.T
    sat = atmos.T0 * np.exp(log_theta)
    delta = np.exp(log_delta)
    alt = atmos.alt_from_delta(delta)
    mass = np.exp(log_mass)
    tas = mach * atmos.sound_speed(sat)
    isa = atmos.isa_temperature(alt)
    pressure_fpm = np.abs(slope * tas * 60 * isa / (atmos.FT * sat))
    cas = atmos.cas_from_mach(mach, alt)
    lift = (
        2
        * mass
        * atmos.G0
        / (atmos.GAMMA * atmos.P0 * delta * mach**2 * aircraft.wing_area_m2)
    )
    lo_mass, hi_mass = aircraft.mass_kg
    level = (pressure_fpm <= 180) & (np.abs(acceleration) <= 0.007)
    vertical = (
        (pressure_fpm >= 300) & (pressure_fpm <= 3200) & (np.abs(acceleration) <= 0.020)
    )
    return (
        (alt >= aircraft.alt_ft[0])
        & (alt <= aircraft.alt_ft[1])
        & (mass >= lo_mass + 0.1 * (hi_mass - lo_mass))
        & (mass <= hi_mass)
        & ((sat - isa) >= -12)
        & ((sat - isa) <= 18)
        & (mach <= aircraft.mmo)
        & (cas >= 185)
        & (cas <= aircraft.vmo_kt)
        & (lift <= 0.85)
        & (tas >= 200 * atmos.KT)
        & (np.abs(slope) <= 0.09)
        & (level | vertical)
    )


def trajectory_teacher(teacher, d):
    """Use backward differences only across adjacent blocks of the same segment."""
    columns = ["time_s", "alt_ft", "gs_kt", "tas_kt"]
    delta = d.groupby(["flight_id", "seg"], sort=False)[columns].diff()
    adjacent = np.isclose(delta.time_s, BLOCK_SECONDS, atol=1e-5, rtol=0)
    rows = d.loc[adjacent]
    rates = delta.loc[adjacent, columns[1:]].div(delta.time_s[adjacent], axis=0)
    vs = rows.dhg * atmos.isa_temperature(rows.alt_ft) / (atmos.FT * rows.sat_k)
    result = np.full(len(d), np.nan, dtype=float)
    result[adjacent] = 3600 * teacher.estimate(
        groundspeed=rows.gs_kt,
        altitude=rows.alt_ft,
        vertical_rate=60 * vs,
        airspeed=rows.tas_kt,
        mass=rows.mass_kg,
        d_altitude=rates.alt_ft,
        d_groundspeed=rates.gs_kt,
        d_airspeed=rates.tas_kt,
    )
    return result


def summarize(d, select, truth, predictions, *, count_label="blocks"):
    report = {}
    for phase in PHASES:
        mask = select & (d["eval_phase"].to_numpy() == phase)
        part = d.loc[mask]
        if part.empty:
            report[phase] = {count_label: 0}
            continue
        target = truth[mask]
        results = {}
        for label, series in predictions.items():
            output = series[mask]
            if not np.isfinite(output).all():
                raise ValueError(f"{label} generated nonfinite predictions in {phase}")
            relative = 100 * (output - target) / target
            # All blocks have the same duration, which cancels in the ratio of
            # integrated fuel on the observed portion of each flight phase.
            totals = (
                pd.DataFrame(
                    {
                        "flight": part.flight_id.to_numpy(),
                        "pred": output,
                        "truth": target,
                    }
                )
                .groupby("flight")[["pred", "truth"]]
                .sum()
            )
            burn_errors = (100 * (totals.pred / totals.truth - 1)).abs()
            results[label] = {
                "flow_mape_pct": float(np.abs(relative).mean()),
                "flow_mean_signed_error_pct": float(relative.mean()),
                "flow_mae_kg_h": float(np.abs(output - target).mean()),
                "observed_phase_burn_mape_per_flight_pct": float(burn_errors.mean()),
            }
        report[phase] = {
            count_label: int(mask.sum()),
            "flights": int(part.flight_id.nunique()),
            "aircraft": int(part["tail"].nunique()),
            "models": results,
        }
    return report


def evaluate(blocks, student_path):
    d = pd.read_parquet(blocks, filters=[("split", "=", "test")])
    d = d.sort_values(["flight_id", "seg", "time_s"]).reset_index(drop=True)
    d["eval_phase"] = np.where(d.cruise, "cruise", d.phase)
    select = (d.alt_ft.to_numpy() >= 10_000) & d.eval_phase.isin(PHASES).to_numpy()
    if not select.any():
        raise ValueError("No matching held-out recorder blocks")
    x = d[FEATURES].to_numpy(dtype=float)
    truth = d.ff_kgh.to_numpy()
    if not (np.isfinite(truth[select]) & (truth[select] > 0)).all():
        raise ValueError("Recorder test blocks contain invalid fuel flow")

    estimator = FuelEstimator().for_aircraft("A320")
    projected = projected_teacher(estimator, x)
    trajectory = trajectory_teacher(estimator, d)
    aerox = build_fuel_model("A320", engine="CFM56-5B4")
    models = {
        "acropole_still_air": projected,
        "neuralfuel_recorder": nn_flow(load("a320"), x),
        "neuralfuel_acars": nn_flow(load("a320", tier="osint", engine="cfm56_5b"), x),
        "aerox": 3600
        * np.asarray(
            aerox.fuel_flow(
                mach=d.mach.to_numpy(),
                h=d.alt_ft.to_numpy() * atmos.FT,
                mass=d.mass_kg.to_numpy(),
                vs=d.dhg.to_numpy(),
                dT=d.dT_isa.to_numpy(),
                acc=d.acc_in.to_numpy() * atmos.G0,
            )
        ),
    }
    if student_path is not None:
        student = load(student_path)
        models["student"] = nn_flow(student, x)
    report = {
        "aircraft": "A320 CFM56-5B",
        "target": "total measured fuel flow in kg/h, averaged in 10-second blocks",
        "split": (
            "clean-flight chronological recorder test flights at or above 10000 ft"
        ),
        "flight_overlap_with_acropole_training": "unknown",
        "observed_phase_burn": (
            "Duration-weighted burn over available phase blocks in each flight. "
            "Flights have equal weight in the reported mean absolute percentage error."
        ),
        "against_recorder": summarize(d, select, truth, models),
        "against_recorder_on_adjacent_blocks": summarize(
            d,
            select & np.isfinite(trajectory),
            truth,
            {"acropole_trajectory": trajectory, **models},
        ),
    }
    if student_path is not None:
        report["against_projected_teacher"] = summarize(
            d, select, projected, {"student": models["student"]}
        )
        inside = in_a320_sampling_envelope(x, student.aircraft)
        report["against_recorder_inside_student_sampling_envelope"] = summarize(
            d, select & inside, truth, models
        )
        # Change only mass. Both endpoints must lie in the sampling envelope.
        low = x.copy()
        high = x.copy()
        low[:, 2] -= 0.01
        high[:, 2] += 0.01
        paired = select & in_a320_sampling_envelope(low, student.aircraft)
        paired &= in_a320_sampling_envelope(high, student.aircraft)
        shape = {}
        for label, fn in (
            ("acropole_still_air", lambda z: projected_teacher(estimator, z)),
            ("student", lambda z: nn_flow(student, z)),
        ):
            change = 100 * (fn(high) / fn(low) - 1)
            shape[label] = {}
            for phase in PHASES:
                changes = change[paired & (d.eval_phase.to_numpy() == phase)]
                if len(changes):
                    shape[label][phase] = {
                        "blocks": len(changes),
                        "median_change_pct": float(np.median(changes)),
                        "pct_with_decrease_over_0_1_pct": float(
                            100 * (changes < -0.1).mean()
                        ),
                    }
        report["flow_change_log_mass_plus_minus_0_01"] = shape
    return report


def evaluate_public(path, student_path):
    """Score the published example flight at the original four-second cadence."""
    raw = pd.read_csv(path)
    if set(raw.FLPL_AIRC_TYPE) != {"A320"} or raw.SYST_TRAJ_ID.nunique() != 1:
        raise ValueError("Expected the public Acropole single-flight A320 example")
    # Upstream samples the 1 Hz example every four seconds, without smoothing.
    d = raw.iloc[::4].reset_index(drop=True)
    time = d.FLIGHT_TIME.to_numpy()
    if not np.all(np.diff(time) == 4):
        raise ValueError(
            "The published flight is expected at a uniform four-second cadence"
        )
    alt = d.ALTI_STD_FT.to_numpy()
    sat = atmos.isa_temperature(alt)
    tas = d.TRUE_AIR_SPD_KT.to_numpy()
    gs = d.GRND_SPD_KT.to_numpy()
    mass = d.MASS_KG.to_numpy()
    vr = d.VERT_SPD_FTMN.to_numpy()
    truth = 2 * d.FUEL_FLOW_KGH.to_numpy()
    # With SAT = ISA, pressure and geometric vertical speed coincide. Groundspeed
    # supplies the acceleration term according to the NeuralFuel prep convention.
    dgs = np.r_[np.nan, np.diff(gs) / np.diff(time)]
    select = (alt >= 10_000) & (tas > 0) & (truth > 0) & np.isfinite(dgs)
    select &= (np.abs(vr) > 300) | (alt > 25_000)
    if not select.any():
        raise ValueError("No matching high-altitude A320 example states")
    teacher = FuelEstimator().for_aircraft("A320")
    observed_teacher = 3600 * teacher.estimate(
        groundspeed=gs,
        altitude=alt,
        vertical_rate=vr,
        airspeed=tas,
        mass=mass,
        second=time,
    )
    alt, sat, tas, gs, mass, vr, dgs, truth = (
        v[select] for v in (alt, sat, tas, gs, mass, vr, dgs, truth)
    )
    x = np.column_stack(
        (
            atmos.mach_from_tas(tas, sat),
            np.log(atmos.isa_delta(alt)),
            np.log(mass),
            (vr * atmos.FT / 60) / (tas * atmos.KT),
            (gs / tas) * (dgs * atmos.KT) / atmos.G0,
            np.log(sat / atmos.T0),
        )
    )
    public = pd.DataFrame(
        {
            "flight_id": 0,
            "tail": 0,
            "eval_phase": np.where(
                vr > 300, "climb", np.where(vr < -300, "descent", "cruise")
            ),
        }
    )
    projected = projected_teacher(teacher, x)
    predictions = {
        "acropole_trajectory": observed_teacher[select],
        "acropole_still_air": projected,
    }
    if student_path is not None:
        predictions["student"] = nn_flow(load(student_path), x)
    same_rows = np.ones(len(x), dtype=bool)
    report = {
        "aircraft": "A320",
        "source": "DGAC/Acropole examples/example_flight.csv",
        "target": (
            "total kg/h estimated as twice the published per-engine measured flow"
        ),
        "sample_interval_s": 4,
        "selection": "at or above 10000 ft; cruise is level flight above 25000 ft",
        "temperature": "ISA assumed because SAT is absent",
        "flight_overlap_with_acropole_training": "unknown",
        "configuration": "flap, gear and speed-brake states unavailable",
        "against_recorder": summarize(
            public, same_rows, truth, predictions, count_label="samples"
        ),
    }
    if student_path is not None:
        report["against_projected_teacher"] = summarize(
            public,
            same_rows,
            projected,
            {"student": predictions["student"]},
            count_label="samples",
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--blocks", type=Path, help="Local prepared recorder blocks")
    parser.add_argument(
        "--student", type=Path, default=EXPERIMENT / "models/a320/nf-a320-acropole.pt"
    )
    parser.add_argument("--out", type=Path, required=True)
    source.add_argument(
        "--public-example",
        type=Path,
        help="Score this upstream example CSV instead of local recorder blocks",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.public_example is None:
        report = evaluate(args.blocks, args.student)
    else:
        report = evaluate_public(args.public_example, args.student)
    report["student_checkpoint_sha256"] = hashlib.sha256(
        args.student.read_bytes()
    ).hexdigest()
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
