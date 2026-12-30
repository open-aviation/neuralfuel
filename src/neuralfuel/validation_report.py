"""Allowlist for sharing aggregate validation reports."""

from .aircraft import SIZES
from .losses import (
    CONSTRAINTS,
)
from .model import TEMPERATURE_RULES, TIERS
from .prep import FEATURES, PrepConfig
from .privacy import (
    CODE,
    CODE_OR_EMPTY,
    NUM,
    NUM_KEY,
    SHA256,
    VERSION,
    Nums,
    Text,
    enum,
    number_text,
    settings_spec,
)
from .support import (
    CODES,
    COVERAGE,
)
from .validate import (
    COVERAGE_SOURCES,
    COVERAGE_VARS,
    ENERGY_SPLIT,
    NOISE_INPUTS,
    PAIR_SETS,
    REPORT_FORMAT,
    SPLITS,
    STATE_NAMES,
    SURVEILLANCE_VARIANT,
    TEMPERATURE_POINTS,
    ValidationConfig,
)

_ACC = dict.fromkeys(("n", "MAPE_pct", "rRMSE_pct", "bias_pct"), NUM)
_PHASES = ("all", "climb", "level", "descent")
_COVERAGE = {
    "blocks": NUM,
    "flights": NUM,
    "windows": NUM,
    "blocks_per_phase": dict.fromkeys(("climb", "level", "descent"), NUM),
    "cruise_blocks": NUM,
    "variables": {
        k: dict.fromkeys(
            (
                "min",
                "p1",
                "p50",
                "p99",
                "max",
                "below_first_edge",
                "above_last_edge",
            ),
            NUM,
        )
        | dict.fromkeys(("bin_edges", "counts"), Nums(64))
        for k in COVERAGE_VARS
    },
}
_PAIR = {
    "flights_used": enum(*(text for _, text in PAIR_SETS.values())),
    "splits": [enum(*SPLITS)],
    **dict.fromkeys(
        (
            "pairs",
            "flights",
            "median_abs_dmach",
            "slope_through_origin",
            "correlation",
            "rmse_of_difference_pct",
            "median_predicted_dlnF_dM",
            "median_measured_dlnF_dM",
        ),
        NUM,
    ),
}
_SR = {"mach_max_sr": NUM, "at_upper_bound": NUM, "n_local_max": NUM}
# the keys of the report (format of neuralfuel.privacy.allowed)
REPORT = {
    "format": enum(REPORT_FORMAT),
    "neuralfuel_version": VERSION,
    "model": {
        "weights_sha256": SHA256,
        "n_params": NUM,
        "features": [enum(*FEATURES)],
        "temperature": enum(*TEMPERATURE_RULES),
        "theta_exp": NUM,
        "size": enum(*SIZES, "custom"),
        "aircraft": {
            **dict.fromkeys(("mmo", "vmo_kt", "wing_area_m2"), NUM),
            **dict.fromkeys(("mass_kg", "alt_ft"), Nums(2, exact=True)),
            "type": CODE,
            "engine": CODE_OR_EMPTY,
        },
        "aircraft_from_file": NUM,
        "tier": enum(*TIERS),
        "name": Text(r"nf(-[a-z0-9_]{1,16}){1,2}(-(osint|acropole))?"),
    },
    "evaluated_splits": [enum(*SPLITS)],
    "accuracy": dict.fromkeys((*_PHASES, "cruise"), _ACC),
    "trip_fuel": dict.fromkeys(
        ("flights", "median_abs_error_pct", "mean_bias_pct", "median_bias_pct"), NUM
    ),
    "steady_windows": _ACC,
    "mach_sensitivity": {
        "supported_cells": NUM,
        "mean_s_supported": NUM,
        "cells_s_above_1_over_mach": NUM,
        "mean_s_per_wd_t": {NUM_KEY: NUM},
        "cells": [
            dict.fromkeys(
                (
                    "wd_quantile",
                    "wd_t",
                    "mach",
                    "n_windows",
                    "supported",
                    "alt_ft",
                    "mass_kg",
                    "sat_k",
                    "s",
                    "one_over_mach",
                ),
                NUM,
            )
        ],
    },
    "max_specific_range": [
        {**dict.fromkeys(("wd_quantile", "wd_t", "alt_ft", "sat_k", "mass_kg"), NUM)}
        | _SR
    ],
    "temperature_test": {
        "point": enum(*TEMPERATURE_POINTS),
        "alt_ft": NUM,
        "mass_kg": NUM,
        "rows": [{"dT_isa_k": NUM, "sat_k": NUM} | _SR],
        "shift_mach_max_sr": NUM,
    },
    "constraints": {
        "grid_points": NUM,
        "inside_support": NUM,
        **dict.fromkeys(
            ("inside", "outside", "all"),
            dict.fromkeys(
                (
                    "mach_convexity_violation_pct",
                    "mass_monotone_violation_pct",
                    "energy_monotone_violation_pct",
                ),
                NUM,
            ),
        ),
        "range_boundary": dict.fromkeys(
            ("points", "mach", "violation_pct", "min_mach_times_dlnF_dM"), NUM
        ),
        "drag_rise": {
            **dict.fromkeys(
                (
                    "points",
                    "cl_max",
                    "tolerance",
                    "violation_pct",
                    "min_margin",
                    "table_sha256_match",
                ),
                NUM,
            ),
            "mach": Nums(2, exact=True),
            "aerox_version": VERSION,
        },
    },
    "roughness": {
        "coordinates": [enum(*STATE_NAMES)],
        "sd": Nums(len(STATE_NAMES)),
        **dict.fromkeys(
            (
                "points",
                "inside_support",
                "mean_hessian_frobenius_inside",
                "mean_hessian_frobenius_outside",
                "mean_hessian_frobenius_all",
            ),
            NUM,
        ),
    },
    "pair_test": {k: _PAIR for k in PAIR_SETS},
    "smoothness": {
        **dict.fromkeys(
            _PHASES,
            dict.fromkeys(
                (
                    "pairs",
                    "rms_diff_pred_kgh",
                    "rms_diff_meas_kgh",
                    "ratio_pred_to_meas",
                ),
                NUM,
            ),
        ),
        "cruise_runs": NUM,
        "cruise_sd_ratio_median": NUM,
        "steady_windows": dict.fromkeys(
            ("windows", "sd_ratio_median", "sd_pred_median_kgh", "sd_meas_median_kgh"),
            NUM,
        ),
    },
    "noise_sensitivity": {
        "blocks": NUM,
        "noise_sd": {
            **dict.fromkeys(
                ("mach", "alt_ft", "mass_rel", "energy_rate", "sat_k"), NUM
            ),
            "energy_split": enum(ENERGY_SPLIT),
        },
        **{f"rms_rel_change_pct_{k}": NUM for k in (*NOISE_INPUTS, "joint")},
    },
    "coverage_share": {
        "source": enum(*COVERAGE_SOURCES),
        "evaluated_outside_pct": dict.fromkeys(_PHASES, NUM),
        "evaluated_pct": dict.fromkeys(_PHASES, dict.fromkeys(CODES, NUM)),
        "description": COVERAGE,
    },
    "coverage": {"evaluated": _COVERAGE, "train": _COVERAGE},
    "config": settings_spec(ValidationConfig),
    "constraint_settings": CONSTRAINTS,
    "prep": settings_spec(PrepConfig),
    "surveillance": {
        "variant": number_text(SURVEILLANCE_VARIANT),
        "blocks": NUM,
        "blocks_without_inputs": NUM,
        "recorded_inputs": dict.fromkeys((*_PHASES, "cruise"), _ACC),
        "surveillance_inputs": dict.fromkeys((*_PHASES, "cruise"), _ACC),
    },
}
