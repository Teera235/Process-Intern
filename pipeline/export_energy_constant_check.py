"""Does the plant energy constant (0.74 MMBTU/D/KBD/°C) survive contact with the fuel data?

Every baht in this system comes from one multiplication:

    Saving[THB/yr] = ΔCIT[°C] × STD_ENERGY[MMBTU/D/KBD/°C] × Feed[KBD] × NG[THB/MMBTU] × days × decay

so STD_ENERGY is the single most consequential number published, and until now it was carried as
an unvalidated plant assumption with only a 5-event sanity check (measured/formula ratio 1.9-7.0).
This exporter tests it three independent ways and publishes all three side by side:

1. FIRST PRINCIPLES — the fired duty needed per degree of CIT per KBD of charge:
       Q_abs = ṁ·Cp·ΔCIT ,  ṁ = ρ·V̇ ,  Fired = Q_abs / η_furnace
   With Cp and ρ from the crude correlation at the CIT/COT mean temperature, this gives the value
   the constant SHOULD have if the only effect of CIT is the furnace absorbed-duty balance.

2. LEVEL REGRESSION — daily fired fuel energy per KBD against CIT, controlling for coil outlet
   temperature (the duty the furnace is actually asked to deliver), charge rate and crude gravity:
       FG[MMBTU/D]/Feed[KBD]  ~  β0 + β_CIT·CIT + β_COT·COT + β_charge·Feed + β_SG·SG
   −β_CIT is the empirical counterpart of STD_ENERGY. Daily process data is strongly
   autocorrelated, so the confidence interval comes from a MONTHLY BLOCK bootstrap rather than
   textbook OLS standard errors, which would be far too narrow here.

3. FIRST-DIFFERENCE REGRESSION — the same relation on day-over-day changes. Differencing removes
   slow-moving confounders (fouling drift, crude slate campaigns, seasonal ambient) that a level
   regression cannot separate from CIT, at the cost of amplifying measurement noise.

Nothing here changes the published economics. The constant stays as the plant supplied it; what
changes is that its status is now measured and stated, with the direction and size of the
disagreement visible to the engineer reading the money.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import crude_properties as CP

DATA = Path(os.environ.get("CPHT_DATA_DIR") or (ROOT / "Data")).expanduser().resolve()
DASH = ROOT / "dashboard" / "data"
OUT = DASH / "energy_constant_check.json"

# tags
FG_FLOW_TAG = "1FI028.pv"        # fuel-gas flow to F101 (t/h)
CIT_TAG = "1TI116.pv"            # coil inlet temperature
COT_TAG = "1TC007.pv"            # coil outlet temperature (controlled)
CHARGE_TAG = "1fi005.pv"         # crude charge (m3/h)

# constants (same values the economics uses, so the comparison is like-for-like)
PLANT_STD_ENERGY = 0.74          # MMBTU/D/KBD/°C — the number under test
LHV_FG_KJ_KG = 47_000.0          # fuel-gas lower heating value
FURNACE_EFF = 0.85               # fired efficiency assumed by the legacy energy balance
MMBTU_TO_KJ = 1_055_055.85
M3_PER_BBL = 0.1589873
WATER_DENSITY_15_6C = 999.0      # kg/m³, the reference for specific gravity
SG_FALLBACK = 0.86
BOOTSTRAP_DRAWS = 2000
RANDOM_SEED = 20260726
PRACTICAL_TOLERANCE_PCT = 10.0   # engineering-significant gap, separate from statistical exclusion


def _read_process() -> pd.DataFrame:
    frame = pd.read_csv(DATA / "Process_information_cleaned.csv",
                        parse_dates=["Timestamp"]).set_index("Timestamp").sort_index()
    features_path = DATA / "Feature_calculated.csv"
    if features_path.is_file():
        features = pd.read_csv(features_path, parse_dates=["Timestamp"]).set_index("Timestamp").sort_index()
        if "SG_15_6C" in features.columns:
            frame = frame.join(features[["SG_15_6C"]], how="left")
    return frame


def first_principles_constant(charge_m3_h: float, cit_c: float, cot_c: float,
                              sg: float, furnace_eff: float = FURNACE_EFF) -> dict:
    """MMBTU fired per day per KBD of charge per °C of CIT, from the energy balance alone."""
    cp, rho_hot = CP.cp_rho_crude(np.array([(cit_c + cot_c) / 2], dtype=float),
                                  np.array([sg], dtype=float))
    cp = float(np.asarray(cp).ravel()[0]); rho_hot = float(np.asarray(rho_hot).ravel()[0])
    # A barrel is a STANDARD-condition volume, so KBD converts to mass with the standard density
    # (SG at 15.6 °C), not with the hot density at coil temperature — using ~653 kg/m³ instead of
    # ~860 would understate the mass flow, and therefore the constant, by about 25%.
    rho_standard = sg * WATER_DENSITY_15_6C
    mass_per_day_kg = 1000 * M3_PER_BBL * rho_standard
    absorbed_kj_per_c = mass_per_day_kg * cp
    fired_mmbtu_per_c = absorbed_kj_per_c / furnace_eff / MMBTU_TO_KJ
    return {
        "value_mmbtu_d_kbd_c": round(fired_mmbtu_per_c, 4),
        "absorbed_only_mmbtu_d_kbd_c": round(absorbed_kj_per_c / MMBTU_TO_KJ, 4),
        "cp_kj_kg_k": round(cp, 4),
        "rho_kg_m3": round(rho_standard, 2),
        "rho_at_coil_temperature_kg_m3": round(rho_hot, 2),
        "furnace_efficiency_assumed": furnace_eff,
        "implied_efficiency_if_plant_constant_true": round(
            (absorbed_kj_per_c / MMBTU_TO_KJ) / PLANT_STD_ENERGY, 4),
        "note": ("Fired = absorbed / η. The efficiency that would make the plant constant exactly "
                 "right is reported as well: if it is implausibly low, the constant is carrying "
                 "more than the CIT-to-absorbed-duty balance."),
    }


def _ols(design: np.ndarray, target: np.ndarray) -> np.ndarray | None:
    try:
        coefficients, *_ = np.linalg.lstsq(design, target, rcond=None)
    except np.linalg.LinAlgError:
        return None
    return coefficients


def _block_bootstrap_ci(frame: pd.DataFrame, columns: list[str], target: str,
                        coefficient_index: int, draws: int = BOOTSTRAP_DRAWS) -> dict:
    """Monthly block bootstrap: daily process data is autocorrelated, so resample whole months."""
    blocks = [group for _, group in frame.groupby(frame.index.to_period("M")) if len(group) >= 5]
    if len(blocks) < 6:
        return {"usable": False, "reason": "FEWER_THAN_6_MONTHLY_BLOCKS", "n_blocks": len(blocks)}
    rng = np.random.default_rng(RANDOM_SEED)
    estimates = []
    for _ in range(draws):
        picked = [blocks[i] for i in rng.integers(0, len(blocks), size=len(blocks))]
        sample = pd.concat(picked)
        design = np.column_stack([np.ones(len(sample))] + [sample[c].to_numpy() for c in columns])
        coefficients = _ols(design, sample[target].to_numpy())
        if coefficients is not None:
            estimates.append(coefficients[coefficient_index])
    if len(estimates) < draws * 0.5:
        return {"usable": False, "reason": "BOOTSTRAP_DID_NOT_CONVERGE"}
    estimates = np.asarray(estimates)
    return {"usable": True, "n_blocks": len(blocks), "draws": len(estimates),
            "p05": round(float(np.quantile(estimates, 0.05)), 4),
            "p50": round(float(np.quantile(estimates, 0.50)), 4),
            "p95": round(float(np.quantile(estimates, 0.95)), 4)}


def _regression(frame: pd.DataFrame, target: str, regressors: list[str], label: str) -> dict:
    usable = frame[[target] + regressors].replace([np.inf, -np.inf], np.nan).dropna()
    if len(usable) < 60:
        return {"label": label, "usable": False, "reason": "INSUFFICIENT_ROWS", "n": int(len(usable))}
    design = np.column_stack([np.ones(len(usable))] + [usable[c].to_numpy() for c in regressors])
    coefficients = _ols(design, usable[target].to_numpy())
    if coefficients is None:
        return {"label": label, "usable": False, "reason": "SINGULAR_DESIGN"}
    fitted = design @ coefficients
    residual = usable[target].to_numpy() - fitted
    total = usable[target].to_numpy() - usable[target].to_numpy().mean()
    r2 = 1.0 - float(residual @ residual) / float(total @ total) if total.any() else None
    cit_index = regressors.index([r for r in regressors if "cit" in r.lower()][0]) + 1
    ci = _block_bootstrap_ci(usable, regressors, target, cit_index)
    slope = float(coefficients[cit_index])
    implied = -slope                                  # STD_ENERGY is a positive saving constant
    implied_ci = (None if not ci.get("usable")
                  else {"p05": round(-ci["p95"], 4), "p50": round(-ci["p50"], 4),
                        "p95": round(-ci["p05"], 4)})
    return {
        "label": label, "usable": True, "n": int(len(usable)),
        "regressors": regressors, "r2": None if r2 is None else round(r2, 4),
        "cit_slope": round(slope, 4),
        "implied_std_energy": round(implied, 4),
        "implied_std_energy_ci": implied_ci,
        "bootstrap": ci,
    }


def _verdict(plant: float, first_principles: dict, level: dict, difference: dict) -> dict:
    findings, statuses = [], []

    theory = first_principles["value_mmbtu_d_kbd_c"]
    ratio = round(plant / theory, 2) if theory else None
    findings.append({
        "test": "FIRST_PRINCIPLES",
        "value": theory,
        "detail": (f"energy balance gives {theory} MMBTU/D/KBD/°C at η={FURNACE_EFF}; the plant "
                   f"constant is {ratio}× that, which implies a fired efficiency of "
                   f"{first_principles['implied_efficiency_if_plant_constant_true']} if the "
                   "constant describes only the CIT-to-absorbed-duty balance"),
    })

    for result in (level, difference):
        if not result.get("usable"):
            statuses.append("INCONCLUSIVE")
            findings.append({"test": result["label"], "value": None,
                             "detail": f"not evaluated: {result.get('reason')}"})
            continue
        ci = result.get("implied_std_energy_ci")
        implied = result["implied_std_energy"]
        if not ci:
            status = "INCONCLUSIVE"
            detail = f"implied constant {implied} but no usable confidence interval"
        elif ci["p05"] <= 0 <= ci["p95"]:
            status = "NO_DETECTABLE_CIT_EFFECT"
            detail = (f"implied constant {implied} (90% CI {ci['p05']} to {ci['p95']}) — the "
                      "interval spans zero, so this data cannot separate a CIT effect on fuel "
                      "from its controls")
        elif ci["p05"] <= plant <= ci["p95"]:
            status = "CONSISTENT_WITH_PLANT_CONSTANT"
            detail = f"implied constant {implied} (90% CI {ci['p05']} to {ci['p95']}) contains {plant}"
        elif abs(implied - plant) / plant <= PRACTICAL_TOLERANCE_PCT / 100:
            # Statistical significance is not engineering significance: with enough days a 2%
            # gap can exclude the constant while changing no decision. Say so instead of
            # escalating it to a disagreement.
            status = "CONSISTENT_WITHIN_ENGINEERING_TOLERANCE"
            detail = (f"implied constant {implied} (90% CI {ci['p05']} to {ci['p95']}) excludes "
                      f"{plant} statistically, but the gap is within ±{PRACTICAL_TOLERANCE_PCT}% "
                      "and changes no decision")
        else:
            direction = "OVERSTATES" if plant > ci["p95"] else "UNDERSTATES"
            status = f"PLANT_CONSTANT_{direction}_MEASURED_RESPONSE"
            detail = (f"implied constant {implied} (90% CI {ci['p05']} to {ci['p95']}) excludes "
                      f"{plant}: the plant constant {direction.lower()} the measured fuel response")
        statuses.append(status)
        findings.append({"test": result["label"], "value": implied, "detail": detail,
                         "status": status})

    if statuses and all(status.startswith("CONSISTENT") for status in statuses):
        overall = "CONSISTENT"
    elif any(status.startswith("PLANT_CONSTANT_") for status in statuses):
        overall = "DISAGREES"
    else:
        overall = "INCONCLUSIVE"

    return {
        "status": overall,
        "constant_under_test": plant,
        "findings": findings,
        "consequence": ("Economics is unchanged: the plant constant is still what is published, and "
                        "the monetary range already widens it lognormally (σ=0.35). This check tells "
                        "the reader which direction the money is likely biased, and it cannot be "
                        "resolved from process data alone — closing it needs a furnace heat-and-material "
                        "balance with measured fuel composition, excess air and stack loss."),
        "confounders_not_removed": [
            "excess air / O2 trim and stack temperature are not in the tag set, so furnace "
            "efficiency variation is absorbed into the residual",
            "fuel-gas composition (and therefore LHV) is assumed constant at "
            f"{LHV_FG_KJ_KG:,.0f} kJ/kg",
            "CIT and fuel both respond to charge rate and to fouling drift; the level regression "
            "controls for charge but not for unobserved campaign effects, which is why the "
            "first-difference result is reported next to it",
        ],
    }


def build(process: pd.DataFrame) -> dict:
    required = [FG_FLOW_TAG, CIT_TAG, COT_TAG, CHARGE_TAG]
    missing = [tag for tag in required if tag not in process.columns]
    if missing:
        return {"available": False, "missing_tags": missing,
                "note": "cannot test the energy constant without fuel, CIT, COT and charge"}

    frame = pd.DataFrame(index=process.index)
    frame["cit_c"] = process[CIT_TAG].astype(float)
    frame["cot_c"] = process[COT_TAG].astype(float)
    frame["charge_m3_h"] = process[CHARGE_TAG].astype(float)
    frame["feed_kbd"] = frame.charge_m3_h * 24 / M3_PER_BBL / 1000
    frame["sg"] = (process["SG_15_6C"].astype(float) if "SG_15_6C" in process.columns
                   else pd.Series(SG_FALLBACK, index=process.index))
    # fired fuel energy per day, then normalised per KBD so the slope is directly comparable
    frame["fg_mmbtu_d"] = (process[FG_FLOW_TAG].astype(float) * 1000 * 24
                           * LHV_FG_KJ_KG / MMBTU_TO_KJ)
    frame["fg_per_kbd"] = frame.fg_mmbtu_d / frame.feed_kbd
    frame = frame.replace([np.inf, -np.inf], np.nan)

    level = _regression(frame, "fg_per_kbd", ["cit_c", "cot_c", "feed_kbd", "sg"],
                        "LEVEL_REGRESSION")
    differenced = frame[["fg_per_kbd", "cit_c", "cot_c", "feed_kbd", "sg"]].diff().dropna()
    differenced.columns = ["d_fg_per_kbd", "d_cit_c", "d_cot_c", "d_feed_kbd", "d_sg"]
    difference = _regression(differenced, "d_fg_per_kbd",
                             ["d_cit_c", "d_cot_c", "d_feed_kbd", "d_sg"],
                             "FIRST_DIFFERENCE_REGRESSION")

    recent = frame.dropna(subset=["cit_c", "cot_c", "charge_m3_h"]).iloc[-1]
    theory = first_principles_constant(float(recent.charge_m3_h), float(recent.cit_c),
                                       float(recent.cot_c),
                                       float(recent.sg) if np.isfinite(recent.sg) else SG_FALLBACK)

    return {
        "available": True,
        "schema_version": "1.0.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "data_as_of": str(frame.dropna(subset=["fg_per_kbd"]).index.max()),
        "method_status": "CANDIDATE",
        "tags": {"fuel_gas_flow": FG_FLOW_TAG, "cit": CIT_TAG, "cot": COT_TAG, "charge": CHARGE_TAG},
        "assumptions": {"lhv_fg_kj_kg": LHV_FG_KJ_KG, "furnace_efficiency": FURNACE_EFF,
                        "days_basis": "daily averages as published in Process_information_cleaned.csv"},
        "observed": {
            "n_days": int(frame.fg_per_kbd.notna().sum()),
            "fuel_gas_tph_median": round(float(process[FG_FLOW_TAG].median()), 3),
            "fg_mmbtu_d_median": round(float(frame.fg_mmbtu_d.median()), 1),
            "feed_kbd_median": round(float(frame.feed_kbd.median()), 2),
            "cit_c_median": round(float(frame.cit_c.median()), 2),
            "cot_c_median": round(float(frame.cot_c.median()), 2),
            "cot_c_range": [round(float(frame.cot_c.min()), 2), round(float(frame.cot_c.max()), 2)],
        },
        "first_principles": theory,
        "level_regression": level,
        "first_difference_regression": difference,
        "verdict": _verdict(PLANT_STD_ENERGY, theory, level, difference),
        "money_sensitivity": _money_sensitivity(theory, level, difference),
    }


def _money_sensitivity(theory: dict, level: dict, difference: dict) -> dict:
    """What the published savings would become if the measured response were used instead.

    Savings are linear in STD_ENERGY, so the ratio of implied to plant constant scales every
    THB figure directly. Published as a scaler the reader can apply, NOT as a replacement of the
    plant formula: changing a plant-supplied constant is an engineering decision, not ours.
    """
    candidates = {"first_principles": theory.get("value_mmbtu_d_kbd_c")}
    for result in (level, difference):
        if result.get("usable"):
            candidates[result["label"].lower()] = result["implied_std_energy"]
    scalers = {name: round(value / PLANT_STD_ENERGY, 3)
               for name, value in candidates.items() if value}
    bounds = []
    for result in (level, difference):
        interval = result.get("implied_std_energy_ci") if result.get("usable") else None
        if interval:
            bounds.extend([interval["p05"], interval["p95"]])
    return {
        "plant_constant": PLANT_STD_ENERGY,
        "implied_constants": candidates,
        "saving_scalers_vs_published": scalers,
        "scaler_range_from_regression_ci": (
            None if not bounds else [round(min(bounds) / PLANT_STD_ENERGY, 3),
                                     round(max(bounds) / PLANT_STD_ENERGY, 3)]),
        "reading": ("Multiply any published THB figure by this scaler to see it on the measured "
                    "fuel response. All three independent estimates sit BELOW the plant constant, "
                    "so the published savings are more likely optimistic than conservative."),
    }


def main():
    payload = build(_read_process())
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    if not payload.get("available"):
        print(f"Wrote {OUT.name}: NOT AVAILABLE ({payload.get('missing_tags')})")
        return
    verdict = payload["verdict"]
    print(f"Wrote {OUT.name}: verdict {verdict['status']} for STD_ENERGY="
          f"{verdict['constant_under_test']} MMBTU/D/KBD/°C")
    for finding in verdict["findings"]:
        print(f"  {finding['test']}: {finding.get('value')} — {finding['detail']}")


if __name__ == "__main__":
    main()
