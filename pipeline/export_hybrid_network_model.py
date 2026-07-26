"""Fit, validate and export the 16-HX hybrid dual-track network model."""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.network.datasheet import read_datasheet_diagnostics
from src.network.hybrid import (
    ALL_HX, DEGENERATE_CLEAN_DT_C, MAX_JOINT_SET_SIZE, RECONSTRUCTION_LAG_DAYS,
    TERMINAL_ALTERNATES, condition_history, counterfactuals, fit_empirical_models, joint_sets,
    reconstruct_past_only, simulate_cpht2,
)

DATA = Path(os.environ.get("CPHT_DATA_DIR", r"C:\Desktop\Bangchak Internship 2026\Data"))
DASH = ROOT / "dashboard" / "data"
FIG = ROOT / "figures" / "hybrid_network"


def _read(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / name, parse_dates=["Timestamp"]).set_index("Timestamp").sort_index()


PROPAGATION_MAE_LIMIT_C = 2.0      # candidate engineering tolerance, not plant-approved
MIX_CORRECTION_MEDIAN_LIMIT_C = 2.0
MIX_CORRECTION_MAX_LIMIT_C = 5.0


def _validate_network(process, features, states, models, max_rows=365):
    """Validate the propagation itself, not an anchored identity.

    The operating simulation anchors the mixed temperature to the measured 1TI115
    (``mix_balance_correction_c``), so "simulated CIT vs measured CIT" collapses to
    measured == measured and used to report MAE = 0.0000 / bias = 0.0000 while
    passing the gate -- a tautology that gave false comfort in the evidence table.
    The gate now uses the UNANCHORED reconstruction (``apply_mix_bias=False``):
    CPHT-2 inlet plus the propagated per-HX rises must reproduce the measured CIT
    on its own. The anchored series is retained for display only, and the size of
    the reconciliation correction is itself a gate (design section 3.5: a large or
    drifting correction is an INVESTIGATE condition).
    """
    idx = process.index.intersection(features.index).intersection(states.index)
    idx = idx[process.loc[idx, "1TI116.pv"].notna()][-max_rows:]
    history = condition_history(process, models)
    rows = []
    for ts in idx:
        anchored = simulate_cpht2(process.loc[ts], features.loc[ts], states.loc[ts], models)
        free = simulate_cpht2(process.loc[ts], features.loc[ts], states.loc[ts], models,
                              apply_mix_bias=False)
        if anchored.get("cit") is None or free.get("cit") is None:
            continue
        past_only = reconstruct_past_only(process.loc[ts], states.loc[ts], models, history, ts)
        measured_mixed = process.at[ts, "1TI115.pv"] if "1TI115.pv" in process.columns else np.nan
        rows.append({"timestamp": ts,
                     "measured": float(process.at[ts, "1TI116.pv"]),
                     "simulated": anchored["cit"],
                     "simulated_unanchored": free["cit"],
                     "reconstructed_past_only": past_only.get("cit"),
                     "calculated_mixed_c": free.get("calculated_mixed_c"),
                     "measured_mixed_c": (float(measured_mixed)
                                          if measured_mixed is not None and np.isfinite(measured_mixed) else None),
                     "mix_correction_c": anchored.get("mix_balance_correction_c"),
                     "degraded_steps": len(free.get("degraded_steps") or []),
                     "measurement_fed_step_share": free.get("measurement_fed_step_share")})
    columns = ["measured", "simulated", "simulated_unanchored", "reconstructed_past_only",
               "calculated_mixed_c", "measured_mixed_c", "mix_correction_c", "degraded_steps",
               "measurement_fed_step_share"]
    frame = pd.DataFrame(rows).set_index("timestamp") if rows else pd.DataFrame(columns=columns)
    if frame.empty:
        return frame, {"passed": False, "reason": "NO_VALIDATION_ROWS"}

    anchored_mae = float(np.mean(np.abs(frame.measured - frame.simulated)))
    propagation_error = frame.measured - frame.simulated_unanchored
    propagation_mae = float(np.mean(np.abs(propagation_error)))
    propagation_bias = float(np.mean(-propagation_error))     # simulated - measured
    persistence = frame.measured.shift(1)
    persistence_mae = float(np.mean(np.abs(frame.measured.iloc[1:] - persistence.iloc[1:])))
    correction = frame.mix_correction_c.dropna().abs()
    correction_median = float(correction.median()) if len(correction) else float("nan")
    correction_max = float(correction.max()) if len(correction) else float("nan")
    correction_bounded = bool(
        len(correction)
        and correction_median <= MIX_CORRECTION_MEDIAN_LIMIT_C
        and correction_max <= MIX_CORRECTION_MAX_LIMIT_C
    )
    # Rows where a per-HX ΔT had to fall back to the measurement (degenerate or missing clean
    # model) are reported separately: a large correction there is a model/data defect at one
    # exchanger, not evidence about the mixing itself.
    clean_rows = frame[frame.degraded_steps == 0]
    clean_correction = clean_rows.mix_correction_c.dropna().abs()
    beats_persistence = propagation_mae <= persistence_mae
    honest = _honest_reconstruction_metrics(frame)
    passed = bool(len(frame) >= 90
                  and propagation_mae <= PROPAGATION_MAE_LIMIT_C
                  and beats_persistence
                  and correction_bounded
                  and bool(honest.get("beats_persistence")))
    return frame, {
        "n": len(frame),
        "degraded_rows": int((frame.degraded_steps > 0).sum()),
        "measurement_fed_step_share_median": (
            None if frame.measurement_fed_step_share.dropna().empty
            else round(float(frame.measurement_fed_step_share.dropna().median()), 4)),
        "past_only_reconstruction": honest,
        "mix_correction_abs_median_excluding_degraded_c": (
            None if clean_correction.empty else round(float(clean_correction.median()), 4)),
        "mix_correction_abs_max_excluding_degraded_c": (
            None if clean_correction.empty else round(float(clean_correction.max()), 4)),
        "mae_c": round(propagation_mae, 4),
        "bias_c": round(propagation_bias, 4),
        "persistence_mae_c": round(persistence_mae, 4),
        "beats_persistence": beats_persistence,
        "anchored_mae_c": round(anchored_mae, 4),
        # simulate_cpht2 rounds its outputs to 4 decimals, so the anchored identity shows
        # up as an O(1e-5) residual rather than an exact zero.
        "anchored_is_identity": bool(anchored_mae < 1e-3),
        "mix_correction_abs_median_c": None if np.isnan(correction_median) else round(correction_median, 4),
        "mix_correction_abs_max_c": None if np.isnan(correction_max) else round(correction_max, 4),
        "mix_correction_bounded": correction_bounded,
        "passed": passed,
        "criteria": (f"UNANCHORED topology/energy-path reconstruction: n>=90, MAE<="
                     f"{PROPAGATION_MAE_LIMIT_C}C, MAE<=persistence MAE, |mix correction| "
                     f"median<={MIX_CORRECTION_MEDIAN_LIMIT_C}C / max<={MIX_CORRECTION_MAX_LIMIT_C}C, "
                     "AND the PAST-ONLY reconstruction must beat persistence (candidate "
                     "tolerances, not plant-approved). The anchored series is display-only: it "
                     "is identical to the measurement by construction, and the unanchored series "
                     "is still scaled by today's observed ΔT at every step, so only the "
                     "past-only reconstruction carries information about predictive skill."),
    }


def _honest_reconstruction_metrics(frame):
    """Error of the reconstruction that may only use information from before the timestamp."""
    usable = frame.dropna(subset=["reconstructed_past_only"])
    if len(usable) < 30:
        return {"n": int(len(usable)), "usable": False,
                "reason": "INSUFFICIENT_ROWS_WITH_PAST_INFORMATION"}
    error = usable.measured - usable.reconstructed_past_only
    persistence = float(np.mean(np.abs(usable.measured.iloc[1:].to_numpy()
                                       - usable.measured.shift(1).iloc[1:].to_numpy())))
    mae = float(np.mean(np.abs(error)))
    return {
        "n": int(len(usable)), "usable": True,
        "lag_days": RECONSTRUCTION_LAG_DAYS,
        "mae_c": round(mae, 4),
        "bias_c": round(float(np.mean(-error)), 4),
        "p95_abs_error_c": round(float(np.quantile(np.abs(error), 0.95)), 4),
        "max_abs_error_c": round(float(np.max(np.abs(error))), 4),
        "persistence_mae_c": round(persistence, 4),
        "beats_persistence": bool(mae <= persistence),
        "note": ("Condition factors and ΔT fallbacks come from the previous "
                 f"{RECONSTRUCTION_LAG_DAYS} days only. This is the uncertainty floor that "
                 "per-HX ΔCIT counterfactuals inherit, because the anchored and unanchored "
                 "series are both fed by the measurement they are compared against."),
    }


SIMULTANEOUS_WINDOW_DAYS = 3       # cleans this close together cannot be attributed separately
CONTEXT_WINDOW_DAYS = 7            # before/after averaging window for throughput and crude
THROUGHPUT_SHIFT_LIMIT_PCT = 5.0
SG_SHIFT_LIMIT = 0.005
CHARGE_TAG = "1fi005.pv"


def _event_context(process, features, event_date):
    """Mean charge rate and crude SG in the weeks before and after an event."""
    date = pd.Timestamp(event_date)
    before = slice(date - pd.Timedelta(days=CONTEXT_WINDOW_DAYS), date - pd.Timedelta(days=1))
    after = slice(date + pd.Timedelta(days=1), date + pd.Timedelta(days=CONTEXT_WINDOW_DAYS))

    def mean_of(frame, column, window):
        if column not in frame.columns:
            return None
        values = frame.loc[window, column].astype(float).dropna()
        return float(values.mean()) if len(values) else None

    charge_before = mean_of(process, CHARGE_TAG, before)
    charge_after = mean_of(process, CHARGE_TAG, after)
    sg_before = mean_of(features, "SG_15_6C", before)
    sg_after = mean_of(features, "SG_15_6C", after)
    throughput_shift = (None if not charge_before or charge_after is None
                        else round((charge_after - charge_before) / charge_before * 100, 2))
    sg_shift = (None if sg_before is None or sg_after is None
                else round(sg_after - sg_before, 5))
    return {"charge_before_m3_h": None if charge_before is None else round(charge_before, 1),
            "charge_after_m3_h": None if charge_after is None else round(charge_after, 1),
            "throughput_shift_pct": throughput_shift,
            "sg_before": None if sg_before is None else round(sg_before, 4),
            "sg_after": None if sg_after is None else round(sg_after, 4),
            "sg_shift": sg_shift}


def _event_confounders(hx, event_date, measured, context, same_day_hx, event_meta):
    """Why a measured ΔCIT across this clean cannot be attributed to this exchanger."""
    confounders = []
    others = sorted(set(same_day_hx) - {hx})
    if others:
        confounders.append({
            "code": "SIMULTANEOUS_MULTI_HX",
            "detail": (f"{len(others) + 1} exchangers cleaned within "
                       f"±{SIMULTANEOUS_WINDOW_DAYS} d ({', '.join(others[:6])}"
                       f"{'…' if len(others) > 6 else ''}) — the CIT step belongs to the set, "
                       "not to one exchanger"),
        })
    shift = context.get("throughput_shift_pct")
    if shift is not None and abs(shift) > THROUGHPUT_SHIFT_LIMIT_PCT:
        confounders.append({"code": "THROUGHPUT_SHIFT",
                            "detail": f"charge changed {shift:+.1f}% across the event"})
    sg_shift = context.get("sg_shift")
    if sg_shift is not None and abs(sg_shift) > SG_SHIFT_LIMIT:
        confounders.append({"code": "CRUDE_SHIFT",
                            "detail": f"crude SG changed {sg_shift:+.4f} across the event"})
    confidence = (event_meta or {}).get("confidence")
    status = (event_meta or {}).get("event_status")
    if confidence in {"Uncertain"} or status == "UNEXPLAINED_RECOVERY":
        confounders.append({"code": "LOW_EVENT_CONFIDENCE",
                            "detail": f"event confidence={confidence}, status={status}"})
    if measured is not None and measured <= 0:
        confounders.append({"code": "MEASURED_NON_POSITIVE",
                            "detail": (f"measured ΔCIT {measured:+.2f} °C — cleaning did not raise CIT, "
                                       "so a positive prediction cannot be validated against it")})
    return confounders


def _validate_events(process, features, states, models):
    """Compare predicted vs measured ΔCIT, but only where the measurement is attributable.

    The previous version pooled every event, including the 2024-06-14 turnaround when 16
    exchangers were cleaned on the same day. Comparing a single-HX counterfactual against the
    CIT step of the whole train is not a model error, it is the wrong comparison — and it is what
    produced the 3.27 °C MAE. Events are now classified, the gate is decided on the attributable
    subset only, and the confounded subset is published with its own metrics so nothing is hidden.
    """
    source = DATA / "Cleaning_Impact_Summary.csv"
    if not source.exists():
        return [], {"passed": False, "reason": "NO_CLEANING_IMPACT_SUMMARY"}
    events = pd.read_csv(source, parse_dates=["event_date"])
    dates = pd.to_datetime(events["event_date"])

    meta_by_key = {}
    meta_path = DATA / "Cleaning_Events.csv"
    if meta_path.exists():
        meta = pd.read_csv(meta_path, parse_dates=["date"])
        for record in meta.to_dict("records"):
            meta_by_key[(str(record["HX"]), pd.Timestamp(record["date"]).date())] = record

    rows = []
    for event in events.itertuples(index=False):
        hx = str(event.HX)
        measured = getattr(event, "dCIT", np.nan)
        if hx not in models or not np.isfinite(measured):
            continue
        event_date = pd.Timestamp(event.event_date)
        candidates = process.index[process.index < event_date]
        if candidates.empty:
            continue
        ts = candidates[-1]
        singles, _ = counterfactuals(process.loc[ts], features.loc[ts], states.loc[ts], models)
        predicted = next((r["cit_recovery_c"] for r in singles if r["HX"] == hx), None)
        if predicted is None:
            continue
        window = (dates - event_date).abs() <= pd.Timedelta(days=SIMULTANEOUS_WINDOW_DAYS)
        same_day_hx = events.loc[window, "HX"].astype(str).tolist()
        context = _event_context(process, features, event_date)
        confounders = _event_confounders(hx, event_date, float(measured), context,
                                         same_day_hx, meta_by_key.get((hx, event_date.date())))
        rows.append({
            "HX": hx, "event_date": str(event_date.date()),
            "predicted_cit_recovery_c": predicted,
            "measured_cit_recovery_c": round(float(measured), 4),
            "error_c": round(predicted - float(measured), 4),
            "attributable": not confounders,
            "confounders": [item["code"] for item in confounders],
            "confounder_detail": confounders,
            "context": context,
        })
    if not rows:
        return [], {"passed": False, "reason": "NO_ELIGIBLE_CONFIRMED_EVENTS"}

    def summarise(subset):
        if not subset:
            return {"n": 0}
        errors = np.asarray([item["error_c"] for item in subset])
        return {"n": len(subset), "mae_c": round(float(np.mean(np.abs(errors))), 4),
                "bias_c": round(float(np.mean(errors)), 4),
                "max_abs_error_c": round(float(np.max(np.abs(errors))), 4)}

    attributable = [item for item in rows if item["attributable"]]
    confounded = [item for item in rows if not item["attributable"]]
    counts, sole_blocker = {}, {}
    for item in confounded:
        for code in item["confounders"]:
            counts[code] = counts.get(code, 0) + 1
        # Events blocked by exactly ONE condition say which data fix would unlock the most
        # evidence -- e.g. confirming uncertain records with operations, versus waiting for
        # isolated cleans that simply have not happened yet.
        if len(item["confounders"]) == 1:
            code = item["confounders"][0]
            sole_blocker[code] = sole_blocker.get(code, 0) + 1
    attributable_metrics = summarise(attributable)
    passed = bool(attributable_metrics["n"] >= 5
                  and attributable_metrics.get("mae_c", float("inf")) <= 2.5)
    metrics = {
        # headline numbers describe the ATTRIBUTABLE subset; the pooled figures stay visible
        "n": attributable_metrics["n"],
        "mae_c": attributable_metrics.get("mae_c"),
        "bias_c": attributable_metrics.get("bias_c"),
        "passed": passed,
        "attributable": attributable_metrics,
        "confounded": summarise(confounded),
        "pooled_all_events": summarise(rows),
        "confounder_counts": counts,
        "sole_blocker_counts": sole_blocker,
        "data_requirement_to_pass": {
            "attributable_events_required": 5,
            "attributable_events_available": attributable_metrics["n"],
            "shortfall": max(0, 5 - attributable_metrics["n"]),
            "note": ("The gate is limited by plant history, not by tuning: isolated single-HX "
                     "cleans with stable throughput and crude are rare. sole_blocker_counts shows "
                     "which single data fix would release the most events for validation."),
        },
        "classification_rules": {
            "simultaneous_window_days": SIMULTANEOUS_WINDOW_DAYS,
            "context_window_days": CONTEXT_WINDOW_DAYS,
            "throughput_shift_limit_pct": THROUGHPUT_SHIFT_LIMIT_PCT,
            "sg_shift_limit": SG_SHIFT_LIMIT,
        },
        "criteria": ("n>=5 ATTRIBUTABLE events (single-HX clean, throughput and crude stable, "
                     "event confidence not Uncertain, measured ΔCIT>0) and MAE<=2.5C. Confounded "
                     "events are reported separately and never used to accept the model."),
        "reason": (None if attributable_metrics["n"] >= 5
                   else "INSUFFICIENT_ATTRIBUTABLE_EVENTS"),
    }
    return rows, metrics


def _joint_cumulative(row, feature_row, state_row, models, singles, max_set=None):
    """Joint ΔCIT of the top-k HX sets, simulated together (never summed).

    For a series network, cleaning HX *i* changes the inlet every downstream exchanger sees,
    so summing single-HX recoveries double-counts the same heat. This runs the full topology
    with the whole set restored at once for k = 1..N (ordered by marginal recovery) and
    reports the additive sum alongside, so the double-count is quantified rather than
    assumed away.
    """
    base = simulate_cpht2(row, feature_row, state_row, models, apply_mix_bias=False)
    base_cit = base.get("cit")
    ranked = [s for s in sorted(singles, key=lambda s: -(s["cit_recovery_c"] or 0))
              if s.get("cit_recovery_c")]
    if base_cit is None or not ranked:
        return []
    terminals = [s["HX"] for s in ranked if s["HX"] in TERMINAL_ALTERNATES]
    # only ONE terminal shell can be active, so a joint set may contain at most one
    keep, seen_terminal = [], False
    for s in ranked:
        if s["HX"] in TERMINAL_ALTERNATES:
            if seen_terminal:
                continue
            seen_terminal = True
        keep.append(s)
    if max_set:
        keep = keep[:max_set]
    rows, chosen = [], []
    for step in keep:
        chosen.append(step["HX"])
        override = next((hx for hx in chosen if hx in TERMINAL_ALTERNATES), None)
        joint = simulate_cpht2(row, feature_row, state_row, models, set(chosen),
                               terminal_override=override, apply_mix_bias=False)
        joint_cit = joint.get("cit")
        if joint_cit is None:
            continue
        additive = float(sum(s["cit_recovery_c"] for s in keep[:len(chosen)]))
        joint_gain = float(joint_cit - base_cit)
        rows.append({
            "k": len(chosen), "hx_set": list(chosen),
            "joint_cit_recovery_c": round(max(0.0, joint_gain), 4),
            "additive_sum_c": round(additive, 4),
            "interaction_c": round(joint_gain - additive, 4),
            "additive_overstatement_pct": (round((additive - joint_gain) / additive * 100, 1)
                                           if additive > 0 else None),
        })
    # Monotonicity check: restoring MORE exchangers cannot physically lower CIT. A decrease
    # means the empirical condition factors are being re-evaluated at inlets outside their
    # training domain, so the joint curve is flagged rather than presented as physics.
    for previous, current in zip(rows, rows[1:]):
        current["monotonic_vs_previous"] = bool(
            current["joint_cit_recovery_c"] + 1e-6 >= previous["joint_cit_recovery_c"])
    if rows:
        rows[0]["monotonic_vs_previous"] = True
    return rows


def _clean_dt_reference(row, models):
    """Clean-ΔT vs observed ΔT at the latest measured inlet, for EVERY modelled exchanger.

    The branch propagation only visits CPHT-2 branch members plus the active terminal shell, so
    consumers had no clean reference for the CPHT-1 exchangers (E101x, E102) or the standby
    terminal even when an accepted model exists — which is why their duty shortfall ΔQ rendered
    as "—" rather than as a number. Evaluating each model at its own MEASURED inlet keeps one
    source of truth (this artifact) and does not depend on where the exchanger sits.
    """
    reference = {}
    for hx, model in models.items():
        cold_in = row.get(model.cold_in_tag) if model.cold_in_tag else None
        cold_out = row.get(model.cold_out_tag) if model.cold_out_tag else None
        observed = (round(float(cold_out) - float(cold_in), 4)
                    if cold_in is not None and cold_out is not None
                    and np.isfinite(cold_in) and np.isfinite(cold_out) else None)
        clean = (model.predict_dt(row, float(cold_in))
                 if model.model is not None and cold_in is not None and np.isfinite(cold_in) else None)
        usable = clean is not None and clean > DEGENERATE_CLEAN_DT_C
        reference[hx] = {
            "dt_clean_c": None if clean is None else round(clean, 4),
            "observed_dt_c": observed,
            "condition_factor": (round(float(np.clip(observed / clean, 0, 1.25)), 4)
                                 if usable and observed is not None else None),
            "model_status": model.status,
            "usable_for_duty_gap": bool(usable and observed is not None),
            "basis": ("MODEL_AT_MEASURED_INLET" if usable
                      else ("CLEAN_DT_DEGENERATE" if clean is not None else "NO_MODEL")),
        }
    return reference


def _plots(validation, model_rows, singles, datasheet, latest_network):
    FIG.mkdir(parents=True, exist_ok=True); paths = []
    fig, ax = plt.subplots(figsize=(11, 5)); ax.plot(validation.index, validation.measured, label="Measured CIT", lw=1.5)
    if "simulated_unanchored" in validation:
        ax.plot(validation.index, validation.simulated_unanchored, label="Unanchored reconstruction (gate)", lw=1.2)
    ax.plot(validation.index, validation.simulated, label="Anchored simulation (identity, display only)", lw=1.0, ls=":")
    ax.set(title="Measured vs hybrid-network CIT", ylabel="°C"); ax.legend(); ax.grid(alpha=.25)
    p=FIG/"actual_vs_simulated_cit.png"; fig.tight_layout(); fig.savefig(p,dpi=160); plt.close(fig); paths.append(str(p.relative_to(ROOT)))

    fig, ax = plt.subplots(figsize=(10, 6)); ordered=sorted(model_rows,key=lambda r:(r["mae_c"] is None,r["mae_c"] or 999)); ax.barh([r["HX"] for r in ordered],[r["mae_c"] or 0 for r in ordered],color=["#2a9d8f" if r["accepted"] else "#e9c46a" for r in ordered]); ax.set(title="Empirical clean ΔT model validation",xlabel="Chronological MAE (°C)")
    p=FIG/"hx_model_mae.png"; fig.tight_layout(); fig.savefig(p,dpi=160); plt.close(fig); paths.append(str(p.relative_to(ROOT)))

    ranked=sorted([r for r in singles if r["cit_recovery_c"] is not None],key=lambda r:r["cit_recovery_c"],reverse=True); fig,ax=plt.subplots(figsize=(10,5)); ax.bar([r["HX"] for r in ranked],[r["cit_recovery_c"] for r in ranked],color="#457b9d"); ax.tick_params(axis="x",rotation=55); ax.set(title="Hybrid clean-one-HX counterfactual",ylabel="CIT recovery (°C)")
    p=FIG/"counterfactual_cit_recovery.png"; fig.tight_layout(); fig.savefig(p,dpi=160); plt.close(fig); paths.append(str(p.relative_to(ROOT)))

    fig,ax=plt.subplots(figsize=(10,5)); hx=ALL_HX; empirical=[1 if next(r for r in model_rows if r["HX"]==h)["status"] not in {"INSUFFICIENT","INFERRED_ONLY","INSUFFICIENT_CLEAN_ROWS"} else 0 for h in hx]; design=[1 if datasheet.get(h,{}).get("coverage")=="AVAILABLE" else 0 for h in hx]; x=np.arange(len(hx)); ax.bar(x-.2,empirical,.4,label="Empirical"); ax.bar(x+.2,design,.4,label="Usable datasheet"); ax.set_xticks(x,hx,rotation=55); ax.set_yticks([0,1],["No","Yes"]); ax.set(title="Model/data coverage by HX"); ax.legend()
    p=FIG/"model_coverage.png"; fig.tight_layout(); fig.savefig(p,dpi=160); plt.close(fig); paths.append(str(p.relative_to(ROOT)))

    fig,ax=plt.subplots(figsize=(10,5)); duty=[datasheet.get(h,{}).get("diagnostic_clean_duty_kw") for h in hx]; keep=[(h,v) for h,v in zip(hx,duty) if v is not None]; ax.bar([h for h,_ in keep],[v/1000 for _,v in keep],color="#8d99ae"); ax.set(title="Datasheet clean-duty diagnostic (partial coverage)",ylabel="MW design reference"); ax.tick_params(axis="x",rotation=50)
    p=FIG/"datasheet_clean_duty.png"; fig.tight_layout(); fig.savefig(p,dpi=160); plt.close(fig); paths.append(str(p.relative_to(ROOT)))

    fig,ax=plt.subplots(figsize=(11,6)); branch_names=[]; outlets=[]
    for name,b in latest_network.get("branches",{}).items(): branch_names.append(name); outlets.append(b["outlet_c"])
    ax.bar(branch_names,outlets,color="#52b788"); ax.axhline(latest_network.get("mixed_c",0),ls="--",color="#e76f51",label="Mixed temperature"); ax.axhline(latest_network.get("cit",0),ls=":",color="#264653",label="Simulated CIT"); ax.set(title="Latest CPHT-2 branch temperature propagation",ylabel="°C"); ax.legend()
    p=FIG/"latest_temperature_profile.png"; fig.tight_layout(); fig.savefig(p,dpi=160); plt.close(fig); paths.append(str(p.relative_to(ROOT)))
    return paths


def main():
    process=_read("Process_information_cleaned.csv"); features=_read("Feature_calculated.csv"); states=_read("Operating_State.csv")
    common=process.index.intersection(features.index).intersection(states.index); process=process.loc[common]; features=features.loc[common]; states=states.loc[common]
    models=fit_empirical_models(process,features,states)
    model_rows=[{"HX":hx,"status":m.status,"accepted":m.accepted,"n_train":m.n_train,"n_test":m.n_test,
                 "mae_c":None if m.mae_c is None else round(m.mae_c,4),"baseline_mae_c":None if m.baseline_mae_c is None else round(m.baseline_mae_c,4),
                 "algorithm":m.algorithm,"feature_tags":list(m.feature_tags)} for hx,m in models.items()]
    validation,metrics=_validate_network(process,features,states,models)
    event_rows,event_metrics=_validate_events(process,features,states,models)
    latest=common[-1]; latest_network=simulate_cpht2(process.loc[latest],features.loc[latest],states.loc[latest],models)
    clean_dt_reference=_clean_dt_reference(process.loc[latest],models)
    singles,interactions=counterfactuals(process.loc[latest],features.loc[latest],states.loc[latest],models)
    joint_cumulative=_joint_cumulative(process.loc[latest],features.loc[latest],states.loc[latest],models,singles)
    enumerated_sets=joint_sets(process.loc[latest],features.loc[latest],states.loc[latest],models,singles)
    datasheet=read_datasheet_diagnostics(DATA/"Data Sheet Heat Exchanger.xlsx")
    accepted_positions=sum(1 for m in models.values() if m.accepted)
    overall_pass=bool(metrics.get("passed") and event_metrics.get("passed") and accepted_positions >= 10)
    selection="EMPIRICAL_PRIMARY_CANDIDATE" if overall_pass else "PERSISTENCE_FALLBACK_NETWORK_FAILED_ACCEPTANCE"
    payload={"schema_version":"1.0.0","generated_at":datetime.now(timezone.utc).isoformat(),"data_as_of":str(latest),
             "scope":"ALL_16_HX","method_status":"CANDIDATE","selected_operational_method":selection,
             "scheduler_replacement_allowed":False,"network_validation":metrics,
             # Any per-HX ΔCIT smaller than this cannot be distinguished from the model's own
             # error, so consumers (economics, scenarios, ranking) must show it next to the gain.
             "cit_uncertainty_floor_c":(metrics.get("past_only_reconstruction") or {}).get("mae_c"),
             "cleaning_event_validation":{"metrics":event_metrics,"events":event_rows},
             "model_coverage_gate":{"accepted_assets":accepted_positions,"required":10,"passed":accepted_positions>=10},
             "overall_acceptance_passed":overall_pass,"hx_models":model_rows,
             "latest_network":latest_network,"clean_dt_reference":clean_dt_reference,
             "single_hx_counterfactuals":singles,"pairwise_interactions":interactions,
             "joint_cumulative":joint_cumulative,
             # every combination the what-if selector may offer, each simulated as a whole set
             "joint_sets":enumerated_sets,
             "joint_sets_status":dict(
                 max_set_size=MAX_JOINT_SET_SIZE, n_sets=len(enumerated_sets),
                 basis="unanchored_propagation_whole_set_restored",
                 note=("Sets larger than max_set_size are NOT enumerated. A consumer must present "
                       "the additive sum as an upper bound for those, never as a joint value.")),
             "joint_cumulative_status":dict(
                 counterfactual_basis="unanchored_propagation",
                 n_sets=len(joint_cumulative),
                 monotonic=all(r.get("monotonic_vs_previous", True) for r in joint_cumulative),
                 max_additive_overstatement_pct=max(
                     [r["additive_overstatement_pct"] for r in joint_cumulative
                      if r.get("additive_overstatement_pct") is not None] or [None]),
                 note=("joint ΔCIT is simulated with the whole set restored at once; the additive "
                       "sum of single-HX recoveries is reported only to quantify the double count. "
                       "A non-monotonic curve means the empirical condition factors were evaluated "
                       "outside their training domain — INVESTIGATE, do not schedule from it.")),
             "datasheet_diagnostics":datasheet,
             "warnings":["Datasheet track is design-only and has partial/OCR-limited coverage.",
                         "E101G remains inferred-only.",
                         "Scheduler remains on its existing reduced-form method until network acceptance passes.",
                         "The operating simulation anchors the mixed temperature to measured 1TI115, so its "
                         "CIT equals the measurement by construction; the reported reconstruction MAE is the "
                         "UNANCHORED propagation error and the mix correction is reconciliation evidence, "
                         "never recovered heat.",
                         "Counterfactual recoveries are differences between two UNANCHORED simulations: with the "
                         "measured-mix anchor enabled every non-terminal recovery is identically zero by "
                         "construction, so the anchored variant cannot rank branch exchangers at all. They "
                         "inherit the unanchored propagation error as their uncertainty floor.",
                         "Multi-HX benefit must be read from joint_cumulative (whole set simulated together); "
                         "the additive sum is published only to quantify the double count.",
                         "The unanchored reconstruction scales every clean ΔT by a condition factor taken from "
                         "TODAY's observed ΔT and falls back to today's observed ΔT where no model exists, so its "
                         "error is a consistency residual, not predictive skill. Read network_validation."
                         "past_only_reconstruction for the honest error and use cit_uncertainty_floor_c as the "
                         "resolution limit of every per-HX ΔCIT.",
                         "A clean-ΔT prediction at or below 0.5 C for an exchanger the plant measures rising is "
                         "treated as a broken model: the step falls back to the measurement, the row is counted in "
                         "network_validation.degraded_rows, and that HX's counterfactual recovery is published as "
                         "null instead of 0.0 (0.0 would read as 'cleaning gains nothing')."],}
    payload["plots"]=_plots(validation,model_rows,singles,datasheet,latest_network)
    (DASH/"hybrid_network_model.json").write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf-8")
    validation.reset_index().to_csv(DATA/"Hybrid_Network_CIT_Validation.csv",index=False)
    print(f"Wrote hybrid_network_model.json: {len(model_rows)} HX, validation={metrics}, plots={len(payload['plots'])}")


if __name__=="__main__": main()
