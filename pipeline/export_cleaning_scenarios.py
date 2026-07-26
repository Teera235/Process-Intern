"""Cleaning vs no-cleaning scenarios for the CPHT preheat network (SmartPM-style).

WHAT THIS PRODUCES
------------------
``dashboard/data/cleaning_scenarios.json`` — one artifact that lets an engineer compare, for
the network and for each exchanger:

* **Do nothing** — CIT keeps decaying at the measured per-HX fouling rates;
* **Follow the plan** — the sawtooth produced by the existing constrained scheduler;
* per-HX recovery in BOTH currencies an engineer thinks in: temperature (ΔCIT, ΔT) and duty
  (ΔQ in kW), plus the money range and the payback that follows from them;
* the network cascade: what cleaning one exchanger does to the ones downstream of it, and how
  far a multi-HX plan falls short of the naive sum.

ENGINEERING BASIS (all quantities are computed, none are re-typed constants)
---------------------------------------------------------------------------
1. Cold-side duty:            Q = m_dot * Cp * (T_out - T_in),  m_dot = rho(T,SG) * V_dot
2. Log-mean driving force:    dT_lm = (dT1 - dT2) / ln(dT1/dT2)
3. Overall coefficient:       UA = Q / (F * dT_lm);  U_relative = UA_dirty / UA_clean
4. Fouling resistance:        Rf = 1/U_dirty - 1/U_clean = A * (1/UA_dirty - 1/UA_clean)
5. Condition factor:          c = dT_observed / dT_clean_model  (clipped to [0, 1.25])
6. Series propagation:        T_out,i = T_in,i + c_i * dT_clean,i ;  T_in,i+1 = T_out,i
7. Branch mixing:             T_mix = sum(m_dot_b * Cp_b * T_b) / sum(m_dot_b * Cp_b)
8. Furnace consequence:       dQ_F101 = m_dot_crude * Cp * dCIT ;
                              dm_fuel = dQ_F101 / (eta_furnace * LHV_fuel)
9. Duty recovery of a clean:  dQ_i = m_dot_i * Cp_i * (dT_clean,i - dT_observed,i)

Fouling growth is taken from the measured per-run rate (kW/day in duty-shortfall space and
degC/day in CIT space) rather than an assumed Ebert-Panchal deposition rate, because the
plant-specific threshold parameters are not approved here. The Ebert-Panchal family is the
reference model class for WHY the rate looks the way it does (film temperature and wall shear
dependence) and is cited in the artifact so a reviewer can trace the reasoning:

* Wilson, Ishiyama & Polley, "Twenty years of Ebert and Panchal" (threshold fouling model)
* Ishiyama et al., cleaning-schedule optimisation of heat-exchanger networks
* Coletti & Macchietto, distributed dynamic model of crude-oil fouling
* Diaby et al. / Al-Haj Ibrahim, cleaning scheduling under uncertainty
* HTRI SmartPM concept sheet (reconciliation / simulation / cleaning modes)

Every output is CANDIDATE: nothing here is a plant-approved cleaning instruction.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DASH = ROOT / "dashboard" / "data"
DATA = Path(os.environ.get("CPHT_DATA_DIR") or (ROOT / "Data")).expanduser().resolve()
OUT = DASH / "cleaning_scenarios.json"

HORIZON_DAYS = 365
SCHEMA_VERSION = "1.0.0"

EQUATIONS = [
    {"id": "Q", "label": "Cold-side duty",
     "latex": r"Q = \dot m\,\bar C_p\,(T_{out}-T_{in}),\qquad \dot m = \rho(T,SG)\,\dot V",
     "note": "Cp and rho from the crude correlation evaluated at the stream average temperature."},
    {"id": "LMTD", "label": "Log-mean temperature difference",
     "latex": r"\Delta T_{lm} = \frac{\Delta T_1-\Delta T_2}{\ln(\Delta T_1/\Delta T_2)}",
     "note": "Valid only for a non-crossing temperature arrangement."},
    {"id": "UA", "label": "Overall coefficient and relative performance",
     "latex": r"UA_{app} = \frac{Q}{F\,\Delta T_{lm}},\qquad U_{rel} = \frac{UA_{dirty}}{UA_{clean}}",
     "note": "U_relative is reported instead of absolute U because area/F are not approved."},
    {"id": "Rf", "label": "Fouling resistance",
     "latex": r"R_f = \frac{1}{U_{dirty}}-\frac{1}{U_{clean}} = A\left(\frac{1}{UA_{dirty}}-\frac{1}{UA_{clean}}\right)",
     "note": "Shown as a relative indicator until area and property basis are approved."},
    {"id": "cfactor", "label": "Condition factor",
     "latex": r"c_i = \mathrm{clip}\!\left(\frac{\Delta T^{obs}_i}{\widehat{\Delta T}^{clean}_i},0,1.25\right)",
     "note": "Screening indicator: sensor bias, bypass or hot-side limits can mimic fouling."},
    {"id": "propagation", "label": "Series propagation",
     "latex": r"T^{out}_i = T^{in}_i + c_i\widehat{\Delta T}^{clean}_i,\qquad T^{in}_{i+1}=T^{out}_i",
     "note": "Cleaning HX i raises the inlet of every exchanger downstream of it."},
    {"id": "mixing", "label": "Branch mixing",
     "latex": r"T_{mix} = \frac{\sum_b \dot m_b \bar C_{p,b} T_b}{\sum_b \dot m_b \bar C_{p,b}}",
     "note": "Flow-weighted when heat capacities are equivalent."},
    {"id": "dQ", "label": "Duty recovered by cleaning",
     "latex": r"\Delta Q_i = \dot m_i \bar C_{p,i}\left(\widehat{\Delta T}^{clean}_i-\Delta T^{obs}_i\right)",
     "note": "The duty currently lost to fouling at this exchanger."},
    {"id": "furnace", "label": "Furnace consequence",
     "latex": r"\Delta Q_{F101} \approx \dot m_{crude}\bar C_p \Delta CIT,\qquad \Delta \dot m_{fuel} = \frac{\Delta Q_{F101}}{\eta\,LHV}",
     "note": "Higher CIT reduces the absorbed duty F101 must supply for the same COT."},
]

REFERENCES = [
    {"key": "Wilson2017", "title": "Twenty years of Ebert and Panchal - what next?",
     "authors": "Wilson, Ishiyama, Polley", "use": "threshold fouling model class (film temperature / wall shear)",
     "file": "reports/รูปโปรเจค/งานวิจัย/01_Wilson_Twenty-years-of-Ebert-and-Panchal_F.pdf"},
    {"key": "Ishiyama", "title": "Cleaning schedule optimization of heat exchanger networks",
     "authors": "Ishiyama et al.", "use": "moving-window cleaning scheduling under constraints",
     "file": "reports/รูปโปรเจค/งานวิจัย/Cleaning_Schedule_Optimization_of_Heat_Exchanger_N.pdf"},
    {"key": "Coletti", "title": "Distributed dynamic model of crude-oil fouling",
     "authors": "Coletti & Macchietto", "use": "why measured fouling rate is used instead of an assumed deposition law",
     "file": "reports/รูปโปรเจค/งานวิจัย/1-s2.0-S0263876207731167-main.pdf"},
    {"key": "Energy2016", "title": "Fouling mitigation / energy impact in preheat trains",
     "authors": "Energy (Elsevier)", "use": "energy and CO2 consequence of preheat-train fouling",
     "file": "reports/รูปโปรเจค/งานวิจัย/1-s2.0-S0360544216306636-main.pdf"},
    {"key": "Uncertainty", "title": "Cleaning scheduling under multi-scenario uncertainty",
     "authors": "Computers & Chemical Engineering", "use": "why plans are published as ranges, not single numbers",
     "file": "reports/รูปโปรเจค/งานวิจัย/1-s2.0-S0098135418310664-main.pdf"},
    {"key": "SmartPM", "title": "HTRI SmartPM concept (reconciliation / simulation / cleaning modes)",
     "authors": "Heat Transfer Research, Inc.", "use": "comparison-view concept this page mirrors",
     "file": "reports/รูปโปรเจค/รูปไอเดีย SmartPM/SmartPM_Info_Sheet.pdf"},
]


def _load(name, default=None):
    path = DASH / name
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def _finite(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _last_valid(series, key, n=1):
    """Last n non-null values of hx_timeseries series[key] (most recent last)."""
    values = [v for v in (series.get(key) or []) if v is not None]
    return values[-n:] if values else []


def _branch_steps(network):
    """{HX: step dict} from the latest unanchored network propagation.

    The active terminal shell is not part of a branch (it sits after the mix), so its clean
    ΔT and condition factor are lifted from the terminal fields of the same simulation.
    """
    steps = {}
    latest = (network or {}).get("latest_network") or {}
    for branch_name, branch in (latest.get("branches") or {}).items():
        for step in branch.get("steps") or []:
            steps[step["HX"]] = dict(step, branch=branch_name,
                                     branch_flow_m3_h=branch.get("flow_m3_h"))
    terminal = latest.get("active_terminal")
    if terminal:
        factor = _finite(latest.get("terminal_condition_factor"))
        dt_clean = _finite(latest.get("terminal_dt_clean_c"))
        steps.setdefault(terminal, {
            "HX": terminal, "branch": "terminal",
            "dt_clean_c": dt_clean,
            "observed_dt_c": (round(dt_clean * factor, 4)
                              if dt_clean is not None and factor is not None else None),
            "condition_factor": factor,
            "branch_flow_m3_h": None,
            "tin_c": _finite(latest.get("mixed_c")),
            "tout_c": _finite(latest.get("cit")),
        })
    return steps


def _cp_rho(t_avg_c, sg):
    from src.features import crude_properties as CP

    cp, rho = CP.cp_rho_crude(np.array([t_avg_c], dtype=float), np.array([sg], dtype=float))
    return float(np.asarray(cp).ravel()[0]), float(np.asarray(rho).ravel()[0])


def duty_recovery_kw(flow_m3_h, t_in_c, t_out_c, dt_clean_c, dt_obs_c, sg=0.86):
    """ΔQ = m_dot Cp (ΔT_clean − ΔT_obs) — the duty currently lost to fouling here."""
    flow = _finite(flow_m3_h)
    if not flow or flow <= 0 or dt_clean_c is None or dt_obs_c is None:
        return None, None, None
    t_avg = ((_finite(t_in_c) or 0.0) + (_finite(t_out_c) or 0.0)) / 2 or 100.0
    cp, rho = _cp_rho(t_avg, sg)
    mdot = rho * flow / 3600.0                    # kg/s
    gap = float(dt_clean_c) - float(dt_obs_c)
    return round(mdot * cp * gap, 1), round(mdot * cp * float(dt_obs_c), 1), round(cp, 3)


def _within_horizon(date_value, start, horizon_days):
    if not date_value or start is None:
        return False
    try:
        offset = (datetime.fromisoformat(str(date_value)).date() - start).days
    except (TypeError, ValueError):
        return False
    return 0 <= offset <= horizon_days


def _projection(current, rate_per_day, days, floor=0.0, ceiling=None):
    """Linear projection of a measured rate (no extrapolated curve fitting)."""
    values = []
    for day in days:
        value = current + rate_per_day * day
        if floor is not None:
            value = max(floor, value)
        if ceiling is not None:
            value = min(ceiling, value)
        values.append(round(value, 4))
    return values


def duty_gap_upper_bound(q_now, u_relative, flow_m3_h, cold_out_c, hot_in_c, sg=0.86):
    """Thermodynamic upper bound on the duty a clean would return, when no clean-ΔT model exists.

    Two bounds are combined, and the SMALLER one is published:

    1. Performance ratio — at fixed area and driving force, Q_clean/Q_dirty = 1/U_relative, so
       ΔQ ≤ Q_now·(1/U_rel − 1). This is optimistic: recovering duty upstream RAISES the inlet
       of this exchanger and shrinks ΔT_lm, so the driving force does not stay constant.
    2. Approach limit — the cold stream can never leave hotter than the hot inlet, so
       ΔQ ≤ ṁ·Cp·(T_hot,in − T_cold,out). Without this, U_relative = 0.15 on E110ABC implied a
       19 MW recovery on a 3.4 MW exchanger, which is not a bound an engineer can use.

    Returned as an explicitly labelled bound; it never enters the ranking or the economics.
    """
    q, u = _finite(q_now), _finite(u_relative)
    ratio_bound = None
    if q is not None and q > 0 and u is not None and 0 < u < 1:
        ratio_bound = q * (1.0 / u - 1.0)

    approach_bound, flow = None, _finite(flow_m3_h)
    cold_out, hot_in = _finite(cold_out_c), _finite(hot_in_c)
    if flow and flow > 0 and cold_out is not None and hot_in is not None and hot_in > cold_out:
        cp, rho = _cp_rho((cold_out + hot_in) / 2, sg)
        approach_bound = rho * flow / 3600.0 * cp * (hot_in - cold_out)

    # No performance shortfall means there is nothing to recover: the approach limit on its own
    # describes spare driving force, not fouling, and must not be published as a duty bound.
    if ratio_bound is None or ratio_bound <= 0:
        return None, None
    if approach_bound is not None and approach_bound < ratio_bound:
        return round(approach_bound, 1), "APPROACH_TO_HOT_INLET"
    return round(ratio_bound, 1), "PERFORMANCE_RATIO"


def build_hx_scenarios(eor, network, timeseries, plan, economics, ranking, recs, horizon_days):
    steps = _branch_steps(network)
    clean_reference = (network or {}).get("clean_dt_reference") or {}
    singles = {row["HX"]: row for row in (network or {}).get("single_hx_counterfactuals") or []}
    plan_by_hx = {row["HX"]: row for row in (plan or {}).get("per_hx_full_horizon") or []}
    econ_by_hx = {row["HX"]: row for row in (economics or {}).get("per_hx") or []}
    rank_by_hx = {row["HX"]: row for row in (ranking or []) if isinstance(row, dict)}
    recs_by_hx = {row["HX"]: row for row in (recs or []) if isinstance(row, dict)}
    grid = list(range(0, horizon_days + 1, 7))

    out = []
    for hx, block in sorted((eor or {}).get("hx", {}).items()):
        urel = block.get("urel") or {}
        series = ((timeseries or {}).get(hx) or {}).get("series") or {}
        meta = ((timeseries or {}).get(hx) or {}).get("meta") or {}
        step = steps.get(hx) or {}
        plan_row = plan_by_hx.get(hx) or {}
        econ_row = econ_by_hx.get(hx) or {}
        rank_row = rank_by_hx.get(hx) or {}
        rec_row = recs_by_hx.get(hx) or {}

        u_now = _finite(urel.get("current"))
        u_rate = _finite(urel.get("rate_per_day")) or 0.0
        u_trigger = _finite(urel.get("trigger"))
        q_now = (_last_valid(series, "Q") or [None])[0]
        cold_in = (_last_valid(series, "cold_in") or [None])[0]
        cold_out = (_last_valid(series, "cold_out") or [None])[0]
        flow = (_last_valid(series, "cold_flow") or [None])[0] or step.get("branch_flow_m3_h")
        reference = clean_reference.get(hx) or {}
        dt_obs = _finite(step.get("observed_dt_c"))
        dt_clean = _finite(step.get("dt_clean_c"))
        condition = _finite(step.get("condition_factor"))
        # Exchangers outside the CPHT-2 branch walk (E101x, E102, standby terminal) have no
        # propagation step, so their clean reference comes from the model evaluated at their own
        # measured inlet — published by the network artifact for exactly this purpose.
        if dt_clean is None and reference.get("usable_for_duty_gap"):
            dt_clean = _finite(reference.get("dt_clean_c"))
            dt_obs = dt_obs if dt_obs is not None else _finite(reference.get("observed_dt_c"))
            condition = condition if condition is not None else _finite(reference.get("condition_factor"))
        if dt_obs is None and cold_in is not None and cold_out is not None:
            dt_obs = round(float(cold_out) - float(cold_in), 3)

        dq_gap, q_obs_calc, cp_used = duty_recovery_kw(flow, cold_in, cold_out, dt_clean, dt_obs)
        # ΔQ is only claimed where a clean-ΔT model supports it. Where it does not exist, a
        # separate, explicitly labelled BOUND is published instead of a look-alike number, so the
        # ranking and the economics cannot quietly consume an assumption.
        hot_in = (_last_valid(series, "hot_in") or [None])[0]
        bound_kw, binding = (None, None) if dq_gap is not None else duty_gap_upper_bound(
            q_now, u_now, flow, cold_out, hot_in)
        duty_basis = ("MODEL_CLEAN_DT" if dq_gap is not None
                      else (f"BOUND_ONLY_{binding}" if bound_kw is not None
                            else f"UNAVAILABLE_{reference.get('basis') or 'NO_CLEAN_REFERENCE'}"))
        cit_gain_network = _finite((singles.get(hx) or {}).get("cit_recovery_c"))
        cit_gain_econ = _finite(econ_row.get("cit_gain_C"))
        rate_cit = _finite(plan_row.get("r_C_per_day")) or 0.0

        # --- do nothing: U_relative and CIT deficit keep drifting at the measured rate
        no_clean_u = _projection(u_now, u_rate, grid, floor=0.0) if u_now is not None else None
        no_clean_deficit = _projection(0.0, rate_cit, grid, floor=0.0)
        # --- clean once at the plan's next date (or day 0 if already due), then re-foul
        next_date = (plan_row.get("next_dates") or [None])[0]
        clean_day = 0
        if next_date:
            try:
                as_of = datetime.fromisoformat(str((eor or {}).get("as_of"))).date()
                clean_day = max(0, (datetime.fromisoformat(str(next_date)).date() - as_of).days)
            except (TypeError, ValueError):
                clean_day = 0
        with_clean_u, with_clean_deficit = [], []
        for day in grid:
            if day < clean_day:
                with_clean_u.append(None if u_now is None else round(max(0.0, u_now + u_rate * day), 4))
                with_clean_deficit.append(round(max(0.0, rate_cit * day), 4))
            else:
                since = day - clean_day
                # cleaning restores the clean-model performance, then fouling resumes
                with_clean_u.append(None if u_now is None else round(min(1.0, 1.0 + u_rate * since), 4))
                with_clean_deficit.append(round(max(0.0, rate_cit * since), 4))

        gates = {
            "evidence_status": rec_row.get("evidence_status"),
            "drop_over_noise": rec_row.get("drop_over_noise"),
            "model_status": (singles.get(hx) or {}).get("model_status"),
            "rate_source": urel.get("rate_source"),
            "cit_gain_source": econ_row.get("cit_gain_source"),
            "cit_gain_events": econ_row.get("cit_gain_n_events"),
        }
        reasons = []
        if u_now is not None and u_trigger is not None and u_now < u_trigger:
            reasons.append(f"U_relative {u_now:.2f} ต่ำกว่าเกณฑ์ {u_trigger:.2f}")
        if dq_gap:
            reasons.append(f"duty ที่หายไป ≈ {dq_gap:,.0f} kW")
        elif bound_kw:
            limit = ("ข้อจำกัดอุณหภูมิขาเข้าฝั่งร้อน" if binding == "APPROACH_TO_HOT_INLET"
                     else "อัตราส่วนสมรรถนะ U_relative")
            reasons.append(f"ยังไม่มีโมเดล clean ΔT — duty ที่คืนได้ไม่เกิน ≈ {bound_kw:,.0f} kW "
                           f"(ขอบบนจาก{limit}) จึงไม่นำไปจัดอันดับหรือคิดเงิน")
        if cit_gain_network:
            reasons.append(f"network counterfactual คืน CIT ≈ {cit_gain_network:.2f} °C")
        if gates["evidence_status"] == "WITHIN_NOISE":
            reasons.append("การลดลงยังอยู่ในช่วง noise ของแคมเปญ")
        if gates["evidence_status"] == "INSUFFICIENT_EVIDENCE":
            reasons.append("ประวัติรอบนี้สั้นเกินไปสำหรับข้อสรุป")

        # Terminal alternates: only the ACTIVE shell can support a like-for-like clean.
        # Restoring the standby shell is an alternate-routing scenario (design doc 3.6) and is
        # listed separately instead of competing in the ranking.
        active_terminal = (((network or {}).get("latest_network") or {}).get("active_terminal"))
        terminal_alternates = {"E113A", "E112C"}
        if hx in terminal_alternates:
            terminal_role = "ACTIVE_TERMINAL" if hx == active_terminal else "STANDBY_ALTERNATE"
        else:
            terminal_role = None

        out.append({
            "HX": hx,
            "terminal_role": terminal_role,
            "effort_tier": block.get("effort_tier"),
            "health": block.get("health"),
            "branch": step.get("branch"),
            "hot_stream": meta.get("hot_stream"),
            "days_on_duty": _finite(block.get("days_on_duty")),
            "now": {
                "u_relative": u_now, "u_trigger": u_trigger,
                "u_rate_per_day": u_rate,
                "condition_factor": condition,
                "dT_observed_C": dt_obs, "dT_clean_model_C": dt_clean,
                "dT_gap_C": (round(dt_clean - dt_obs, 3)
                             if dt_clean is not None and dt_obs is not None else None),
                "cold_flow_m3_h": _finite(flow), "cp_kj_kg_k": cp_used,
                "Q_kW": _finite(q_now), "Q_gap_kW": dq_gap,
                "Q_gap_basis": duty_basis,
                "Q_gap_upper_bound_kW": bound_kw,
                "Q_gap_bound_binding": binding,
                "hot_in_C": _finite(hot_in),
                "clean_dt_source": reference.get("basis") if not step.get("dt_clean_c") else "BRANCH_PROPAGATION",
                "Q_clean_kW": (round(_finite(q_now) + dq_gap, 1)
                               if _finite(q_now) is not None and dq_gap is not None else None),
            },
            "recovery": {
                "duty_recovery_basis": duty_basis,
                "cit_gain_network_C": cit_gain_network,
                "cit_gain_economics_C": cit_gain_econ,
                "cit_gain_p10_C": econ_row.get("cit_gain_p10_C"),
                "cit_gain_p90_C": econ_row.get("cit_gain_p90_C"),
                "duty_recovery_kW": dq_gap,
                "saving_thb_yr": econ_row.get("saving_thb_yr"),
                "saving_thb_yr_p10": econ_row.get("saving_thb_yr_p10"),
                "saving_thb_yr_p90": econ_row.get("saving_thb_yr_p90"),
                "cleaning_cost_thb": econ_row.get("cleaning_cost") or plan_row.get("cleaning_cost"),
                "payback_days": econ_row.get("payback_days"),
                "uncertainty_basis": econ_row.get("uncertainty_basis"),
            },
            "priority": {
                "score": _finite(rank_row.get("priority_score")),
                "rank": rank_row.get("priority_rank"),
                "safety_flag": rank_row.get("safety_flag"),
                "recommended_action": rec_row.get("recommended_action"),
            },
            "fouling": {
                "cit_rate_C_per_day": rate_cit,
                "u_rate_per_day": u_rate,
                "next_plan_date": next_date,
                "clean_day_offset": clean_day,
                "n_cleans_to_tam": plan_row.get("n_cleans_to_tam"),
            },
            "scenarios": {
                "days": grid,
                "no_clean_u_relative": no_clean_u,
                "with_clean_u_relative": with_clean_u,
                "no_clean_cit_deficit_C": no_clean_deficit,
                "with_clean_cit_deficit_C": with_clean_deficit,
            },
            "gates": gates,
            "reasons": reasons,
        })
    return out


def build_network_cascade(network, hx_rows):
    """Which exchangers sit downstream of each HX, and the joint-vs-additive gap."""
    latest = (network or {}).get("latest_network") or {}
    cascade = {}
    for branch_name, branch in (latest.get("branches") or {}).items():
        order = [step["HX"] for step in branch.get("steps") or []]
        for index, hx in enumerate(order):
            cascade[hx] = {"branch": branch_name, "position": index + 1,
                           "downstream": order[index + 1:],
                           "terminal_next": latest.get("active_terminal")}
    gap = (network or {}).get("joint_cumulative") or []
    status = (network or {}).get("joint_cumulative_status") or {}
    return {
        "branches": {name: {"flow_m3_h": branch.get("flow_m3_h"),
                            "outlet_c": branch.get("outlet_c"),
                            "order": [s["HX"] for s in branch.get("steps") or []],
                            "steps": branch.get("steps")}
                     for name, branch in (latest.get("branches") or {}).items()},
        "mixed_c": latest.get("calculated_mixed_c"),
        "mix_correction_c": latest.get("mix_balance_correction_c"),
        "active_terminal": latest.get("active_terminal"),
        "cit_simulated_C": latest.get("cit"),
        "cascade": cascade,
        "joint_cumulative": gap,
        "joint_status": status,
        # Every combination the what-if selector may offer, keyed so the page can look one up
        # without computing anything: "E104+E113A" -> simulated joint ΔCIT.
        "joint_sets": {"+".join(row["hx_set"]): row
                       for row in ((network or {}).get("joint_sets") or [])},
        "joint_sets_status": (network or {}).get("joint_sets_status") or {},
    }


def build_top5(hx_rows, gates):
    """Rank candidates by defensible value per unit of effort, with the reason spelled out."""
    effort_weight = {"SWAP_CAPABLE": 1.0, "ONLINE_FULL": 1.0, "ONLINE_PARTIAL": 0.8, "TAM_ONLY": 0.4}
    evidence_weight = {"CANDIDATE_INVESTIGATE": 1.0, "PROJECTED_CROSSING": 0.8,
                       "WITHIN_NOISE": 0.35, "STABLE": 0.2, "INSUFFICIENT_EVIDENCE": 0.2}
    scored = []
    for row in hx_rows:
        if row.get("terminal_role") == "STANDBY_ALTERNATE":
            continue        # alternate-routing scenario, not a like-for-like clean
        cit = (row["recovery"]["cit_gain_network_C"] or row["recovery"]["cit_gain_economics_C"] or 0.0)
        duty = row["now"]["Q_gap_kW"] or 0.0
        evidence = evidence_weight.get((row["gates"] or {}).get("evidence_status"), 0.3)
        effort = effort_weight.get(row.get("effort_tier"), 0.6)
        measured = 1.15 if (row["gates"] or {}).get("cit_gain_source") == "measured" else 1.0
        # A gain smaller than the model's own reconstruction error is not a resolvable finding,
        # so it must not outrank one that is.
        resolution = 0.5 if row["recovery"].get("within_model_error") else 1.0
        score = (cit + max(0.0, duty) / 1000.0) * evidence * effort * measured * resolution
        scored.append((score, row))
    scored.sort(key=lambda item: -item[0])

    top = []
    for rank, (score, row) in enumerate(scored[:5], 1):
        recovery = row["recovery"]
        top.append({
            "rank": rank, "HX": row["HX"], "score": round(score, 3),
            "effort_tier": row.get("effort_tier"),
            "evidence_status": (row["gates"] or {}).get("evidence_status"),
            "cit_gain_C": recovery["cit_gain_network_C"] or recovery["cit_gain_economics_C"],
            "cit_gain_p10_C": recovery["cit_gain_p10_C"], "cit_gain_p90_C": recovery["cit_gain_p90_C"],
            "cit_uncertainty_floor_C": recovery.get("cit_uncertainty_floor_C"),
            "within_model_error": recovery.get("within_model_error"),
            "duty_recovery_kW": recovery["duty_recovery_kW"],
            "duty_recovery_basis": recovery.get("duty_recovery_basis"),
            "duty_upper_bound_kW": row["now"].get("Q_gap_upper_bound_kW"),
            "saving_thb_yr": recovery["saving_thb_yr"],
            "saving_thb_yr_p10": recovery["saving_thb_yr_p10"],
            "saving_thb_yr_p90": recovery["saving_thb_yr_p90"],
            "cleaning_cost_thb": recovery["cleaning_cost_thb"],
            "payback_days": recovery["payback_days"],
            "next_plan_date": row["fouling"]["next_plan_date"],
            "downstream_affected": (row.get("branch") and row["HX"]) and None,
            "why": row["reasons"],
            "action": ("ตรวจสอบและเตรียมแผนล้าง (ต้องให้วิศวกรอนุมัติ)"
                       if (row["gates"] or {}).get("evidence_status") == "CANDIDATE_INVESTIGATE"
                       else "เฝ้าติดตาม — หลักฐานยังไม่ถึงเกณฑ์สั่งงาน"),
            "decision_pole": ("CANDIDATE" if gates.get("overall_acceptance_passed")
                              else "INVESTIGATE — DO NOT SCHEDULE"),
        })
    return top


def main():
    eor = _load("end_of_run.json", {})
    network = _load("hybrid_network_model.json", {})
    timeseries = _load("hx_timeseries.json", {})
    plan = _load("cleaning_plan.json", {})
    economics = _load("economics.json", {})
    ranking = _load("engineering_priority.json", [])
    recs = _load("cleaning_recommendations.json", [])
    simulation = _load("cit_simulation.json", {})
    topo = _load("pfd_topology.json", {})
    mix = _load("mix_reconciliation.json", {})
    energy = _load("energy_constant_check.json", {})

    if isinstance(recs, dict):
        recs = recs.get("data") or []
    if isinstance(ranking, dict):
        ranking = ranking.get("data") or []

    hx_rows = build_hx_scenarios(eor, network, timeseries, plan, economics, ranking, recs,
                                 HORIZON_DAYS)
    cascade = build_network_cascade(network, hx_rows)

    # Resolution limit of every per-HX ΔCIT: the error of the reconstruction that is allowed to
    # use past information only. A gain smaller than this cannot be separated from model error,
    # so it is flagged on the row instead of being ranked as if it were established.
    floor = _finite((network or {}).get("cit_uncertainty_floor_c"))
    for row in hx_rows:
        gain = (row["recovery"]["cit_gain_network_C"]
                or row["recovery"]["cit_gain_economics_C"])
        row["recovery"]["cit_uncertainty_floor_C"] = floor
        row["recovery"]["within_model_error"] = (
            None if floor is None or gain is None else bool(abs(gain) < floor))
        if row["recovery"]["within_model_error"]:
            row["reasons"].append(
                f"ΔCIT ที่คาด ({gain:.2f} °C) เล็กกว่าความคลาดเคลื่อนของโมเดลเอง ({floor:.2f} °C) "
                "— แยกจาก noise ของโมเดลไม่ได้")

    gates = {
        "network_validation_passed": ((network or {}).get("network_validation") or {}).get("passed"),
        "cleaning_event_validation_passed": (((network or {}).get("cleaning_event_validation") or {})
                                            .get("metrics") or {}).get("passed"),
        "model_coverage_passed": ((network or {}).get("model_coverage_gate") or {}).get("passed"),
        "overall_acceptance_passed": (network or {}).get("overall_acceptance_passed"),
        "scheduler_replacement_allowed": (network or {}).get("scheduler_replacement_allowed"),
        "method_status": (network or {}).get("method_status"),
        "cit_uncertainty_floor_C": floor,
        "cleaning_efficacy": (lambda metrics: ({
            "attributable": metrics.get("attributable"),
            "confounded": metrics.get("confounded"),
            "pooled": metrics.get("pooled_all_events"),
            "confounder_counts": metrics.get("confounder_counts"),
            "sole_blocker_counts": metrics.get("sole_blocker_counts"),
            "data_requirement": metrics.get("data_requirement_to_pass"),
        } if metrics.get("attributable") else None))(
            ((network or {}).get("cleaning_event_validation") or {}).get("metrics") or {}),
        "past_only_reconstruction": ((network or {}).get("network_validation") or {})
                                    .get("past_only_reconstruction"),
        "measurement_fed_step_share_median": ((network or {}).get("network_validation") or {})
                                             .get("measurement_fed_step_share_median"),
        "degraded_rows": ((network or {}).get("network_validation") or {}).get("degraded_rows"),
        "energy_constant": ({
            "status": ((energy or {}).get("verdict") or {}).get("status"),
            "plant_constant": ((energy or {}).get("money_sensitivity") or {}).get("plant_constant"),
            "implied_constants": ((energy or {}).get("money_sensitivity") or {}).get("implied_constants"),
            "saving_scalers": ((energy or {}).get("money_sensitivity") or {}).get("saving_scalers_vs_published"),
            "scaler_range": ((energy or {}).get("money_sensitivity") or {}).get("scaler_range_from_regression_ci"),
            "findings": [{"test": f["test"], "value": f.get("value"), "detail": f["detail"]}
                         for f in (((energy or {}).get("verdict") or {}).get("findings") or [])],
        } if energy.get("available") else None),
        "mix_reconciliation": ({
            "dominant_component": ((mix or {}).get("verdict") or {}).get("dominant_component"),
            "instrument_offset_median_c": ((mix or {}).get("instrument_offset") or {}).get("median_c"),
            "instrument_offset_abs_max_c": ((mix or {}).get("instrument_offset") or {}).get("abs_max_c"),
            "junction_inconsistent_rows": ((mix or {}).get("junction_consistency") or {})
                                          .get("inconsistent_rows"),
            "causes": [cause["cause"] for cause in (((mix or {}).get("verdict") or {}).get("causes") or [])],
            "recommended_actions": (mix or {}).get("recommended_actions") or [],
        } if mix else None),
    }

    # network-level do-nothing vs plan: the plan trajectory comes from the same constrained
    # optimizer the plan tab uses; the do-nothing line is the summed measured CIT decay rate.
    cit_now = _finite(simulation.get("current_cit_C")) or _finite(
        next((f["value"] for f in (topo or {}).get("furnace", []) if f.get("key") == "CIT"), None))
    total_rate = sum((row["fouling"]["cit_rate_C_per_day"] or 0.0) for row in hx_rows)
    # One shared weekly grid over the published horizon. The scheduler's own trajectory spans
    # several TAM cycles; extrapolating a linear do-nothing decay that far produces physically
    # meaningless CIT values, so both scenarios are resampled onto the 1-year horizon only.
    as_of = simulation.get("as_of") or (eor or {}).get("as_of")
    start = datetime.fromisoformat(str(as_of)).date() if as_of else None
    day_offsets = list(range(0, HORIZON_DAYS + 1, 7))
    dates = ([(start + timedelta(days=day)).strftime("%Y-%m-%d") for day in day_offsets]
             if start else [])

    # Both scenarios must start from the SAME measured CIT, otherwise the plan looks worse than
    # doing nothing at t=0. The scheduler publishes an absolute trajectory whose day-0 value
    # already carries the existing deficit, so the plan is re-based on its own day-0 deficit:
    #     CIT_plan(t) = CIT_now - (deficit_plan(t) - deficit_plan(0))
    plan_dates = simulation.get("dates") or []
    plan_values = simulation.get("deficit_trajectory_C") or []
    plan_is_deficit = bool(plan_values)
    if not plan_is_deficit:
        plan_values = simulation.get("cit_trajectory_C") or []
    plan_points = []
    if start:
        for value_date, value in zip(plan_dates, plan_values):
            try:
                offset = (datetime.fromisoformat(str(value_date)).date() - start).days
            except (TypeError, ValueError):
                continue
            if value is not None:
                plan_points.append((offset, float(value)))
    plan_points.sort()
    with_plan_cit = None
    if plan_points and cit_now is not None:
        xs = [point[0] for point in plan_points]
        ys = [point[1] for point in plan_points]
        base = float(np.interp(0, xs, ys))
        with_plan_cit = []
        for day in day_offsets:
            value = float(np.interp(day, xs, ys))
            if plan_is_deficit:
                with_plan_cit.append(round(cit_now - (value - base), 3))
            else:
                with_plan_cit.append(round(cit_now + (value - base), 3))

    no_clean_cit = [None if cit_now is None else round(cit_now - total_rate * offset, 3)
                    for offset in day_offsets]

    # Each scheduled clean carries the ΔCIT its own exchanger is expected to give back, taken
    # from the same per-HX counterfactual shown elsewhere on the page (single-HX network
    # counterfactual, else the measured economics gain) so the table is not a column of dashes.
    gain_by_hx = {row["HX"]: (row["recovery"]["cit_gain_network_C"],
                              row["recovery"]["cit_gain_economics_C"],
                              (row["gates"] or {}).get("cit_gain_source"))
                  for row in hx_rows}
    clean_events = []
    for event in (simulation.get("clean_events") or []):
        if not _within_horizon(event.get("date"), start, HORIZON_DAYS):
            continue
        hx = event.get("HX") or event.get("hx")
        network_gain, econ_gain, source = gain_by_hx.get(hx, (None, None, None))
        clean_events.append(dict(
            event,
            cit_gain_C=network_gain if network_gain is not None else econ_gain,
            cit_gain_basis=("network_counterfactual" if network_gain is not None
                            else (f"economics:{source}" if econ_gain is not None else None)),
        ))

    payload = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "data_as_of": as_of,
        "method_status": "CANDIDATE",
        "horizon_days": HORIZON_DAYS,
        "plant": {
            "cit_now_C": cit_now,
            "cit_target_C": _finite((economics or {}).get("totals", {}).get("cit_target_C")),
            "cit_headroom_C": _finite((economics or {}).get("totals", {}).get("cit_headroom_C")),
            "charge_m3_h": _finite((economics or {}).get("charge_m3h")),
            "feed_kbd": _finite((economics or {}).get("feed_kbd")),
            "post_tam_ceiling_C": _finite(simulation.get("post_tam_ceiling_C")),
        },
        "network_scenarios": {
            "dates": dates,
            "day_offsets": day_offsets,
            "no_clean_cit_C": no_clean_cit,
            "with_plan_cit_C": with_plan_cit,
            "with_plan_deficit_C": ([None if value is None or cit_now is None else round(cit_now - value, 3)
                                     for value in with_plan_cit] if with_plan_cit else None),
            "clean_events": clean_events,
            "total_cit_decay_C_per_day": round(total_rate, 5),
            "no_clean_loss_1yr_C": (None if cit_now is None else round(total_rate * 365, 2)),
            "method": ("แผน = sawtooth จาก constrained scheduler เดิม (cleaning_schedule_v2) "
                       "ปรับฐานให้เริ่มที่ CIT ที่วัดได้วันนี้ (CIT_plan(t)=CIT_now−[deficit(t)−deficit(0)]) · "
                       "ไม่ล้าง = CIT_now − ผลรวมอัตราการเสื่อมที่วัดได้ต่อ HX × t (เชิงเส้น, จำกัดที่ 1 ปี "
                       "เพราะการ extrapolate ไกลกว่านั้นออกนอกช่วงข้อมูล)"),
        },
        "economics_totals": {
            "additive_cit_gain_C": (economics or {}).get("totals", {}).get("cum_cit_C"),
            "additive_saving_thb_yr": (economics or {}).get("totals", {}).get("saving_thb_yr"),
            "saving_p10": (economics or {}).get("totals", {}).get("saving_thb_yr_p10"),
            "saving_p90": (economics or {}).get("totals", {}).get("saving_thb_yr_p90"),
            "defensible_cit_gain_C": (economics or {}).get("totals", {}).get("defensible_cit_gain_C"),
            "defensible_saving_thb_yr": (economics or {}).get("totals", {}).get("defensible_saving_thb_yr"),
            "joint_simulation": (economics or {}).get("totals", {}).get("joint_simulation"),
        },
        "per_hx": hx_rows,
        "network": cascade,
        "top5": build_top5(hx_rows, gates),
        "alternate_terminal_scenarios": [
            {"HX": row["HX"], "terminal_role": row["terminal_role"],
             "cit_gain_network_C": row["recovery"]["cit_gain_network_C"],
             "note": ("การคืนสมรรถนะเชลล์สำรองเป็น 'alternate routing scenario' "
                      "ไม่ใช่การล้างแบบเทียบเท่า จึงไม่นับในอันดับแนะนำ")}
            for row in hx_rows if row.get("terminal_role") == "STANDBY_ALTERNATE"
        ],
        "gates": gates,
        "basis": {"equations": EQUATIONS, "references": REFERENCES,
                  "note": ("ทุกค่าที่แสดงคำนวณจาก artifact ของ generation เดียวกัน — "
                           "ไม่มีการคำนวณซ้ำในเบราว์เซอร์ และไม่มีการเดาค่าที่ยังไม่อนุมัติ")},
        "assumptions": [
            "อัตราการเสื่อมเชิงเส้นจากรอบปัจจุบัน (ไม่ extrapolate curve นอกช่วงข้อมูล)",
            "การล้างคืนสมรรถนะกลับสู่ค่าที่โมเดล clean baseline ทำนาย (U_relative = 1.0)",
            "ΔQ ใช้ Cp/ρ จาก correlation ของ crude ที่อุณหภูมิเฉลี่ยของสตรีม",
            "ผลกระทบต่อ CIT ต่อ HX มาจาก counterfactual ของ network model (unanchored)",
            "ทุกตัวเลขเป็น CANDIDATE จนกว่าจะมีวิศวกรอนุมัติ",
        ],
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    top = ", ".join(f"{row['rank']}:{row['HX']}" for row in payload["top5"])
    print(f"Wrote {OUT.name}: {len(hx_rows)} HX, horizon {HORIZON_DAYS}d, top5 [{top}]")
    print(f"  do-nothing CIT loss in 1 year: {payload['network_scenarios']['no_clean_loss_1yr_C']} C "
          f"(decay {payload['network_scenarios']['total_cit_decay_C_per_day']} C/day)")


if __name__ == "__main__":
    main()
