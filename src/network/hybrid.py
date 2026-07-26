"""Hybrid empirical/datasheet CPHT network model.

The empirical track is the only track allowed to participate in temperature
propagation. Datasheet values are retained as diagnostic design references.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.domain.config import HX_CONFIG as COLD_CONFIG
from src.features.heat_duty import HX_CONFIG as FULL_CONFIG, parse_hx


CPHT2_BRANCHES = {
    "branch_15": ["E103AB", "E104", "E105AB"],
    "branch_16": ["E106AB", "E107AB", "E108AB", "E109AB"],
    "branch_17": ["E110ABC", "E111", "E112AB"],
}
TERMINAL_ALTERNATES = ("E113A", "E112C")
# A clean-ΔT prediction at or below this is treated as a model failure, not as a clean
# exchanger: no CPHT shell in this train transfers ~zero heat while in service.
DEGENERATE_CLEAN_DT_C = 0.5
ALL_HX = list(COLD_CONFIG)[:3] + ["E101G", "E102"] + [hx for b in CPHT2_BRANCHES.values() for hx in b] + list(TERMINAL_ALTERNATES)


@dataclass
class EmpiricalHXModel:
    hx: str
    model: Any | None
    feature_tags: tuple[str, ...]
    cold_in_tag: str | None
    cold_out_tag: str | None
    cold_flow_tag: str | None
    n_train: int
    n_test: int
    mae_c: float | None
    baseline_mae_c: float | None
    accepted: bool
    status: str
    algorithm: str | None

    def predict_dt(self, row: pd.Series, cold_in_override: float | None = None) -> float | None:
        if self.model is None or self.cold_in_tag is None:
            return None
        values = []
        for tag in self.feature_tags:
            value = cold_in_override if tag == self.cold_in_tag and cold_in_override is not None else row.get(tag)
            if value is None or not np.isfinite(value):
                return None
            values.append(float(value))
        frame = pd.DataFrame([values], columns=self.feature_tags)
        return max(0.0, float(self.model.predict(frame)[0]))

    def predict_dt_frame(self, frame: pd.DataFrame) -> pd.Series | None:
        """Vectorised clean-ΔT prediction over many timestamps (same clip as predict_dt).

        Used by the one-step-ahead reconstruction, which needs a prediction for every row in
        the history; calling ``predict_dt`` per row rebuilds a DataFrame each time and made
        that check too slow to run inside the pipeline.
        """
        if self.model is None or self.cold_in_tag is None:
            return None
        missing = [tag for tag in self.feature_tags if tag not in frame.columns]
        if missing:
            return None
        subset = frame[list(self.feature_tags)].astype(float)
        usable = subset.replace([np.inf, -np.inf], np.nan).dropna()
        if usable.empty:
            return None
        predicted = np.clip(self.model.predict(usable), 0.0, None)
        return pd.Series(predicted, index=usable.index)


def stream_config(hx: str) -> dict[str, str | None]:
    cold = COLD_CONFIG.get(hx, {})
    full = parse_hx(FULL_CONFIG[hx]) if hx in FULL_CONFIG else {}
    return {
        "cold_in": cold.get("cold_in"), "cold_out": cold.get("cold_out"),
        "cold_flow": cold.get("cold_flow"), "hot_in": full.get("hot_in"),
        "hot_flow": full.get("hot_flow"),
    }


def fit_empirical_models(process: pd.DataFrame, features: pd.DataFrame,
                         states: pd.DataFrame, min_train: int = 60) -> dict[str, EmpiricalHXModel]:
    """Fit chronological clean-state Ridge models for cold-side delta-T."""
    models: dict[str, EmpiricalHXModel] = {}
    for hx in ALL_HX:
        cfg = stream_config(hx)
        ci, co, flow = cfg["cold_in"], cfg["cold_out"], cfg["cold_flow"]
        if not ci or not co or not flow or ci not in process or co not in process or flow not in process:
            models[hx] = EmpiricalHXModel(hx, None, (), ci, co, flow, 0, 0, None, None, False, "INFERRED_ONLY" if hx == "E101G" else "INSUFFICIENT", None)
            continue
        candidate_tags = list(dict.fromkeys([ci, flow, "1fi005.pv"]))
        for tag in (cfg["hot_in"], cfg["hot_flow"]):
            if tag and tag in process and tag not in candidate_tags:
                candidate_tags.append(tag)
        frame = process[candidate_tags].copy()
        frame["target_dt"] = process[co] - process[ci]
        ucol = f"{hx}_U_relative"
        clean = features[ucol].reindex(frame.index) >= 0.90 if ucol in features else pd.Series(False, index=frame.index)
        if hx in states:
            clean &= states[hx].reindex(frame.index).isin(["NORMAL", "SUBSTITUTE_ACTIVE", "PARALLEL"])
        sample = frame.loc[clean].replace([np.inf, -np.inf], np.nan).dropna()
        sample = sample[(sample["target_dt"] > 0) & (sample["target_dt"] < 150)]
        if len(sample) < min_train:
            models[hx] = EmpiricalHXModel(hx, None, tuple(candidate_tags), ci, co, flow, len(sample), 0, None, None, False, "INSUFFICIENT_CLEAN_ROWS", None)
            continue
        split = max(min_train, int(len(sample) * 0.8))
        train, test = sample.iloc[:split], sample.iloc[split:]
        if test.empty:
            test = sample.iloc[-max(10, len(sample) // 5):]
            train = sample.iloc[:-len(test)]
        candidates = {
            "RIDGE": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
            "HIST_GRADIENT_BOOSTING": HistGradientBoostingRegressor(max_iter=150, max_depth=4, learning_rate=0.05, random_state=42),
        }
        fitted = []
        for name, estimator in candidates.items():
            estimator.fit(train[candidate_tags], train["target_dt"])
            pred = estimator.predict(test[candidate_tags])
            fitted.append((float(np.mean(np.abs(test["target_dt"].to_numpy() - pred))), name, estimator))
        mae, algorithm, estimator = min(fitted, key=lambda item: item[0])
        baseline = float(np.mean(np.abs(test["target_dt"].to_numpy() - train["target_dt"].median())))
        accepted = len(train) >= min_train and mae <= baseline and mae <= 5.0
        models[hx] = EmpiricalHXModel(hx, estimator, tuple(candidate_tags), ci, co, flow,
                                      len(train), len(test), mae, baseline, accepted,
                                      "ACCEPTED" if accepted else "CANDIDATE_FAILED_ACCEPTANCE", algorithm)
    return models


def active_terminal(state_row: pd.Series) -> str | None:
    active = [hx for hx in TERMINAL_ALTERNATES if state_row.get(hx) in {"NORMAL", "SUBSTITUTE_ACTIVE", "PARALLEL"}]
    return active[0] if len(active) == 1 else ("E113A" if not active else active[0])


def simulate_cpht2(row: pd.Series, feature_row: pd.Series, state_row: pd.Series,
                   models: dict[str, EmpiricalHXModel], clean_hx: set[str] | None = None,
                   terminal_override: str | None = None, apply_mix_bias: bool = True) -> dict:
    """Propagate CPHT-2 branch temperatures and mix before the active terminal shell.

    ``apply_mix_bias`` controls the measured-mixed-temperature reconciliation. With
    it enabled (the operating mode) the mixed temperature is anchored to the
    measured 1TI115, which cancels every propagation error before the terminal --
    convenient for counterfactual DIFFERENCES (both scenarios share the anchor) but
    it makes "simulated CIT vs measured CIT" a tautology, which is why the
    reconstruction gate must validate with ``apply_mix_bias=False``.
    """
    clean_hx = clean_hx or set()
    inlet = row.get("1TI225.pv")
    if inlet is None or not np.isfinite(inlet):
        return {"cit": None, "status": "MISSING_CPHT2_INLET"}
    branch_results, weighted, total_flow = {}, 0.0, 0.0
    degraded = []
    for name, path in CPHT2_BRANCHES.items():
        temp = float(inlet); steps = []; branch_flow = None
        branch_degraded = []
        for hx in path:
            model = models[hx]
            dt_clean = model.predict_dt(row, temp)
            actual_ci = row.get(model.cold_in_tag) if model.cold_in_tag else None
            actual_co = row.get(model.cold_out_tag) if model.cold_out_tag else None
            observed_dt = (float(actual_co) - float(actual_ci)
                           if actual_ci is not None and actual_co is not None and np.isfinite(actual_ci) and np.isfinite(actual_co) else None)
            clean_at_actual = model.predict_dt(row, float(actual_ci)) if actual_ci is not None and np.isfinite(actual_ci) else None
            factor = (float(np.clip(observed_dt / clean_at_actual, 0, 1.25))
                      if observed_dt is not None and clean_at_actual is not None and clean_at_actual > 0 else 1.0)
            # A clean model that predicts ~0 rise for an exchanger the plant measures rising by
            # tens of degrees is not "a clean exchanger", it is a broken prediction. Trusting it
            # silently deleted E108AB's ~21 C rise from branch_16 and, after flow weighting,
            # produced the mix-reconciliation excursions the network gate failed on. Such a step
            # falls back to the measurement and is reported as degraded.
            degenerate = (dt_clean is not None and dt_clean <= DEGENERATE_CLEAN_DT_C
                          and observed_dt is not None and observed_dt > DEGENERATE_CLEAN_DT_C)
            if degenerate:
                dt, dt_source = observed_dt, "observed_fallback_degenerate_model"
                branch_degraded.append({"HX": hx, "reason": "CLEAN_DT_DEGENERATE",
                                        "dt_clean_c": round(dt_clean, 4),
                                        "observed_dt_c": round(observed_dt, 4)})
            elif hx in clean_hx and dt_clean is not None:
                dt, dt_source = dt_clean, "model_clean_restored"
            elif dt_clean is not None:
                dt, dt_source = dt_clean * factor, "model_scaled_by_today_observation"
            else:
                dt, dt_source = observed_dt, "observed_no_model"
                if observed_dt is None:
                    branch_degraded.append({"HX": hx, "reason": "NO_DT_AVAILABLE",
                                            "dt_clean_c": None, "observed_dt_c": None})
            if dt is not None: temp += dt
            if branch_flow is None and model.cold_flow_tag:
                branch_flow = row.get(model.cold_flow_tag)
            steps.append({"HX": hx, "tin_c": round(temp - (dt or 0), 4), "tout_c": round(temp, 4),
                          "dt_clean_c": None if dt_clean is None else round(dt_clean, 4),
                          "observed_dt_c": None if observed_dt is None else round(observed_dt, 4),
                          "condition_factor": round(factor, 4), "dt_source": dt_source})
        flow = float(branch_flow) if branch_flow is not None and np.isfinite(branch_flow) and branch_flow > 0 else 0.0
        branch_results[name] = {"flow_m3_h": flow, "outlet_c": round(temp, 4), "steps": steps,
                                "degraded_steps": branch_degraded}
        degraded.extend(dict(item, branch=name) for item in branch_degraded)
        weighted += temp * flow; total_flow += flow
    calculated_mixed = weighted / total_flow if total_flow > 0 else float(np.mean([v["outlet_c"] for v in branch_results.values()]))
    measured_mixed = row.get("1TI115.pv")
    mix_bias = (float(measured_mixed) - calculated_mixed
                if measured_mixed is not None and np.isfinite(measured_mixed) else 0.0)
    mixed = calculated_mixed + (mix_bias if apply_mix_bias else 0.0)
    terminal = terminal_override or active_terminal(state_row)
    terminal_model = models.get(terminal) if terminal else None
    terminal_dt_clean = terminal_model.predict_dt(row, mixed) if terminal_model else None
    terminal_actual_ci = row.get(terminal_model.cold_in_tag) if terminal_model else None
    terminal_actual_co = row.get(terminal_model.cold_out_tag) if terminal_model else None
    terminal_observed_dt = (float(terminal_actual_co) - float(terminal_actual_ci)
                            if terminal_actual_ci is not None and terminal_actual_co is not None and np.isfinite(terminal_actual_ci) and np.isfinite(terminal_actual_co) else None)
    terminal_clean_actual = terminal_model.predict_dt(row, float(terminal_actual_ci)) if terminal_model and terminal_actual_ci is not None and np.isfinite(terminal_actual_ci) else None
    factor = (float(np.clip(terminal_observed_dt / terminal_clean_actual, 0, 1.25))
              if terminal_observed_dt is not None and terminal_clean_actual is not None and terminal_clean_actual > 0 else 1.0)
    if terminal in clean_hx and terminal_dt_clean is not None:
        terminal_dt = terminal_dt_clean
    elif terminal_dt_clean is not None:
        terminal_dt = terminal_dt_clean * factor
    else:
        terminal_dt = terminal_observed_dt or 0.0
    cit = mixed + terminal_dt
    # How much of this reconstruction is model output vs today's own measurement. A chain built
    # mostly from measured ΔT reproduces the measurement by construction, so this share must
    # travel with the reconstruction error or the error looks like predictive skill.
    sources = [step["dt_source"] for branch in branch_results.values() for step in branch["steps"]]
    measurement_fed = sum(1 for source in sources
                          if source in {"observed_no_model", "observed_fallback_degenerate_model",
                                        "model_scaled_by_today_observation"})
    return {"cit": round(cit, 4), "status": "OK", "cpht2_inlet_c": round(float(inlet), 4),
            "degraded_steps": degraded, "observable": not any(
                item["reason"] == "NO_DT_AVAILABLE" for item in degraded),
            "measurement_fed_step_share": (round(measurement_fed / len(sources), 4)
                                           if sources else None),
            "branches": branch_results, "calculated_mixed_c": round(calculated_mixed, 4),
            "mix_balance_correction_c": round(mix_bias, 4), "mix_bias_applied": bool(apply_mix_bias),
            "mixed_c": round(mixed, 4), "active_terminal": terminal,
            "terminal_dt_clean_c": None if terminal_dt_clean is None else round(terminal_dt_clean, 4),
            "terminal_condition_factor": round(factor, 4)}


def counterfactuals(row: pd.Series, feature_row: pd.Series, state_row: pd.Series,
                    models: dict[str, EmpiricalHXModel],
                    apply_mix_bias: bool = False) -> tuple[list[dict], list[dict]]:
    """Clean-one-HX (and pairwise) CIT recovery, by re-running the whole topology.

    ``apply_mix_bias`` must normally stay False. With the measured-mixed-temperature anchor
    ENABLED, the mixed temperature is pinned to 1TI115 in both the base and the scenario, so
    every upstream (branch) improvement is cancelled before the terminal and the recovery of
    all non-terminal HX is **identically zero by construction** — which is exactly what the
    published artifact showed (only E113A/E112C non-zero). Differencing two UNANCHORED
    simulations keeps the physical propagation, at the cost of inheriting the unanchored
    reconstruction error as the uncertainty floor (reported in network_validation).
    """
    base = simulate_cpht2(row, feature_row, state_row, models, apply_mix_bias=apply_mix_bias)
    base_cit = base.get("cit")
    degenerate_now = {item["HX"] for item in base.get("degraded_steps", [])
                      if item["reason"] == "CLEAN_DT_DEGENERATE"}
    singles = []
    for hx in [h for b in CPHT2_BRANCHES.values() for h in b] + list(TERMINAL_ALTERNATES):
        override = hx if hx in TERMINAL_ALTERNATES else None
        result = simulate_cpht2(row, feature_row, state_row, models, {hx},
                                terminal_override=override, apply_mix_bias=apply_mix_bias)
        gain = None if base_cit is None or result.get("cit") is None else result["cit"] - base_cit
        # If the clean model for this HX is degenerate today, restoring it in the simulation
        # cannot produce a meaningful recovery. Publishing 0.0 would read as "cleaning this
        # exchanger gains nothing", which is a claim the model cannot support -- so it is None.
        if hx in degenerate_now:
            gain, status = None, "CLEAN_DT_DEGENERATE_NOT_USABLE"
        else:
            status = models[hx].status
        singles.append({"HX": hx, "cit_recovery_c": None if gain is None else round(max(0.0, gain), 4),
                        "model_status": status, "approval_status": "CANDIDATE"})
    interactions = []
    usable = [r["HX"] for r in singles if r["cit_recovery_c"] is not None]
    single_map = {r["HX"]: r["cit_recovery_c"] for r in singles}
    for i, a in enumerate(usable):
        for b in usable[i + 1:]:
            if a in TERMINAL_ALTERNATES and b in TERMINAL_ALTERNATES:
                continue
            override = a if a in TERMINAL_ALTERNATES else (b if b in TERMINAL_ALTERNATES else None)
            pair = simulate_cpht2(row, feature_row, state_row, models, {a, b},
                                  terminal_override=override, apply_mix_bias=apply_mix_bias)
            pair_gain = pair["cit"] - base_cit
            interactions.append({"hx_a": a, "hx_b": b, "pair_recovery_c": round(max(0.0, pair_gain), 4),
                                 "interaction_c": round(pair_gain - single_map[a] - single_map[b], 4)})
    return singles, interactions


# ── honest (past-only) reconstruction ────────────────────────────────────────────────────
#
# WHY THIS EXISTS
# ---------------
# Both published reconstructions are fed by today's measurement:
#   * the anchored one pins the mixed temperature to measured 1TI115 -> identity;
#   * the "unanchored" one still scales every clean ΔT by a condition factor computed from
#     TODAY's observed ΔT, and falls back to today's observed ΔT wherever no model exists.
# So its 0.37 °C error is a consistency residual, not predictive skill, and it must not be
# read as "the network model can forecast CIT". This routine rebuilds the same topology using
# ONLY information available before the timestamp (condition factors and ΔT fallbacks taken
# from the previous LAG days), which is the weakest honest test of the propagation chain.

RECONSTRUCTION_LAG_DAYS = 14
RECONSTRUCTION_MIN_HISTORY = 5


def condition_history(process: pd.DataFrame, models: dict[str, EmpiricalHXModel]) -> dict[str, dict[str, pd.Series]]:
    """Per-HX daily series of observed ΔT and observed/clean condition factor."""
    history: dict[str, dict[str, pd.Series]] = {}
    for hx in [h for b in CPHT2_BRANCHES.values() for h in b] + list(TERMINAL_ALTERNATES):
        model = models[hx]
        if not model.cold_in_tag or not model.cold_out_tag or \
                model.cold_in_tag not in process.columns or model.cold_out_tag not in process.columns:
            history[hx] = {"observed_dt": pd.Series(dtype=float), "factor": pd.Series(dtype=float)}
            continue
        cold_in = process[model.cold_in_tag].astype(float)
        observed = (process[model.cold_out_tag].astype(float) - cold_in).dropna()
        factor = pd.Series(dtype=float)
        clean = model.predict_dt_frame(process)
        if clean is not None:
            shared = clean.index.intersection(observed.index)
            usable = clean.loc[shared]
            usable = usable[usable > 0]
            if len(usable):
                factor = (observed.loc[usable.index] / usable).clip(0.0, 1.25)
        history[hx] = {"observed_dt": observed.sort_index(), "factor": factor.sort_index()}
    return history


def _past_median(series: pd.Series, timestamp, lag_days: int, min_points: int) -> float | None:
    if series is None or series.empty:
        return None
    window = series.loc[:timestamp - pd.Timedelta(days=1)].tail(lag_days)
    return float(window.median()) if len(window) >= min_points else None


def reconstruct_past_only(row: pd.Series, state_row: pd.Series,
                          models: dict[str, EmpiricalHXModel],
                          history: dict[str, dict[str, pd.Series]], timestamp,
                          lag_days: int = RECONSTRUCTION_LAG_DAYS,
                          min_points: int = RECONSTRUCTION_MIN_HISTORY) -> dict:
    """Reconstruct CIT using only pre-``timestamp`` condition information."""
    inlet = row.get("1TI225.pv")
    if inlet is None or not np.isfinite(inlet):
        return {"cit": None, "status": "MISSING_CPHT2_INLET"}
    sources = {"model_lagged_factor": 0, "observed_lagged": 0}
    weighted = total_flow = 0.0
    for path in CPHT2_BRANCHES.values():
        temp = float(inlet); branch_flow = None
        for hx in path:
            model = models[hx]
            dt = None
            if model.model is not None:
                clean = model.predict_dt(row, temp)
                factor = _past_median(history[hx]["factor"], timestamp, lag_days, min_points)
                if clean is not None and clean > DEGENERATE_CLEAN_DT_C and factor is not None:
                    dt = clean * factor
                    sources["model_lagged_factor"] += 1
            if dt is None:
                dt = _past_median(history[hx]["observed_dt"], timestamp, lag_days, min_points)
                if dt is not None:
                    sources["observed_lagged"] += 1
            if dt is None:
                return {"cit": None, "status": f"NO_PAST_INFORMATION_FOR_{hx}"}
            temp += dt
            if branch_flow is None and model.cold_flow_tag:
                branch_flow = row.get(model.cold_flow_tag)
        flow = float(branch_flow) if branch_flow is not None and np.isfinite(branch_flow) and branch_flow > 0 else 0.0
        weighted += temp * flow; total_flow += flow
    if total_flow <= 0:
        return {"cit": None, "status": "NO_BRANCH_FLOW"}
    mixed = weighted / total_flow
    terminal = active_terminal(state_row)
    model = models.get(terminal)
    dt = None
    if model is not None and model.model is not None:
        clean = model.predict_dt(row, mixed)
        factor = _past_median(history[terminal]["factor"], timestamp, lag_days, min_points)
        if clean is not None and clean > DEGENERATE_CLEAN_DT_C and factor is not None:
            dt = clean * factor
            sources["model_lagged_factor"] += 1
    if dt is None:
        dt = _past_median((history.get(terminal) or {}).get("observed_dt"), timestamp, lag_days, min_points)
        if dt is not None:
            sources["observed_lagged"] += 1
    if dt is None:
        return {"cit": None, "status": "NO_PAST_INFORMATION_FOR_TERMINAL"}
    return {"cit": round(mixed + dt, 4), "status": "OK", "calculated_mixed_c": round(mixed, 4),
            "active_terminal": terminal, "step_sources": sources}


# ── enumerated joint sets (for the what-if selector) ─────────────────────────────────────
#
# The workbench lets an engineer pick the exchangers a maintenance window can actually take.
# Adding single-HX recoveries would double-count the same heat, and the browser must not run
# physics, so every set the page can offer is simulated HERE with the whole set restored at once
# and published. Sets larger than MAX_JOINT_SET_SIZE are not enumerated (combinatorics), and the
# page says so instead of quietly summing.

MAX_JOINT_SET_SIZE = 3


def joint_sets(row: pd.Series, feature_row: pd.Series, state_row: pd.Series,
               models: dict[str, EmpiricalHXModel], singles: list[dict],
               max_size: int = MAX_JOINT_SET_SIZE) -> list[dict]:
    """Joint ΔCIT for every cleanable combination up to ``max_size`` exchangers."""
    from itertools import combinations

    base = simulate_cpht2(row, feature_row, state_row, models, apply_mix_bias=False)
    base_cit = base.get("cit")
    if base_cit is None:
        return []
    single_gain = {item["HX"]: item["cit_recovery_c"] for item in singles
                   if item.get("cit_recovery_c") is not None}
    candidates = [item["HX"] for item in singles if item["HX"] in single_gain]

    rows = []
    for size in range(1, max_size + 1):
        for combination in combinations(candidates, size):
            terminals = [hx for hx in combination if hx in TERMINAL_ALTERNATES]
            if len(terminals) > 1:
                continue                       # only one terminal shell can be in service
            result = simulate_cpht2(row, feature_row, state_row, models, set(combination),
                                    terminal_override=terminals[0] if terminals else None,
                                    apply_mix_bias=False)
            joint = result.get("cit")
            if joint is None:
                continue
            gain = float(joint - base_cit)
            additive = float(sum(single_gain[hx] for hx in combination))
            rows.append({
                "hx_set": sorted(combination),
                "k": size,
                "joint_cit_recovery_c": round(max(0.0, gain), 4),
                "additive_sum_c": round(additive, 4),
                "interaction_c": round(gain - additive, 4),
                "additive_overstatement_pct": (round((additive - gain) / additive * 100, 1)
                                               if additive > 0 else None),
                "degraded_steps": len(result.get("degraded_steps") or []),
                # Restoring an exchanger cannot physically lower CIT. When the simulation says it
                # does, the condition factors were evaluated outside their training domain: the
                # published value is clipped at zero, and the fact is flagged rather than hidden.
                "non_physical_raw_gain": bool(gain < -1e-6),
            })
    return rows
