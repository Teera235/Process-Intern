# CPHT Series-Network Fouling Decision Support

**Status:** Technical design / engineering review required  
**System boundary:** Read-only decision support; no DCS write-back or automatic scheduling  
**Primary assets:** CPHT heat-exchanger network, CIT to F101, active terminal E113A or E112C  
**Implementation basis:** Existing `src/network/hybrid.py`, immutable dashboard snapshots, and candidate `hybrid_network_model.json`

## 1. Decision statement

The system must help a refinery engineer answer five separate questions without treating them as one model:

1. Is the observed loss caused by fouling, instrumentation, operating mode, feed conditions, or flow redistribution?
2. What is the **marginal** CIT effect of restoring one HX under the current network state?
3. What is the **joint** CIT effect of restoring a feasible set of HX, including interaction and double-count prevention?
4. What F101 fuel, constraint, and economic consequence follows from the CIT range?
5. Is the evidence strong enough to investigate, plan a cleaning window, or retain the current fallback?

The current repository remains an engineering analytical prototype. Candidate network outputs are not plant-approved cleaning instructions. A failed or missing gate must produce `INVESTIGATE — DO NOT SCHEDULE`, never a fabricated recommendation.

## 2. Physical topology and causal boundary

### 2.1 Current CPHT-2 representation

| Path | Ordered cold-side propagation |
|---|---|
| `branch_15` | E103AB → E104 → E105AB |
| `branch_16` | E106AB → E107AB → E108AB → E109AB |
| `branch_17` | E110ABC → E111 → E112AB |
| Terminal alternate | E113A **or** E112C after branch mixing |

For exchangers in series, the outlet of exchanger `i` is the inlet of exchanger `i+1`. For parallel branches, branch outlet temperatures must be mixed on a mass/heat-capacity basis before the active terminal. Therefore, single-HX recoveries cannot be summed to estimate a multi-HX plan.

### 2.2 Required causal ordering

```text
source tags + operating state
        ↓
data quality / reconciliation
        ↓
clean-state model for each HX
        ↓
ordered branch propagation
        ↓
flow-weighted branch mixing
        ↓
active terminal propagation
        ↓
CIT counterfactual distribution
        ↓
F101 duty/fuel consequence
        ↓
feasible cleaning schedule + human review
```

A downstream HX response is conditional on the upstream counterfactual inlet. Mode/configuration is a confounder and must be identified before fouling is inferred.

## 3. Engineering basis and equations

### 3.1 Measured heat balance

For side `s` of exchanger `i`:

\[
Q_{i,s}=\dot m_{i,s}\,\bar C_{p,i,s}\,(T_{out,i,s}-T_{in,i,s})
\]

Cold- and hot-side duties should agree within an approved tolerance after unit conversion, density/property evaluation, and measurement uncertainty are considered. If only volumetric flow is available, mass flow is:

\[
\dot m=\rho(T, composition)\,\dot V
\]

**Gate:** Do not present an energy-balance closure as approved when density, composition, flow allocation, or side temperatures are assumed. Label it `ASSUMPTION` or `NO DATA`.

### 3.2 LMTD, UA, and fouling resistance

For a valid temperature arrangement:

\[
\Delta T_{lm}=\frac{\Delta T_1-\Delta T_2}{\ln(\Delta T_1/\Delta T_2)}
\]

\[
UA_{app}=\frac{Q}{F\Delta T_{lm}}
\]

With approved area `A` and correction factor `F`:

\[
R_f=\frac{1}{U_{dirty}}-\frac{1}{U_{clean}}
=A\left(\frac{1}{UA_{dirty}}-\frac{1}{UA_{clean}}\right)
\]

Until exchanger area, pass arrangement, property basis, and `F` are approved, the system may show `apparent UA` or relative clean performance, but must not claim an approved absolute fouling resistance.

### 3.3 Empirical clean-state performance

For HX `i`, estimate clean cold-side rise under operating context `x_t`:

\[
\widehat{\Delta T}^{clean}_{i,t}=f_i(x_t)
\]

The current candidate implementation compares chronological Ridge and HistGradientBoosting models trained on rows classified as relatively clean (`U_relative ≥ 0.90`) and valid operating states. A condition factor is:

\[
c_{i,t}=clip\left(\frac{\Delta T^{obs}_{i,t}}
{\widehat{\Delta T}^{clean}_{i,t}},0,1.25\right)
\]

This ratio is a screening indicator, not proof of deposit fouling. Sensor bias, bypass, hot-side limitation, phase/property changes, and maldistribution can create the same signal.

### 3.4 Series propagation

For ordered HX `i` in branch `b`:

\[
T^{out}_{i,t}=T^{in}_{i,t}+\Delta T_{i,t}
\]

\[
T^{in}_{i+1,t}=T^{out}_{i,t}
\]

Current-state propagation uses:

\[
\Delta T_{i,t}=c_{i,t}\widehat{\Delta T}^{clean}_{i,t}
\]

A clean counterfactual for selected set `S` replaces the factor for `i∈S` with 1 while propagating the changed inlet through all downstream models.

### 3.5 Parallel mixing

Preferred heat-capacity mixing:

\[
T_{mix}=\frac{\sum_b \dot m_b\bar C_{p,b}T^{out}_b}
{\sum_b \dot m_b\bar C_{p,b}}
\]

If heat capacities are equivalent and only flow is available, a flow-weighted approximation is permissible:

\[
T_{mix}\approx\frac{\sum_b \dot V_bT^{out}_b}{\sum_b \dot V_b}
\]

The existing model applies a measured mixed-temperature correction. That correction must be displayed as reconciliation evidence, bounded by an engineering threshold, and never interpreted as recovered heat. A large or drifting correction is an `INVESTIGATE` condition.

### 3.6 Active terminal and CIT

\[
CIT=T_{mix}+\Delta T_{terminal}
\]

Only the physically active terminal may support a current cleaning recommendation. A simulation that overrides E113A/E112C is an **alternate-routing scenario**, not a like-for-like clean-one-HX intervention, and must be labeled separately.

### 3.7 Marginal and joint recovery

For current state `X` and restored set `S`:

\[
\Delta CIT(S)=CIT(X,S)-CIT(X,\varnothing)
\]

For a pair `a,b`:

\[
I_{a,b}=\Delta CIT(\{a,b\})-\Delta CIT(\{a\})-\Delta CIT(\{b\})
\]

- `I < 0`: additive ranking overstates the joint benefit.
- `I > 0`: complementary recovery exists.
- `I ≈ 0`: approximately additive only under the evaluated state.

Ranking must use joint simulation for the proposed set, not `sum(single gains)`.

### 3.8 F101 consequence

For positive CIT recovery:

\[
\Delta Q_{F101}\approx \dot m_{crude}\bar C_p\Delta CIT
\]

Avoided fuel rate is approximately:

\[
\Delta \dot m_{fuel}=\frac{\Delta Q_{F101}}
{\eta_{furnace}\,LHV_{fuel}}
\]

The sign convention is: higher recovered CIT reduces required F101 absorbed duty for the same coil outlet target. This relationship must be cross-checked against FI028/fuel measurements and operating constraints. Fuel price, efficiency, LHV, run length, and production basis are assumptions until approved.

## 4. Hypothesis and experiment registry

Each experiment must preserve a timestamped dataset split, configuration state, code revision, parameters, output artifact, and acceptance decision.

| ID | Hypothesis / objective | Experiment | Primary metric and proposed gate | Safe fallback |
|---|---|---|---|---|
| H01 | Topology propagation is more reliable than independent additive HX gains. | Compare joint topology predictions with an additive baseline on confirmed post-clean events and leave-out operating windows. Include same-branch, cross-branch, and terminal cases. | Event MAE and bias; topology must improve MAE over additive baseline and show stable interaction signs. No operational promotion with fewer than 5 eligible confirmed events. | Show singles as `CANDIDATE`; prohibit plan-level sum. |
| H02 | A clean-trained empirical model separates operating-condition effects from degradation better than a fixed clean delta-T. | Chronological model comparison: median/persistence, Ridge, HGB, and an ε-NTU candidate when geometry/properties exist. Split by time, never random shuffle. | HX test MAE ≤ baseline and ≤ approved engineering tolerance; current code uses 5 °C candidate threshold. Require coverage across feed/mode envelope. | Per-HX `INSUFFICIENT` / measured delta-T only. |
| H03 | Explicit upstream-inlet propagation reduces downstream attribution error. | For each series path, compare (A) downstream model evaluated at measured inlet and (B) model evaluated at propagated counterfactual inlet. Validate around upstream changes/cleanings. | Reduced downstream residual bias and no implausible temperature crossover/negative duty. | Do not assign downstream CIT gain; label path `INVESTIGATE`. |
| H04 | Parallel flow split materially changes marginal CIT recovery. | Sweep feasible branch flows under constant total throughput; then compare with observed naturally occurring flow-shift windows. Use heat-capacity weighting where properties permit. | Sensitivity curve, balance closure, and stable direction within observed envelope. Extrapolation outside envelope is blocked. | Freeze measured split and state `NO FLOW OPTIMIZATION`. |
| H05 | Operating mode/configuration explains some apparent fouling signals. | Stratify residuals by NORMAL, OFF, BYPASS, PARALLEL, SUBSTITUTE_ACTIVE, crude/feed class, throughput band, and terminal selection. | Residual/misclassification rate by stratum; no accepted fouling flag in unidentified mode. | `MODE UNKNOWN — INVESTIGATE`. |
| H06 | Confirmed cleaning produces a measurable causal recovery beyond concurrent process changes. | Matched-window or difference-in-differences analysis using pre/post windows, matched throughput/feed/mode, upstream/downstream controls, sensor-health checks, and washout exclusion. | Eligible-event count, measured CIT/HX recovery, CI, MAE and bias against counterfactual. Current exporter gate is n≥5 and MAE≤2.5 °C. | Event remains `SIGNAL_INFERRED`; no cleaning efficacy claim. |
| H07 | Fouling evolution is predictable enough to support a time-to-threshold range. | Walk-forward compare persistence, robust linear, asymptotic, power-law, and GP/state-space candidates by HX and mode. Use cleaning resets only when confirmed. | Forecast MAE/coverage vs persistence; calibrated 80/95% interval coverage; stable crossing-time distribution. | Persistence/no RUL; show `NO APPROVED THRESHOLD`. |
| H08 | Uncertainty-aware ranking avoids false certainty. | Bootstrap model residuals and confirmed events; Monte Carlo sensor, flow, Cp, efficiency, cost, and fouling-rate uncertainty. Re-run full network for each draw. | Median, P10/P90 ΔCIT and fuel; probability of positive net value; calibration backtest. | Deterministic value shown only as `ASSUMPTION`; no schedule. |
| H09 | Network-predicted CIT recovery maps to measurable F101 fuel reduction. | Regress/energy-balance FI028 or approved fuel signal against CIT, throughput, COT, feed, excess O₂, efficiency proxies, and mode. Validate on clean events and natural CIT changes. | Out-of-time incremental fuel MAE, sign stability, energy-consistency residual, baseline improvement. | Report thermal-duty range only; economics `BLOCKED`. |
| H10 | Robust moving-window scheduling outperforms naive worst-condition ranking. | Compare naive condition rank, marginal-CIT rank, deterministic schedule, and scenario-robust schedule under TAM, online isolation, crew, downtime, CIT/furnace, and interaction constraints. | Expected and P10 NPV/fuel saving, violations, regret, false-clean cost. Zero hard-constraint violations. | Existing reduced-form scheduler; `scheduler_replacement_allowed=false`. |
| H11 | A false-positive-aware decision rule prevents unnecessary cleaning. | Cost-sensitive threshold study using confirmed true/false findings and inspection outcomes; compare fixed score with probability-of-benefit threshold. | Expected loss with false-clean, missed-clean, downtime, and safety costs; minimum precision/PPV approved by engineering. | Recommend inspection/data validation, not cleaning. |
| H12 | Mix correction and virtual sensors remain bounded and auditable. | Sensor holdout tests, drift monitoring, balance residual analysis, and comparison of raw/reconciled/virtual values. | Correction magnitude/drift gate, holdout MAE, uncertainty interval; reason code for every substitution. | Use raw valid measurements or mark network unavailable. |

### 4.1 Experiment strata

Every applicable hypothesis should be tested across:

- throughput bands and crude/feed classes;
- seasonal/ambient bands where relevant;
- active terminal E113A versus E112C;
- normal, bypass, parallel, substitute, startup/shutdown, and unknown states;
- same-branch versus cross-branch cleaning sets;
- low/medium/high data-quality windows;
- recently cleaned, mature fouling, and suspected sensor-fault periods.

A global pass must not hide a failed high-risk stratum.

## 5. Uncertainty model

### 5.1 Sources

1. Sensor random error, bias, drift, and timestamp alignment.
2. Density/Cp/property uncertainty and flow allocation.
3. Clean-state label uncertainty.
4. Model residual and extrapolation uncertainty.
5. Configuration and terminal uncertainty.
6. Cleaning efficacy and duration uncertainty.
7. Furnace efficiency/LHV and price uncertainty.
8. Future fouling-rate and production uncertainty.

### 5.2 Required scenario output

For scenario/set `S`, publish at minimum:

- `delta_cit_c`: median, P10, P90;
- `f101_duty_reduction_mw`: median, P10, P90, or `NO DATA`;
- `fuel_reduction`: range with unit and assumptions, or `BLOCKED`;
- `net_value`: range and basis, or `BLOCKED`;
- probability of positive CIT recovery;
- probability of violating each constraint;
- evidence status and extrapolation flags.

Do not collapse uncertainty into one confidence score without retaining its components.

## 6. Acceptance gates and recommendation state machine

### 6.1 Gate order

1. **Snapshot gate** — immutable published snapshot, one generation ID, schema valid.
2. **Freshness gate** — data timestamp within approved latency.
3. **Data-quality gate** — required tags available; substitutions and reconciliation bounded.
4. **Mode gate** — branch split, bypass state, and active terminal identified.
5. **HX model gate** — per-asset clean model accepted and in-domain.
6. **Network gate** — validation rows/MAE/bias pass. Current exporter uses `n≥90` and `MAE≤1 °C` as candidate criteria.
7. **Cleaning-event gate** — confirmed-event validation passes. Current exporter uses `n≥5` and `MAE≤2.5 °C`.
8. **Consequence gate** — furnace/fuel mapping validated or explicitly blocked.
9. **Feasibility gate** — isolation/TAM/crew/process constraints approved.
10. **Human approval gate** — named engineer reviews evidence and assumptions.

Current exporter operational selection is permitted only when network validation, event validation, and at least 10 accepted asset models pass. Even then, this design requires explicit engineering approval before a plant recommendation.

### 6.2 State machine

| Gate condition | UI status | Allowed action |
|---|---|---|
| Artifact missing | `NO DATA` | Re-run validated pipeline; inspect publication log. |
| Snapshot/data/mode gate fails | `INVESTIGATE` | Validate tags/configuration. |
| Models available but acceptance incomplete | `CANDIDATE` | Review scenario only; no schedule. |
| Physical/consequence assumption unapproved | `ASSUMPTION` | Sensitivity review; block savings claim. |
| Furnace or operating margin binding | `CONSTRAINT` | Escalate to process/operations review. |
| All analytical gates pass, no human approval | `CANDIDATE` | Prepare recommendation package. |
| Analytical gates + documented engineer approval | `APPROVED` | Human-controlled planning only. |

`overall_acceptance_passed=false` or `scheduler_replacement_allowed=false` always forces `INVESTIGATE — DO NOT SCHEDULE` in the dashboard recommendation block.

## 7. Recommendation computation

### 7.1 Candidate generation

1. Remove HX unavailable in the current topology/mode.
2. Separate active-terminal cleaning from alternate-terminal routing experiments.
3. Enumerate feasible singles and selected pairs/sets; use branch-aware pruning to control combinatorics.
4. Run complete topology propagation for every set and every uncertainty draw.
5. Evaluate F101 consequence only if its gate passes.
6. Apply cleaning feasibility, downtime, TAM, and furnace constraints.
7. Rank feasible sets by robust objective; retain the fallback and reason codes.

### 7.2 Illustrative robust objective

\[
\min_{schedule}\ E[C_{fuel}+C_{clean}+C_{downtime}+C_{risk}]
+\lambda\,CVaR_{\alpha}(C_{total})
\]

Subject to approved constraints such as:

- allowed cleaning windows and isolation feasibility;
- crew/resource limits;
- minimum CIT/furnace margin during execution;
- mutually exclusive terminal configuration;
- minimum run length/payback;
- chance constraints on process-limit violation.

No optimizer may invent an unapproved limit. Missing limits make the optimization `BLOCKED`, not unconstrained.

## 8. Artifact and lineage contract

### 8.1 Candidate artifact

`hybrid_network_model.json` should remain optional for snapshot publication until its schema is stabilized. If present, it must be copied into the same immutable snapshot and decorated with the snapshot `_meta` like every other dashboard artifact.

Required top-level fields from the existing exporter:

- `schema_version`, `generated_at`, `data_as_of`, `scope`, `method_status`;
- `selected_operational_method`, `scheduler_replacement_allowed`;
- `network_validation`, `cleaning_event_validation`, `model_coverage_gate`;
- `overall_acceptance_passed`, `hx_models`;
- `latest_network`, `single_hx_counterfactuals`, `pairwise_interactions`;
- `datasheet_diagnostics`, `warnings`, `plots`.

### 8.2 Additional future fields

Before operational promotion, add versioned fields for:

- property basis and units;
- uncertainty distributions and interval levels;
- mode/terminal confidence;
- mix-reconciliation magnitude and gate;
- extrapolation flags per HX;
- constraint IDs and approval records;
- scenario IDs and selected HX sets;
- furnace/economic assumption IDs;
- evidence IDs linking events, tags, models, and reviewer decisions.

### 8.3 Immutability

Interactive scenarios must be transient or stored separately as user-created review records. They must never overwrite a published snapshot or its analytical artifacts.

## 9. Dashboard design

The first implementation should add a monochrome `NETWORK EVIDENCE / SCENARIO` panel without pretending that absent artifacts exist.

### 9.1 Mandatory content

1. `READ-ONLY DECISION SUPPORT` banner.
2. Method stamp: `CANDIDATE`, `INVESTIGATE`, or `NO DATA`.
3. Snapshot generation ID and data-as-of timestamp.
4. Gate table: network, cleaning event, model coverage, overall acceptance, scheduler replacement.
5. Physical branch paths and active terminal.
6. Base simulated CIT, mixed temperature, and mix correction with units.
7. Single-HX marginal CIT table with model status.
8. Pair interaction table using signed values and line/hatch patterns, not color.
9. Warnings, assumptions, and explicit fallback.
10. Decision pole: `INVESTIGATE — DO NOT SCHEDULE` unless all applicable gates and reviewer approval exist.

### 9.2 Missing artifact behavior

If `hybrid_network_model.json` is absent:

- render a dotted `NO DATA` panel;
- state that the validated pipeline must be re-run/published;
- do not derive values from other artifacts in the browser;
- keep the rest of the dashboard usable.

### 9.3 Accessibility

Use semantic table/button structures, visible focus, minimum 44 px targets, explicit units, text status labels, and reduced-motion support. Monochrome styling follows `DESIGN.md`; status is never encoded by gray shade alone.

## 10. Safety and security controls

- No DCS/PLC/OPC write path, setpoint output, or automatic work-order creation.
- Backend artifact resolution accepts only the basename and verifies the resolved file remains inside the published snapshot.
- Validate JSON shape and numeric finiteness before rendering or using a scenario.
- Treat free text, artifact content, and imported files as untrusted; escape output and avoid dynamic HTML injection.
- Preserve immutable snapshots, generation IDs, hashes, and run manifests.
- Never expose secrets, raw credentials, or unrestricted filesystem paths.
- Log scenario inputs, model/version IDs, result status, and reviewer outcome without logging sensitive credentials.
- High-impact engineering approval remains outside automated model execution.

## 11. Implementation phases

### Phase A — Evidence visibility (current scope)

- Load `hybrid_network_model.json` optionally from the selected immutable snapshot.
- Render gates, topology, marginal recoveries, interactions, warnings, and fallback in mono UI.
- Keep scheduler replacement disabled and scenarios read-only.
- Add schema/smoke regression coverage and validate existing network tests.

### Phase B — Experiment framework

- Add experiment registry and reproducible data splits.
- Implement causal cleaning-event validation and uncertainty bootstrap.
- Add mix-correction and extrapolation gates.
- Keep all outputs candidate.

### Phase C — Furnace consequence

- Approve property/furnace assumptions and validate FI028 mapping.
- Publish duty/fuel intervals with evidence IDs.
- Add economic sensitivity, not a single unqualified saving.

### Phase D — Robust planning pilot

- Encode approved feasibility/maintenance constraints.
- Shadow-test robust schedule against existing planner.
- Require engineer sign-off and post-action measurement.

### Phase E — Controlled operationalization

- Formal MOC, model governance, alarm/monitoring, rollback, cybersecurity, training, and periodic revalidation.
- Remain advisory unless a separate approved control-system project is commissioned.

## 12. Verification criteria for Phase A

1. Existing immutable snapshot flow and required artifacts still validate.
2. Dashboard loads normally when hybrid artifact is present, absent, malformed, or partial.
3. Absent/failed evidence cannot display `CLEAN NOW`, `APPROVED`, or scheduler replacement.
4. Branch order, terminal, units, model status, and signed pair interaction are visible.
5. The UI never sums marginal recoveries as a plan estimate.
6. Candidate values are traceable to snapshot generation and data timestamp.
7. Targeted network/dashboard tests pass, HTML/JS parses, and `git diff --check` is clean.

## 13. Evidence basis

The approach combines standard heat-exchanger energy/LMTD/fouling-resistance theory with the local research set and SmartPM concept references reviewed for this project. The local papers cover Ebert–Panchal fouling behavior, operating-condition effects, flow-velocity/cleaning optimization, moving-window scheduling, multi-scenario uncertainty, and clean-trained virtual sensing. Relevant source files include:

- `01_Wilson_Twenty-years-of-Ebert-and-Panchal_F.pdf`
- `1-s2.0-S0098135418310664-main.pdf`
- `1-s2.0-S0263876207731167-main.pdf`
- `1-s2.0-S0360544216306636-main.pdf`
- `Cleaning_Schedule_Optimization_of_Heat_Exchanger_N.pdf`
- `applsci-13-00604-v2.pdf`
- `sensors-25-04936-v3 (1).pdf`

These references support the method classes; they do not validate Bangchak Plant 3 parameters. Plant-specific promotion depends on confirmed topology, measurements, cleaning records, properties, constraints, and engineering approval.
