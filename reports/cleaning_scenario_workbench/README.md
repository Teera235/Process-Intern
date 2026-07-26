# CPHT Cleaning Scenario Workbench — Clean vs No-Clean on the Preheat Network

**Deliverable:** `dashboard/scenario.html` (engineer-facing page) + `pipeline/export_cleaning_scenarios.py` → `cleaning_scenarios.json`
**Concept reference:** HTRI SmartPM comparison view (reconciliation → simulation → cleaning)
**Report date:** 2026-07-26
**Status of every number:** `CANDIDATE` — read-only decision support, not a cleaning instruction.

---

## 1. What an engineer can now answer in one screen

| Question | Where it is answered | Today's figure |
|---|---|---|
| If we clean **nothing**, where does CIT go? | *เปรียบเทียบ CIT: ล้าง vs ไม่ล้าง* | −21.6 °C in one year (0.0592 °C/day, summed measured per-HX rates) |
| If we follow the existing plan, what do we keep? | same chart, both curves re-based to today's CIT | ≈ **22 °C** difference at the 1-year mark (plan 246.3 °C vs do-nothing 224.2 °C) |
| Which five exchangers deserve attention first? | *5 อันดับแรกที่ควรจัดการ* | 1 E113A · 2 E104 · 3 E101AB · 4 E110ABC · 5 E102 |
| What does each clean give back in engineering units? | per-HX card + *ผลของการล้างต่อ Q และ U* | e.g. E104: ΔCIT 2.94 °C (1.6–3.3), ΔQ 2,716 kW, 9.9 M฿/yr, payback 10.9 d |
| Who is affected downstream if we clean this one? | *ผลกระทบเชิงเครือข่าย* | branch order + downstream list per HX, plus the joint-vs-additive gap |
| Why should I believe it? | *ด่านตรวจของโมเดล* + *สมการและงานวิจัยอ้างอิง* | gates shown as pass/fail chips; 9 equations + 6 traceable papers |
| How do I bring in new data? | *อัปเดตข้อมูล* | file check → preview only; numbers change only after a full validated pipeline run publishes a new generation |

---

## 2. Engineering basis (nothing on the page is a typed-in constant)

| # | Quantity | Relation used |
|---|---|---|
| 1 | Cold-side duty | `Q = ṁ·Cp̄·(T_out − T_in)`, `ṁ = ρ(T,SG)·V̇` (Cp, ρ from the crude correlation at stream mean T) |
| 2 | Driving force | `ΔT_lm = (ΔT₁ − ΔT₂)/ln(ΔT₁/ΔT₂)` |
| 3 | Performance | `UA_app = Q/(F·ΔT_lm)`, reported as `U_rel = UA_dirty/UA_clean` (absolute area/F not approved) |
| 4 | Fouling resistance | `R_f = 1/U_dirty − 1/U_clean` (relative indicator) |
| 5 | Condition factor | `c_i = clip(ΔT_obs/ΔT̂_clean, 0, 1.25)` |
| 6 | Series propagation | `T_out,i = T_in,i + c_i·ΔT̂_clean,i`, `T_in,i+1 = T_out,i` — this is why cleaning one shell lifts everything downstream |
| 7 | Branch mixing | `T_mix = Σ(ṁ_b·Cp̄_b·T_b)/Σ(ṁ_b·Cp̄_b)` |
| 8 | Duty recovered by a clean | `ΔQ_i = ṁ_i·Cp̄_i·(ΔT̂_clean,i − ΔT_obs,i)` |
| 9 | Furnace consequence | `ΔQ_F101 ≈ ṁ_crude·Cp̄·ΔCIT`, `Δṁ_fuel = ΔQ_F101/(η·LHV)` |

**Fouling growth** is taken from the **measured** per-run rate (°C/day for CIT, ΔU_rel/day for performance), not from an assumed deposition law. The Ebert–Panchal threshold family (film temperature / wall shear dependence) is cited as the *reference model class* that explains the shape of those rates; its plant-specific parameters are not approved here, so they are not used. References shipped inside the artifact (files verified to exist on disk by test): Wilson/Ishiyama/Polley (threshold fouling), Ishiyama et al. (network cleaning scheduling), Coletti & Macchietto (distributed fouling dynamics), Energy 2016 (energy/CO₂ consequence), CACE 2018 (scheduling under uncertainty), HTRI SmartPM info sheet.

---

## 3. Modelling decisions that keep the comparison honest

| Decision | Why |
|---|---|
| Both curves start at **the same measured CIT** (`CIT_plan(t) = CIT_now − [deficit(t) − deficit(0)]`) | the scheduler publishes an absolute trajectory whose day 0 already carries the existing deficit; plotted raw it started at 237.4 °C and the plan looked *worse* than doing nothing at t = 0 |
| Horizon capped at **365 days** | the do-nothing line is a linear extrapolation of a measured rate; the scheduler's own horizon spans several TAM cycles, where the same extrapolation produced physically meaningless CIT (≈116 °C) |
| Ranking = (ΔCIT + ΔQ/1000) × evidence weight × effort weight × measured bonus | a large ΔCIT built on a within-noise signal, or one that can only be done at TAM, is not the best next action; pure ΔCIT ranking hid both |
| Standby terminal shell (`E112C`, ΔCIT 9.37 °C) **excluded** from the top-5 | restoring a standby shell is an alternate-routing scenario (design doc §3.6), not a like-for-like clean; it is listed separately with that wording |
| Per-HX ΔCIT comes from the **unanchored** single-HX network counterfactual, else the measured economics gain | the anchored simulation forces every non-terminal recovery to zero; each event in the plan table now shows `cit_gain_basis` so the origin is visible |
| Additive total is shown as an **upper bound** next to the joint simulation | additive 21.0 °C vs joint 6.3 °C at k=5 (52.4 % overstatement, non-monotonic) — the defensible figure is headroom-capped at 12.3 °C / 50.9 M฿ |
| Missing inputs render “—”, never 0 | three of the top five have no usable cold-flow tag, so their ΔQ is genuinely unknown |

---

## 4. Integrity properties

* The page **fail-closes**: it calls `/api/snapshot-status` first and refuses to request any artifact unless a fully verified snapshot is being served (test asserts the gate precedes the fetch).
* Nothing is recomputed in the browser — no physics, no statistics; the page only formats one artifact.
* The exporter reads **only same-generation artifacts** and runs as the **last** POST step of `pipeline/run_all.py`, after economics, the network model and the CIT simulation (test asserts this ordering).
* Data-update actions use the transient endpoints (`/api/run` preview, `/api/run-full`); neither writes a publishable artifact.
* Decision pole is derived from the gates, so while `overall_acceptance_passed = false` every card is stamped **INVESTIGATE — DO NOT SCHEDULE**.
* The anonymized demo build ships the page with `window.__DEMO__` (no backend ⇒ no verification service) and the update controls switched off.

---

## 5. Verification

| Check | Result |
|---|---|
| Full pipeline | exit 0, all 28 steps OK, `cleaning_scenarios.json` published in the snapshot |
| Serving | `GET /data/cleaning_scenarios.json` → 200 from the verified snapshot (404 before publication, by design) |
| Tests | `tests/test_cleaning_scenarios.py` 15 tests (physics helpers, ranking rules, artifact schema, fail-closed page, pipeline ordering, demo build); full suite green |
| Static | `node --check` on the inline script, `compileall`, `git diff --check` |
| Render | headless Chrome screenshot of `/scenario.html` renders all seven sections with live values |

---

## 6. Known limits (stated on the page as well)

1. The network acceptance gate **fails** (mix correction max 6.86 °C > 5 °C bound), so the workbench ranks and explains — it does not schedule.
2. `ΔQ` is unavailable where a per-HX cold-flow tag is missing.
3. The do-nothing line assumes fouling continues at the current campaign's rate with no operational change (throughput, crude slate, bypass).
4. Cleaning is assumed to restore the clean-baseline model (`U_rel → 1.0`); partial cleans are not modelled.
5. Cleaning cost and the 0.74 MMBTU/D/KBD/°C energy constant remain unvalidated plant assumptions and are disclosed as such.
