# CPHT Decision Support — Closing the Evidence Gaps

**Generation under review:** `cpht-20260726_224022` (31 artifacts, publication verified, all pipeline steps OK)
**Report date:** 2026-07-26
**Scope:** Read-only engineering decision support. No DCS write-back, no automatic scheduling.
**Status of every analytical output:** `CANDIDATE` — not plant-approved.

This round attacked the five things that stood between the workbench and a defensible cleaning
decision. Four of them turned out to be **data or single-component defects, not modelling
choices** — and one of them showed that the previously reported model skill was not skill at all.

---

## 1. Executive summary

| Question | Answer today | Changed by this work? |
|---|---|---|
| Does the network model predict CIT? | **No.** With same-day measurements withheld, MAE is **1.63 °C** vs persistence **0.70 °C**. | Yes — this was previously reported as 0.37 °C "beating persistence" |
| Why did the mix-reconciliation gate fail? | 91.7 % of the correction is a **header-vs-branch instrument offset** (median +0.72 °C); the multi-degree excursions came from **one broken per-HX model** | Yes — root-caused and fixed; max correction 6.86 → **3.91 °C** (now inside bound) |
| Can cleaning efficacy be validated? | **Not yet:** only **1 of 26** events is attributable to a single exchanger. Confirming 4 uncertain records reaches the n≥5 threshold | Yes — the old 3.27 °C MAE was a wrong comparison, not a model failure |
| Is the money constant right? | **No.** Three independent tests give **0.36–0.51** vs the plant's **0.74** → published savings are likely **1.5–2× optimistic** | Yes — first test of the constant against fuel data |
| Why was ΔQ blank for three of the top five? | Not missing tags — a **missing clean-ΔT reference**. Now modelled for 11 exchangers; the rest get a labelled thermodynamic bound | Yes |
| Can an engineer test their own cleaning set? | Yes — **287 pre-simulated sets** (up to 3 exchangers), looked up, never summed | New |

Net effect: the system says **less** than it did, and everything it still says is traceable to a
measurement, a simulation, or an explicitly labelled bound.

---

## 2. Finding 1 — The reconstruction was measurement-fed, not predictive

The published simulation anchors the mixed temperature to measured `1TI115` (identity by
construction). The "unanchored" variant that replaced it in the gate still

* scaled every clean ΔT by a condition factor computed from **today's** observed ΔT, and
* fell back to **today's** observed ΔT wherever no per-HX model exists.

Measured share of steps fed by same-day data: **100 % (median)**. So its 0.34 °C residual is a
consistency check, not skill.

**New test (`reconstruct_past_only`)** rebuilds the same topology using only information from the
previous 14 days:

| Metric | Value |
|---|---|
| MAE | **1.63 °C** |
| bias | −0.10 °C |
| p95 / max abs error | 5.01 / 7.77 °C |
| persistence MAE | **0.70 °C** |
| beats persistence | **No** |

Consequences now published and enforced:

* `cit_uncertainty_floor_c = 1.63 °C` travels with every per-HX ΔCIT. A gain smaller than the
  floor is flagged (`within_model_error`) and down-weighted in the ranking — E102's 1.37 °C is
  flagged today.
* The network gate now requires the past-only reconstruction to beat persistence, so it fails for
  the right reason.
* The network is used to **rank and explain**, never to forecast CIT.

---

## 3. Finding 2 — The mix-correction failure was one broken model plus an instrument offset

`E108AB`'s clean-ΔT model predicted **≈0 °C** while the plant measured a **21.6 °C** rise
(2026-01-28 → 02-09). The simulator trusted the model, deleted that rise from `branch_16`, and
after flow weighting (27 % share) it surfaced as the **6.86 °C** mix correction the gate failed on.

Fixes in `src/network/hybrid.py`:

* a clean-ΔT prediction ≤ 0.5 °C against a measured rise is treated as a **broken prediction**:
  the step falls back to the measurement, the row is counted in `degraded_rows` (15 of 365), and
  `dt_source` records what happened at every step;
* that exchanger's counterfactual recovery is published as **null**, not `0.0` — `0.0` reads as
  "cleaning this exchanger gains nothing", a claim the model cannot make.

New `mix_reconciliation.json` attributes the remaining correction using the fact that every branch
outlet is measured on its own:

| Component | Median \|·\| | Max \|·\| | Share of \|correction\| |
|---|---|---|---|
| Header vs its own branches (instrument) | 0.76 °C | 3.91 °C | **91.7 %** |
| Simulation vs measured branch outlets (propagation) | 0.00 °C | 5.76 °C | 9.4 % |

Two model-free checks came with it: **14 of 365 days put `1TI115` outside the range of its own
branch outlets** (no mixing model can reconcile those — a data-quality reject), and enthalpy
(ṁ·Cp) weighting differs from volumetric weighting by **< 0.05 °C**, so the weighting formula is
not the problem. Named actions: calibrate `1TI115` against `1TI114/1TI134/1TI126`, exclude
junction-inconsistent rows as data-quality rejects, refit or reject the degenerate model.

---

## 4. Finding 3 — Cleaning efficacy was the wrong comparison

The old gate pooled every cleaning event, including the **2024-06-14 turnaround where 16
exchangers were cleaned on the same day**, and compared a single-HX counterfactual against the CIT
step of the whole train. Events are now classified before use:

| Subset | n | MAE | Used to decide the gate? |
|---|---|---|---|
| Attributable | **1** | 4.19 °C | Yes |
| Confounded | 25 | 3.37 °C | No (published for transparency) |
| Pooled (old basis) | 26 | 3.40 °C | No |

Confounders: `SIMULTANEOUS_MULTI_HX` (±3 d), `THROUGHPUT_SHIFT` (>5 % charge), `CRUDE_SHIFT`
(|ΔSG| > 0.005), `LOW_EVENT_CONFIDENCE`, `MEASURED_NON_POSITIVE`. The gate now fails with
`INSUFFICIENT_ATTRIBUTABLE_EVENTS` (shortfall 4) — a data limitation, not a tuning problem.

**What unlocks it:** events blocked by exactly one condition — `MEASURED_NON_POSITIVE` 4,
`LOW_EVENT_CONFIDENCE` 4, `SIMULTANEOUS_MULTI_HX` 2, `CRUDE_SHIFT` 2. Confirming the four
uncertain records with operations reaches the n ≥ 5 threshold.

---

## 5. Finding 4 — The money constant does not survive the fuel data

Every published baht multiplies through `STD_ENERGY = 0.74 MMBTU/D/KBD/°C`. Tested three
independent ways against `1FI028` (fuel gas), `1TI116` (CIT), `1TC007` (COT) and `1fi005` (charge):

| Test | Implied constant | 90 % CI | Verdict |
|---|---|---|---|
| Energy balance (η = 0.85) | **0.432** | — | plant value is 1.71× the balance; would need η ≈ 0.50 |
| Level regression (controls COT, charge, SG) | **0.507** | 0.410 – 0.624 | excludes 0.74 |
| First-difference regression | **0.362** | 0.187 – 0.594 | excludes 0.74 |

Verdict **DISAGREES**, all three below the plant value, so the published savings are more likely
optimistic than conservative. Saving scalers (0.49–0.69, CI range 0.25–0.84) are published so a
reader can see the money on the measured response.

**Economics is deliberately unchanged** — replacing a plant-supplied constant is an engineering
decision, not ours. Closing it needs a furnace heat-and-material balance with fuel composition,
excess air and stack loss; process tags alone cannot do it. Confidence intervals use a **monthly
block bootstrap** because daily process data is autocorrelated, and a statistically-excluded but
engineering-equal gap (±10 %) reports as consistent rather than as a disagreement.

*(A calculation bug of my own was found and fixed here: mass per barrel must use standard density
(859 kg/m³), not the hot density at coil temperature (653 kg/m³), which understated the
first-principles constant by about 25 %.)*

---

## 6. Finding 5 — ΔQ was blank because the clean reference was missing, not the tags

All cold-flow tags exist. The branch walk only visits CPHT-2 branch members plus the active
terminal, so CPHT-1 exchangers had no clean-ΔT reference even when an accepted model existed.

* `clean_dt_reference` is now published for **every** modelled exchanger (model evaluated at its
  own measured inlet) → E101CD, E102 and E112C gained a modelled ΔQ; 11 exchangers are modelled.
* Where no clean model exists, a **separately labelled thermodynamic bound** is published:
  `ΔQ ≤ min( Q·(1/U_rel − 1), ṁ·Cp·(T_hot,in − T_cold,out) )`. The approach cap matters: the
  performance ratio alone implied a **19.3 MW** recovery on a **3.4 MW** exchanger.
* Bounds never enter the ranking or the economics, and the page renders them as `≤ x kW`.

---

## 7. New capability — what-if on pre-simulated sets

287 combinations of up to three exchangers are simulated in the pipeline with the whole set
restored at once and published (`joint_sets`). The workbench looks a set up; it never sums ΔCIT.

| Example | Joint ΔCIT | Additive sum | Additive overstatement |
|---|---|---|---|
| E104 + E113A | 6.48 °C | 7.94 °C | 18.4 % |
| best 5 (k=5) | 6.27 °C | 12.82 °C | **51.1 %** |

Sets larger than three, or containing two terminal shells (physically impossible), are refused with
an explicit message and only the additive upper bound.

---

## 8. Gate status for this generation

| Gate | Result |
|---|---|
| Unanchored reconstruction (consistency) | MAE 0.34 °C, mix correction max 3.91 °C — **bounded** |
| Past-only reconstruction (skill) | MAE 1.63 °C vs persistence 0.70 °C — **fails** |
| Cleaning efficacy (attributable) | n = 1 of 5 required — **fails** |
| Per-HX model coverage | 9 accepted of 10 required — **fails** |
| Energy constant | **DISAGREES** with the fuel data |
| Overall acceptance / scheduler replacement | **false / false** → existing reduced-form scheduler remains authoritative |

Published decision pole everywhere: **INVESTIGATE — DO NOT SCHEDULE**.

Key numbers unchanged by this work: CIT 245.78 °C, target 258.05 °C, headroom 12.27 °C;
do-nothing loss 21.6 °C/yr; defensible saving 50.9 M฿/yr (additive 21.01 °C is an upper bound
only); top five E113A, E104, E101AB, E110ABC, E102.

---

## 9. Deliverables added

| Item | Purpose |
|---|---|
| `pipeline/export_mix_reconciliation.py` → `mix_reconciliation.json` | attributes the mix correction to instrument / propagation / degraded model |
| `pipeline/export_energy_constant_check.py` → `energy_constant_check.json` | tests the plant energy constant three ways |
| `src/network/hybrid.py`: `reconstruct_past_only`, `condition_history`, `joint_sets`, degeneracy guards | honest error, pre-simulated sets, no silent truncation |
| `dashboard/scenario.html` new sections | past-only error, efficacy split, energy-constant verdict, mix attribution, what-if selector |
| `dashboard/deck.html` | customer-facing deck from the same verified generation, fails closed, carries the limitations |
| `tests/test_network_soundness.py`, `tests/test_energy_constant.py`, `tests/test_presentation_deck.py` | 39 new tests |

---

## 10. Verification

| Check | Result |
|---|---|
| Full pipeline | exit 0, published `cpht-20260726_224022`, 31 artifacts, verify OK |
| Serving | `cleaning_scenarios.json`, `mix_reconciliation.json`, `energy_constant_check.json`, `scenario.html`, `deck.html` → 200 from the verified snapshot |
| Test suite | **372 passed / 10 skipped** |
| Headless render (opt-in) | 7 passed — dashboard, workbench and deck render; each fails closed without verification |
| Static | `node --check` on both inline scripts, `compileall`, `git diff --check` clean |

## 11. What is still open

1. **Network acceptance** needs the past-only reconstruction to beat persistence. That is a model
   capability question, not a threshold question; with 100 % of steps currently measurement-fed the
   honest position is that the propagation chain adds no predictive information yet.
2. **Cleaning efficacy** needs 4 more attributable events (or 4 confirmed records).
3. **Energy constant** needs a furnace heat-and-material balance.
4. **Model coverage** needs one more accepted per-HX model (four exchangers have 33–36 clean rows
   against a 60-row training floor).
5. **`1TI115` calibration** and the 14 junction-inconsistent days remain a data-quality item.
