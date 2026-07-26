# CPHT Decision Support — Integrity Hardening & Model-Soundness Report

**Generation under review:** `cpht-20260726_134211` (27 artifacts, publication verified, all 28 pipeline steps OK)
**Report date:** 2026-07-26
**Scope:** Read-only engineering decision support. No DCS write-back, no automatic scheduling.
**Status of every analytical output:** `CANDIDATE` — not plant-approved.

---

## 1. Executive summary

| Question | Answer today |
|---|---|
| How much CIT is actually missing? | **12.3 °C** (CIT 245.8 °C vs target 258.05 °C) |
| What is the defensible annual value? | **≈ 50.9 M THB/yr** (headroom-capped). The additive per-HX sum, 87.1 M THB/yr, exceeds the physical headroom and is published only as an upper bound (P10–P90 63.2–108.8 M). |
| Which exchangers need attention? | **9 of 14** tracked HX are `CANDIDATE_INVESTIGATE`; 1 is within measurement noise; 4 are stable. Top risk: E113A (swap-capable). |
| Can the system schedule cleaning? | **No.** Network acceptance, cleaning-efficacy validation and age-based risk all fail their gates, so the system holds at `INVESTIGATE — DO NOT SCHEDULE`. |
| Can the numbers be audited? | Yes. One immutable generation, SHA-256 per artifact, per-artifact freshness, recorded override lineage, 314 automated tests. |

The work in this report did two things: it made the publication/serving path **fail closed**, and it removed four places where the analytics **looked more certain than the evidence allows**. The net effect is that the system now says less, and what it says can be defended in front of a process engineer.

---

## 2. What was wrong, and what it is now

| # | Finding | Before | Now |
|---|---|---|---|
| 1 | Look-ahead leak in crude assay | forward+backward fill let a **future** lab result describe today | backward-only, age-limited alignment, producer manifest verified; 1,851 rows usable, 47 lead-in rows honestly `NaN` |
| 2 | Meaningless fouling-signal comparison | E101CD compared **−1,067.92 kW** against a **+867.92 kW** threshold (asset-level model offset) | signal referenced to each run's own post-clean state → "growth since last clean"; 8 HX projectable, 7 explicitly `BELOW_CLEAN_REFERENCE` (no date) |
| 3 | Network gate passed on a tautology | reported **MAE 0.0000 °C / bias 0.0000** and PASSED, because the simulation is anchored to the measured mixed temperature | gate uses the **unanchored** reconstruction: MAE **0.372 °C** vs persistence 0.704 °C, plus a mix-correction bound (max 6.86 °C > 5 °C limit) → gate now **fails honestly** |
| 4 | Counterfactuals structurally zero | with the anchor on, every **non-terminal** HX recovery was exactly 0 → branch exchangers could not be ranked at all | unanchored counterfactuals: 6 of 12 non-zero; joint sets simulated together |
| 5 | Additive multi-HX benefit | per-HX ΔCIT summed to 21.0 °C — above the 12.3 °C that physically exists | joint simulation shows additive overstates by up to **52.4 %** at k=5 (12.82 → 6.27 °C); a `defensible_cit_gain_C` is published |
| 6 | Calibration contradicted by events | terminal-group measured/model ratio **−0.226** was clipped up to +0.15 and monetised | group marked `BLOCKED_CONTRADICTED_BY_EVENTS`; no model-based saving published for it |
| 7 | Over-triage | **10 of 14** HX labelled "Clean now" from a single noisy day vs an optimistic baseline | robust 14-day level, drop must exceed 2× the campaign's own MAD scatter, minimum-history floor → 9 candidate / 1 within-noise / 4 stable, with `evidence_status` + `drop_over_noise` published |
| 8 | Age-based risk presented as physics | pooled Weibull shape 0.701 (decreasing hazard) plotted without qualification | shape CI **[0.377, 1.025]** spans 1, scale-free shape 0.927, 14 observed vs 49 censored runs, RMST 935 d vs Weibull MTBC 4,845 d → `usable_for_age_based_planning = false` |
| 9 | Crossing dates without error context | P50 dates shown as projections | walk-forward backtest disclosed next to them (best model: MAE 201 d, median 57.5 d, within-30 d 25 %, false alarm 55 %, missed warning 60 %) with an explicit "not a plan date" warning |
| 10 | Interactive edits could become published truth | `/api/recompute-plan` overwrote `cleaning_plan.json`; override inputs were invisible in the manifest | interactive runs are transient with an append-only scenario log; override inputs are recorded as run lineage; only a validated pipeline run can publish |
| 11 | Serving could mix generations | fallback to the mutable working copy when an artifact was missing from the snapshot | `/data/*` served only from a fully verified snapshot (409 otherwise); dashboard renders a fail-closed screen instead of partial numbers |
| 12 | Portability/data-hygiene defects | Windows-only paths built with `+ r'\file.csv'`; snapshots and figures tracked in git despite containing real tags | repo-relative roots, `os.path.join`, regression tests; snapshots/run records/figures/models are local-only, demo build is the publishable artifact |

---

## 3. Model verdicts (published, per gate)

| Model / claim | Evidence | Verdict in the product |
|---|---|---|
| CIT point forecast (XGB/RF) | walk-forward 5-fold: **−62.9 %** skill vs persistence | not used for forecasting; SHAP attribution only |
| Network CIT reconstruction | unanchored MAE 0.372 °C (persistence 0.704 °C) | component passes; **overall gate fails** on mix correction |
| Mix reconciliation | \|correction\| median 0.83 °C, **max 6.86 °C** vs 5 °C bound | `INVESTIGATE` |
| Cleaning efficacy (confirmed events) | n=17, MAE **3.27 °C** vs 2.5 °C criterion | fails; no efficacy claim |
| Per-HX model coverage | 9 accepted vs 10 required | fails |
| Age-based risk (Weibull) | shape CI spans 1; 14 of 63 runs uncensored | blocked for planning; shown as cross-check |
| Threshold crossing (RUL) | false alarm 55 %, missed 60 %, MAE 201 d | ranking only; P50 must not be a plan date |
| Fouling drivers | leave-HX-out CV R² −12.95 (baseline −10.79) | auto-hidden (`show_in_dashboard = false`) |
| Economics constant 0.74 MMBTU/D/KBD/°C | measured/formula ratio **1.9–7.0** on n=5 events | unvalidated assumption, disclosed |

Overall: `overall_acceptance_passed = false`, `scheduler_replacement_allowed = false` → the existing reduced-form planner remains authoritative.

---

## 4. Integrity controls now in force

1. **Transactional publication** — build in `snapshots/.staging-<gen>`, re-hash after write, verify staged and promoted copies, atomic promotion, atomic pointer move; any failure removes only what the run created.
2. **No publication of a broken run** — refused if any step failed, or if any artifact predates the run (`source_modified_at`), so partial reruns cannot masquerade as a fresh generation.
3. **Tamper detection** — full re-hash on stat change and at least every 30 s, so a size/mtime-preserving edit is still caught.
4. **Fail-closed serving** — `/data/*` → 409 unless the snapshot verifies; `/api/snapshot-status` exposes the reasons (repo paths redacted).
5. **Fail-closed UI** — no artifact is fetched before verification; mixed generations, missing generation IDs, or a pointer/artifact mismatch replace the whole dashboard with `INVESTIGATE — DO NOT SCHEDULE`.
6. **Scenario isolation** — what-if recomputes never touch publishable bytes; inputs are logged to `Data/interactive_scenarios.jsonl`; committed overrides appear in the run manifest.
7. **Data protection** — real artifacts, snapshots, run records, figures and models stay local; only the anonymized `demo/` build is publishable (86 tags replaced, automated leak check).

---

## 5. Verification performed

| Check | Result |
|---|---|
| Automated tests | **314 passed, 8 skipped** (new: publication integrity, decision soundness, deviation signal, survival gating, economics uncertainty/joint, opt-in headless-Chrome render smoke) |
| Full pipeline | `python pipeline/run_all.py` → exit 0, ~5.5 min, published `cpht-20260726_134211` |
| Artifact validation | 27 artifacts, one generation, every SHA-256 verified, freshness recorded, no staging residue |
| Backend runtime | 200 from snapshot only; 404 for an unpublished name; 404 for an encoded traversal; 409 for every `/data` request with the pointer removed |
| UI smoke (headless Chrome) | verified snapshot renders the analytical shell; absent pointer renders only the fail-closed alert |
| Static checks | `compileall`, `git diff --check`, `node --check` clean |
| Demo build | 28 anonymized data files, leak check OK |

---

## 6. Open items requiring plant input

| Item | Blocks | What is needed |
|---|---|---|
| Terminal-group calibration ratio −0.226 (12 events) | economics for E113A/E112C | engineering explanation: pinch effect, measurement window, or event mis-classification |
| Mix correction up to 6.86 °C | network acceptance gate | verification of 1TI115 and the branch-mixing assumption |
| Energy constant 0.74 MMBTU/D/KBD/°C | approved monetary figures | more fuel-response events, or an approved constant with tolerance |
| Trigger threshold (12.5 % drop vs 90th-percentile baseline) | turning "investigate" into a plan | agreed criterion that separates fouling from throughput/crude effects, plus a minimum precision |
| Confirmed cleaning records (14 observed of 63 runs) | age-based risk, cleaning efficacy | additional audited clean/swap events |
| Non-monotonic joint curve (CIT falls when a 4th HX is added) | using joint simulation as a ceiling | review of condition-factor extrapolation outside the training envelope |

---

## 7. Recommended next steps

1. One-hour workshop with the process team to close items 1–4 of section 6.
2. Pilot on **E113A only**, with pre/post measurement following the method the system already publishes, to produce the first plant-confirmed efficacy point.
3. Re-run the gates after the pilot; if mix reconciliation and event validation pass, promote the network model from `CANDIDATE` to review-ready and re-evaluate the joint-simulation ceiling.
4. Keep the reduced-form planner authoritative until a named engineer signs off the evidence package.

---

## 8. Delivered changes (git)

Branch `feat/cpht-integrity-and-model-soundness`:

```
2e3c899 review: refresh engineering review package for the current generation
4e0508f chore: stop tracking regenerated figures and trained models (real plant data)
ab0a54c docs: CPHT series-network decision-support design and design notes
4a3cc74 tests: publication integrity, decision soundness, signal/survival/economics gating
43a7afb dashboard: fail-closed gate and evidence-first surfaces
6e499ae decision: honest network gate, joint benefit, uncertainty intervals, screening guards
9c91c3c phm: canonical deviation signal and a defensible run-duration hazard
c2ed368 data: authoritative crude profile with backward-only alignment for every consumer
2250b31 integrity: transactional immutable publication and fail-closed artifact serving
```

Not yet pushed: the configured remote (`Yalika200946/Process-Intern`) denies write access to the authenticated account.

**Key modules:** `src/features/crude_profile.py`, `src/features/deviation_signal.py`, `src/models/survival.py`, `src/network/hybrid.py`, `pipeline/run_integrity.py`, `pipeline/export_hybrid_network_model.py`, `pipeline/export_economics.py`, `backend/server.py`, `dashboard/index.html`, `dashboard/js/network-evidence.js`.
