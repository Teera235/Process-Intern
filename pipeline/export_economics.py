"""
Export dashboard/data/economics.json — the money model behind "CIT gain -> ฿" (v2).

v2 (2026-07-09): PRIMARY formula switched to the PLANT'S OWN Energy-Saving-Benefit
method (engineer's slide, 3E-113 example):

    Saving[THB/yr] = ΔCIT[°C] × STD_ENERGY × Feed[KBD] × NG_PRICE[THB/MMBTU]
                     × 360[D] × CIT_DECAY_FACTOR

    STD_ENERGY        = 0.74 MMBTU/D/KBD/°C   (F101 standard energy — plant value)
    CIT_DECAY_FACTOR  = 0.5   (post-clean CIT gain decays back over the run,
                               so the average benefit ≈ half the initial gain)
    Feed[KBD]         = charge[m³/h] × 24 / 158.987  (m³ -> bbl)

Slide check: ΔCIT=2°C, Feed=80 KBD, NG=390 → 8,311,680 THB/yr ✓ (reproduced in test).

ΔCIT per HX: prefer the MEASURED median recovery from cleaning_history.json (the
actual sawtooth jump audited against past cleans) -- but ONLY from type=='SWITCH'
events (an actual shell swap/online clean of just that HX). type=='TAM' events are
EXCLUDED from both measured_cit_gain() and event_study_calibration(): a turnaround
cleans the whole preheat train at once, so its CIT recovery can't be credited to any
one HX. Fixed 2026-07-15 after the plant engineer flagged that E105AB has never
actually been part of an online cleaning plan, yet its old "measured" ΔCIT was the
median of one TAM event (+7.3degC, whole-plant-confounded) and one genuine SWITCH
event (+0.3degC) -- the TAM number, not real online-clean history, was driving its
rank. For HX with no qualifying SWITCH event, fall back to the model value
(expected_CIT_gain_C) CORRECTED by an event-study calibration factor
(event_study_calibration()) — the model is known to over-estimate, and that "~3x"
figure used to come from a single TAM event; it's now the median measured/model
ratio across every real SWITCH-only clean event with both values, split by
terminal-vs-non-terminal train position since that split shows a real
difference in this data that a single pooled factor would wash out. See
METHODOLOGY.md and cit_gain_model_calibration in the export.
The legacy first-principles formula (charge·ρ·Cp/LHV/η) is kept as a
cross-check field.

Cleaning cost: per-HX table CLEANING_COST_BY_HX. Baseline set 2026-07-12 to match
the plant engineer's real-world range (~100k-500k THB/event, never higher) —
tiered by cleaning method (shell swap < online bundle pull < TAM-scope). Still
flagged COSTS_ASSUMED pending the plant's final quotes.

Run: python pipeline/export_economics.py
"""
import os, sys, json
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / 'dashboard' / 'data'
OUT  = DATA / 'economics.json'
RAW_DATA = Path(os.environ.get('CPHT_DATA_DIR', r'C:\Desktop\Bangchak Internship 2026\Data'))
MMBTU_TO_KJ = 1_055_055.85

M3_PER_BBL = 0.1589873

# --- plant economic constants (from engineer's Energy Saving Benefit slide) ---
PLANT = dict(
    STD_ENERGY=0.74,       # MMBTU/D/KBD/°C — F101 standard energy (plant value)
    NG_PRICE=390,          # THB/MMBTU (plant value from slide)
    DAYS_PER_YEAR=360,     # plant convention
    CIT_DECAY_FACTOR=0.5,  # average benefit = half the initial CIT gain (decays over run)
)

# --- legacy cross-check constants (first-principles furnace balance, assumed) ---
LEGACY = dict(CP_CRUDE=2.2, RHO_CRUDE=850, LHV_FG=48000, FURNACE_EFF=0.88,
              FG_PRICE=18000, CO2_FACTOR=2.75, HOURS_PER_DAY=24)

# --- per-HX cleaning cost [THB/event] — baseline reflects the plant engineer's
# real-world range (~100k-500k THB, never higher). Tiered guess: swap (spare
# shell, no crane job) < online bundle pull < TAM-scope. Still ASSUMED pending
# the plant's final quotes.
CLEANING_COST_BY_HX = {
    'E113A': 150000, 'E112C': 150000,                       # shell swap
    'E101AB': 300000, 'E102': 300000, 'E104': 300000,       # online bundle (bypass exists)
    'E105AB': 300000, 'E108AB': 300000, 'E110ABC': 300000,
    'E111': 300000, 'E112AB': 300000, 'E101EF': 300000, 'E101CD': 300000,
    'E103AB': 400000, 'E106AB': 400000, 'E107AB': 400000, 'E109AB': 400000,  # TAM-only
    'E101G': 400000,                                        # TAM-only (was missing -> silently
                                                             # fell back to the 300k online-bundle
                                                             # default despite having no bypass)
}
DEFAULT_CLEANING_COST = 300000
COSTS_ASSUMED = True


def resolve_cost_override(override, default_cost):
    """Resolve one HX's entry in cost_overrides.json (written by the dashboard's
    "คำนวณใหม่" form) to a single THB cost, choosing the cheapest cleaning METHOD
    when a formula is given rather than a single number.

    Two supported shapes, kept backward compatible with the original scalar form:
      - number (legacy): a flat THB override, used as-is.
      - {"methods": [{"label": str, "base_cost": THB,
                       "variable_cost_per_day": THB/day, "downtime_cost_per_day": THB/day,
                       "duration_days": days}, ...]}:
        each method's total cost = base_cost + (variable_cost_per_day +
        downtime_cost_per_day) * duration_days; the optimizer effectively picks
        the cleaning method by using min(total) across methods -- letting a
        cheaper-but-slower or pricier-but-faster method win on total cost instead
        of the dashboard operator having to pre-decide which method to cost out.

    Returns (cost_thb, meta) where meta is None for a plain-number override/no
    override, or a dict describing which method was chosen and why for formula
    overrides (surfaced in cleaning_plan.json so the choice isn't silent)."""
    if override is None:
        return default_cost, None
    if isinstance(override, (int, float)):
        return float(override), None
    if isinstance(override, dict) and override.get('methods'):
        priced = []
        for m in override['methods']:
            total = (float(m.get('base_cost', 0))
                     + (float(m.get('variable_cost_per_day', 0)) + float(m.get('downtime_cost_per_day', 0)))
                     * float(m.get('duration_days', 0)))
            priced.append((total, m))
        priced.sort(key=lambda t: t[0])
        best_cost, best_method = priced[0]
        return best_cost, dict(
            chosen_method=best_method.get('label', '?'), chosen_cost_thb=round(best_cost),
            all_methods=[dict(label=m.get('label', '?'), cost_thb=round(c)) for c, m in priced])
    return default_cost, None

BASIS = ('สูตรโรงงาน: Saving[฿/ปี] = ΔCIT × 0.74 MMBTU/D/KBD/°C × Feed[KBD] × NG[฿/MMBTU] × 360 × 0.5(decay) ; '
         'Feed[KBD] = charge[m³/h]×24/158.987 ; ΔCIT ใช้ค่าวัดจริงก่อน (median จาก audit history — '
         'เฉพาะเหตุการณ์สลับเชลล์/ล้าง online ของ HX นั้นเอง ไม่รวม TAM เพราะ TAM ล้างทั้งเทรนพร้อมกัน '
         'ล้อผลไม่ได้ว่าเป็นของ HX ไหน), '
         'fallback ค่าโมเดล คูณด้วย calibration factor จาก event-study (measured/model ratio จริงทุก clean event '
         'ที่ไม่ใช่ TAM แยกกลุ่ม terminal/non-terminal — ดู cit_gain_model_calibration) ; '
         'ค่าล้างต่อ HX เป็นค่าสมมติ ~100k-500k บาท (ตามช่วงจริงหน้างาน) รอราคาจริง')


def _load(name, default=None):
    p = DATA / name
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else default


def measured_cit_gain(chist, hx):
    """Median measured CIT recovery [°C] over audited cleans (only estimable, >0).

    EXCLUDES type=='TAM' events: a turnaround cleans the ENTIRE preheat train at once, so
    whatever CIT recovery is observed around a TAM cannot be attributed to this one HX --
    doing so let a whole-plant TAM recovery masquerade as "this HX's own online-clean
    value." Confirmed against real plant knowledge (2026-07-15): the engineer flagged that
    E105AB has never actually been part of an online cleaning plan, yet its 'measured'
    ΔCIT here was the median of one TAM event (+7.34degC) and one genuine online SWITCH
    event (+0.33degC) -- the TAM number was doing all the work. Checked project-wide: 4 of
    the 6 non-terminal HX with a 'measured' economics.json entry had ZERO or only one
    genuine (non-TAM) positive event backing that number (see git history for the audit).
    Only SWITCH-type events (an actual shell swap/online clean of just this HX) are trusted
    here; HX with no qualifying SWITCH event fall back to the calibrated model estimate
    (calibrated_model_gain), same as before."""
    h = (chist or {}).get('hx', {}).get(hx)
    if not h:
        return None
    vals = [c['cit_measured_C'] for c in h.get('cleans', [])
            if c.get('type') != 'TAM' and c.get('gain_estimable')
            and c.get('cit_measured_C') is not None and c['cit_measured_C'] > 0]
    return round(float(np.median(vals)), 2) if vals else None


def measured_cit_gain_stats(chist, hx):
    """Sample size + range behind measured_cit_gain()'s point estimate -- 2026-07-20:
    engineer feedback that a single median number gives no sense of how much data (or how
    much spread) backs it. 11/16 HX have ZERO qualifying events (100% model_calibrated,
    not measured at all) and even the 'measured' HX range from n=1 (E101CD, E105AB -- a
    single data point) to n=11 (E113A). Surfacing n/min/max lets the dashboard show that
    difference instead of presenting a single-point guess and an 11-point median identically."""
    h = (chist or {}).get('hx', {}).get(hx)
    vals = [c['cit_measured_C'] for c in (h or {}).get('cleans', [])
            if c.get('type') != 'TAM' and c.get('gain_estimable')
            and c.get('cit_measured_C') is not None and c['cit_measured_C'] > 0]
    if not vals:
        return dict(n=0, min=None, max=None)
    return dict(n=len(vals), min=round(min(vals), 2), max=round(max(vals), 2))


def measured_cit_gain_samples(chist, hx):
    """The individual audited (non-TAM, estimable, positive) ΔCIT observations [°C]."""
    h = (chist or {}).get('hx', {}).get(hx)
    return [float(c['cit_measured_C']) for c in (h or {}).get('cleans', [])
            if c.get('type') != 'TAM' and c.get('gain_estimable')
            and c.get('cit_measured_C') is not None and c['cit_measured_C'] > 0]


# --- uncertainty model (ASSUMED ranges, documented; design doc section 5) -------------
UNCERTAINTY = dict(
    n_draws=4000,
    random_seed=20260726,
    # Fuel/price/efficiency inputs are plant constants without an approved tolerance. The
    # ranges below are DECLARED ASSUMPTIONS, chosen from the evidence we do have:
    #   * STD_ENERGY: fg_flow_cross_check measured/plant ratios span ~1.9-7.0 on n=5 events,
    #     i.e. the constant may understate the real response -- modelled lognormally with a
    #     wide multiplicative spread rather than pretending it is exact.
    std_energy_lognorm_sigma=0.35,
    ng_price_rel_sd=0.15,          # THB/MMBTU procurement variation
    decay_factor_range=(0.35, 0.65),   # benefit decays over the run; 0.5 is the plant value
    calibration_rel_sd=0.30,       # spread of the measured/model event-study ratio
    single_event_rel_sd=0.50,      # ΔCIT uncertainty when only ONE audited event exists
)


def _cit_gain_draws(rng, n, *, samples=None, point=None, rel_sd=None):
    """ΔCIT draws: bootstrap the audited events when available, else a bounded lognormal.

    With >=2 events the empirical bootstrap of the median carries the real spread. With a
    single event (or a calibrated model value) there is no spread in the data, so an
    explicitly ASSUMED relative uncertainty is applied instead of implying certainty.
    """
    if samples and len(samples) >= 2:
        values = np.asarray(samples, dtype=float)
        idx = rng.integers(0, values.size, size=(n, values.size))
        return np.median(values[idx], axis=1)
    base = float(samples[0]) if samples else float(point or 0.0)
    if base <= 0:
        return np.zeros(n)
    sigma = float(rel_sd if rel_sd is not None else UNCERTAINTY['single_event_rel_sd'])
    return base * np.exp(rng.normal(0.0, sigma, size=n) - 0.5 * sigma ** 2)


def saving_draws(rng, cit_draws, feed_kbd):
    """THB/year draws for a ΔCIT sample, propagating price/efficiency/decay uncertainty."""
    n = cit_draws.size
    std_energy = PLANT['STD_ENERGY'] * np.exp(
        rng.normal(0.0, UNCERTAINTY['std_energy_lognorm_sigma'], size=n)
        - 0.5 * UNCERTAINTY['std_energy_lognorm_sigma'] ** 2)
    ng_price = PLANT['NG_PRICE'] * (1 + rng.normal(0.0, UNCERTAINTY['ng_price_rel_sd'], size=n))
    ng_price = np.clip(ng_price, PLANT['NG_PRICE'] * 0.5, None)
    decay = rng.uniform(*UNCERTAINTY['decay_factor_range'], size=n)
    return np.clip(cit_draws, 0, None) * std_energy * feed_kbd * ng_price * \
        PLANT['DAYS_PER_YEAR'] * decay


def _percentiles(draws, digits=2):
    if draws is None or len(draws) == 0:
        return dict(p10=None, p50=None, p90=None)
    p10, p50, p90 = np.percentile(draws, [10, 50, 90])
    return dict(p10=round(float(p10), digits), p50=round(float(p50), digits),
                p90=round(float(p90), digits))


def estimate_cit_gain_early(q_shortfall, cit_sensitivity_degC_per_qnorm):
    """Pre-economics CIT-gain proxy: expected_CIT_gain = Q_shortfall x CIT_sensitivity.

    This is deliberately NOT `measured_cit_gain`/`calibrated_model_gain` above -- those need
    `cleaning_history.json` (built by `export_cleaning_history.py`, a POST step that runs
    AFTER notebook 08 in `pipeline/run_all.py`'s CHAIN), so they are not yet computable at the
    point notebook 08 needs a CIT-gain number for its engineering_priority_score. This is the
    ONE shared implementation of that necessarily-earlier estimate (previously duplicated
    inline in notebook 08's cell computing `expected_CIT_gain_C`) -- notebook 08 already
    downweights it to a 0.25 secondary/tie-breaker behind the measured Q_shortfall signal
    (see its own cell 25/26 commentary: the CIT point model does not beat a persistence
    baseline out-of-sample, see notebook 6a), so this proxy never drives the ranking alone.
    Returns None for non-positive sensitivity (gain not estimable that way)."""
    if cit_sensitivity_degC_per_qnorm is None or cit_sensitivity_degC_per_qnorm <= 0 or q_shortfall is None:
        return None
    return round(max(0.0, q_shortfall * cit_sensitivity_degC_per_qnorm), 3)


CALIB_RATIO_CLIP = (0.15, 1.0)   # sane bounds on the correction factor: never inflate the
                                  # model estimate, never let a lone noisy event zero it out


def event_study_calibration(chist):
    """Empirical measured/model ΔCIT ratio from EVERY real cleaning event with both
    a measured and a model value (not just the single TAM event this correction used
    to be pinned to) -- the fix for the model fallback's documented ~3x over-estimate.

    Grouped by terminal-vs-non-terminal train position (cleaning_history.json's
    sensitivity.is_terminal_CIT, the cheapest available chain-position proxy) rather
    than pooled into one global number: terminal HX (E113A/E112C, right before the
    furnace) show a materially different ratio than mid-train HX in this data, so a
    single pooled factor would misrepresent both groups -- the same generalize-
    across-dissimilar-HX pitfall the 3a leave-HX-out CV already ran into (R^2~0.10).
    Falls back to the global ratio, then to no correction (1.0), if a group has too
    few events to trust its own median.

    EXCLUDES type=='TAM' events for the same reason measured_cit_gain() does: a TAM's CIT
    recovery reflects the WHOLE preheat train being cleaned at once, not this one HX, so
    letting those events into the measured/model ratio would bias the calibration factor
    applied to every model-fallback HX. Confirmed real-world (2026-07-15): 12 of the 32
    events previously used here were TAM events -- over a third of the calibration sample
    was whole-plant-confounded."""
    MIN_GROUP_N = 5
    by_group = {True: [], False: []}
    all_ratios = []
    for h, v in (chist or {}).get('hx', {}).items():
        term = bool((v.get('sensitivity') or {}).get('is_terminal_CIT'))
        for c in v.get('cleans', []):
            if c.get('type') == 'TAM':
                continue
            m, mdl = c.get('cit_measured_C'), c.get('cit_model_C')
            if c.get('gain_estimable') and m is not None and mdl and mdl > 0:
                ratio = m / mdl
                by_group[term].append(ratio)
                all_ratios.append(ratio)

    def _med(xs):
        return round(float(np.median(xs)), 3) if xs else None

    global_ratio = _med(all_ratios)
    group_ratio_raw = {'terminal': _med(by_group[True]), 'non_terminal': _med(by_group[False])}
    group_n = {'terminal': len(by_group[True]), 'non_terminal': len(by_group[False])}
    # a group with too few events falls back to the global (still-empirical) ratio
    # rather than trusting a median of a handful of noisy points
    group_ratio = {k: (v if v is not None and group_n[k] >= MIN_GROUP_N else global_ratio)
                   for k, v in group_ratio_raw.items()}
    # A measured/model median <= 0 means the audited events did NOT show the CIT gain the
    # model claims (for the terminal group the measured median was NEGATIVE: CIT fell after
    # cleaning). Clipping that into +0.15 silently manufactures a benefit out of evidence
    # that contradicts it, so the group is marked contradicted and its model fallback is
    # BLOCKED instead (no saving is published for HX without measured history in that group).
    contradicted = sorted(k for k, v in group_ratio.items() if v is not None and v <= 0)
    return dict(n_events=len(all_ratios), global_ratio=global_ratio,
                group_ratio=group_ratio, group_ratio_own_group_only=group_ratio_raw,
                group_n=group_n, min_group_n=MIN_GROUP_N, clip=list(CALIB_RATIO_CLIP),
                contradicted_groups=contradicted,
                calibration_status=('BLOCKED_CONTRADICTED_BY_EVENTS' if contradicted else 'CANDIDATE'))


def calibrated_model_gain(model_C, is_terminal, calib):
    """Apply event_study_calibration()'s group ratio to a raw model estimate, clipped
    to CALIB_RATIO_CLIP. Returns ``(calibrated_value, factor_used)``.

    Returns ``(None, None)`` when the group's own measured events contradict the model
    (ratio <= 0): a blocked economic claim is the honest output, not a floor-clipped one.
    """
    key = 'terminal' if is_terminal else 'non_terminal'
    if key in ((calib or {}).get('contradicted_groups') or []):
        return None, None
    factor = (calib or {}).get('group_ratio', {}).get(key) or (calib or {}).get('global_ratio') or 1.0
    if factor <= 0:
        return None, None
    factor = min(max(factor, CALIB_RATIO_CLIP[0]), CALIB_RATIO_CLIP[1])
    return model_C * factor, round(factor, 3)


def fg_flow_cross_check(chist, feed_kbd, window_days=7):
    """Cross-check the two ΔCIT->fuel-gas formulas (plant STD_ENERGY vs legacy LHV/eta) against
    the ACTUAL measured 1FI028.pv (FG flow) response around real audited cleaning events, using
    Process_information_cleaned.csv (daily). Does NOT change either formula -- this is an
    honesty check surfaced for the engineer, same spirit as the Evidence tab's validation
    scorecard: report the real ratio, don't assume either formula is exactly right.

    Restricted to TERMINAL HX events (E113A/E112C, whose cold_out IS the CIT tag) because for
    non-terminal HX the FG-flow response to one HX's clean is confounded by every other HX in
    the train changing CIT at the same time -- terminal HX are the cleanest single-cause window
    available in this data (same reasoning export_economics already uses for the terminal/
    non-terminal calibration split, see event_study_calibration). Also excludes type=='TAM'
    events for the identical reason: a turnaround cleans the whole train at once, so the
    FG-flow response can't be credited to the terminal HX's clean specifically either
    (same fix as measured_cit_gain()/event_study_calibration(), 2026-07-15).

    Returns None (not an empty dict) if the raw process CSV isn't available (e.g. a stripped
    demo dataset with no dashboard/data raw tags) -- callers must not read a missing check as
    "formulas agree", only as "not checked"."""
    csv_path = RAW_DATA / 'Process_information_cleaned.csv'
    if not csv_path.exists():
        return None
    try:
        proc = pd.read_csv(csv_path, usecols=['Timestamp', '1FI028.pv'], parse_dates=['Timestamp']).set_index('Timestamp').sort_index()
    except (ValueError, OSError):
        return None
    fg = proc['1FI028.pv']

    def _window_mean(center, before):
        lo, hi = (center - pd.Timedelta(days=window_days), center) if before else (center, center + pd.Timedelta(days=window_days))
        vals = fg.loc[lo:hi]
        return float(vals.mean()) if len(vals) else None

    rows = []
    for hx, h in (chist or {}).get('hx', {}).items():
        if not (h.get('sensitivity') or {}).get('is_terminal_CIT'):
            continue
        for c in h.get('cleans', []):
            if c.get('type') == 'TAM':
                continue
            dC = c.get('cit_measured_C')
            if not c.get('gain_estimable') or dC is None or dC <= 0:
                continue
            d = pd.Timestamp(c['date'])
            before, after = _window_mean(d, True), _window_mean(d, False)
            if before is None or after is None:
                continue
            measured_drop_tph = before - after   # FG should DROP after a clean recovers CIT
            plant_mmbtu_day = dC * PLANT['STD_ENERGY'] * feed_kbd
            plant_drop_tph = plant_mmbtu_day * MMBTU_TO_KJ / LEGACY['LHV_FG'] / 24 / 1000
            charge = (feed_kbd * 1000) * 0.1589873 / 24   # KBD -> m3/h, inverse of main()'s feed_kbd calc
            legacy_drop_tph = charge * LEGACY['RHO_CRUDE'] * LEGACY['CP_CRUDE'] * dC / (LEGACY['LHV_FG'] * LEGACY['FURNACE_EFF']) / 1000
            rows.append(dict(HX=hx, date=c['date'], cit_measured_C=dC,
                             fg_measured_drop_tph=round(measured_drop_tph, 3),
                             fg_plant_formula_drop_tph=round(plant_drop_tph, 3),
                             fg_legacy_formula_drop_tph=round(legacy_drop_tph, 3),
                             ratio_measured_vs_plant=(round(measured_drop_tph / plant_drop_tph, 2) if plant_drop_tph else None),
                             ratio_measured_vs_legacy=(round(measured_drop_tph / legacy_drop_tph, 2) if legacy_drop_tph else None)))

    if not rows:
        return dict(available=True, n_events=0, rows=[],
                    note='ไม่มีเหตุการณ์ล้าง terminal HX ที่มีทั้ง cit_measured_C และข้อมูล FG flow รอบวันนั้นให้เทียบ')
    ratios_plant = [r['ratio_measured_vs_plant'] for r in rows if r['ratio_measured_vs_plant'] is not None]
    ratios_legacy = [r['ratio_measured_vs_legacy'] for r in rows if r['ratio_measured_vs_legacy'] is not None]
    return dict(
        available=True, n_events=len(rows), window_days=window_days, rows=rows,
        median_ratio_measured_vs_plant=(round(float(np.median(ratios_plant)), 2) if ratios_plant else None),
        median_ratio_measured_vs_legacy=(round(float(np.median(ratios_legacy)), 2) if ratios_legacy else None),
        note=('ratio ~1.0 = สูตรทำนาย FG-flow ที่ลดลงจริงได้ตรง · ratio<1 = สูตรทำนายสูงเกินจริง · ratio>1 = ทำนายต่ำไป · '
              'ค่าจริงมี noise สูง (FG flow ขึ้นกับปัจจัยอื่นด้วย เช่น O2/charge rate/crude grade ไม่ใช่แค่ CIT — '
              'n เล็ก อย่าตีความเป็นการ validate สูตรที่แม่นยำ เป็นเพียง sanity-check ทิศทาง)')
    )


def main():
    ranking = _load('hx_ranking.json', [])
    topo = _load('pfd_topology.json', {})
    chist = _load('cleaning_history.json')

    charge = (topo.get('nodes', {}).get('E113A', {}).get('cold_flow_val')
              or next((f['value'] for f in topo.get('furnace', []) if f.get('key') == 'CHARGE'), None)
              or 525.0)
    feed_kbd = charge * 24 / M3_PER_BBL / 1000   # m³/h -> bbl/day -> KBD (thousand bbl/day)

    def plant_saving_yr(dC):   # THB/year (plant formula)
        return dC * PLANT['STD_ENERGY'] * feed_kbd * PLANT['NG_PRICE'] * \
               PLANT['DAYS_PER_YEAR'] * PLANT['CIT_DECAY_FACTOR']

    def legacy_fg_ton_h(dC):   # tonnes/hr fuel-gas reduction (first-principles energy balance)
        kgph = charge * LEGACY['RHO_CRUDE'] * LEGACY['CP_CRUDE'] * dC / (LEGACY['LHV_FG'] * LEGACY['FURNACE_EFF'])
        return kgph / 1000

    def legacy_baht_day(dC):   # THB/day (first-principles cross-check)
        return legacy_fg_ton_h(dC) * LEGACY['HOURS_PER_DAY'] * LEGACY['FG_PRICE']

    def legacy_co2_ton_day(dC):   # tonnes CO2/day avoided, same fuel-gas-reduction basis
        return legacy_fg_ton_h(dC) * LEGACY['HOURS_PER_DAY'] * LEGACY['CO2_FACTOR']

    calib = event_study_calibration(chist)

    cand, blocked = [], []
    for r in ranking:
        meas = measured_cit_gain(chist, r['HX'])
        model = r.get('expected_CIT_gain_C')
        is_term = bool(((chist or {}).get('hx', {}).get(r['HX'], {}).get('sensitivity') or {}).get('is_terminal_CIT'))
        if meas is not None:
            dC, src, calib_factor = meas, 'measured', None
        elif model and model > 0:
            dC, calib_factor = calibrated_model_gain(model, is_term, calib)
            src = 'model_calibrated'
            if dC is None:
                # measured events contradict the model for this group -> no economic claim
                blocked.append(dict(HX=r['HX'],
                                    group='terminal' if is_term else 'non_terminal',
                                    model_cit_gain_C=round(float(model), 2),
                                    reason='CALIBRATION_CONTRADICTED_BY_EVENTS'))
                continue
        else:
            continue
        if dC is None or dC <= 0:
            continue
        cand.append((r, dC, src, calib_factor))
    cand.sort(key=lambda t: t[0].get('priority_score', 0), reverse=True)

    # Uncertainty layer: every published ΔCIT/saving also carries a P10/P50/P90 built from
    # the audited event spread (bootstrap) plus declared price/efficiency/decay assumptions,
    # so a single-event estimate and an 11-event median are no longer displayed identically.
    rng = np.random.default_rng(UNCERTAINTY['random_seed'])
    n_draws = int(UNCERTAINTY['n_draws'])
    cum_cit_draws = np.zeros(n_draws)
    cum_yr_draws = np.zeros(n_draws)

    per_hx, cum_cit, cum_yr, cum_co2 = [], 0.0, 0.0, 0.0
    for i, (r, dC, src, calib_factor) in enumerate(cand, 1):
        yr = plant_saving_yr(dC)
        day = yr / PLANT['DAYS_PER_YEAR']
        cost = CLEANING_COST_BY_HX.get(r['HX'], DEFAULT_CLEANING_COST)
        co2_ton_day = legacy_co2_ton_day(dC)   # legacy first-principles basis (see fg_ton_h)
        cum_cit += dC
        cum_yr += yr
        cum_co2 += co2_ton_day
        gain_stats = measured_cit_gain_stats(chist, r['HX'])
        samples = measured_cit_gain_samples(chist, r['HX']) if src == 'measured' else None
        cit_draws = _cit_gain_draws(
            rng, n_draws, samples=samples, point=dC,
            rel_sd=(UNCERTAINTY['calibration_rel_sd'] if src == 'model_calibrated' else None))
        yr_draws = saving_draws(rng, cit_draws, feed_kbd)
        cum_cit_draws = cum_cit_draws + cit_draws
        cum_yr_draws = cum_yr_draws + yr_draws
        cit_interval = _percentiles(cit_draws)
        yr_interval = _percentiles(yr_draws, digits=0)
        per_hx.append(dict(
            HX=r['HX'], rank=i,
            cit_gain_C=round(dC, 2), cit_gain_source=src,
            cit_gain_n_events=gain_stats['n'], cit_gain_min_C=gain_stats['min'], cit_gain_max_C=gain_stats['max'],
            cit_gain_model_C=(round(float(r['expected_CIT_gain_C']), 2)
                              if r.get('expected_CIT_gain_C') else None),
            cit_gain_calibration_factor=calib_factor,
            cit_gain_p10_C=cit_interval['p10'], cit_gain_p50_C=cit_interval['p50'],
            cit_gain_p90_C=cit_interval['p90'],
            saving_thb_yr_p10=yr_interval['p10'], saving_thb_yr_p50=yr_interval['p50'],
            saving_thb_yr_p90=yr_interval['p90'],
            uncertainty_basis=('bootstrap_of_audited_events' if samples and len(samples) >= 2
                               else 'assumed_relative_spread'),
            saving_thb_yr=round(yr), baht_day=round(day),
            cleaning_cost=cost, cleaning_cost_assumed=COSTS_ASSUMED,
            payback_days=(round(cost / day, 1) if day > 0 else None),
            legacy_baht_day=round(legacy_baht_day(dC)),   # cross-check (LHV/η formula)
            legacy_fg_reduction_ton_h=round(legacy_fg_ton_h(dC), 3),
            legacy_co2_reduction_ton_day=round(co2_ton_day, 3),
            cum_cit_C=round(cum_cit, 2), cum_saving_thb_yr=round(cum_yr),
            cum_baht_day=round(cum_yr / PLANT['DAYS_PER_YEAR']),
            cum_co2_reduction_ton_day=round(cum_co2, 3),
        ))

    # Physical-headroom check: the summed ΔCIT cannot exceed the gap between the current CIT
    # and its target -- restoring every HX to clean cannot raise CIT past the clean-train
    # value. A sum above the headroom means the per-HX gains double-count the same heat and
    # must not be read as an attainable saving.
    # Joint-simulation ceiling: the per-HX sum double-counts heat in a series train. The
    # hybrid network artifact (published earlier in the same run) carries a JOINT ΔCIT for the
    # top-k sets, simulated with the whole set restored at once. Use the largest usable set as
    # the network ceiling, and refuse to use it when the joint curve is non-monotonic (a
    # condition-factor extrapolation artefact) or the network artifact is absent.
    network = _load('hybrid_network_model.json', {}) or {}
    joint_rows = network.get('joint_cumulative') or []
    joint_status = network.get('joint_cumulative_status') or {}
    joint_generation = (network.get('_meta') or {}).get('generation_id')
    joint_usable = bool(joint_rows) and bool(joint_status.get('monotonic', False))
    joint_reference = (max(joint_rows, key=lambda r: r.get('k', 0)) if joint_rows else None)
    joint_block = dict(
        available=bool(joint_rows),
        usable_as_ceiling=joint_usable,
        counterfactual_basis=joint_status.get('counterfactual_basis'),
        monotonic=joint_status.get('monotonic'),
        network_generation_id=joint_generation,
        k=(joint_reference or {}).get('k'),
        hx_set=(joint_reference or {}).get('hx_set'),
        joint_cit_recovery_c=(joint_reference or {}).get('joint_cit_recovery_c'),
        additive_sum_c=(joint_reference or {}).get('additive_sum_c'),
        max_additive_overstatement_pct=joint_status.get('max_additive_overstatement_pct'),
        note=('เพดานจาก joint simulation ของ hybrid network (ชุด HX ถูกล้างพร้อมกันในแบบจำลองเดียว) — '
              'ถ้าเส้น joint ไม่ monotonic หรือไม่มี artifact จะไม่ใช้เป็นเพดาน และต้องถือว่าผลรวมต่อ HX '
              'เป็น upper bound เท่านั้น'),
    )

    cit_now = next((f['value'] for f in topo.get('furnace', []) if f.get('key') == 'CIT'), None)
    cit_target = next((f.get('target') for f in topo.get('furnace', [])
                       if f.get('key') == 'CIT' and f.get('target')), None) or 258.05
    headroom_C = (round(float(cit_target) - float(cit_now), 2)
                  if cit_now is not None and np.isfinite(cit_now) else None)
    headroom_exceeded = bool(headroom_C is not None and cum_cit > headroom_C)

    totals = dict(n_hx=len(per_hx), cum_cit_C=round(cum_cit, 2),
                  saving_thb_yr=round(cum_yr),
                  baht_day=round(cum_yr / PLANT['DAYS_PER_YEAR']),
                  co2_reduction_ton_day=round(cum_co2, 3),
                  cum_cit_C_p10=_percentiles(cum_cit_draws)['p10'],
                  cum_cit_C_p50=_percentiles(cum_cit_draws)['p50'],
                  cum_cit_C_p90=_percentiles(cum_cit_draws)['p90'],
                  saving_thb_yr_p10=_percentiles(cum_yr_draws, digits=0)['p10'],
                  saving_thb_yr_p50=_percentiles(cum_yr_draws, digits=0)['p50'],
                  saving_thb_yr_p90=_percentiles(cum_yr_draws, digits=0)['p90'],
                  uncertainty_assumptions={k: v for k, v in UNCERTAINTY.items()
                                           if k not in ('n_draws', 'random_seed')},
                  uncertainty_note=(
                      'ΔCIT: bootstrap ของเหตุการณ์ที่ตรวจสอบแล้ว (n>=2) หรือค่าสมมติ spread เมื่อมี '
                      'ข้อมูลจุดเดียว/ใช้โมเดล · ค่าเงิน: Monte Carlo บน STD_ENERGY (lognormal), '
                      'NG price, decay factor — ทุกช่วงเป็น ASSUMPTION ยังไม่ผ่านการอนุมัติ'),
                  cit_now_C=(round(float(cit_now), 2) if cit_now is not None else None),
                  cit_target_C=round(float(cit_target), 2),
                  cit_headroom_C=headroom_C,
                  headroom_exceeded=headroom_exceeded,
                  headroom_capped_saving_thb_yr=(round(plant_saving_yr(headroom_C))
                                                 if headroom_exceeded and headroom_C and headroom_C > 0 else None),
                  headroom_caveat=(
                      'ผลรวม ΔCIT สูงกว่าช่องว่างจริงระหว่าง CIT ปัจจุบันกับเป้า — เป็นสัญญาณว่าค่าต่อ HX '
                      'นับความร้อนก้อนเดียวกันซ้ำ ใช้ headroom_capped_saving_thb_yr เป็นเพดานที่เป็นไปได้ '
                      'ทางกายภาพ และต้องให้ production/13 จำลองปฏิสัมพันธ์จริงก่อนใช้ตัวเลขใด ๆ'
                      if headroom_exceeded else None),
                  blocked_hx=blocked,
                  joint_simulation=joint_block,
                  # Defensible ceiling = the tightest of (additive sum, joint network
                  # simulation, physical CIT headroom). Published separately from the sum so a
                  # reviewer sees both the optimistic and the defensible figure.
                  defensible_cit_gain_C=round(min(
                      [cum_cit]
                      + ([float(joint_block['joint_cit_recovery_c'])] if joint_usable
                         and joint_block['joint_cit_recovery_c'] is not None else [])
                      + ([float(headroom_C)] if headroom_C is not None and headroom_C > 0 else [])
                  ), 2),
                  defensible_saving_thb_yr=round(plant_saving_yr(min(
                      [cum_cit]
                      + ([float(joint_block['joint_cit_recovery_c'])] if joint_usable
                         and joint_block['joint_cit_recovery_c'] is not None else [])
                      + ([float(headroom_C)] if headroom_C is not None and headroom_C > 0 else [])
                  ))),
                  independence_caveat=(
                      'ผลรวมนี้บวก ΔCIT ของแต่ละ HX ตรงๆ โดยสมมติว่าเป็นอิสระต่อกัน แต่ในเทรน '
                      'preheat แบบอนุกรม การล้าง HX ตัวหนึ่งจะเปลี่ยน ΔT ที่ HX ถัดไปในเทรนได้รับ '
                      'จริง — ตัวเลขนี้จึงเป็นค่าประมาณขอบบน (upper bound) ไม่ใช่ผลลัพธ์ที่ผ่านการ '
                      'จัดลำดับ/จำลองปฏิสัมพันธ์ระหว่าง HX จริง ซึ่งเป็นหน้าที่ของ '
                      'production/13_cleaning_plan_optimization.ipynb'))

    # slide reproduction check (E113A: ΔCIT=2, Feed=80, NG=390 -> 8,311,680)
    check = 2 * PLANT['STD_ENERGY'] * 80 * PLANT['NG_PRICE'] * 360 * 0.5

    fg_check = fg_flow_cross_check(chist, feed_kbd)

    out = dict(formula='plant', plant_constants=PLANT, legacy_constants=LEGACY,
               m3_per_bbl=M3_PER_BBL,
               charge_m3h=round(float(charge), 1), feed_kbd=round(feed_kbd, 1),
               slide_check_thb_yr=round(check),
               cleaning_costs_assumed=COSTS_ASSUMED, basis=BASIS,
               cit_gain_model_calibration=calib,
               fg_flow_cross_check=fg_check,
               per_hx=per_hx, totals=totals)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    n_calibrated = sum(1 for p in per_hx if p['cit_gain_source'] == 'model_calibrated')
    print(f'Wrote {OUT.name}: {len(per_hx)} HX, feed {feed_kbd:.1f} KBD, '
          f'slide check {check:,.0f} THB/yr (expect 8,311,680), '
          f'total {totals["saving_thb_yr"]:,} THB/yr')
    print(f'dCIT model calibration: {calib["n_events"]} events, global ratio={calib["global_ratio"]}, '
          f'group ratio={calib["group_ratio"]} -> applied to {n_calibrated}/{len(per_hx)} HX with no measured history')


if __name__ == '__main__':
    main()
