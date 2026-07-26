/* CPHT topology-aware network evidence panel.
 * Plain React (no build step) so it can be loaded before the Babel dashboard bundle.
 * Read-only by design: this component only fetches a published JSON artifact.
 */
(function () {
  'use strict';

  const h = React.createElement;
  const DATA_URL = './data/hybrid_network_model.json';

  const css = `
    .cpht-mono-shell{min-height:100vh;border:6px solid #000;background:#f5f5f5;color:#111}
    .cpht-mono-shell header.glass{background:#fff!important;backdrop-filter:none!important;-webkit-backdrop-filter:none!important}
    .cpht-mono-shell .tabbtn.active{color:#000!important;font-weight:800!important}
    .cpht-mono-shell .tabbtn.active::after{height:4px!important;border-radius:0!important;background:#000!important}
    .mono-network button:focus-visible,.mono-network a:focus-visible,.mono-network input:focus-visible,.mono-network select:focus-visible,.mono-network textarea:focus-visible{outline:2px solid #000!important;outline-offset:2px!important}
    .mono-network button{min-height:44px}
    .mono-network{font-family:Helvetica,Arial,sans-serif;color:#111}
    .mono-network *{box-sizing:border-box}
    .mono-frame{border:2px solid #000;background:#fff}
    .mono-ribbon{display:flex;align-items:center;justify-content:space-between;gap:16px;min-height:44px;padding:8px 12px;background:#000;color:#fff;font-family:Arial Black,Helvetica,Arial,sans-serif;font-size:12px;letter-spacing:.08em;text-transform:uppercase}
    .mono-body{padding:16px}
    .mono-stamp{display:inline-flex;align-items:center;min-height:32px;padding:5px 9px;background:#fff;color:#000;font:700 11px SFMono-Regular,Menlo,Consolas,monospace;letter-spacing:.05em;white-space:nowrap}
    .mono-stamp-investigate{border:2px dashed #000;background:repeating-linear-gradient(135deg,#fff,#fff 5px,#e5e5e5 5px,#e5e5e5 8px)}
    .mono-stamp-candidate{border:3px double #000}
    .mono-stamp-no-data{border:1px dotted #6b6b6b;color:#3f3f3f}
    .mono-stamp-constraint{border:4px solid #000}
    .mono-stamp-pass{border:2px solid #000}
    .mono-stamp-fail{border:2px dashed #000}
    .mono-grid{display:grid;grid-template-columns:repeat(12,minmax(0,1fr));gap:12px}
    .mono-col-12{grid-column:span 12}.mono-col-8{grid-column:span 8}.mono-col-6{grid-column:span 6}.mono-col-4{grid-column:span 4}.mono-col-3{grid-column:span 3}
    .mono-metric{min-height:88px;border:1px solid #000;background:#fff;padding:12px}
    .mono-label{font-size:10px;font-weight:800;letter-spacing:.09em;text-transform:uppercase;color:#3f3f3f}
    .mono-value{margin-top:5px;font:700 20px SFMono-Regular,Menlo,Consolas,monospace;font-variant-numeric:tabular-nums}
    .mono-note{font-size:11px;line-height:1.45;color:#3f3f3f}
    .mono-decision{border:4px solid #000;background:#fff;padding:16px}
    .mono-decision strong{display:block;font-family:Arial Black,Helvetica,Arial,sans-serif;font-size:20px;line-height:1.15;text-transform:uppercase}
    .mono-table-wrap{overflow-x:auto;border:1px solid #000}
    .mono-table{width:100%;border-collapse:collapse;font-size:12px;background:#fff}
    .mono-table th{padding:9px 10px;background:#000;color:#fff;text-align:left;font-size:10px;letter-spacing:.07em;text-transform:uppercase;white-space:nowrap}
    .mono-table td{padding:9px 10px;border-top:1px solid #000;vertical-align:top}
    .mono-table .num{text-align:right;font-family:SFMono-Regular,Menlo,Consolas,monospace;font-variant-numeric:tabular-nums;white-space:nowrap}
    .mono-gate{display:grid;grid-template-columns:minmax(130px,1.25fr) minmax(90px,.55fr) minmax(180px,2fr);gap:8px;align-items:center;padding:9px 0;border-top:1px solid #000;font-size:11px}
    .mono-gate:first-child{border-top:0}
    .mono-path{border:1px solid #000;padding:10px;background:#fff}
    .mono-path-name{font:700 10px SFMono-Regular,Menlo,Consolas,monospace;text-transform:uppercase}
    .mono-path-chain{margin-top:6px;font:700 12px SFMono-Regular,Menlo,Consolas,monospace;line-height:1.6}
    .mono-warning{padding:9px 10px;border:2px dashed #000;background:repeating-linear-gradient(135deg,#fff,#fff 7px,#f0f0f0 7px,#f0f0f0 10px);font-size:11px;line-height:1.45}
    .mono-interaction-pos td:first-child{border-left:4px double #000}.mono-interaction-neg td:first-child{border-left:4px dashed #000}.mono-interaction-zero td:first-child{border-left:4px solid #a3a3a3}
    .mono-button{min-height:44px;padding:9px 14px;border:2px solid #000;background:#fff;color:#000;font-size:12px;font-weight:800;cursor:pointer}
    .mono-button:hover{background:#000;color:#fff}
    .mono-lineage{font:11px SFMono-Regular,Menlo,Consolas,monospace;line-height:1.55;overflow-wrap:anywhere}
    @media(max-width:900px){.mono-col-8,.mono-col-6,.mono-col-4,.mono-col-3{grid-column:span 12}.mono-gate{grid-template-columns:1fr}.mono-ribbon{align-items:flex-start;flex-direction:column}}
    @media(max-width:640px){.cpht-mono-shell{border-width:2px}.mono-body{padding:12px}.mono-grid{gap:8px}}
    @media(prefers-reduced-motion:reduce){*,*::before,*::after{animation-duration:.01ms!important;animation-iteration-count:1!important;transition-duration:.01ms!important;scroll-behavior:auto!important}}
  `;
  const style = document.createElement('style');
  style.setAttribute('data-cpht-mono', 'true');
  style.textContent = css;
  document.head.appendChild(style);

  function finite(value) {
    return typeof value === 'number' && Number.isFinite(value);
  }

  function canonicalHxId(value) {
    return typeof value === 'string' && value.length > 0 && value.trim() === value;
  }

  function number(value, digits) {
    return finite(value) ? Number(value).toFixed(digits == null ? 2 : digits) : 'NO DATA';
  }

  function dateText(value) {
    if (!value) return 'NO DATA';
    const parsed = new Date(value);
    return Number.isNaN(parsed.getTime()) ? String(value) : parsed.toISOString().replace('T', ' ').slice(0, 19) + ' UTC';
  }

  function unwrap(payload) {
    if (payload && Array.isArray(payload.data) && payload._meta) return payload.data;
    return payload;
  }

  function validate(payload) {
    if (!payload || typeof payload !== 'object' || Array.isArray(payload)) return 'root object';
    const required = ['network_validation', 'cleaning_event_validation', 'model_coverage_gate', 'latest_network', 'single_hx_counterfactuals', 'pairwise_interactions'];
    const missing = required.filter(function (key) { return !(key in payload); });
    if (missing.length) return missing.join(', ');
    if (!Array.isArray(payload.single_hx_counterfactuals)) return 'single_hx_counterfactuals must be an array';
    if (!Array.isArray(payload.pairwise_interactions)) return 'pairwise_interactions must be an array';
    return null;
  }

  function Stamp(props) {
    const kind = props.kind || 'candidate';
    return h('span', { className: 'mono-stamp mono-stamp-' + kind, role: 'status', 'aria-label': props.label }, props.label);
  }

  function Frame(props) {
    return h('section', { className: 'mono-frame ' + (props.className || '') },
      h('div', { className: 'mono-ribbon' }, h('span', null, props.title), props.stamp || null),
      h('div', { className: 'mono-body' }, props.children));
  }

  function Metric(props) {
    return h('div', { className: 'mono-metric ' + (props.className || '') },
      h('div', { className: 'mono-label' }, props.label),
      h('div', { className: 'mono-value' }, props.value),
      props.note ? h('div', { className: 'mono-note', style: { marginTop: '5px' } }, props.note) : null);
  }

  function Gate(props) {
    return h('div', { className: 'mono-gate' },
      h('strong', null, props.name),
      h('div', null, h(Stamp, { kind: props.passed ? 'pass' : 'fail', label: props.passed ? 'PASS' : 'FAIL' })),
      h('div', { className: 'mono-note' }, props.detail));
  }

  function MissingPanel(props) {
    const malformed = props.reason && props.reason !== 'HTTP 404';
    return h('div', { className: 'mono-network', 'aria-live': 'polite' },
      h(Frame, { title: 'Network evidence / scenario', stamp: h(Stamp, { kind: 'no-data', label: 'NO DATA' }) },
        h('div', { className: 'mono-decision' },
          h('div', { className: 'mono-label' }, malformed ? 'Artifact unavailable or invalid' : 'Optional artifact not published'),
          h('strong', { style: { marginTop: '7px' } }, 'INVESTIGATE — DO NOT SCHEDULE'),
          h('p', { className: 'mono-note', style: { marginTop: '9px', maxWidth: '76ch' } },
            malformed
              ? 'hybrid_network_model.json could not be validated. Preserve the current fallback and inspect the pipeline publication log.'
              : 'No hybrid network artifact exists in this immutable snapshot. Re-run the validated pipeline to generate and publish it; values are never reconstructed in the browser.'),
          props.reason ? h('div', { className: 'mono-lineage', style: { marginTop: '10px' } }, 'DETAIL: ' + props.reason) : null)));
  }

  function NetworkEvidencePanel(props) {
    const topo = props && props.topo;
    const stateTuple = React.useState({ loading: true, payload: null, error: null });
    const state = stateTuple[0];
    const setState = stateTuple[1];
    const expandedTuple = React.useState(false);
    const expanded = expandedTuple[0];
    const setExpanded = expandedTuple[1];

    React.useEffect(function () {
      let active = true;
      fetch(DATA_URL + '?t=' + Date.now(), { cache: 'no-store' })
        .then(function (response) {
          if (!response.ok) throw new Error('HTTP ' + response.status);
          return response.json();
        })
        .then(function (raw) {
          const payload = unwrap(raw);
          const invalid = validate(payload);
          if (invalid) throw new Error('Missing required fields: ' + invalid);
          if (active) setState({ loading: false, payload: payload, error: null });
        })
        .catch(function (error) {
          if (active) setState({ loading: false, payload: null, error: error.message || String(error) });
        });
      return function () { active = false; };
    }, []);

    if (state.loading) {
      return h('div', { className: 'mono-network', 'aria-live': 'polite' },
        h(Frame, { title: 'Network evidence / scenario', stamp: h(Stamp, { kind: 'candidate', label: 'LOADING' }) },
          h('p', { className: 'mono-note' }, 'Loading the optional immutable network artifact…')));
    }
    if (!state.payload) return h(MissingPanel, { reason: state.error });

    const data = state.payload;
    const network = data.network_validation || {};
    const pastOnly = network.past_only_reconstruction || {};
    const eventBlock = data.cleaning_event_validation || {};
    const events = eventBlock.metrics || {};
    const coverage = data.model_coverage_gate || {};
    const latest = data.latest_network || {};
    const singles = Array.isArray(data.single_hx_counterfactuals) ? data.single_hx_counterfactuals.slice() : [];
    const rawInteractions = Array.isArray(data.pairwise_interactions) ? data.pairwise_interactions.slice() : [];
    const interactions = rawInteractions.filter(function (row) {
      return row && canonicalHxId(row.hx_a) && canonicalHxId(row.hx_b)
        && row.hx_a !== row.hx_b
        && finite(row.pair_recovery_c) && finite(row.interaction_c);
    });
    const rejectedInteractionRows = rawInteractions.length - interactions.length;
    const branches = latest.branches && typeof latest.branches === 'object' ? Object.entries(latest.branches) : [];
    const warnings = Array.isArray(data.warnings) ? data.warnings : [];

    singles.sort(function (a, b) {
      const av = finite(a.cit_recovery_c) ? Number(a.cit_recovery_c) : -Infinity;
      const bv = finite(b.cit_recovery_c) ? Number(b.cit_recovery_c) : -Infinity;
      return bv - av;
    });
    interactions.sort(function (a, b) {
      return Math.abs(Number(b.interaction_c)) - Math.abs(Number(a.interaction_c));
    });

    const hybridGeneration = data._meta && data._meta.generation_id;
    const topoGeneration = topo && topo._meta && topo._meta.generation_id;
    const lineageMatch = Boolean(hybridGeneration && topoGeneration && hybridGeneration === topoGeneration);
    const overall = data.overall_acceptance_passed === true;
    const scheduler = data.scheduler_replacement_allowed === true;
    const interactionsValid = rawInteractions.length > 0 && rejectedInteractionRows === 0;
    const readyForReview = overall && scheduler && lineageMatch && interactionsValid;
    const statusKind = readyForReview ? 'candidate' : 'investigate';
    const statusLabel = readyForReview ? 'CANDIDATE' : 'INVESTIGATE';
    const decision = readyForReview ? 'PREPARE ENGINEERING REVIEW' : 'INVESTIGATE — DO NOT SCHEDULE';
    const shownInteractions = expanded ? interactions : interactions.slice(0, 16);

    const gateRows = [
      { name: 'Unanchored reconstruction', passed: network.passed === true, detail: 'n=' + number(network.n, 0) + ' · MAE=' + number(network.mae_c, 3) + ' °C · bias=' + number(network.bias_c, 3) + ' °C · persistence=' + number(network.persistence_mae_c, 3) + ' °C · ' + (network.measurement_fed_step_share_median === null || network.measurement_fed_step_share_median === undefined ? 'step source share unavailable' : (number(network.measurement_fed_step_share_median * 100, 0) + '% of steps fed by today\u2019s measurement')) },
      // The honest test: no information from the timestamp itself. Reported as its own gate row
      // because the unanchored residual above is a consistency check, not predictive skill.
      { name: 'Past-only reconstruction (no same-day data)', passed: pastOnly.beats_persistence === true, detail: pastOnly.usable === true ? ('n=' + number(pastOnly.n, 0) + ' · MAE=' + number(pastOnly.mae_c, 3) + ' °C · persistence=' + number(pastOnly.persistence_mae_c, 3) + ' °C · p95=' + number(pastOnly.p95_abs_error_c, 2) + ' °C · lag=' + number(pastOnly.lag_days, 0) + ' d → ΔCIT resolution floor') : (pastOnly.reason || 'not evaluated') },
      { name: 'Degraded per-HX ΔT steps', passed: (network.degraded_rows || 0) === 0, detail: number(network.degraded_rows, 0) + ' of ' + number(network.n, 0) + ' rows fell back to the measurement because a clean-ΔT prediction collapsed (that HX cannot be ranked on those rows)' },
      { name: 'Mix reconciliation bound', passed: network.mix_correction_bounded === true, detail: '|correction| median=' + number(network.mix_correction_abs_median_c, 3) + ' °C · max=' + number(network.mix_correction_abs_max_c, 3) + ' °C (reconciliation evidence, not recovered heat)' },
      // Decided on ATTRIBUTABLE events only: comparing a single-HX counterfactual against the CIT
      // step of a 16-exchanger turnaround is the wrong comparison, not a model error.
      { name: 'Cleaning efficacy (attributable events)', passed: events.passed === true, detail: 'attributable n=' + number((events.attributable || {}).n, 0) + ' · MAE=' + number((events.attributable || {}).mae_c, 3) + ' °C · confounded n=' + number((events.confounded || {}).n, 0) + ' (MAE=' + number((events.confounded || {}).mae_c, 3) + ' °C, excluded) · ' + (events.reason || 'criteria met') },
      { name: 'Per-HX model coverage', passed: coverage.passed === true, detail: number(coverage.accepted_assets, 0) + ' accepted / ' + number(coverage.required, 0) + ' required' },
      { name: 'Overall analytical acceptance', passed: overall, detail: data.selected_operational_method || 'NO DATA' },
      { name: 'Scheduler replacement', passed: scheduler, detail: scheduler ? 'candidate replacement permitted' : 'existing reduced-form scheduler remains authoritative' },
      { name: 'Pair interaction schema', passed: interactionsValid, detail: interactionsValid ? (rawInteractions.length + ' finite joint rows') : (rejectedInteractionRows + ' rejected / ' + rawInteractions.length + ' total rows; readiness blocked') },
      { name: 'Snapshot lineage', passed: lineageMatch, detail: hybridGeneration && topoGeneration ? ('network=' + hybridGeneration + ' · topology=' + topoGeneration) : 'generation ID unavailable for one or both artifacts' }
    ];

    return h('div', { className: 'mono-network', 'aria-live': 'polite' },
      h('div', { className: 'mono-ribbon', style: { marginBottom: '12px', border: '2px solid #000' } },
        h('span', null, 'CPHT-2 topology-aware evidence'),
        h('span', { style: { fontFamily: 'SFMono-Regular,Menlo,Consolas,monospace', fontSize: '10px' } }, 'READ-ONLY DECISION SUPPORT')),

      h('div', { className: 'mono-grid' },
        h('div', { className: 'mono-col-12 mono-decision' },
          h('div', { style: { display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: '12px', flexWrap: 'wrap' } },
            h('div', null,
              h('div', { className: 'mono-label' }, 'Safe decision pole'),
              h('strong', { style: { marginTop: '7px' } }, decision),
              h('p', { className: 'mono-note', style: { marginTop: '8px', maxWidth: '82ch' } },
                'A passed model is still not a plant approval. Multi-HX benefit must come from joint topology simulation; never add the marginal rows below.')),
            h(Stamp, { kind: statusKind, label: statusLabel }))),

        h(Metric, { className: 'mono-col-3', label: 'Simulated CIT (anchored)', value: number(latest.cit, 2) + (finite(latest.cit) ? ' °C' : ''), note: network.anchored_is_identity ? 'display only: identical to measured CIT by construction' : 'candidate topology reconstruction' }),
        h(Metric, { className: 'mono-col-3', label: 'Mixed branch outlet', value: number(latest.mixed_c, 2) + (finite(latest.mixed_c) ? ' °C' : ''), note: 'after reconciliation correction' }),
        h(Metric, { className: 'mono-col-3', label: 'Mix correction', value: number(latest.mix_balance_correction_c, 2) + (finite(latest.mix_balance_correction_c) ? ' °C' : ''), note: 'anchors mixed temp to measured 1TI115 — simulated CIT then equals the measurement by construction' }),
        h(Metric, { className: 'mono-col-3', label: 'Active terminal', value: latest.active_terminal || 'NO DATA', note: 'alternate-terminal runs are routing scenarios' }),

        h(Frame, { className: 'mono-col-6', title: 'Acceptance gates', stamp: h(Stamp, { kind: overall ? 'candidate' : 'investigate', label: overall ? 'ANALYTICAL PASS' : 'ANALYTICAL FAIL' }) },
          gateRows.map(function (gate) { return h(Gate, Object.assign({ key: gate.name }, gate)); })),

        h(Frame, { className: 'mono-col-6', title: 'Physical propagation paths', stamp: h(Stamp, { kind: 'candidate', label: 'TOPOLOGY' }) },
          branches.length ? branches.map(function (entry) {
            const name = entry[0];
            const branch = entry[1] || {};
            const steps = Array.isArray(branch.steps) ? branch.steps : [];
            return h('div', { className: 'mono-path', key: name, style: { marginBottom: '8px' } },
              h('div', { style: { display: 'flex', justifyContent: 'space-between', gap: '8px', flexWrap: 'wrap' } },
                h('span', { className: 'mono-path-name' }, name),
                h('span', { className: 'mono-lineage' }, number(branch.flow_m3_h, 1) + ' m³/h · OUT ' + number(branch.outlet_c, 2) + ' °C')),
              h('div', { className: 'mono-path-chain' }, steps.map(function (step) { return step.HX; }).join(' > ') || 'NO DATA'));
          }) : h('p', { className: 'mono-note' }, 'NO DATA — branch paths are absent.'),
          h('div', { className: 'mono-path', style: { marginTop: '8px', borderWidth: '2px' } },
            h('div', { className: 'mono-path-name' }, 'MIX > TERMINAL > F101'),
            h('div', { className: 'mono-path-chain' }, 'BRANCH MIX > ' + (latest.active_terminal || 'NO DATA') + ' > CIT / F101'))),

        h(Frame, { className: 'mono-col-12', title: 'Single-HX marginal counterfactuals', stamp: h(Stamp, { kind: 'candidate', label: 'DO NOT SUM' }) },
          h('p', { className: 'mono-note', style: { marginBottom: '10px' } },
            'Each value restores one HX in the current state. It is a marginal screening result, not a multi-HX plan and not proof that fouling caused the loss.'),
          h('div', { className: 'mono-table-wrap' },
            h('table', { className: 'mono-table' },
              h('thead', null, h('tr', null,
                h('th', null, 'Rank'), h('th', null, 'HX'), h('th', { style: { textAlign: 'right' } }, 'Marginal ΔCIT'), h('th', null, 'Model status'), h('th', null, 'Evidence status'))),
              h('tbody', null, singles.length ? singles.map(function (row, index) {
                return h('tr', { key: row.HX || index },
                  h('td', { className: 'num' }, String(index + 1)),
                  h('td', null, h('strong', null, row.HX || 'NO DATA')),
                  h('td', { className: 'num' }, number(row.cit_recovery_c, 3) + (finite(row.cit_recovery_c) ? ' °C' : '')),
                  h('td', null, row.model_status || 'NO DATA'),
                  h('td', null, h(Stamp, { kind: 'candidate', label: row.approval_status || 'CANDIDATE' })));
              }) : h('tr', null, h('td', { colSpan: 5 }, 'NO DATA')))))),

        h(Frame, { className: 'mono-col-12', title: 'Pair interaction residuals', stamp: h(Stamp, { kind: 'candidate', label: 'JOINT SIMULATION' }) },
          h('p', { className: 'mono-note', style: { marginBottom: '10px' } },
            'interaction = pair recovery − marginal(A) − marginal(B). Negative values mean an additive plan overstates benefit; positive values indicate complementarity.'),
          rejectedInteractionRows ? h('div', { className: 'mono-warning', style: { marginBottom: '10px' } },
            rejectedInteractionRows + ' malformed interaction row(s) rejected as NO DATA; no additive interpretation was assigned.') : null,
          h('div', { className: 'mono-table-wrap' },
            h('table', { className: 'mono-table' },
              h('thead', null, h('tr', null,
                h('th', null, 'HX A'), h('th', null, 'HX B'), h('th', { style: { textAlign: 'right' } }, 'Joint recovery'), h('th', { style: { textAlign: 'right' } }, 'Interaction'), h('th', null, 'Interpretation'))),
              h('tbody', null, shownInteractions.length ? shownInteractions.map(function (row, index) {
                const iv = Number(row.interaction_c);
                const cls = iv > 0.0005 ? 'mono-interaction-pos' : iv < -0.0005 ? 'mono-interaction-neg' : 'mono-interaction-zero';
                return h('tr', { className: cls, key: (row.hx_a || '') + '-' + (row.hx_b || '') + '-' + index },
                  h('td', null, row.hx_a || 'NO DATA'),
                  h('td', null, row.hx_b || 'NO DATA'),
                  h('td', { className: 'num' }, number(row.pair_recovery_c, 3) + (finite(row.pair_recovery_c) ? ' °C' : '')),
                  h('td', { className: 'num' }, (iv > 0 ? '+' : '') + number(iv, 3) + ' °C'),
                  h('td', null, iv > 0.0005 ? 'COMPLEMENTARY' : iv < -0.0005 ? 'ADDITIVE OVERSTATES' : 'APPROX. ADDITIVE'));
              }) : h('tr', null, h('td', { colSpan: 5 }, 'NO DATA'))))),
          interactions.length > 16 ? h('button', { type: 'button', className: 'mono-button', style: { marginTop: '10px' }, onClick: function () { setExpanded(!expanded); }, 'aria-expanded': expanded }, expanded ? 'SHOW TOP 16' : 'SHOW ALL ' + interactions.length) : null),

        h(Frame, { className: 'mono-col-8', title: 'Warnings and assumptions', stamp: h(Stamp, { kind: 'investigate', label: 'REVIEW REQUIRED' }) },
          warnings.length ? h('div', null, warnings.map(function (warning, index) { return h('div', { className: 'mono-warning', key: index, style: { marginBottom: '8px' } }, warning); })) : h('div', { className: 'mono-warning' }, 'No warning register was published; treat this as incomplete evidence.')),

        h(Frame, { className: 'mono-col-4', title: 'Lineage', stamp: h(Stamp, { kind: lineageMatch ? 'candidate' : 'investigate', label: lineageMatch ? 'ONE GENERATION' : 'MISMATCH' }) },
          h('div', { className: 'mono-lineage' },
            h('div', null, 'SCHEMA: ' + (data.schema_version || 'NO DATA')),
            h('div', null, 'SCOPE: ' + (data.scope || 'NO DATA')),
            h('div', null, 'GENERATED: ' + dateText(data.generated_at)),
            h('div', null, 'DATA AS OF: ' + dateText(data.data_as_of)),
            h('div', null, 'SNAPSHOT: ' + (hybridGeneration || 'NO DATA')),
            h('div', null, 'METHOD: ' + (data.method_status || 'NO DATA')),
            h('div', null, 'SCHEDULER REPLACEMENT: ' + (scheduler ? 'ALLOWED' : 'NOT ALLOWED'))))));
  }

  window.NetworkEvidencePanel = NetworkEvidencePanel;
}());
