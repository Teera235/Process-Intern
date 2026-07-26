"""
Zero-dependency backend for the CPHT dashboard (Python stdlib only — no
FastAPI/Flask needed, so it runs on any plant machine with plain Python).

Serves the static dashboard AND provides the "upload new data + re-analyze"
endpoint the operators asked for:

  GET  /                     -> dashboard/index.html
  GET  /<path>               -> static files under dashboard/
  POST /api/run              -> accept an uploaded cleaned-process file (raw
                                body; filename in X-Filename, optimization
                                params JSON in X-Params), validate its tag
                                columns against cpht_config, save it, and
                                regenerate dashboard/data/pfd_topology.json
                                (P&ID latest values + furnace constraints) from
                                the new data. Returns a JSON status report.

The heavier ranking/forecast recompute (notebooks 01->02->03->08->06->13) is the
`pipeline/` package (A6) — this endpoint refreshes the artifacts that a single
cleaned-process file can regenerate on its own and reports exactly what it did.

Run:  python backend/server.py         (defaults to http://localhost:8899)
"""
import os
import contextlib
import email.utils
import json, logging, sys, subprocess, io, threading, uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit
import pandas as pd

ROOT      = Path(__file__).resolve().parent.parent
DASH      = ROOT / 'dashboard'
NB        = ROOT / 'notebooks'
SRC       = ROOT / 'src'
# Repository-local fallback: the legacy workstation default (r'C:\Desktop\...') made this
# module create a directory literally named 'C:\Desktop\...' on macOS/Linux at import time.
DATA      = Path(os.environ.get('CPHT_DATA_DIR') or (ROOT / 'Data')).expanduser().resolve()
UPLOADS   = DATA / 'uploads'
UPLOADS.mkdir(parents=True, exist_ok=True)
TOPO_OUT  = DASH / 'data' / 'pfd_topology.json'
PARAMS_OUT= DASH / 'data' / 'opt_params.json'
EXECUTED_NB = ROOT / 'reports' / 'executed_notebooks'
EXECUTED_NB.mkdir(parents=True, exist_ok=True)
# Keep module import side-effect free: pytest, WSGI helpers, and other callers place
# their own flags in sys.argv.  The optional positional CLI port is parsed only in main.
PORT      = int(os.environ.get('PORT', 8899))

# Upload size cap -- previously /api/run and /api/run-full read `Content-Length` bytes
# unconditionally, so an arbitrarily large (or falsified) Content-Length could exhaust
# memory/disk before any tag validation ran. Override with CPHT_MAX_UPLOAD_MB.
MAX_UPLOAD_BYTES = int(os.environ.get('CPHT_MAX_UPLOAD_MB', 200)) * 1024 * 1024

# Guards /api/run-full against a second full-pipeline run starting while one is still
# in progress (run_all.py takes several minutes and mutates shared Data/ CSVs + dashboard
# JSON in place -- two overlapping runs would race on the same files). Tracks the most
# recently started pipeline subprocess; `_full_run_lock` only protects the brief
# check-then-launch window, not the run itself.
_full_run_lock = threading.Lock()
_full_run_proc = None


def _safe_filename(name):
    """Return just the basename of an untrusted X-Filename header value, rejecting
    anything that would let it escape UPLOADS/ (e.g. '../../evil.py', an absolute path,
    a Windows-style path, or a bare '..'). Both separator styles are normalized because
    pathlib follows the host OS and would otherwise treat backslashes as ordinary
    characters on macOS/Linux."""
    name = (name or '').strip()
    base = Path(name.replace('\\', '/')).name
    if not base or base in ('.', '..'):
        raise ValueError("X-Filename ไม่ถูกต้อง")
    return base


def _subprocess_env():
    inherited = os.environ.get('PYTHONPATH', '')
    pythonpath = os.pathsep.join(
        p for p in (str(ROOT), str(NB), str(ROOT / 'pipeline'), inherited) if p
    )
    return {**os.environ, 'PYTHONUTF8': '1', 'PYTHONIOENCODING': 'utf-8',
            'PYTHONPATH': pythonpath, 'CPHT_DATA_DIR': str(DATA)}

# Structured log file -- BaseHTTPRequestHandler.log_message() is overridden to a no-op below
# ("quieter console"), so previously nothing about a request/failure was persisted anywhere;
# this is the only record of what the backend did/failed on, across every endpoint, without
# watching the terminal live.
logging.basicConfig(
    level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[logging.FileHandler(DATA / 'backend_server.log', encoding='utf-8')])
log = logging.getLogger('backend.server')

sys.path.append(str(ROOT))
from src.domain.config import HX_CONFIG, CIT_TAG, TOTAL_CHARGE_TAG
from pipeline.run_integrity import published_snapshot_status, resolve_published_artifact
from src.events.review import append_review, read_reviews

sys.path.append(str(ROOT / 'pipeline'))
import cleaning_scheduler_network as SCHED
import export_economics as ECON
import export_cit_simulation as CITSIM

# tags a cleaned-process file MUST contain for the topology/furnace to rebuild
REQUIRED_TAGS = {CIT_TAG, TOTAL_CHARGE_TAG}
for cfg in HX_CONFIG.values():
    for k in ('cold_in', 'cold_out'):
        if cfg.get(k):
            REQUIRED_TAGS.add(cfg[k])

CTYPE = {'.html':'text/html','.js':'text/javascript','.css':'text/css','.json':'application/json',
         '.png':'image/png','.svg':'image/svg+xml','.ico':'image/x-icon'}


def validate_and_load(raw, filename):
    """Return (df, missing_tags). Raises ValueError on unreadable/invalid file."""
    buf = io.BytesIO(raw)
    if filename.lower().endswith(('.xlsx', '.xls')):
        df = pd.read_excel(buf)
    else:
        df = pd.read_csv(buf)
    if 'Timestamp' not in df.columns:
        raise ValueError("ไฟล์ต้องมีคอลัมน์ 'Timestamp' (schema เดียวกับ Process_information_cleaned.csv)")
    df = df.set_index('Timestamp')
    missing = sorted(t for t in REQUIRED_TAGS if t not in df.columns)
    return df, missing


def validate_raw_excel(raw, filename):
    """Return missing_tags for a RAW process Excel headed for the full pipeline
    (`/api/run-full` -> `run_all.py --input`). Raises ValueError on a file that
    isn't even readable/structured as `notebooks/01_data_cleaning.ipynb` expects
    (sheet 'Sheet1', tag names in row 4 / 1-indexed, data from row 8).

    Unlike `validate_and_load` above (which validates an already-cleaned CSV
    with tags as column headers), a raw historian export has tags embedded in
    a header ROW, not as DataFrame columns -- so this is a separate check, not
    a call to `validate_and_load`. Exists to close the gap where this upload
    path previously staged the file with zero validation and let a malformed
    file fail deep inside notebook 01 with a cryptic pandas error instead of a
    clear message at the boundary (docs/03 section 2.2, FR-DQ-* gap)."""
    if not filename.lower().endswith(('.xlsx', '.xls')):
        raise ValueError("ไฟล์ pipeline เต็มรูปแบบต้องเป็น .xlsx/.xls (raw historian export) ไม่ใช่ไฟล์ประเภทอื่น")
    buf = io.BytesIO(raw)
    try:
        raw_df = pd.read_excel(buf, sheet_name='Sheet1', header=None, nrows=8)
    except Exception as e:
        raise ValueError(f"อ่านไฟล์ Excel ไม่ได้ หรือไม่มี sheet ชื่อ 'Sheet1': {e}")
    if raw_df.shape[0] < 8 or raw_df.shape[1] < 4:
        raise ValueError("โครงสร้างไฟล์ไม่ตรงกับที่ pipeline คาดไว้ "
                          "(ต้องมีอย่างน้อย 8 แถว และ 4 คอลัมน์ก่อนถึงแถวข้อมูลจริง)")
    tags_row = raw_df.iloc[3, 3:]
    found_tags = {t for t in tags_row if isinstance(t, str)}
    return sorted(t for t in REQUIRED_TAGS if t not in found_tags)


def _normalized_request_path(request_target):
    """Decode and validate an HTTP origin-form request target before routing it.

    Classification must happen after decoding so encoded separators/dot segments cannot
    bypass the immutable ``/data/`` snapshot boundary. Backslashes are rejected rather
    than normalized because their separator semantics differ across clients/platforms.
    """
    parsed = urlsplit(request_target)
    if parsed.scheme or parsed.netloc or not parsed.path.startswith('/'):
        raise ValueError("invalid request target")
    try:
        path = unquote(parsed.path, errors='strict')
    except UnicodeDecodeError as exc:
        raise ValueError("invalid request path encoding") from exc
    if '\x00' in path or '\\' in path:
        raise ValueError("invalid request path separator")
    if any(component in ('.', '..') for component in path.split('/')):
        raise ValueError("dot segments are not allowed")
    return path


SCENARIO_INPUT_FILES = ('cost_overrides.json', 'cit_floor_override.json',
                        'furnace_limit_overrides.json')
SCENARIO_PLAN_ARTIFACT = 'cleaning_plan.json'
SCENARIO_LOG = DATA / 'interactive_scenarios.jsonl'


@contextlib.contextmanager
def _transient_plan_inputs(*, commit_inputs=False):
    """Run a what-if plan recompute without leaving a trace in publishable bytes.

    ``cleaning_plan.json`` is ALWAYS restored: only a validated pipeline run may
    produce the plan that gets published. The override input files are restored
    too unless the caller explicitly commits them for the next pipeline run.
    """
    targets = [DASH / 'data' / name
               for name in (*SCENARIO_INPUT_FILES, SCENARIO_PLAN_ARTIFACT)]
    saved = {path: (path.read_bytes() if path.is_file() else None) for path in targets}
    try:
        yield
    finally:
        for path, original in saved.items():
            if commit_inputs and path.name in SCENARIO_INPUT_FILES:
                continue
            if original is None:
                path.unlink(missing_ok=True)
            else:
                path.write_bytes(original)


def append_scenario(record):
    """Append-only audit trail for interactive what-if runs (never published)."""
    entry = dict(record)
    entry['scenario_id'] = uuid.uuid4().hex[:12]
    entry['created_at'] = datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')
    SCENARIO_LOG.parent.mkdir(parents=True, exist_ok=True)
    with SCENARIO_LOG.open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + '\n')
    log.info('interactive scenario %s recorded (%s)', entry['scenario_id'], entry.get('endpoint'))
    return entry


def snapshot_status_payload():
    """Snapshot readiness for the dashboard, with repository paths redacted.

    Verification reasons are produced by the publication layer and can contain
    absolute paths; the dashboard only needs the reason, not the filesystem
    layout of the host.
    """
    status = published_snapshot_status()
    root = str(ROOT)
    return {
        'ready': bool(status.get('ready')),
        'generation_id': status.get('generation_id'),
        'snapshot': status.get('snapshot'),
        'published_at': status.get('published_at'),
        'errors': [str(error).replace(root, '<repo>') for error in status.get('errors') or []],
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # quieter console
        pass

    def _send(self, code, body, ctype='application/json', extra_headers=None):
        # Single choke point every response goes through -- logging HERE (rather than at each
        # individual except-block across every endpoint below) means every non-2xx response
        # gets a persisted record automatically, including any future endpoint that forgets to
        # log its own errors.
        if code >= 400:
            log.error(f'{self.command} {self.path} -> {code}: '
                      f'{body if isinstance(body, dict) else "<binary/other>"}')
        else:
            log.info(f'{self.command} {self.path} -> {code}')
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        for k, v in (extra_headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        try:
            path = _normalized_request_path(self.path)
        except ValueError:
            return self._send(404, {'error': 'not found'})
        if path == '/api/event-reviews':
            return self._send(200, {'reviews': read_reviews(), 'identity_verified': False})
        if path == '/api/snapshot-status':
            return self._send(200, snapshot_status_payload())
        rel = 'index.html' if path in ('/', '') else path.lstrip('/')
        if rel.startswith('data/'):
            # Analytical artifacts are served ONLY from a fully verified immutable
            # snapshot: pointer present, manifest intact, every artifact hash and the
            # generation lineage matching, and no failed step in the published run.
            # Any failure (including "not published yet") fails closed rather than
            # falling back to the mutable dashboard/data working copy, which can hold
            # a mixture of runs or the partial outputs of a failed one.
            status = snapshot_status_payload()
            if not status['ready']:
                return self._send(409, {'error': 'no verified published snapshot',
                                        'snapshot_status': status})
            fp = resolve_published_artifact(Path(rel).name)
            if fp is None:
                return self._send(404, {'error': 'artifact not present in published snapshot',
                                        'snapshot_status': status})
        else:
            fp = (DASH / rel).resolve()
        if DASH.resolve() not in fp.parents or not fp.is_file():
            return self._send(404, {'error': 'not found'})
        # Last-Modified lets the dashboard detect when /api/run's "quick update" (topology
        # only) has left pfd_topology.json newer than hx_ranking.json/economics.json --
        # i.e. the displayed ranking/economics are stale relative to the current topology --
        # without requiring every pipeline export script to embed its own generated_at field.
        mtime = email.utils.formatdate(fp.stat().st_mtime, usegmt=True)
        self._send(200, fp.read_bytes(), CTYPE.get(fp.suffix, 'application/octet-stream'),
                   extra_headers={'Last-Modified': mtime})

    def do_POST(self):
        endpoint = self.path.split('?')[0]
        if endpoint == '/api/review-event':
            return self._review_event()
        if endpoint == '/api/run-full':
            return self._run_full()
        if endpoint == '/api/recompute-plan':
            return self._recompute_plan()
        if endpoint == '/api/recompute-tam-comparison':
            return self._recompute_tam_comparison()
        if endpoint == '/api/recompute-cit-simulation':
            return self._recompute_cit_simulation()
        if endpoint != '/api/run':
            return self._send(404, {'error': 'unknown endpoint'})
        try:
            n = int(self.headers.get('Content-Length', 0))
            if n > MAX_UPLOAD_BYTES:
                return self._send(413, {'error': f'ไฟล์ใหญ่เกินไป (>{MAX_UPLOAD_BYTES // (1024*1024)}MB)'})
            raw = self.rfile.read(n)
            filename = _safe_filename(self.headers.get('X-Filename', 'upload.csv'))
            try:
                params = json.loads(self.headers.get('X-Params', '{}'))
            except Exception:
                params = {}

            df, missing = validate_and_load(raw, filename)
            if missing:
                return self._send(422, {'error': f'ไฟล์ขาด tag ที่จำเป็น {len(missing)} คอลัมน์',
                                        'missing_tags': missing[:20]})

            # persist the validated file + params
            saved = UPLOADS / filename
            saved.write_bytes(raw)
            df.to_csv(UPLOADS / 'last_cleaned.csv')  # normalized CSV the builder reads
            PARAMS_OUT.write_text(json.dumps(params, ensure_ascii=False, indent=2), encoding='utf-8')

            # Preview-only topology rebuild. Serving reads exclusively from the verified
            # immutable snapshot, so writing pfd_topology.json into the working copy would
            # be invisible in the UI AND would poison the next publication (an artifact
            # produced outside the validated chain). Build into a scratch file instead and
            # return the preview in the response; publication still requires a full run.
            preview_dir = DATA / 'previews'
            preview_dir.mkdir(parents=True, exist_ok=True)
            preview_out = preview_dir / f'pfd_topology_preview_{uuid.uuid4().hex[:8]}.json'
            r = subprocess.run([sys.executable, str(SRC / 'reporting' / 'dashboard_topology.py'),
                                str(UPLOADS / 'last_cleaned.csv'), str(preview_out)],
                               capture_output=True, text=True, timeout=120)
            if r.returncode != 0:
                preview_out.unlink(missing_ok=True)
                return self._send(500, {'error': 'topology rebuild failed', 'detail': r.stderr[-800:]})
            try:
                topology_preview = json.loads(preview_out.read_text(encoding='utf-8'))
            finally:
                preview_out.unlink(missing_ok=True)
            scenario = append_scenario({
                'endpoint': '/api/run',
                'uploaded_file': filename,
                'rows': int(len(df)),
                'last_timestamp': str(df.index.max()),
                'params': params,
            })

            self._send(200, {
                'ok': True,
                'message': (f'ตรวจไฟล์ {filename} แล้ว ({len(df)} แถว, ล่าสุด {df.index.max()}) '
                            '— แสดงเป็น preview เท่านั้น'),
                'transient': True,
                'topology_preview': topology_preview,
                'scenario_id': scenario['scenario_id'],
                'note': ('ผลนี้ยังไม่ถูกเผยแพร่: snapshot ที่ dashboard ใช้จะเปลี่ยนเมื่อรัน '
                         'full pipeline สำเร็จและผ่านด่านตรวจสอบเท่านั้น (ปุ่ม "รัน pipeline เต็ม")'),
            })
        except ValueError as e:
            self._send(422, {'error': str(e)})
        except Exception as e:
            self._send(500, {'error': f'{type(e).__name__}: {e}'})

    def _review_event(self):
        try:
            n = int(self.headers.get('Content-Length', 0))
            if n > 1024 * 1024:
                return self._send(413, {'error': 'review payload too large'})
            body = json.loads(self.rfile.read(n).decode('utf-8') or '{}')
            record = append_review(body)
            self._send(200, {'ok': True, 'review': record})
        except (ValueError, json.JSONDecodeError) as exc:
            self._send(422, {'error': str(exc)})
        except Exception as exc:
            self._send(500, {'error': f'{type(exc).__name__}: {exc}'})

    def _recompute_plan(self):
        """Apply per-HX cleaning-cost overrides, an optional CIT-floor constraint, AND an
        optional furnace FG_FLOW limit override from the dashboard's "คำนวณใหม่" button, then
        actually re-run production/13_cleaning_plan_optimization.ipynb's optimizer (not a client-side approximation) so the
        returned schedule/priority genuinely reflects the new inputs. Blocking — takes
        ~10-30s (longer with a tight CIT floor/limit, since that adds SLSQP constraints);
        the dashboard shows a loading state while this runs.

        The result is a TRANSIENT what-if: notebook 13 must write through
        dashboard/data (its published contract), so this endpoint restores every
        publishable byte afterwards via `_transient_plan_inputs`. Previously the
        scenario plan stayed on disk and the next pipeline run published it as if
        the pipeline had produced it, with the override inputs invisible in the run
        manifest. Scenario inputs are appended to an audit log instead, and only
        an explicit `commit: true` keeps the override INPUT files for the next
        validated run (never the plan artifact itself)."""
        try:
            n = int(self.headers.get('Content-Length', 0))
            raw = self.rfile.read(n) if n else b'{}'
            try:
                body = json.loads(raw.decode('utf-8') or '{}')
            except Exception:
                body = {}
            overrides = body.get('overrides') or {}
            if not isinstance(overrides, dict):
                # value per HX is either a flat THB number or a {"methods":[...]} formula --
                # see export_economics.resolve_cost_override, this endpoint is a pure
                # passthrough (writes whatever shape it's given) so no schema change needed here.
                return self._send(422, {'error': 'overrides ต้องเป็น object {HX: cost | {"methods":[...]}}'})

            cit_floor_C = body.get('cit_floor_C')
            if cit_floor_C is not None:
                try:
                    cit_floor_C = float(cit_floor_C)
                except (TypeError, ValueError):
                    return self._send(422, {'error': 'cit_floor_C ต้องเป็นตัวเลข'})
            furnace_limits = body.get('furnace_limit_overrides')
            if furnace_limits and not isinstance(furnace_limits, dict):
                return self._send(422, {'error': 'furnace_limit_overrides ต้องเป็น object {key: limit}'})
            commit_inputs = body.get('commit') is True

            overrides_path = DASH / 'data' / 'cost_overrides.json'
            cit_floor_path = DASH / 'data' / 'cit_floor_override.json'
            furnace_limit_path = DASH / 'data' / 'furnace_limit_overrides.json'

            with _transient_plan_inputs(commit_inputs=commit_inputs):
                overrides_path.write_text(
                    json.dumps(overrides, ensure_ascii=False, indent=1), encoding='utf-8')
                if cit_floor_C is not None:
                    cit_floor_path.write_text(
                        json.dumps({'max_deficit_C': cit_floor_C}, indent=1), encoding='utf-8')
                elif cit_floor_path.exists():
                    cit_floor_path.unlink()   # fall back to notebook 13's default floor
                if furnace_limits:
                    furnace_limit_path.write_text(
                        json.dumps(furnace_limits, ensure_ascii=False, indent=1), encoding='utf-8')
                elif furnace_limit_path.exists():
                    furnace_limit_path.unlink()   # fall back to pfd_topology.json's static limit

                env = _subprocess_env()
                r = subprocess.run(
                    [sys.executable, '-m', 'nbconvert', '--to', 'notebook', '--execute',
                     f'--output-dir={EXECUTED_NB}',
                     '--ExecutePreprocessor.timeout=420',
                     str(NB / 'production' / '13_cleaning_plan_optimization.ipynb')],
                    capture_output=True, text=True, env=env, timeout=440)
                if r.returncode != 0:
                    return self._send(500, {'error': 'production/13_cleaning_plan_optimization.ipynb recompute failed',
                                            'detail': (r.stderr or '')[-1500:]})
                plan = json.loads((DASH / 'data' / 'cleaning_plan.json').read_text(encoding='utf-8'))

            scenario = append_scenario({
                'endpoint': '/api/recompute-plan',
                'overrides': overrides,
                'cit_floor_C': cit_floor_C,
                'furnace_limit_overrides': furnace_limits or None,
                'commit_inputs': commit_inputs,
                'plan_hx_count': len(plan.get('per_hx') or []),
            })
            floor_msg = f' · CIT floor {cit_floor_C}°C' if cit_floor_C is not None else ''
            fg_msg = f' · FG_FLOW limit {furnace_limits["FG_FLOW"]}t/h' if furnace_limits and furnace_limits.get('FG_FLOW') is not None else ''
            self._send(200, {
                'ok': True,
                'message': f'คำนวณใหม่แล้วด้วยค่าล้าง {len(overrides)} HX ที่แก้{floor_msg}{fg_msg}',
                'plan': plan,
                'scenario_id': scenario['scenario_id'],
                'transient': True,
                'note': ('ผลนี้เป็น what-if ชั่วคราว (ไม่ทับ snapshot ที่เผยแพร่) — '
                         'ถ้าต้องการให้เป็นแผนที่เผยแพร่ ต้องรัน pipeline เต็มอีกครั้ง'),
            })
        except subprocess.TimeoutExpired:
            self._send(504, {'error': 'คำนวณใหม่ใช้เวลานานเกินไป (>440s)'})
        except Exception as e:
            self._send(500, {'error': f'{type(e).__name__}: {e}'})

    def _recompute_tam_comparison(self):
        """Real TAM 3-year-vs-4-year scenario comparison (pipeline.cleaning_scheduler_network.
        compare_tam_cycles). Runs IN-PROCESS -- unlike _recompute_plan, this does NOT go through
        nbconvert/a fresh Jupyter kernel, avoiding that ~10-20s startup cost. That said, this is
        still SLOW in absolute terms (measured ~6 minutes for both scenarios combined): each
        scenario reruns the full 5-window SLSQP sweep over a multi-year horizon, and that cost
        dominates over the kernel-startup saving. Don't undersell this as "fast" in UI copy --
        the dashboard button explicitly warns it can take minutes. Applies
        the same overrides/cit_floor_C/furnace_limit_overrides shape _recompute_plan accepts (NOT
        persisted to disk -- this is a read-only "what if" comparison, doesn't affect
        cleaning_plan.json) so the comparison reflects whatever the dashboard currently has
        entered, without duplicating the override-resolution logic (reuses
        export_economics.resolve_cost_override)."""
        try:
            n = int(self.headers.get('Content-Length', 0))
            raw = self.rfile.read(n) if n else b'{}'
            try:
                body = json.loads(raw.decode('utf-8') or '{}')
            except Exception:
                body = {}

            def _load(name, default=None):
                p = DASH / 'data' / name
                return json.loads(p.read_text(encoding='utf-8')) if p.exists() else default

            econ = _load('economics.json', {})
            chist = _load('cleaning_history.json', {'hx': {}})
            logi = _load('cleaning_logistics.json', {'hx': []})
            sched_v1 = _load('cleaning_schedule.json')
            topo = _load('pfd_topology.json', {})

            overrides = body.get('overrides') or {}
            econ_live = dict(econ)
            econ_live['per_hx'] = [
                {**r, 'cleaning_cost': ECON.resolve_cost_override(overrides.get(r['HX']), r.get('cleaning_cost'))[0]}
                for r in econ.get('per_hx', [])
            ]

            cit_floor_C = body.get('cit_floor_C')
            if cit_floor_C is not None:
                cit_floor_C = float(cit_floor_C)
            furnace_limits = body.get('furnace_limit_overrides') or {}
            base_tam = body.get('base_tam') or str(SCHED.NEXT_TAM.date())
            years_options = tuple(body.get('years_options') or (3, 4))

            comparison = SCHED.compare_tam_cycles(
                econ_live, chist, logi, sched_v1, base_tam=base_tam, years_options=years_options,
                max_cit_deficit_C=cit_floor_C, topo=topo, limit_overrides=furnace_limits)
            # Scenario output is returned to the caller only.  It must not overwrite the
            # immutable canonical snapshot or the next pipeline's source artifacts.
            self._send(200, {'ok': True, 'comparison': comparison})
        except Exception as e:
            self._send(500, {'error': f'{type(e).__name__}: {e}'})

    def _recompute_cit_simulation(self):
        """Cleaning-plan wizard Step 1 ("เลือกอุณหภูมิเป้าหมาย"): given a target CIT (°C),
        recompute the absolute-CIT sawtooth via pipeline/export_cit_simulation.py, IN-PROCESS
        (no nbconvert/notebook kernel, no full SLSQP window re-sweep beyond what
        compute_schedule already does) so this responds fast enough for interactive use, unlike
        _recompute_plan's ~10-30s notebook rerun. Does not write cost_overrides.json /
        cit_floor_override.json — this is a read-only what-if for the wizard's chart, not a
        change to the committed cleaning_plan.json (that still requires the wizard's later
        "กรอกค่าใช้จ่าย" step + the existing recompute-plan flow)."""
        try:
            n = int(self.headers.get('Content-Length', 0))
            raw = self.rfile.read(n) if n else b'{}'
            try:
                body = json.loads(raw.decode('utf-8') or '{}')
            except Exception:
                body = {}
            target_cit_C = body.get('target_cit_C')
            if target_cit_C is not None:
                try:
                    target_cit_C = float(target_cit_C)
                except (TypeError, ValueError):
                    return self._send(422, {'error': 'target_cit_C ต้องเป็นตัวเลข'})
            tam_years = body.get('tam_years')
            if tam_years is not None:
                try:
                    tam_years = int(tam_years)
                except (TypeError, ValueError):
                    return self._send(422, {'error': 'tam_years ต้องเป็นจำนวนเต็ม'})

            sim = CITSIM.build_simulation(target_cit_C=target_cit_C, tam_years=tam_years)
            # Read-only scenario: return the result without replacing canonical output.
            self._send(200, {'ok': True, 'simulation': sim})
        except RuntimeError as e:
            self._send(422, {'error': str(e)})
        except Exception as e:
            self._send(500, {'error': f'{type(e).__name__}: {e}'})

    def _run_full(self):
        """Kick off the full notebook pipeline (run_all.py) in the background.
        Optionally stages an uploaded RAW process Excel first. Returns
        immediately — the full chain takes several minutes; the dashboard
        refreshes when the operator reloads after it finishes."""
        global _full_run_proc
        try:
            with _full_run_lock:
                if _full_run_proc is not None and _full_run_proc.poll() is None:
                    return self._send(409, {'error': 'pipeline เต็มรูปแบบกำลังรันอยู่ กรุณารอให้เสร็จก่อนเริ่มใหม่'})

                n = int(self.headers.get('Content-Length', 0))
                if n > MAX_UPLOAD_BYTES:
                    return self._send(413, {'error': f'ไฟล์ใหญ่เกินไป (>{MAX_UPLOAD_BYTES // (1024*1024)}MB)'})
                raw = self.rfile.read(n) if n else b''
                filename = self.headers.get('X-Filename', '')
                cmd = [sys.executable, str(ROOT / 'pipeline' / 'run_all.py'), '--timeout', '1200']
                staged = None
                if raw and filename:
                    filename = _safe_filename(filename)
                    missing = validate_raw_excel(raw, filename)
                    if missing:
                        return self._send(422, {'error': f'ไฟล์ขาด tag ที่จำเป็น {len(missing)} คอลัมน์',
                                                'missing_tags': missing[:20]})
                    staged = UPLOADS / filename
                    staged.write_bytes(raw)
                    cmd += ['--input', str(staged)]
                env = _subprocess_env()
                log = (UPLOADS / 'pipeline_last.log').open('wb')
                _full_run_proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
            self._send(200, {
                'ok': True, 'started': True,
                'message': ('เริ่มรัน pipeline เต็มรูปแบบแล้ว (รันโน้ตบุ๊ก 13 ไฟล์ อาจใช้เวลาหลายนาที)'
                            + (f' · ใช้ไฟล์ {filename}' if staged else ' · ใช้ข้อมูลปัจจุบัน')),
                'note': 'เมื่อเสร็จแล้วให้กดรีเฟรชหน้าเพื่อโหลดผลใหม่ · log: Data/uploads/pipeline_last.log',
            })
        except ValueError as e:
            self._send(422, {'error': str(e)})
        except Exception as e:
            self._send(500, {'error': f'{type(e).__name__}: {e}'})


if __name__ == '__main__':
    # bind 127.0.0.1 by default (local only, safe). Docker/intranet sets CPHT_BIND=0.0.0.0
    HOST = os.environ.get('CPHT_BIND', '127.0.0.1')
    cli_port = int(sys.argv[1]) if len(sys.argv) > 1 else PORT
    print(f'CPHT backend on http://{HOST}:{cli_port}/  (serving {DASH}, data={DATA})')
    print(f'  required tags for upload: {len(REQUIRED_TAGS)} columns')
    ThreadingHTTPServer((HOST, cli_port), Handler).serve_forever()
