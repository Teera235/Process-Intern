"""Opt-in headless-browser smoke test for the dashboard's fail-closed gate.

The dashboard is a Babel-in-the-browser bundle, so the only honest way to check that
(a) a verified snapshot renders the analytical shell and (b) an unverified one renders
ONLY the fail-closed alert, is to execute it. That needs Chrome and a real server, so
this test is opt-in:

    CPHT_UI_SMOKE=1 pytest tests/test_dashboard_render_smoke.py -q

It never mutates the published pointer: the "unverified" case is produced by pointing
the backend at an empty snapshot root via monkeypatched module paths.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CHROME_CANDIDATES = (
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/usr/bin/google-chrome",
    "/usr/bin/chromium",
)

pytestmark = pytest.mark.skipif(
    os.environ.get("CPHT_UI_SMOKE") != "1",
    reason="UI smoke test is opt-in: set CPHT_UI_SMOKE=1 (needs Chrome)",
)


def _chrome():
    for candidate in CHROME_CANDIDATES:
        if Path(candidate).is_file():
            return candidate
    found = shutil.which("google-chrome") or shutil.which("chromium")
    if found:
        return found
    pytest.skip("no Chrome/Chromium binary available")


def _dump_dom(url, root_id="root"):
    result = subprocess.run(
        [_chrome(), "--headless", "--disable-gpu", "--no-sandbox", "--hide-scrollbars",
         "--window-size=1440,1200", "--virtual-time-budget=15000", "--dump-dom", url],
        capture_output=True, text=True, timeout=180,
    )
    assert result.returncode == 0, result.stderr[-800:]
    dom = result.stdout
    match = re.search(rf'id="{root_id}">', dom)
    assert match, f"no #{root_id} element in the rendered DOM"
    # Only the RENDERED subtree counts: the page also inlines the component source, so
    # searching the whole document would match strings that were never rendered.
    rendered = dom[match.end():]
    script_start = rendered.find("<script")
    return rendered[:script_start] if script_start != -1 else rendered


@pytest.fixture()
def serve_dashboard():
    from backend import server

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    time.sleep(0.2)
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}/"
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


def test_verified_snapshot_renders_the_analytical_shell(serve_dashboard):
    from pipeline.run_integrity import published_snapshot_status

    if not published_snapshot_status()["ready"]:
        pytest.skip("no verified published snapshot in this working copy")
    root_html = _dump_dom(serve_dashboard)
    assert "cpht-mono-shell" in root_html
    assert "ENGINEERING REVIEW MODE" in root_html
    assert "NO VERIFIED SNAPSHOT" not in root_html


def test_unverified_snapshot_renders_only_the_fail_closed_alert(serve_dashboard, tmp_path, monkeypatch):
    from pipeline import run_integrity

    # Point verification at an empty pointer location: nothing published -> fail closed.
    monkeypatch.setattr(run_integrity, "POINTER", tmp_path / "current_snapshot.json")
    run_integrity._status_cache.clear()
    try:
        root_html = _dump_dom(serve_dashboard)
        assert "NO VERIFIED SNAPSHOT" in root_html
        assert 'role="alert"' in root_html
        assert "cpht-mono-shell" not in root_html
    finally:
        run_integrity._status_cache.clear()


def test_scenario_workbench_renders_its_sections(serve_dashboard):
    """The cleaning workbench must show the decision surfaces with real values, and must
    stamp the do-not-schedule pole while the model gates are failing."""
    from pipeline.run_integrity import ROOT as REPO_ROOT, published_snapshot_status

    status = published_snapshot_status()
    if not status["ready"]:
        pytest.skip("no verified published snapshot in this working copy")
    if not (REPO_ROOT / "dashboard" / status["snapshot"] / "cleaning_scenarios.json").is_file():
        pytest.skip("cleaning_scenarios.json not in the published snapshot yet")

    app_html = _dump_dom(serve_dashboard + "scenario.html", root_id="app")
    for section in ("5 อันดับแรกที่ควรจัดการ", "เปรียบเทียบ CIT: ล้าง vs ไม่ล้าง",
                    "ผลกระทบเชิงเครือข่าย", "สมการและงานวิจัยอ้างอิง"):
        assert section in app_html, section
    assert "INVESTIGATE — DO NOT SCHEDULE" in app_html
    assert "ไม่พบ snapshot ที่ตรวจสอบได้" not in app_html
    assert "°C" in app_html and "kW" in app_html          # numbers actually rendered


def test_scenario_workbench_fails_closed_without_verification(serve_dashboard, monkeypatch, tmp_path):
    from pipeline import run_integrity

    monkeypatch.setattr(run_integrity, "POINTER", tmp_path / "current_snapshot.json")
    run_integrity._status_cache.clear()
    try:
        app_html = _dump_dom(serve_dashboard + "scenario.html", root_id="app")
        assert "ไม่พบ snapshot ที่ตรวจสอบได้" in app_html
        assert 'role="alert"' in app_html
        assert "5 อันดับแรกที่ควรจัดการ" not in app_html
    finally:
        run_integrity._status_cache.clear()


def test_presentation_deck_renders_every_slide_with_published_values(serve_dashboard):
    """The customer deck must render from the snapshot and carry the limitations, not just value."""
    from pipeline.run_integrity import ROOT as REPO_ROOT, published_snapshot_status

    status = published_snapshot_status()
    if not status["ready"]:
        pytest.skip("no verified published snapshot in this working copy")
    if not (REPO_ROOT / "dashboard" / status["snapshot"] / "cleaning_scenarios.json").is_file():
        pytest.skip("cleaning_scenarios.json not in the published snapshot yet")

    app_html = _dump_dom(serve_dashboard + "deck.html", root_id="app")
    assert app_html.count('class="slide') >= 7
    for anchor in ("5 อันดับแรกที่ควรจัดการ", "ล้างสองตัวไม่ได้ผลเท่ากับผลของตัวหนึ่งบวกตัวหนึ่ง",
                   "สิ่งที่ระบบยัง", "INVESTIGATE — DO NOT SCHEDULE"):
        assert anchor in app_html, anchor
    assert "°C" in app_html and "M ฿" in app_html
    assert "ไม่พบ snapshot ที่ตรวจสอบได้" not in app_html


def test_presentation_deck_fails_closed_without_verification(serve_dashboard, monkeypatch, tmp_path):
    from pipeline import run_integrity

    monkeypatch.setattr(run_integrity, "POINTER", tmp_path / "current_snapshot.json")
    run_integrity._status_cache.clear()
    try:
        app_html = _dump_dom(serve_dashboard + "deck.html", root_id="app")
        assert "ไม่พบ snapshot ที่ตรวจสอบได้" in app_html
        assert "5 อันดับแรกที่ควรจัดการ" not in app_html
    finally:
        run_integrity._status_cache.clear()


def test_published_artifacts_are_json_and_single_generation():
    from pipeline.run_integrity import ROOT as REPO_ROOT, published_snapshot_status

    status = published_snapshot_status()
    if not status["ready"]:
        pytest.skip("no verified published snapshot in this working copy")
    snapshot = REPO_ROOT / "dashboard" / status["snapshot"]
    generations = set()
    for path in snapshot.glob("*.json"):
        if path.name == "run_manifest.json":
            continue
        generations.add(json.loads(path.read_text(encoding="utf-8"))["_meta"]["generation_id"])
    assert generations == {status["generation_id"]}
