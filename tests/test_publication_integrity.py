"""Publication-integrity and runtime fail-closed regression tests.

Covers the two boundaries a reviewer depends on:

* ``pipeline/run_integrity.publish_snapshot`` — staging-based, atomically promoted,
  hash/generation verified, and refused for any failed pipeline step;
* ``backend/server.py`` GET ``/data/*`` — serves only a fully verified immutable
  snapshot and fails closed otherwise.
"""
from __future__ import annotations

import http.client
import json
import threading
from datetime import datetime, timedelta, timezone
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from pipeline import run_integrity

REQUIRED = run_integrity.REQUIRED_ARTIFACTS
REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _clear_status_cache():
    run_integrity._status_cache.clear()
    yield
    run_integrity._status_cache.clear()


@pytest.fixture()
def repo(tmp_path, monkeypatch):
    """Isolated repository layout for publication tests."""
    dash_data = tmp_path / "dashboard" / "data"
    snapshots = tmp_path / "dashboard" / "snapshots"
    runs = tmp_path / "reports" / "runs"
    dash_data.mkdir(parents=True)
    snapshots.mkdir(parents=True)
    runs.mkdir(parents=True)
    monkeypatch.setattr(run_integrity, "ROOT", tmp_path)
    monkeypatch.setattr(run_integrity, "DASH_DATA", dash_data)
    monkeypatch.setattr(run_integrity, "SNAPSHOTS", snapshots)
    monkeypatch.setattr(run_integrity, "RUNS", runs)
    monkeypatch.setattr(run_integrity, "POINTER", dash_data / "current_snapshot.json")
    return tmp_path


def _write_live_artifacts(repo_root: Path, *, extra: dict | None = None):
    dash_data = repo_root / "dashboard" / "data"
    for name in REQUIRED:
        (dash_data / name).write_text(
            json.dumps({"artifact": name, "last_timestamp": "2026-06-02 00:00:00"}),
            encoding="utf-8",
        )
    for name, payload in (extra or {}).items():
        (dash_data / name).write_text(json.dumps(payload), encoding="utf-8")


def _steps(ok: bool = True):
    return [
        {"kind": "producer", "name": "authoritative crude profile", "ok": True},
        {"kind": "notebook", "name": "production/01_data_quality.ipynb", "ok": True},
        {"kind": "post", "name": "evidence & confidence surface", "ok": ok},
    ]


def _publish(repo_root: Path, generation_id="cpht-test", *, steps=None):
    return run_integrity.publish_snapshot(
        generation_id,
        input_path=None,
        step_results=_steps() if steps is None else steps,
        started_at="2026-07-22T00:00:00Z",
    )


def test_publication_stages_then_promotes_a_verified_generation(repo):
    _write_live_artifacts(repo)

    manifest = _publish(repo)

    snapshot_dir = repo / "dashboard" / "snapshots" / "cpht-test"
    assert manifest["generation_id"] == "cpht-test"
    assert manifest["validation"] == {"passed": True, "errors": []}
    assert (snapshot_dir / run_integrity.MANIFEST_NAME).is_file()
    assert (repo / "reports" / "runs" / "cpht-test" / run_integrity.MANIFEST_NAME).is_file()
    # no staging residue survives a successful publication
    assert [p.name for p in (repo / "dashboard" / "snapshots").iterdir()] == ["cpht-test"]

    pointer = json.loads(run_integrity.POINTER.read_text(encoding="utf-8"))
    assert pointer["generation_id"] == "cpht-test"
    assert pointer["snapshot"] == "snapshots/cpht-test"

    status = run_integrity.published_snapshot_status()
    assert status == {
        "ready": True,
        "generation_id": "cpht-test",
        "snapshot": "snapshots/cpht-test",
        "published_at": pointer["published_at"],
        "errors": [],
    }
    assert run_integrity.verify_snapshot(snapshot_dir) == []
    resolved = run_integrity.resolve_published_artifact("pfd_topology.json")
    assert resolved == snapshot_dir / "pfd_topology.json"


def test_publication_records_every_artifact_hash_exactly(repo):
    _write_live_artifacts(repo, extra={"hybrid_network_model.json": {"scope": "CPHT-2"}})

    manifest = _publish(repo)

    snapshot_dir = repo / "dashboard" / "snapshots" / "cpht-test"
    recorded = {entry["name"]: entry for entry in manifest["artifacts"]}
    assert "hybrid_network_model.json" in recorded
    for name, entry in recorded.items():
        path = snapshot_dir / name
        assert entry["sha256"] == run_integrity.sha256_file(path)
        assert entry["bytes"] == path.stat().st_size
        meta = json.loads(path.read_text(encoding="utf-8"))["_meta"]
        assert meta["generation_id"] == "cpht-test"


def test_failed_pipeline_step_blocks_publication_entirely(repo):
    _write_live_artifacts(repo)

    with pytest.raises(RuntimeError, match="Publication blocked"):
        _publish(repo, steps=_steps(ok=False))

    assert list((repo / "dashboard" / "snapshots").iterdir()) == []
    assert list((repo / "reports" / "runs").iterdir()) == []
    assert not run_integrity.POINTER.exists()


def test_incomplete_outputs_leave_no_snapshot_run_record_or_pointer(repo):
    _write_live_artifacts(repo)
    (repo / "dashboard" / "data" / "evidence.json").unlink()   # required artifact missing

    with pytest.raises(RuntimeError, match="Publish validation failed"):
        _publish(repo)

    assert list((repo / "dashboard" / "snapshots").iterdir()) == []
    assert list((repo / "reports" / "runs").iterdir()) == []
    assert not run_integrity.POINTER.exists()


def test_failed_publication_can_be_retried_with_the_same_generation_id(repo):
    _write_live_artifacts(repo)
    (repo / "dashboard" / "data" / "cleaning_plan.json").unlink()
    with pytest.raises(RuntimeError):
        _publish(repo)

    _write_live_artifacts(repo)
    manifest = _publish(repo)   # the aborted attempt must not have squatted the generation

    assert manifest["generation_id"] == "cpht-test"
    assert run_integrity.published_snapshot_status()["ready"] is True


def test_publication_preserves_the_previous_generation_on_failure(repo):
    _write_live_artifacts(repo)
    _publish(repo, "cpht-good")
    pointer_before = run_integrity.POINTER.read_text(encoding="utf-8")

    (repo / "dashboard" / "data" / "model_metrics.json").unlink()
    with pytest.raises(RuntimeError):
        _publish(repo, "cpht-bad")

    assert run_integrity.POINTER.read_text(encoding="utf-8") == pointer_before
    assert run_integrity.published_snapshot_status()["generation_id"] == "cpht-good"
    assert (repo / "dashboard" / "snapshots" / "cpht-good").is_dir()
    assert not (repo / "dashboard" / "snapshots" / "cpht-bad").exists()


def test_stale_staging_directory_is_never_published_or_served(repo):
    _write_live_artifacts(repo)
    stale = repo / "dashboard" / "snapshots" / f"{run_integrity.STAGING_PREFIX}cpht-old"
    stale.mkdir()
    (stale / "pfd_topology.json").write_text("{}", encoding="utf-8")

    _publish(repo)

    assert not stale.exists()
    run_integrity.POINTER.write_text(
        json.dumps({"generation_id": "cpht-old",
                    "snapshot": f"snapshots/{run_integrity.STAGING_PREFIX}cpht-old"}),
        encoding="utf-8",
    )
    status = run_integrity.published_snapshot_status()
    assert status["ready"] is False
    assert any("staging directory" in error for error in status["errors"])


def test_tampered_artifact_fails_closed_after_publication(repo):
    _write_live_artifacts(repo)
    _publish(repo)
    assert run_integrity.published_snapshot_status()["ready"] is True

    target = repo / "dashboard" / "snapshots" / "cpht-test" / "engineering_priority.json"
    payload = json.loads(target.read_text(encoding="utf-8"))
    payload["artifact"] = "edited by hand"
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    status = run_integrity.published_snapshot_status()
    assert status["ready"] is False
    assert any("SHA-256 mismatch" in error for error in status["errors"])
    assert run_integrity.resolve_published_artifact("pfd_topology.json") is None


def test_unmanifested_or_missing_artifact_fails_closed(repo):
    _write_live_artifacts(repo)
    _publish(repo)
    snapshot_dir = repo / "dashboard" / "snapshots" / "cpht-test"

    (snapshot_dir / "smuggled.json").write_text('{"_meta": {"generation_id": "x"}}', encoding="utf-8")
    errors = run_integrity.verify_snapshot(snapshot_dir)
    assert any("Unmanifested artifacts" in error for error in errors)

    (snapshot_dir / "smuggled.json").unlink()
    (snapshot_dir / "evidence.json").unlink()
    errors = run_integrity.verify_snapshot(snapshot_dir)
    assert any("Manifest artifact missing from snapshot" in error for error in errors)


def test_missing_manifest_and_pointer_fail_closed(repo):
    assert run_integrity.published_snapshot_status()["ready"] is False
    _write_live_artifacts(repo)
    _publish(repo)

    (repo / "dashboard" / "snapshots" / "cpht-test" / run_integrity.MANIFEST_NAME).unlink()
    status = run_integrity.published_snapshot_status()
    assert status["ready"] is False
    assert any("Missing run manifest" in error for error in status["errors"])


def test_pointer_cannot_escape_the_dashboard_root(repo):
    _write_live_artifacts(repo)
    _publish(repo)
    run_integrity.POINTER.write_text(
        json.dumps({"generation_id": "cpht-test", "snapshot": "../../etc"}), encoding="utf-8"
    )

    status = run_integrity.published_snapshot_status()
    assert status["ready"] is False
    assert any("escapes the dashboard root" in error for error in status["errors"])


def test_generation_lineage_is_checked_exactly():
    assert run_integrity.failed_step_names([{"name": "a", "ok": True}]) == []
    assert run_integrity.failed_step_names([{"name": "a", "ok": False}]) == ["a"]


def test_expected_generation_mismatch_is_reported(tmp_path):
    for name in REQUIRED:
        (tmp_path / name).write_text(
            json.dumps({"_meta": {"generation_id": "cpht-other"}}), encoding="utf-8"
        )
    errors = run_integrity.collect_validation_errors(
        tmp_path, expected_generation_id="cpht-expected"
    )
    assert errors
    assert all("Generation mismatch" in error for error in errors)


# ── runtime (backend) fail-closed behaviour ────────────────────────────────────

@pytest.fixture()
def serve(repo, monkeypatch):
    """Run backend/server.py's handler against the isolated repository layout."""
    from backend import server

    monkeypatch.setattr(server, "DASH", repo / "dashboard")
    monkeypatch.setattr(server, "ROOT", repo)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()

    def request(path):
        connection = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=10)
        try:
            connection.request("GET", path)
            response = connection.getresponse()
            body = response.read()
            try:
                parsed = json.loads(body)
            except ValueError:
                parsed = None
            return response.status, parsed, body
        finally:
            connection.close()

    try:
        yield request
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


def test_backend_refuses_artifacts_without_a_verified_snapshot(serve, repo):
    _write_live_artifacts(repo)   # mutable working copy exists but nothing is published

    status_code, payload, _ = serve("/data/pfd_topology.json")
    assert status_code == 409
    assert payload["error"] == 'no verified published snapshot'
    assert payload["snapshot_status"]["ready"] is False

    status_code, payload, _ = serve("/api/snapshot-status")
    assert status_code == 200
    assert payload["ready"] is False
    assert payload["errors"]


def test_backend_serves_only_the_published_generation(serve, repo):
    _write_live_artifacts(repo)
    _publish(repo)

    status_code, payload, _ = serve("/data/pfd_topology.json")
    assert status_code == 200
    assert payload["_meta"]["generation_id"] == "cpht-test"

    # An artifact that exists only in the mutable working copy is never served.
    (repo / "dashboard" / "data" / "unpublished.json").write_text("{}", encoding="utf-8")
    status_code, payload, _ = serve("/data/unpublished.json")
    assert status_code == 404
    assert payload["error"] == 'artifact not present in published snapshot'

    status_code, payload, _ = serve("/api/snapshot-status")
    assert status_code == 200
    assert payload == {
        "ready": True,
        "generation_id": "cpht-test",
        "snapshot": "snapshots/cpht-test",
        "published_at": payload["published_at"],
        "errors": [],
    }


def test_backend_fails_closed_when_a_published_artifact_is_tampered(serve, repo):
    _write_live_artifacts(repo)
    _publish(repo)
    assert serve("/data/pfd_topology.json")[0] == 200

    target = repo / "dashboard" / "snapshots" / "cpht-test" / "pfd_topology.json"
    target.write_text(json.dumps({"artifact": "tampered"}), encoding="utf-8")

    status_code, payload, _ = serve("/data/pfd_topology.json")
    assert status_code == 409
    assert any("SHA-256 mismatch" in error or "Missing _meta" in error
               for error in payload["snapshot_status"]["errors"])


def test_backend_status_redacts_repository_paths(serve, repo):
    _write_live_artifacts(repo)
    _publish(repo)
    (repo / "dashboard" / "snapshots" / "cpht-test" / run_integrity.MANIFEST_NAME).unlink()

    status_code, payload, _ = serve("/api/snapshot-status")
    assert status_code == 200
    assert payload["ready"] is False
    assert all(str(repo) not in error for error in payload["errors"])


def test_backend_still_serves_static_dashboard_assets(serve, repo):
    (repo / "dashboard" / "index.html").write_text("<html></html>", encoding="utf-8")

    status_code, _, body = serve("/")
    assert status_code == 200
    assert b"<html>" in body


# ── dashboard fail-closed surface ─────────────────────────────────────────────

DASHBOARD_HTML = Path(__file__).resolve().parent.parent / "dashboard" / "index.html"


def test_dashboard_gates_artifact_loading_on_snapshot_verification():
    source = DASHBOARD_HTML.read_text(encoding="utf-8")

    assert "/api/snapshot-status" in source
    # readiness is resolved BEFORE any artifact request is issued
    gate = source.index("const status=await fetchSnapshotStatus();")
    first_artifact_load = source.index("loadJSON('hx_ranking.json')")
    assert gate < first_artifact_load
    assert "if(!status.ready){setLoading(false);return;}" in source

    # an unverified snapshot replaces the whole dashboard, it does not warn behind it
    assert "if(snapStatus&&!snapStatus.ready)return <SnapshotFailClosed" in source
    assert "function SnapshotFailClosed(" in source
    assert "INVESTIGATE — DO NOT SCHEDULE" in source


def test_dashboard_fails_closed_on_generation_lineage_problems():
    source = DASHBOARD_HTML.read_text(encoding="utf-8")

    assert "if(lineageErrors.length)return <SnapshotFailClosed" in source
    for reason in (
        "artifacts disagree on generation_id",
        "pfd_topology.json has no generation_id",
        "are not the published generation",
    ):
        assert reason in source
    # the old behaviour (render everything behind a red mismatch banner) must not return
    assert "ARTIFACT GENERATION MISMATCH" not in source


# ── co-generation (freshness) and override lineage ────────────────────────────

def _age_artifact(repo_root: Path, name: str, seconds_before: float = 3600.0):
    """Make one working-copy artifact look like it predates the run being published."""
    import os
    target = repo_root / "dashboard" / "data" / name
    stat = target.stat()
    old = stat.st_mtime - seconds_before
    os.utime(target, (old, old))
    return target


def test_publication_refuses_artifacts_not_regenerated_by_this_run(repo):
    _write_live_artifacts(repo)
    started_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    _age_artifact(repo, "forecast_6mo.json")

    with pytest.raises(RuntimeError) as failure:
        run_integrity.publish_snapshot(
            "cpht-partial", input_path=None, step_results=_steps(), started_at=started_at,
        )
    assert "not regenerated by this run" in str(failure.value)
    assert "forecast_6mo.json" in str(failure.value)
    assert list((repo / "dashboard" / "snapshots").iterdir()) == []
    assert not run_integrity.POINTER.exists()


def test_publication_records_artifact_freshness_and_accepts_a_full_rerun(repo):
    _write_live_artifacts(repo)
    started_at = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat().replace("+00:00", "Z")

    manifest = run_integrity.publish_snapshot(
        "cpht-fresh", input_path=None, step_results=_steps(), started_at=started_at,
    )

    assert all(entry.get("source_modified_at") for entry in manifest["artifacts"])
    assert run_integrity.stale_artifact_errors(manifest["artifacts"], started_at) == []
    assert run_integrity.published_snapshot_status()["ready"] is True


def test_operator_overrides_are_recorded_as_run_lineage(repo):
    _write_live_artifacts(repo)
    (repo / "dashboard" / "data" / "cost_overrides.json").write_text(
        json.dumps({"E113A": 250000}), encoding="utf-8")
    (repo / "dashboard" / "data" / "cit_floor_override.json").write_text(
        json.dumps({"max_deficit_C": 4.5}), encoding="utf-8")

    manifest = _publish(repo)

    recorded = {entry["name"]: entry for entry in manifest["interactive_overrides"]}
    assert set(recorded) == {"cost_overrides.json", "cit_floor_override.json"}
    assert recorded["cost_overrides.json"]["content"] == {"E113A": 250000}
    assert recorded["cit_floor_override.json"]["content"] == {"max_deficit_C": 4.5}
    assert all(entry["sha256"] for entry in recorded.values())
    # override files are inputs, not published artifacts
    snapshot_files = {p.name for p in (repo / "dashboard" / "snapshots" / "cpht-test").glob("*.json")}
    assert "cost_overrides.json" not in snapshot_files


def test_verification_is_repeated_even_when_the_stat_fingerprint_is_unchanged(repo, monkeypatch):
    import os
    _write_live_artifacts(repo)
    _publish(repo)
    assert run_integrity.published_snapshot_status()["ready"] is True

    # Rewrite one artifact preserving BOTH size and mtime: the cheap fingerprint cannot
    # see this, so only the periodic full re-hash catches it.
    target = repo / "dashboard" / "snapshots" / "cpht-test" / "evidence.json"
    stat = target.stat()
    original = target.read_bytes()
    tampered = bytearray(original)
    swap = next(i for i, byte in enumerate(tampered) if chr(byte).isdigit() or chr(byte).isalpha())
    tampered[swap] = ord("Z") if chr(tampered[swap]) != "Z" else ord("Y")
    target.write_bytes(bytes(tampered))
    os.utime(target, (stat.st_atime, stat.st_mtime))
    assert target.stat().st_size == stat.st_size

    monkeypatch.setattr(run_integrity, "MAX_VERIFICATION_AGE_SECONDS", 0.0)
    status = run_integrity.published_snapshot_status()
    assert status["ready"] is False
    assert any("SHA-256 mismatch" in error or "Invalid JSON" in error or "Missing _meta" in error
               for error in status["errors"])


def test_orchestrator_never_publishes_after_a_post_failure():
    source = (REPO_ROOT / "pipeline" / "run_all.py").read_text(encoding="utf-8")
    assert "if ran_terminal and not post_failed:" in source
    # ... and the publish gate itself refuses a failed step even if a caller forgets
    assert "publication skipped after POST failure" in source
