"""Run manifests, validation, and immutable dashboard snapshot publication."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.governance import approval_summary, config_hash, utc_now


ROOT = Path(__file__).resolve().parents[1]
DASH_DATA = ROOT / "dashboard" / "data"
SNAPSHOTS = ROOT / "dashboard" / "snapshots"
RUNS = ROOT / "reports" / "runs"
POINTER = DASH_DATA / "current_snapshot.json"
SCHEMA_VERSION = "review-1.0"
MANIFEST_NAME = "run_manifest.json"
STAGING_PREFIX = ".staging-"
EXCLUDE = {
    "current_snapshot.json", "cost_overrides.json", "cit_floor_override.json",
    "furnace_limit_overrides.json", "opt_params.json",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_revision() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
            text=True, timeout=10, check=False,
        )
        return result.stdout.strip() or None
    except Exception:
        return None


def _data_as_of(payload: Any) -> str | None:
    if isinstance(payload, dict):
        for key in ("data_as_of", "last_timestamp", "as_of", "generated_at"):
            if payload.get(key) is not None:
                return str(payload[key])
    return None


def _decorate(payload: Any, generation_id: str, generated_at: str) -> Any:
    meta = {
        "generation_id": generation_id,
        "generated_at": generated_at,
        "data_as_of": _data_as_of(payload),
        "schema_version": SCHEMA_VERSION,
        "approval_summary": approval_summary(),
    }
    if isinstance(payload, dict):
        decorated = dict(payload)
        decorated["_meta"] = meta
        decorated.setdefault("approval_summary", meta["approval_summary"])
        decorated.setdefault("assumption_flags", meta["approval_summary"]["assumption_flags"])
        return decorated
    return {"data": payload, "_meta": meta, "approval_summary": meta["approval_summary"]}


REQUIRED_ARTIFACTS = (
    "pfd_topology.json", "engineering_priority.json", "model_metrics.json",
    "forecast_6mo.json", "cleaning_plan.json", "evidence.json",
)


def collect_validation_errors(
    snapshot_dir: Path, *, expected_generation_id: str | None = None
) -> list[str]:
    """Validate artifact presence, JSON shape, and exact generation lineage.

    ``expected_generation_id`` makes the check exact rather than merely
    self-consistent: a snapshot whose artifacts all agree on some *other*
    generation is still a lineage failure, because it means the decorated
    payloads did not come from the run being published/served.
    """
    errors: list[str] = []
    missing = sorted(name for name in REQUIRED_ARTIFACTS if not (snapshot_dir / name).is_file())
    if missing:
        errors.append(f"Missing required dashboard artifacts: {missing}")
    generation_ids: set[str] = set()
    for path in sorted(snapshot_dir.glob("*.json")):
        if path.name == MANIFEST_NAME:
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"Invalid JSON {path.name}: {exc}")
            continue
        meta = payload.get("_meta") if isinstance(payload, dict) else None
        if not isinstance(meta, dict):
            errors.append(f"Missing _meta in {path.name}")
            continue
        generation_id = meta.get("generation_id")
        if not generation_id:
            errors.append(f"Missing generation_id in {path.name}")
            continue
        generation_ids.add(str(generation_id))
        if expected_generation_id is not None and str(generation_id) != expected_generation_id:
            errors.append(
                f"Generation mismatch in {path.name}: "
                f"{generation_id} != {expected_generation_id}"
            )
    if len(generation_ids) > 1:
        errors.append(f"Mixed generation IDs: {sorted(generation_ids)}")
    return errors


INTERACTIVE_OVERRIDE_FILES = (
    "cost_overrides.json", "cit_floor_override.json", "furnace_limit_overrides.json",
)


def interactive_override_lineage() -> list[dict[str, Any]]:
    """Record the operator override inputs that shaped this run's analytical outputs.

    These files are deliberately not published as artifacts (they are inputs, not
    results), but a plan produced with an un-recorded cost/CIT-floor/furnace-limit
    override is not reproducible. ``config_hash()`` covers only ``config/*.json``,
    so their content is captured here instead.
    """
    lineage: list[dict[str, Any]] = []
    for name in INTERACTIVE_OVERRIDE_FILES:
        path = DASH_DATA / name
        if not path.is_file():
            continue
        raw = path.read_bytes()
        try:
            content = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            content = None
        lineage.append({
            "name": name,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "bytes": len(raw),
            "modified_at": datetime.fromtimestamp(
                path.stat().st_mtime, tz=timezone.utc).isoformat().replace("+00:00", "Z"),
            "content": content,
        })
    return lineage


def _parse_timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def stale_artifact_errors(artifacts: list[dict[str, Any]], started_at: str) -> list[str]:
    """Reject artifacts that were not (re)generated by the run being published.

    Every artifact is stamped with the new ``generation_id`` when it is copied, so
    generation agreement alone cannot prove co-generation: a partial rerun
    (``--from 08``) would otherwise publish weeks-old files as a fresh generation.
    A source file older than the run start is exactly that case.
    """
    run_started = _parse_timestamp(started_at)
    if run_started is None:
        return [f"Cannot verify artifact freshness: unparsable started_at {started_at!r}"]
    stale = []
    for entry in artifacts:
        source_modified = _parse_timestamp(entry.get("source_modified_at"))
        if source_modified is None:
            stale.append(f"{entry.get('name')} (no source timestamp)")
        elif source_modified < run_started:
            stale.append(f"{entry.get('name')} (written {entry['source_modified_at']})")
    if not stale:
        return []
    return [
        "Artifacts were not regenerated by this run (run started " + started_at + "): "
        + ", ".join(sorted(stale))
    ]


def failed_step_names(step_results: list[dict[str, Any]] | None) -> list[str]:
    """Names of pipeline steps that did not succeed, in recorded order."""
    names: list[str] = []
    for step in step_results or []:
        if not isinstance(step, dict):
            names.append("<malformed step record>")
        elif not step.get("ok"):
            names.append(str(step.get("name", "<unnamed step>")))
    return names


def _clear_stale_staging() -> None:
    """Remove leftover staging directories from earlier interrupted publications."""
    if not SNAPSHOTS.is_dir():
        return
    for path in SNAPSHOTS.iterdir():
        if path.is_dir() and path.name.startswith(STAGING_PREFIX):
            shutil.rmtree(path, ignore_errors=True)


def publish_snapshot(
    generation_id: str,
    *,
    input_path: Path | None,
    step_results: list[dict[str, Any]],
    started_at: str,
) -> dict[str, Any]:
    """Build an immutable snapshot in staging, verify it, then publish atomically.

    Nothing outside the staging directory is created until every gate passes:

    * a run that reports any failed step is never published (a mixture of fresh
      and stale artifacts is not a valid generation);
    * artifacts are re-hashed after being written, so a truncated/corrupted copy
      cannot be published with a manifest hash that was computed in memory;
    * generation lineage is checked exactly against ``generation_id``;
    * the promoted snapshot is verified again before the pointer moves, so the
      backend never resolves an unverifiable generation.

    A failure leaves the previously published pointer, snapshot, and run record
    untouched and removes everything this call created.
    """
    failed_steps = failed_step_names(step_results)
    if failed_steps:
        raise RuntimeError(
            "Publication blocked: pipeline step(s) did not succeed: " + ", ".join(failed_steps)
        )

    generated_at = utc_now()
    snapshot_dir = SNAPSHOTS / generation_id
    run_dir = RUNS / generation_id
    if snapshot_dir.exists():
        raise RuntimeError(f"Snapshot already exists: {snapshot_dir}")
    if run_dir.exists():
        raise RuntimeError(f"Run record already exists: {run_dir}")

    SNAPSHOTS.mkdir(parents=True, exist_ok=True)
    _clear_stale_staging()
    staging_dir = SNAPSHOTS / f"{STAGING_PREFIX}{generation_id}"
    staging_dir.mkdir(parents=True)

    promoted = False
    try:
        artifacts: list[dict[str, Any]] = []
        for source in sorted(DASH_DATA.glob("*.json")):
            if source.name in EXCLUDE:
                continue
            payload = json.loads(source.read_text(encoding="utf-8"))
            destination = staging_dir / source.name
            destination.write_text(
                json.dumps(
                    _decorate(payload, generation_id, generated_at),
                    ensure_ascii=False, indent=2,
                ),
                encoding="utf-8",
            )
            artifacts.append({
                "name": source.name,
                "sha256": sha256_file(destination),
                "bytes": destination.stat().st_size,
                "schema_version": SCHEMA_VERSION,
                "source_modified_at": datetime.fromtimestamp(
                    source.stat().st_mtime, tz=timezone.utc).isoformat().replace("+00:00", "Z"),
            })

        errors = collect_validation_errors(staging_dir, expected_generation_id=generation_id)
        errors.extend(stale_artifact_errors(artifacts, started_at))
        manifest = {
            "schema_version": "1.0.0",
            "generation_id": generation_id,
            "mode": "REVIEW",
            "started_at": started_at,
            "finished_at": generated_at,
            "input": ({"path": str(input_path), "sha256": sha256_file(input_path)}
                      if input_path and input_path.is_file() else None),
            "config_hash": config_hash(),
            "code_revision": git_revision(),
            "environment": {"python": sys.version, "platform": platform.platform()},
            "steps": step_results,
            "artifacts": artifacts,
            "interactive_overrides": interactive_override_lineage(),
            "approval_summary": approval_summary(),
            "validation": {"passed": not errors, "errors": errors},
        }
        (staging_dir / MANIFEST_NAME).write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if errors:
            raise RuntimeError("Publish validation failed: " + "; ".join(errors))

        staged_errors = verify_snapshot(staging_dir, expected_generation_id=generation_id)
        if staged_errors:
            raise RuntimeError("Publish verification failed: " + "; ".join(staged_errors))

        # Atomic promotion: the immutable generation appears complete or not at all.
        os.replace(staging_dir, snapshot_dir)
        promoted = True

        run_dir.mkdir(parents=True, exist_ok=False)
        shutil.copy2(snapshot_dir / MANIFEST_NAME, run_dir / MANIFEST_NAME)

        published_errors = verify_snapshot(snapshot_dir, expected_generation_id=generation_id)
        if published_errors:
            raise RuntimeError(
                "Published snapshot failed post-promotion verification: "
                + "; ".join(published_errors)
            )

        pointer_payload = {
            "generation_id": generation_id,
            "snapshot": str(snapshot_dir.relative_to(ROOT / "dashboard")).replace("\\", "/"),
            "published_at": generated_at,
            "manifest": MANIFEST_NAME,
        }
        temporary = POINTER.with_suffix(".tmp")
        POINTER.parent.mkdir(parents=True, exist_ok=True)
        temporary.write_text(
            json.dumps(pointer_payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        os.replace(temporary, POINTER)
    except BaseException:
        # Rollback-safe cleanup: remove only what this call created. The previously
        # published generation and its pointer are never touched on failure.
        shutil.rmtree(staging_dir, ignore_errors=True)
        if promoted:
            shutil.rmtree(snapshot_dir, ignore_errors=True)
            shutil.rmtree(run_dir, ignore_errors=True)
        raise
    finally:
        _status_cache.clear()
    return manifest


def verify_snapshot(
    snapshot_dir: Path, *, expected_generation_id: str | None = None
) -> list[str]:
    """Return every reason a snapshot directory must not be served.

    Verification is content based: the manifest must exist, cover exactly the
    artifacts present, and every artifact's SHA-256/byte size must still match.
    Any extra, missing, or edited file is a fail-closed condition.
    """
    errors: list[str] = []
    snapshot_dir = Path(snapshot_dir)
    if not snapshot_dir.is_dir():
        return [f"Snapshot directory not found: {snapshot_dir}"]

    manifest_path = snapshot_dir / MANIFEST_NAME
    if not manifest_path.is_file():
        return [f"Missing run manifest: {manifest_path}"]
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"Invalid run manifest {manifest_path.name}: {exc}"]
    if not isinstance(manifest, dict):
        return [f"Invalid run manifest shape: {manifest_path.name}"]

    generation_id = manifest.get("generation_id")
    if not generation_id:
        errors.append("Manifest is missing generation_id")
    if expected_generation_id is not None and str(generation_id) != expected_generation_id:
        errors.append(
            f"Manifest generation mismatch: {generation_id} != {expected_generation_id}"
        )

    validation = manifest.get("validation")
    if not isinstance(validation, dict) or not validation.get("passed"):
        detail = (validation or {}).get("errors") if isinstance(validation, dict) else None
        errors.append(f"Manifest records failed validation: {detail}")

    failed_steps = failed_step_names(manifest.get("steps"))
    if failed_steps:
        errors.append(f"Manifest records failed pipeline step(s): {failed_steps}")

    recorded_artifacts = manifest.get("artifacts")
    if isinstance(recorded_artifacts, list) and manifest.get("started_at"):
        # Defence in depth: the same co-generation rule is re-checked at serve time,
        # not only at publish time.
        errors.extend(stale_artifact_errors(recorded_artifacts, str(manifest["started_at"])))

    recorded = manifest.get("artifacts")
    if not isinstance(recorded, list) or not recorded:
        errors.append("Manifest records no artifacts")
        recorded = []

    recorded_names: set[str] = set()
    for entry in recorded:
        if not isinstance(entry, dict) or not entry.get("name"):
            errors.append(f"Malformed artifact record: {entry!r}")
            continue
        name = str(entry["name"])
        recorded_names.add(name)
        path = snapshot_dir / name
        if Path(name).name != name or not path.is_file():
            errors.append(f"Manifest artifact missing from snapshot: {name}")
            continue
        actual_sha256 = sha256_file(path)
        if entry.get("sha256") != actual_sha256:
            errors.append(f"Artifact SHA-256 mismatch: {name}")
        recorded_bytes = entry.get("bytes")
        if recorded_bytes is not None and int(recorded_bytes) != path.stat().st_size:
            errors.append(f"Artifact byte-size mismatch: {name}")

    present = {path.name for path in snapshot_dir.glob("*.json")} - {MANIFEST_NAME}
    unexpected = sorted(present - recorded_names)
    if unexpected:
        errors.append(f"Unmanifested artifacts present in snapshot: {unexpected}")

    errors.extend(
        collect_validation_errors(
            snapshot_dir,
            expected_generation_id=str(generation_id) if generation_id else None,
        )
    )
    return errors


_status_cache: dict[str, Any] = {}
# A stat fingerprint catches ordinary edits, but an attacker (or a careless script) can
# rewrite a file preserving both size and mtime. Re-hash the whole snapshot at least this
# often so such an edit cannot be served indefinitely from a "verified" cache entry.
MAX_VERIFICATION_AGE_SECONDS = float(os.environ.get("CPHT_SNAPSHOT_REVERIFY_SECONDS", 30))


def _snapshot_fingerprint(pointer_stat: os.stat_result, snapshot_dir: Path) -> tuple:
    """Cheap stat-only fingerprint: any content edit changes size or mtime."""
    files = []
    if snapshot_dir.is_dir():
        for path in sorted(snapshot_dir.iterdir()):
            if not path.is_file():
                continue
            stat = path.stat()
            files.append((path.name, stat.st_size, stat.st_mtime_ns))
    return (pointer_stat.st_size, pointer_stat.st_mtime_ns, tuple(files))


def published_snapshot_status() -> dict[str, Any]:
    """Readiness of the published generation, or the reasons it must be refused.

    Hashes are recomputed whenever the stat fingerprint of the pointer or of any
    snapshot file changes, so post-publication tampering is detected instead of
    being served from a stale "verified" result.
    """
    if not POINTER.is_file():
        return {
            "ready": False,
            "generation_id": None,
            "snapshot": None,
            "published_at": None,
            "errors": ["No published snapshot pointer: run the validated pipeline"],
        }
    try:
        pointer = json.loads(POINTER.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {
            "ready": False, "generation_id": None, "snapshot": None, "published_at": None,
            "errors": [f"Invalid snapshot pointer: {exc}"],
        }
    if not isinstance(pointer, dict) or not pointer.get("snapshot"):
        return {
            "ready": False, "generation_id": None, "snapshot": None, "published_at": None,
            "errors": ["Snapshot pointer is missing its snapshot path"],
        }

    relative = str(pointer["snapshot"])
    dashboard_root = (ROOT / "dashboard").resolve()
    snapshot_dir = (dashboard_root / relative).resolve()
    status = {
        "ready": False,
        "generation_id": pointer.get("generation_id"),
        "snapshot": relative,
        "published_at": pointer.get("published_at"),
        "errors": [],
    }
    if dashboard_root not in snapshot_dir.parents:
        status["errors"] = [f"Snapshot pointer escapes the dashboard root: {relative}"]
        return status
    if snapshot_dir.name.startswith(STAGING_PREFIX):
        status["errors"] = [f"Snapshot pointer references a staging directory: {relative}"]
        return status

    fingerprint = _snapshot_fingerprint(POINTER.stat(), snapshot_dir)
    cached = _status_cache.get("entry")
    if (cached and cached[0] == fingerprint
            and time.monotonic() - cached[2] < MAX_VERIFICATION_AGE_SECONDS):
        return dict(cached[1], errors=list(cached[1]["errors"]))

    errors = verify_snapshot(
        snapshot_dir,
        expected_generation_id=str(pointer["generation_id"]) if pointer.get("generation_id") else None,
    )
    status["errors"] = errors
    status["ready"] = not errors
    _status_cache["entry"] = (fingerprint, dict(status, errors=list(errors)), time.monotonic())
    return status


def resolve_published_artifact(name: str) -> Path | None:
    """Resolve an artifact only from a fully verified published snapshot."""
    status = published_snapshot_status()
    if not status["ready"]:
        return None
    dashboard_root = (ROOT / "dashboard").resolve()
    snapshot = (dashboard_root / str(status["snapshot"])).resolve()
    candidate = (snapshot / Path(name).name).resolve()
    if snapshot not in candidate.parents or not candidate.is_file():
        return None
    return candidate
