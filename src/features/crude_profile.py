"""Authoritative crude-assay profiling and no-future alignment.

The producer keeps observed assay rows only.  It never reindexes, interpolates,
or fills crude properties.  Consumers align observations with ``merge_asof`` in
backward direction and reject values older than the shared maximum age.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import pandas as pd


PROFILE_POLICY_VERSION = "cpht-crude-profile-v1"
ALIGNMENT_POLICY_VERSION = "cpht-crude-backward-asof-v1"
DEFAULT_CRUDE_MAX_AGE_DAYS = 7
CRUDE_MAX_AGE_ENV = "CPHT_CRUDE_MAX_AGE_DAYS"
SOURCE_SHEET = "Sheet1"
SOURCE_HEADER_ROW = 2
SOURCE_USECOLS = "B:H"

SOURCE_COLUMN_MAP = {
    "Curde Feed": "Date",
    "API (none)": "API",
    "Specific gravity at 15.6C (none)": "SG_15_6C",
    "Viscosity (kinematic) at 50.0C (cSt)": "Visc_50C_cSt",
    "Viscosity (kinematic) at 100.0C (cSt)": "Visc_100C_cSt",
    "Carbon Residue (MCRT) (% wgt)": "MCRT_pct",
    "Asphaltenes (C7) (% wgt)": "Asphaltenes_pct",
}
PROFILE_COLUMNS = tuple(SOURCE_COLUMN_MAP.values())
PROPERTY_COLUMNS = PROFILE_COLUMNS[1:]
PROPERTY_RANGES: Mapping[str, tuple[float, float]] = {
    "API": (20.0, 50.0),
    "SG_15_6C": (0.75, 0.95),
    "Visc_50C_cSt": (0.5, 15.0),
    "Visc_100C_cSt": (0.3, 8.0),
    "MCRT_pct": (0.0, 5.0),
    "Asphaltenes_pct": (0.0, 5.0),
}
REJECTION_COLUMNS = ("source_row",) + PROFILE_COLUMNS + ("rejection_reasons",)


class CrudeProfileError(RuntimeError):
    """Raised when the authoritative crude profile cannot be produced safely."""


@dataclass(frozen=True)
class CrudeProfileArtifacts:
    profile_path: Path
    manifest_path: Path
    rejections_path: Path
    manifest: dict


@dataclass(frozen=True)
class CrudeAlignmentResult:
    frame: pd.DataFrame
    audit: dict


def configured_crude_max_age_days(value: int | None = None) -> int:
    """Return the one canonical assay-age limit, optionally overridden by env."""
    raw = value if value is not None else os.environ.get(
        CRUDE_MAX_AGE_ENV, str(DEFAULT_CRUDE_MAX_AGE_DAYS)
    )
    try:
        days = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{CRUDE_MAX_AGE_ENV} must be a non-negative integer") from exc
    if days < 0:
        raise ValueError(f"{CRUDE_MAX_AGE_ENV} must be a non-negative integer")
    return days


def _sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
        ) as handle:
            temporary = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _csv_bytes(frame: pd.DataFrame) -> bytes:
    buffer = io.StringIO(newline="")
    frame.to_csv(
        buffer,
        index=False,
        date_format="%Y-%m-%d",
        float_format="%.10g",
        lineterminator="\n",
    )
    return buffer.getvalue().encode("utf-8")


def _json_bytes(payload: dict) -> bytes:
    return (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode(
        "utf-8"
    )


def _git_revision(repo_root: Path | None) -> dict:
    if repo_root is None:
        return {"commit": None, "dirty": None}
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=repo_root,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
        return {"commit": commit, "dirty": dirty}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}


def _default_artifact_paths(profile_path: Path) -> tuple[Path, Path]:
    return (
        profile_path.with_name(f"{profile_path.stem}.manifest.json"),
        profile_path.with_name(f"{profile_path.stem}_rejections.csv"),
    )


def _reason_for_row(row: pd.Series) -> str:
    reasons: list[str] = []
    if pd.isna(row["Date"]):
        reasons.append("invalid:Date")
    for column, (lower, upper) in PROPERTY_RANGES.items():
        value = row[column]
        if pd.isna(value):
            reasons.append(f"missing:{column}")
        elif not lower <= float(value) <= upper:
            reasons.append(f"out_of_range:{column}[{lower:g},{upper:g}]")
    return ";".join(reasons)


def produce_crude_profile(
    source_path: str | Path,
    profile_path: str | Path,
    *,
    manifest_path: str | Path | None = None,
    rejections_path: str | Path | None = None,
    repo_root: str | Path | None = None,
) -> CrudeProfileArtifacts:
    """Build validated observed crude profile and auditable sidecars atomically.

    Exact duplicate observations are collapsed by first workbook row.  A date
    with different observed property values is ambiguous and fails closed
    before any output is replaced.
    """
    source_path = Path(source_path)
    profile_path = Path(profile_path)
    default_manifest, default_rejections = _default_artifact_paths(profile_path)
    manifest_path = Path(manifest_path) if manifest_path is not None else default_manifest
    rejections_path = (
        Path(rejections_path) if rejections_path is not None else default_rejections
    )
    repo_root_path = Path(repo_root) if repo_root is not None else None

    if not source_path.is_file():
        raise FileNotFoundError(source_path)

    raw = pd.read_excel(
        source_path,
        sheet_name=SOURCE_SHEET,
        header=SOURCE_HEADER_ROW,
        usecols=SOURCE_USECOLS,
    )
    expected = list(SOURCE_COLUMN_MAP)
    if list(raw.columns) != expected:
        raise CrudeProfileError(
            f"unexpected crude workbook schema: expected {expected}, got {list(raw.columns)}"
        )

    parsed_dates = pd.to_datetime(raw[expected[0]], errors="coerce")
    numeric = raw[expected[1:]].apply(pd.to_numeric, errors="coerce")
    observed_mask = numeric.notna().any(axis=1)
    observed = pd.concat([parsed_dates.rename("Date"), numeric], axis=1).loc[observed_mask]
    observed = observed.rename(columns=SOURCE_COLUMN_MAP)
    observed.insert(0, "source_row", observed.index.to_numpy(dtype=int) + 4)

    exact_subset = list(PROFILE_COLUMNS)
    exact_duplicate_mask = observed.duplicated(subset=exact_subset, keep="first")
    exact_duplicate_rows = int(exact_duplicate_mask.sum())
    deduplicated = observed.loc[~exact_duplicate_mask].copy()

    valid_date = deduplicated["Date"].notna()
    conflicting = deduplicated.loc[
        valid_date & deduplicated.duplicated(subset=["Date"], keep=False)
    ].sort_values(["Date", "source_row"])
    if not conflicting.empty:
        dates = sorted(conflicting["Date"].dt.strftime("%Y-%m-%d").unique().tolist())
        preview = ", ".join(dates[:10])
        suffix = "..." if len(dates) > 10 else ""
        raise CrudeProfileError(f"conflicting duplicate crude dates: {preview}{suffix}")

    deduplicated["rejection_reasons"] = deduplicated.apply(_reason_for_row, axis=1)
    rejected = deduplicated.loc[deduplicated["rejection_reasons"].ne("")].copy()
    accepted = deduplicated.loc[deduplicated["rejection_reasons"].eq(""), PROFILE_COLUMNS].copy()
    accepted = accepted.sort_values("Date", kind="mergesort").reset_index(drop=True)

    if accepted.empty:
        raise CrudeProfileError("crude profile contains no accepted observations")
    if accepted["Date"].duplicated().any():
        raise CrudeProfileError("accepted crude profile contains duplicate dates")
    if accepted[list(PROPERTY_COLUMNS)].isna().any().any():
        raise CrudeProfileError("accepted crude profile contains null properties")

    rejected = rejected.loc[:, REJECTION_COLUMNS].sort_values(
        ["source_row"], kind="mergesort"
    ).reset_index(drop=True)
    profile_content = _csv_bytes(accepted)
    rejection_content = _csv_bytes(rejected)

    reason_counts: dict[str, int] = {}
    for reasons in rejected["rejection_reasons"]:
        for reason in str(reasons).split(";"):
            if reason:
                reason_counts[reason] = reason_counts.get(reason, 0) + 1

    manifest = {
        "schema_version": "1.0.0",
        "policy_version": PROFILE_POLICY_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": {
            "file": source_path.name,
            "sha256": _sha256_file(source_path),
            "sheet": SOURCE_SHEET,
            "header": SOURCE_HEADER_ROW,
            "usecols": SOURCE_USECOLS,
            "columns": SOURCE_COLUMN_MAP,
        },
        "output": {
            "file": profile_path.name,
            "sha256": _sha256_bytes(profile_content),
            "columns": list(PROFILE_COLUMNS),
            "date_start": accepted["Date"].min().strftime("%Y-%m-%d"),
            "date_end": accepted["Date"].max().strftime("%Y-%m-%d"),
        },
        "rejections": {
            "file": rejections_path.name,
            "sha256": _sha256_bytes(rejection_content),
            "reason_counts": dict(sorted(reason_counts.items())),
        },
        "counts": {
            "workbook_rows": int(len(raw)),
            "observed_rows": int(observed_mask.sum()),
            "exact_duplicate_rows_removed": exact_duplicate_rows,
            "deduplicated_rows": int(len(deduplicated)),
            "rejected_rows": int(len(rejected)),
            "output_rows": int(len(accepted)),
        },
        "validation": {
            "property_ranges_inclusive": {
                key: [lower, upper] for key, (lower, upper) in PROPERTY_RANGES.items()
            },
            "duplicate_policy": "exact rows keep earliest workbook row; conflicting dates fail closed",
            "synthetic_values_allowed": False,
        },
        "alignment_contract": {
            "policy_version": ALIGNMENT_POLICY_VERSION,
            "direction": "backward",
            "default_max_age_days": DEFAULT_CRUDE_MAX_AGE_DAYS,
            "max_age_environment": CRUDE_MAX_AGE_ENV,
        },
        "code_revision": _git_revision(repo_root_path),
    }
    manifest_content = _json_bytes(manifest)

    # The manifest is the commit marker: data and rejection files are replaced
    # first, then the manifest that hashes both is replaced last.
    _atomic_write_bytes(profile_path, profile_content)
    _atomic_write_bytes(rejections_path, rejection_content)
    _atomic_write_bytes(manifest_path, manifest_content)
    return CrudeProfileArtifacts(profile_path, manifest_path, rejections_path, manifest)


def _normalise_datetimes(values: Iterable, *, name: str) -> pd.DatetimeIndex:
    try:
        result = pd.DatetimeIndex(pd.to_datetime(values, errors="raise"))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} contains invalid timestamps") from exc
    if result.hasnans:
        raise ValueError(f"{name} contains missing timestamps")
    if result.tz is not None:
        result = result.tz_convert("UTC").tz_localize(None)
    return result


def align_crude_profile(
    target_dates: Iterable,
    profile: pd.DataFrame,
    *,
    max_age_days: int | None = None,
) -> CrudeAlignmentResult:
    """Align observed assays to targets without using any future observation.

    Stale and unavailable targets retain source/age audit fields but property
    values are set to NaN so downstream calculations cannot silently use them.
    """
    age_limit = configured_crude_max_age_days(max_age_days)
    target_index = _normalise_datetimes(target_dates, name="target_dates")
    missing_columns = [column for column in PROFILE_COLUMNS if column not in profile.columns]
    if missing_columns:
        raise ValueError(f"crude profile missing columns: {missing_columns}")

    source = profile.loc[:, PROFILE_COLUMNS].copy()
    source_dates = _normalise_datetimes(source["Date"], name="crude profile Date")
    source["Date"] = source_dates
    if source["Date"].duplicated().any():
        duplicates = source.loc[source["Date"].duplicated(keep=False), "Date"]
        dates = sorted(duplicates.dt.strftime("%Y-%m-%d").unique().tolist())
        raise ValueError(f"crude profile has duplicate dates: {dates[:10]}")
    for column in PROPERTY_COLUMNS:
        source[column] = pd.to_numeric(source[column], errors="coerce")
    if source[list(PROPERTY_COLUMNS)].isna().any().any():
        raise ValueError("crude profile contains missing or non-numeric properties")
    source = source.sort_values("Date", kind="mergesort").rename(
        columns={"Date": "crude_source_date"}
    )

    left = pd.DataFrame(
        {"_target_date": target_index, "_target_position": np.arange(len(target_index))}
    ).sort_values(["_target_date", "_target_position"], kind="mergesort")
    merged = pd.merge_asof(
        left,
        source,
        left_on="_target_date",
        right_on="crude_source_date",
        direction="backward",
        allow_exact_matches=True,
    )
    merged["crude_age_days"] = (
        merged["_target_date"] - merged["crude_source_date"]
    ).dt.total_seconds() / 86400.0
    unavailable = merged["crude_source_date"].isna()
    stale = ~unavailable & merged["crude_age_days"].gt(float(age_limit))
    merged["crude_alignment_status"] = np.select(
        [unavailable, stale], ["unavailable", "stale"], default="available"
    )
    unusable = merged["crude_alignment_status"].ne("available")
    merged.loc[unusable, list(PROPERTY_COLUMNS)] = np.nan

    future = merged["crude_source_date"].gt(merged["_target_date"])
    if future.fillna(False).any():
        raise AssertionError("crude alignment selected a future assay")

    merged = merged.sort_values("_target_position", kind="mergesort").drop(
        columns=["_target_position", "_target_date"]
    )
    merged.index = target_index
    merged.index.name = getattr(target_dates, "name", None)

    status_counts = merged["crude_alignment_status"].value_counts().to_dict()
    target_count = int(len(merged))
    available_count = int(status_counts.get("available", 0))
    audit = {
        "policy_version": ALIGNMENT_POLICY_VERSION,
        "direction": "backward",
        "max_age_days": age_limit,
        "target_count": target_count,
        "available_count": available_count,
        "stale_count": int(status_counts.get("stale", 0)),
        "unavailable_count": int(status_counts.get("unavailable", 0)),
        "coverage_rate": available_count / target_count if target_count else 0.0,
        "future_source_count": 0,
        "target_date_start": target_index.min().isoformat() if target_count else None,
        "target_date_end": target_index.max().isoformat() if target_count else None,
        "source_date_start": source["crude_source_date"].min().isoformat()
        if len(source)
        else None,
        "source_date_end": source["crude_source_date"].max().isoformat()
        if len(source)
        else None,
    }
    return CrudeAlignmentResult(frame=merged, audit=audit)


def load_crude_profile_manifest(
    profile_path: str | Path,
    *,
    manifest_path: str | Path | None = None,
) -> dict:
    """Load and verify the producer commit marker for an observed profile.

    Consumers must never trust a CSV independently of its producer manifest.  A
    missing/stale/tampered manifest therefore fails closed before alignment.
    """
    profile_path = Path(profile_path)
    default_manifest, default_rejections = _default_artifact_paths(profile_path)
    manifest_path = Path(manifest_path) if manifest_path is not None else default_manifest
    if not profile_path.is_file():
        raise FileNotFoundError(profile_path)
    if not manifest_path.is_file():
        raise CrudeProfileError(f"crude profile manifest not found: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CrudeProfileError(f"invalid crude profile manifest: {manifest_path}") from exc

    if manifest.get("policy_version") != PROFILE_POLICY_VERSION:
        raise CrudeProfileError("unexpected crude profile policy version")
    output = manifest.get("output")
    if not isinstance(output, dict) or output.get("file") != profile_path.name:
        raise CrudeProfileError("crude profile manifest output identity mismatch")
    actual_profile_sha256 = _sha256_file(profile_path)
    if output.get("sha256") != actual_profile_sha256:
        raise CrudeProfileError("crude profile SHA-256 mismatch")

    rejections = manifest.get("rejections")
    if not isinstance(rejections, dict):
        raise CrudeProfileError("crude profile rejection lineage missing")
    rejections_path = profile_path.with_name(str(rejections.get("file", default_rejections.name)))
    if not rejections_path.is_file():
        raise CrudeProfileError(f"crude profile rejections not found: {rejections_path}")
    if rejections.get("sha256") != _sha256_file(rejections_path):
        raise CrudeProfileError("crude profile rejection SHA-256 mismatch")
    return manifest


def load_and_align_crude_profile(
    target_dates: Iterable,
    profile_path: str | Path,
    *,
    max_age_days: int | None = None,
    manifest_path: str | Path | None = None,
) -> CrudeAlignmentResult:
    """Verify producer lineage, then apply the shared backward-only aligner."""
    profile_path = Path(profile_path)
    manifest_path = (
        Path(manifest_path)
        if manifest_path is not None
        else _default_artifact_paths(profile_path)[0]
    )
    manifest = load_crude_profile_manifest(profile_path, manifest_path=manifest_path)
    profile = pd.read_csv(profile_path, parse_dates=["Date"])
    result = align_crude_profile(target_dates, profile, max_age_days=max_age_days)
    source = manifest.get("source") if isinstance(manifest.get("source"), dict) else {}
    lineage = {
        "profile_policy_version": manifest["policy_version"],
        "profile_file": profile_path.name,
        "profile_sha256": manifest["output"]["sha256"],
        "manifest_file": manifest_path.name,
        "manifest_sha256": _sha256_file(manifest_path),
        "source_file": source.get("file"),
        "source_sha256": source.get("sha256"),
        "rejections_file": manifest["rejections"].get("file"),
        "rejections_sha256": manifest["rejections"].get("sha256"),
    }
    return CrudeAlignmentResult(frame=result.frame, audit={**result.audit, "lineage": lineage})
