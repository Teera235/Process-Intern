import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from src.features.crude_profile import (
    ALIGNMENT_POLICY_VERSION,
    CrudeProfileError,
    PROPERTY_COLUMNS,
    SOURCE_COLUMN_MAP,
    align_crude_profile,
    configured_crude_max_age_days,
    produce_crude_profile,
)


def _write_workbook(path: Path, rows: list[dict]) -> None:
    source = pd.DataFrame(rows, columns=list(SOURCE_COLUMN_MAP))
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        source.to_excel(
            writer,
            sheet_name="Sheet1",
            index=False,
            startrow=2,
            startcol=1,
        )


def _source_row(date: str, **overrides) -> dict:
    row = {
        "Curde Feed": date,
        "API (none)": 35.0,
        "Specific gravity at 15.6C (none)": 0.85,
        "Viscosity (kinematic) at 50.0C (cSt)": 3.0,
        "Viscosity (kinematic) at 100.0C (cSt)": 1.5,
        "Carbon Residue (MCRT) (% wgt)": 1.0,
        "Asphaltenes (C7) (% wgt)": 0.2,
    }
    row.update(overrides)
    return row


def _profile() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Date": pd.to_datetime(["2026-01-02", "2026-01-05"]),
            "API": [35.0, 36.0],
            "SG_15_6C": [0.85, 0.84],
            "Visc_50C_cSt": [3.0, 2.8],
            "Visc_100C_cSt": [1.5, 1.4],
            "MCRT_pct": [1.0, 0.9],
            "Asphaltenes_pct": [0.2, 0.18],
        }
    )


def test_producer_keeps_observed_rows_deduplicates_and_rejects_invalid(tmp_path):
    source = tmp_path / "Curde Property.xlsx"
    output = tmp_path / "Crude_property_profiled.csv"
    valid = _source_row("2026-01-01")
    invalid = _source_row(
        "2026-01-02",
        **{
            "API (none)": 100.0,
            "Specific gravity at 15.6C (none)": None,
        },
    )
    date_only = {column: None for column in SOURCE_COLUMN_MAP}
    date_only["Curde Feed"] = "2026-01-03"
    _write_workbook(source, [valid, valid.copy(), invalid, date_only])

    artifacts = produce_crude_profile(source, output)
    profile = pd.read_csv(output)
    rejected = pd.read_csv(artifacts.rejections_path)
    manifest = json.loads(artifacts.manifest_path.read_text(encoding="utf-8"))

    assert profile.to_dict("records") == [
        {
            "Date": "2026-01-01",
            "API": 35.0,
            "SG_15_6C": 0.85,
            "Visc_50C_cSt": 3.0,
            "Visc_100C_cSt": 1.5,
            "MCRT_pct": 1.0,
            "Asphaltenes_pct": 0.2,
        }
    ]
    assert len(rejected) == 1
    assert "out_of_range:API[20,50]" in rejected.loc[0, "rejection_reasons"]
    assert "missing:SG_15_6C" in rejected.loc[0, "rejection_reasons"]
    assert manifest["counts"] == {
        "workbook_rows": 4,
        "observed_rows": 3,
        "exact_duplicate_rows_removed": 1,
        "deduplicated_rows": 2,
        "rejected_rows": 1,
        "output_rows": 1,
    }
    assert manifest["validation"]["synthetic_values_allowed"] is False
    assert manifest["output"]["sha256"] == hashlib.sha256(output.read_bytes()).hexdigest()
    assert manifest["rejections"]["sha256"] == hashlib.sha256(
        artifacts.rejections_path.read_bytes()
    ).hexdigest()


def test_producer_fails_closed_on_conflicting_duplicate_date(tmp_path):
    source = tmp_path / "Curde Property.xlsx"
    output = tmp_path / "Crude_property_profiled.csv"
    second = _source_row("2026-01-01", **{"API (none)": 36.0})
    _write_workbook(source, [_source_row("2026-01-01"), second])

    with pytest.raises(CrudeProfileError, match="conflicting duplicate crude dates"):
        produce_crude_profile(source, output)

    assert not output.exists()
    assert not output.with_name("Crude_property_profiled.manifest.json").exists()
    assert not output.with_name("Crude_property_profiled_rejections.csv").exists()


def test_producer_output_is_deterministic(tmp_path):
    source = tmp_path / "Curde Property.xlsx"
    output = tmp_path / "Crude_property_profiled.csv"
    _write_workbook(source, [_source_row("2026-01-02"), _source_row("2026-01-01")])

    produce_crude_profile(source, output)
    first = output.read_bytes()
    produce_crude_profile(source, output)

    assert output.read_bytes() == first


def test_backward_alignment_never_uses_future_and_blocks_stale_values():
    targets = pd.DatetimeIndex(
        ["2026-01-01", "2026-01-02", "2026-01-04", "2026-01-10"],
        name="Timestamp",
    )
    result = align_crude_profile(targets, _profile(), max_age_days=2)
    aligned = result.frame

    assert aligned["crude_alignment_status"].tolist() == [
        "unavailable",
        "available",
        "available",
        "stale",
    ]
    assert pd.isna(aligned.iloc[0]["crude_source_date"])
    assert aligned.iloc[1]["crude_source_date"] == pd.Timestamp("2026-01-02")
    assert aligned.iloc[2]["crude_source_date"] == pd.Timestamp("2026-01-02")
    assert aligned.iloc[2]["crude_age_days"] == 2.0
    assert aligned.iloc[3]["crude_source_date"] == pd.Timestamp("2026-01-05")
    assert aligned.iloc[3]["crude_age_days"] == 5.0
    assert aligned.loc[aligned["crude_alignment_status"] != "available", list(PROPERTY_COLUMNS)].isna().all().all()
    comparable = aligned.dropna(subset=["crude_source_date"])
    assert (comparable["crude_source_date"] <= comparable.index).all()
    assert result.audit == {
        "policy_version": ALIGNMENT_POLICY_VERSION,
        "direction": "backward",
        "max_age_days": 2,
        "target_count": 4,
        "available_count": 2,
        "stale_count": 1,
        "unavailable_count": 1,
        "coverage_rate": 0.5,
        "future_source_count": 0,
        "target_date_start": "2026-01-01T00:00:00",
        "target_date_end": "2026-01-10T00:00:00",
        "source_date_start": "2026-01-02T00:00:00",
        "source_date_end": "2026-01-05T00:00:00",
    }


def test_alignment_preserves_target_order_and_duplicate_targets():
    targets = pd.DatetimeIndex(["2026-01-05", "2026-01-03", "2026-01-05"])
    aligned = align_crude_profile(targets, _profile(), max_age_days=7).frame

    assert aligned.index.equals(targets)
    assert aligned["API"].tolist() == [36.0, 35.0, 36.0]
    assert aligned["crude_source_date"].tolist() == [
        pd.Timestamp("2026-01-05"),
        pd.Timestamp("2026-01-02"),
        pd.Timestamp("2026-01-05"),
    ]


def test_alignment_rejects_duplicate_source_dates():
    profile = pd.concat([_profile(), _profile().iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate dates"):
        align_crude_profile(pd.to_datetime(["2026-01-03"]), profile)


def test_configured_max_age_is_validated(monkeypatch):
    monkeypatch.setenv("CPHT_CRUDE_MAX_AGE_DAYS", "14")
    assert configured_crude_max_age_days() == 14
    monkeypatch.setenv("CPHT_CRUDE_MAX_AGE_DAYS", "-1")
    with pytest.raises(ValueError, match="non-negative integer"):
        configured_crude_max_age_days()


# ── repository-wide unsafe-pattern regression coverage ────────────────────────
#
# The producer/aligner above is only authoritative if no consumer re-implements
# crude alignment. These checks fail the build when a consumer reintroduces a
# fill/reindex/nearest-match pattern (which can leak a FUTURE assay into a past
# timestamp) or reads the profile CSV without its producer manifest.

ROOT = Path(__file__).resolve().parent.parent
PRODUCER_FILES = {
    ROOT / "src" / "features" / "crude_profile.py",
    ROOT / "pipeline" / "build_crude_profile.py",
}
CRUDE_TOKENS = (
    "crude", "Crude", "SG_15_6C", "API", "Visc_50C_cSt", "Visc_100C_cSt",
    "MCRT_pct", "Asphaltenes_pct",
)
UNSAFE_PATTERNS = (".ffill(", ".bfill(", "fillna(", "interpolate(", "reindex(",
                   'direction="nearest"', "direction='nearest'",
                   'direction="forward"', "direction='forward'")
PROFILE_CSV = "Crude_property_profiled.csv"


def _code_units():
    """(label, code) for every reviewed pipeline/library/notebook code unit."""
    units: list[tuple[str, str]] = []
    for directory in ("pipeline", "src", "backend"):
        for path in sorted((ROOT / directory).rglob("*.py")):
            if path in PRODUCER_FILES or "__pycache__" in path.parts:
                continue
            units.append((str(path.relative_to(ROOT)), path.read_text(encoding="utf-8")))
    for directory in ("production", "diagnostics"):
        for path in sorted((ROOT / "notebooks" / directory).rglob("*.ipynb")):
            if ".ipynb_checkpoints" in path.parts:
                continue
            notebook = json.loads(path.read_text(encoding="utf-8"))
            code = "".join(
                "".join(cell.get("source", []))
                for cell in notebook.get("cells", [])
                if cell.get("cell_type") == "code"
            )
            units.append((str(path.relative_to(ROOT)), code))
    return units


def test_no_consumer_reimplements_crude_alignment_with_fill_or_reindex():
    offenders = []
    for label, code in _code_units():
        for line_number, line in enumerate(code.splitlines(), 1):
            if not any(token in line for token in CRUDE_TOKENS):
                continue
            for pattern in UNSAFE_PATTERNS:
                if pattern in line:
                    offenders.append(f"{label}:{line_number}: {pattern} -> {line.strip()}")
    assert offenders == [], (
        "crude properties must use src.features.crude_profile.load_and_align_crude_profile "
        "(backward-only, age-limited, manifest-verified):\n" + "\n".join(offenders)
    )


def test_every_crude_profile_consumer_verifies_the_producer_manifest():
    offenders = []
    for label, code in _code_units():
        if PROFILE_CSV not in code:
            continue
        if "load_and_align_crude_profile" in code or "load_crude_profile_manifest" in code:
            continue
        if label.endswith("run_all.py"):
            continue   # orchestrator only names the artifact for backup/rollback
        offenders.append(label)
    assert offenders == [], (
        f"these consumers read {PROFILE_CSV} without verifying its producer manifest: "
        f"{offenders}"
    )


def test_no_consumer_reads_the_raw_crude_workbook_directly():
    offenders = [
        label for label, code in _code_units()
        if "Curde Property" in code or "Crude Property.xlsx" in code
    ]
    assert offenders == [], (
        "only pipeline/build_crude_profile.py may read the raw crude workbook: " f"{offenders}"
    )
