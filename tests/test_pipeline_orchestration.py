"""Regression checks for pipeline selection, artifact lineage, and upload safety."""

import json
import re
from pathlib import Path

import pytest

from backend.server import _safe_filename
from pipeline.run_all import (
    CHAIN,
    POST,
    _create_backup,
    materialized_notebook,
    reaches_terminal,
    restore_backup,
    select_chain,
)


ROOT = Path(__file__).resolve().parent.parent


def test_every_production_chain_notebook_exists():
    missing = [name for name in CHAIN if not (ROOT / "notebooks" / name).is_file()]
    assert missing == []


def test_only_selector_requires_one_real_notebook():
    assert select_chain(only="forecast_export") == [
        "production/10_economic_evaluation_forecast_export.ipynb"
    ]
    with pytest.raises(ValueError, match="does not match"):
        select_chain(only="does-not-exist")
    with pytest.raises(ValueError, match="ambiguous"):
        select_chain(only="0")


def test_from_selector_requires_one_real_notebook():
    selected = select_chain(start="fouling_cit_impact_forecast")
    assert selected[0] == "production/04_fouling_cit_impact_forecast.ipynb"
    assert selected == CHAIN[3:]
    with pytest.raises(ValueError, match="does not match"):
        select_chain(start="does-not-exist")


@pytest.mark.parametrize(
    ("untrusted", "expected"),
    [
        ("upload.csv", "upload.csv"),
        ("../../outside.csv", "outside.csv"),
        (r"C:\\temp\\outside.xlsx", "outside.xlsx"),
    ],
)
def test_upload_filename_is_reduced_to_a_basename(untrusted, expected):
    assert _safe_filename(untrusted) == expected


def test_upload_filename_rejects_empty_values():
    for value in ("", " ", ".", ".."):
        with pytest.raises(ValueError):
            _safe_filename(value)


def test_active_forecast_consumers_use_q_deviation_signal():
    """Prevent a stale Cold_Out artifact from silently re-entering production."""
    active_consumers = [
        ROOT / "pipeline" / "phm_analysis.py",
        ROOT / "notebooks" / "production" / "10_economic_evaluation_forecast_export.ipynb",
    ]
    for path in active_consumers:
        text = path.read_text(encoding="utf-8")
        assert "Q_Deviation_Signal.csv" in text, path
        assert "Cold_Out_Deviation_Signal.csv" not in text, path


def test_data_quality_crude_section_uses_shared_backward_only_alignment():
    notebook_path = ROOT / "notebooks" / "production" / "01_data_quality.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    cells = notebook["cells"]

    section_start = next(
        index
        for index, cell in enumerate(cells)
        if cell["cell_type"] == "markdown"
        and "## 8. Merge Crude Property Data" in "".join(cell.get("source", []))
    )
    section_end = next(
        index
        for index, cell in enumerate(cells[section_start + 1 :], section_start + 1)
        if cell["cell_type"] == "markdown"
        and "## 9." in "".join(cell.get("source", []))
    )
    section_code = "".join(
        "".join(cell.get("source", []))
        for cell in cells[section_start:section_end]
        if cell["cell_type"] == "code"
    )

    assert "load_and_align_crude_profile(" in section_code
    forbidden_snippets = (
        "pd.read_csv(CRUDE_PROPERTY_PATH",
        "crude_prop.reindex",
        ".ffill()",
        ".bfill()",
        "coverage_end",
        "ffilled_tail",
        r"C:\Desktop\Bangchak Internship 2026\Data\Process_information_with_crude.csv",
    )
    for snippet in forbidden_snippets:
        assert snippet not in section_code


def test_orchestrator_does_not_execute_source_notebooks_inplace():
    source = (ROOT / "pipeline" / "run_all.py").read_text(encoding="utf-8")
    assert "--inplace" not in source
    assert "executed_notebooks" in source


def test_only_upstream_notebook_cannot_publish_or_run_post_processors():
    assert not reaches_terminal(select_chain(only="01_data_quality"))
    assert reaches_terminal(select_chain(start="08_cleaning_priority"))


def _write_synthetic_notebook(path, code_source):
    notebook = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [r"Keep C:\Desktop\Bangchak Internship 2026\Data in documentation."],
            },
            {
                "cell_type": "code",
                "execution_count": 7,
                "metadata": {"legacy_note": r"C:\Desktop\Bangchak Internship 2026\Data"},
                "outputs": [
                    {
                        "name": "stdout",
                        "output_type": "stream",
                        "text": [r"C:\Desktop\Bangchak Internship 2026\Data\old.csv"],
                    }
                ],
                "source": code_source,
            },
        ],
        "metadata": {},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    path.write_text(json.dumps(notebook, ensure_ascii=False), encoding="utf-8")
    return notebook


def test_materialized_notebook_rewrites_only_code_and_cleans_temp_copy(tmp_path):
    source = tmp_path / "portable.ipynb"
    original = _write_synthetic_notebook(
        source,
        [
            "DATA = r'C:\\Desktop\\Bangchak Internship 2026\\Data\\input.xlsx'\n",
            "REPO = r'C:/Desktop/Bangchak Internship 2026/furnace-optimization'\n",
            "DOUBLED = r'C:\\\\Desktop\\\\Bangchak Internship 2026\\\\Data\\\\nested.csv'\n",
            "FIGS = r'C:\\Desktop\\Bangchak Internship 2026\\furnace-optimization\\figures\\features'\n",
        ],
    )
    original_bytes = source.read_bytes()
    repo_root = tmp_path / "repo"
    data_root = tmp_path / "authoritative-data"
    temp_root = tmp_path / "executed"

    with materialized_notebook(
        source, repo_root=repo_root, data_root=data_root, temp_root=temp_root
    ) as portable:
        assert portable.name == source.name
        assert portable.parent.parent == temp_root
        assert portable.is_file()
        temporary_directory = portable.parent
        rewritten = json.loads(portable.read_text(encoding="utf-8"))
        code = "".join(rewritten["cells"][1]["source"])
        assert f"{data_root}/input.xlsx" in code
        assert f"{repo_root}'" in code
        assert f"{data_root}/nested.csv" in code
        # every segment is normalised, not only the root: a leftover backslash would
        # create one directory named "figures\features" instead of the nested one
        assert f"{repo_root}/figures/features" in code
        assert "\\" not in code
        assert rewritten["cells"][0] == original["cells"][0]
        assert rewritten["cells"][1]["outputs"] == original["cells"][1]["outputs"]
        assert rewritten["cells"][1]["metadata"] == original["cells"][1]["metadata"]
        assert source.read_bytes() == original_bytes

    assert not portable.exists()
    assert not temporary_directory.exists()
    assert source.read_bytes() == original_bytes


def test_materialized_notebook_fails_closed_on_unknown_legacy_code_path(tmp_path):
    source = tmp_path / "unresolved.ipynb"
    _write_synthetic_notebook(
        source,
        r"UNKNOWN = r'C:\Desktop\Bangchak Internship 2026\Other\input.csv'",
    )
    temp_root = tmp_path / "executed"

    with pytest.raises(RuntimeError, match="unresolved legacy Windows path"):
        with materialized_notebook(source, temp_root=temp_root):
            pytest.fail("an unresolved notebook must never be executed")

    assert list(temp_root.iterdir()) == []


def test_post_notebooks_use_shared_notebook_executor_markers():
    post_steps = dict(POST)
    assert post_steps["TAM deep analysis (production/17)"] == (
        "notebook",
        "production/17_tam_constraint_analysis.ipynb",
        900,
    )
    assert post_steps["integrated cleaning plan (production/13)"] == (
        "notebook",
        "production/13_cleaning_plan_optimization.ipynb",
        600,
    )


def test_transaction_backup_restores_overwrites_deletions_and_removes_new_files(tmp_path):
    root = tmp_path / "mutable"
    root.mkdir()
    original = root / "existing.csv"
    deleted = root / "nested" / "deleted.json"
    deleted.parent.mkdir()
    original.write_text("original\n", encoding="utf-8")
    deleted.write_text('{"before": true}\n', encoding="utf-8")

    artifact_backup = _create_backup(root, "test")
    original.write_text("changed\n", encoding="utf-8")
    deleted.unlink()
    (root / "new.csv").write_text("partial\n", encoding="utf-8")
    (root / "new-dir").mkdir()
    (root / "new-dir" / "new.json").write_text("{}\n", encoding="utf-8")

    restore_backup(artifact_backup)

    assert original.read_text(encoding="utf-8") == "original\n"
    assert deleted.read_text(encoding="utf-8") == '{"before": true}\n'
    assert not (root / "new.csv").exists()
    assert not (root / "new-dir").exists()
    assert artifact_backup.backup_dir.is_dir()


def test_orchestrator_uses_repository_data_default_and_runs_crude_pre_stage():
    source = (ROOT / "pipeline" / "run_all.py").read_text(encoding="utf-8")
    assert "os.environ.get('CPHT_DATA_DIR', REPO / 'Data')" in source
    assert "run_crude_producer()" in source
    assert source.index("crude_result = run_crude_producer()") < source.index("for nb in chain:")


def test_pipeline_code_does_not_concatenate_windows_path_separators():
    """Path constants must be joined, not concatenated with a '\\' separator.

    ``src/domain/config.py`` previously did ``DATA_DIR + r'\\Operating_State.csv'``; with a
    POSIX data root that resolves to one filename containing a backslash, which is exactly
    how the orchestrator failed at notebook 05 before this check existed.
    """
    # a filename-looking literal that starts with a backslash separator (escape
    # sequences such as "\n" have no extension and are therefore not matched)
    pattern = re.compile(r"""\+\s*r?f?['"]\\\\?[A-Za-z0-9_][^'"]*\.[A-Za-z0-9]{2,5}['"]""")
    offenders = []
    for directory in ("src", "pipeline", "backend"):
        for path in sorted((ROOT / directory).rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if pattern.search(line):
                    offenders.append(f"{path.relative_to(ROOT)}:{line_number}: {line.strip()}")
    assert offenders == [], "use os.path.join/pathlib instead:\n" + "\n".join(offenders)


def test_reviewed_notebooks_do_not_concatenate_windows_path_separators():
    """A materialized notebook runs with POSIX roots: ``DIR + r'\\file.csv'`` would then
    ask the OS for a file literally named ``...Data\\file.csv`` and fail (or, worse on a
    different platform, write outside the auditable data directory)."""
    pattern = re.compile(r"""[+,]\s*r?f?['"]\\\\?[A-Za-z0-9_][^'"]*\.[A-Za-z0-9]{2,5}['"]""")
    offenders = []
    for directory in ("production", "diagnostics"):
        for notebook_path in sorted((ROOT / "notebooks" / directory).rglob("*.ipynb")):
            if ".ipynb_checkpoints" in notebook_path.parts:
                continue
            notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
            for index, cell in enumerate(notebook.get("cells", [])):
                if cell.get("cell_type") != "code":
                    continue
                source = "".join(cell.get("source", []))
                for line_number, line in enumerate(source.splitlines(), 1):
                    if pattern.search(line):
                        offenders.append(
                            f"{notebook_path.relative_to(ROOT)}[cell {index} line {line_number}]: "
                            f"{line.strip()}"
                        )
    assert offenders == [], "use '/' (or os.path.join) in notebook paths:\n" + "\n".join(offenders)
