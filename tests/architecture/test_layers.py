"""The import-linter contracts in pyproject.toml hold, and each one really fires (negative tests)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "sk_ai_rag"
# The console script next to this interpreter (`python -m importlinter` has no entry point).
LINT_IMPORTS = Path(sys.executable).parent / "lint-imports"


def lint_imports(src: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(LINT_IMPORTS), "--config", str(ROOT / "pyproject.toml"), "--no-cache"],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(src)},
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.fixture
def broken_copy(tmp_path: Path) -> Path:
    shutil.copytree(ROOT / "src", tmp_path / "src")
    return tmp_path / "src"


def test_contracts_hold() -> None:
    result = lint_imports(ROOT / "src")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "0 broken" in result.stdout


@pytest.mark.parametrize(
    ("module", "bad_import", "contract"),
    [
        ("search/rrf.py", "import sqlalchemy", "pure modules"),
        ("answer/service.py", "import fastapi", "answers and ingestion know no HTTP"),
    ],
)
def test_contract_fires_on_a_violation(
    broken_copy: Path, module: str, bad_import: str, contract: str
) -> None:
    target = broken_copy / PACKAGE / module
    target.write_text(
        target.read_text(encoding="utf-8") + f"\n{bad_import}  # deliberate violation\n"
    )
    result = lint_imports(broken_copy)
    assert result.returncode != 0
    assert "BROKEN" in result.stdout
    assert contract in result.stdout
