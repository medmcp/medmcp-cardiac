"""Shared fixtures: every test runs in its own workspace."""

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point MedMCP's workspace at the test's tmp_path, so results land there, not in cwd."""
    monkeypatch.setenv("MEDMCP_WORKSPACE", str(tmp_path))
    return tmp_path
