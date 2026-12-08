import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture()
def client(tmp_path, monkeypatch):
    """A TestClient whose request and alert logs go to a temporary folder."""

    monkeypatch.setenv("LAB10_LOG_DIR", str(tmp_path))
    from fastapi.testclient import TestClient
    from app.main import app

    with TestClient(app) as c:
        c.log_dir = tmp_path
        yield c
