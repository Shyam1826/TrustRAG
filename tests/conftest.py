"""
Global pytest fixtures isolating runtime manifests, SQLite databases, and vault state
into temporary directories so test runs never pollute `data/processed/`.
"""

import os
from pathlib import Path
import pytest

from src.common.config import config


@pytest.fixture(autouse=True, scope="session")
def _isolate_test_runtime_state(tmp_path_factory):
    """Redirect ingestion manifest and auth SQLite paths to a temporary pytest root."""
    test_root = tmp_path_factory.mktemp("trustrag_runtime")
    manifest_tmp = test_root / "ingestion_manifest.json"
    auth_db_tmp = test_root / "users.db"
    trust_db_tmp = test_root / "trustrag.db"

    prev_manifest = config.ingestion.manifest_path
    prev_db_url = config.database.url
    prev_auth_env = os.environ.get("AUTH_DB_PATH")

    config.ingestion.manifest_path = str(manifest_tmp)
    config.database.url = f"sqlite:///{trust_db_tmp}"
    os.environ["AUTH_DB_PATH"] = str(auth_db_tmp)

    yield

    config.ingestion.manifest_path = prev_manifest
    config.database.url = prev_db_url
    if prev_auth_env is None:
        os.environ.pop("AUTH_DB_PATH", None)
    else:
        os.environ["AUTH_DB_PATH"] = prev_auth_env
