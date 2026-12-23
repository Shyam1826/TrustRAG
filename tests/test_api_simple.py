r"""
================================================================================
1. PURPOSE & ROLE:
   - Module: tests/test_api_simple.py
   - Role: FastAPI integration and regression verification suite for TrustRAG API.
   - Purpose: Verifies `/api/health`, `/api/upload`, `/api/chat`, `/api/history`,
     `/api/documents`, and `/api/vault/set-directory` endpoints, ensuring user-facing
     "Trust Score" metrics, dynamic vault switching, and provenance coordinates are correctly formatted.

2. INPUT (IP):
   - Multipart file payloads and JSON chat request payloads.
   - Initialized TrustRAGPipeline using MockGenerator.

3. PROCESS UNDER THE HOOD:
   - Uses `fastapi.testclient.TestClient`.
   - Injects mock pipeline into `src.api.app`.
   - Validates endpoint status codes, JSON response schemas, and "Trust Score" naming.

4. OUTPUT (OP):
   - Pytest assertion results.

5. LIBRARIES & DEPENDENCIES:
   - pytest, io, tempfile, fastapi.testclient.TestClient.
   - src.api (app, set_pipeline).
   - src.main (TrustRAGPipeline).
================================================================================
"""

import io
from pathlib import Path
import tempfile
import pytest
from fastapi.testclient import TestClient

from src.api import app, get_auth_store, get_pipeline, set_auth_store, set_pipeline
from src.auth import AuthStore
from src.main import TrustRAGPipeline
from src.pipeline_1_ingestion.manifest import IngestionManifest


@pytest.fixture(scope="module")
def client(tmp_path_factory) -> TestClient:
    """Initialize authenticated TestClient with injected mock TrustRAGPipeline and isolated AuthStore."""
    tmp_dir = tmp_path_factory.mktemp("api_simple_auth")
    auth_store = AuthStore(db_path=tmp_dir / "users.db")
    set_auth_store(auth_store)

    mock_pipeline = TrustRAGPipeline(
        generator_type="mock",
        qdrant_location=":memory:",
        manifest=IngestionManifest(manifest_path=tmp_dir / "manifest.json"),
        vault_state_path=tmp_dir / "vault_state.json",
    )
    set_pipeline(mock_pipeline)

    test_client = TestClient(app)
    reg = test_client.post(
        "/auth/register",
        json={"username": "simple_tester", "password": "secret_password_123"},
    )
    assert reg.status_code == 200
    reg_data = reg.json()
    uploads_dir = tmp_dir / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    auth_store.set_user_vault_dir(reg_data["user"]["id"], str(uploads_dir))

    token = reg_data["access_token"]
    test_client.headers.update({"Authorization": f"Bearer {token}"})
    yield test_client
    set_auth_store(None)
    mock_pipeline.close()


def test_api_health(client: TestClient):
    """Verify /api/health probe returns ok status and known documents list."""
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert isinstance(data["known_documents"], list)


def test_api_upload_document(client: TestClient):
    """Verify /api/upload accepts a multipart file and completes ingestion."""
    file_content = (
        b"Enterprise Storage Architecture Specification:\n"
        b"The Model-X storage subsystem provides 125W TDP cooling and redundant power supply."
    )
    files = {"file": ("storage_spec.txt", io.BytesIO(file_content), "text/plain")}

    response = client.post("/api/upload", files=files)
    assert response.status_code == 200
    data = response.json()
    assert data["filename"] == "storage_spec.txt"
    assert data["doc_id"] == "storage_spec"
    assert data["chunks_indexed"] >= 1


def test_api_chat_trust_score(client: TestClient):
    """Verify /api/chat returns answer, trust_score, trust_verdict, claims, and provenance_map."""
    response = client.post(
        "/api/chat",
        json={"query": "What is the TDP wattage of Model-X processor?"},
    )
    assert response.status_code == 200
    data = response.json()

    # Core response assertions with Trust Score terminology
    assert "answer" in data
    assert "trust_score" in data
    assert isinstance(data["trust_score"], float)
    assert "trust_verdict" in data
    assert data["trust_verdict"] in ("PASS", "WARN", "TRIGGER_REWRITE")

    # Claim breakdown and provenance map
    assert "claims" in data
    assert isinstance(data["claims"], list)
    assert "provenance_map" in data
    assert isinstance(data["provenance_map"], dict)


def test_api_history_and_documents(client: TestClient):
    """Verify /api/history returns message history and /api/documents returns catalog."""
    # History check
    hist_response = client.get("/api/history")
    assert hist_response.status_code == 200
    history = hist_response.json()
    assert isinstance(history, list)
    assert len(history) >= 2  # user + assistant from previous chat test

    latest_asst = next((m for m in reversed(history) if m["role"] == "assistant"), None)
    assert latest_asst is not None
    assert "trust_score" in latest_asst
    assert "trust_verdict" in latest_asst

    # Documents check
    docs_response = client.get("/api/documents")
    assert docs_response.status_code == 200
    docs_data = docs_response.json()
    assert "documents" in docs_data
    assert "tables" in docs_data
    assert "active_source_dir" in docs_data
    assert "document_details" in docs_data
    assert "source_paths" in docs_data
    assert "storage_spec" in docs_data["documents"]
    assert any(
        d["doc_id"] == "storage_spec" and isinstance(d["source_path"], str) and d["source_path"]
        for d in docs_data["document_details"]
    )


def test_api_refresh_documents(client: TestClient):
    """Verify /api/documents/refresh triggers re-sync and returns updated documents and tables."""
    refresh_response = client.post("/api/documents/refresh")
    assert refresh_response.status_code == 200
    data = refresh_response.json()
    assert "documents" in data
    assert "tables" in data
    assert isinstance(data["documents"], list)
    assert isinstance(data["tables"], list)
    assert "storage_spec" in data["documents"]


def test_api_thread_lifecycle(client: TestClient):
    """Verify full chat session thread CRUD lifecycle: create, list, chat, get messages, and delete."""
    # 1. Create a new thread
    create_res = client.post("/api/threads")
    assert create_res.status_code == 200
    thread_data = create_res.json()
    assert "thread_id" in thread_data
    assert thread_data["title"] == "New Conversation"
    th_id = thread_data["thread_id"]

    # 2. List threads and verify new thread is present
    list_res = client.get("/api/threads")
    assert list_res.status_code == 200
    threads = list_res.json()
    assert any(t["thread_id"] == th_id for t in threads)

    # 3. Post a message to this specific thread
    chat_res = client.post(
        "/api/chat",
        json={"query": "Explain database consistency models", "thread_id": th_id},
    )
    assert chat_res.status_code == 200
    chat_data = chat_res.json()
    assert chat_data["thread_id"] == th_id

    # 4. Retrieve messages for the thread
    msgs_res = client.get(f"/api/threads/{th_id}/messages")
    assert msgs_res.status_code == 200
    msgs = msgs_res.json()
    assert len(msgs) >= 2
    assert msgs[0]["role"] == "user"
    assert "Explain database consistency models" in msgs[0]["content"]

    # 5. Delete the thread
    del_res = client.delete(f"/api/threads/{th_id}")
    assert del_res.status_code == 200
    assert del_res.json()["status"] == "deleted"

    # 6. Verify thread is gone
    list_res_after = client.get("/api/threads")
    threads_after = list_res_after.json()
    assert not any(t["thread_id"] == th_id for t in threads_after)


def test_api_vault_set_directory(tmp_path: Path):
    """Verify /api/vault/set-directory validates paths and scopes active vault directory per logged-in user."""
    previous_pipeline = get_pipeline()
    previous_auth_store = get_auth_store()
    vault_state_file = tmp_path / "vault_state.json"
    manifest_file = tmp_path / "ingestion_manifest.json"
    isolated_auth = AuthStore(db_path=tmp_path / "users.db")
    isolated_pipeline = TrustRAGPipeline(
        generator_type="mock",
        qdrant_location=":memory:",
        manifest=IngestionManifest(manifest_path=manifest_file),
        vault_state_path=vault_state_file,
    )
    set_auth_store(isolated_auth)
    set_pipeline(isolated_pipeline)
    local_client = TestClient(app)

    reg = local_client.post(
        "/auth/register",
        json={"username": "vault_tester", "password": "secret_password_123"},
    )
    assert reg.status_code == 200
    reg_data = reg.json()
    user_id = reg_data["user"]["id"]
    local_client.headers.update({"Authorization": f"Bearer {reg_data['access_token']}"})

    try:
        # 1. Invalid / missing directory returns 404
        missing_res = local_client.post(
            "/api/vault/set-directory",
            json={"directory_path": str(tmp_path / "nonexistent_folder")},
        )
        assert missing_res.status_code == 404

        # 2. Empty directory path returns 400
        empty_res = local_client.post(
            "/api/vault/set-directory",
            json={"directory_path": "   "},
        )
        assert empty_res.status_code == 400

        # 3. File path (not a directory) returns 400
        sample_file = tmp_path / "not_a_dir.txt"
        sample_file.write_text("dummy content", encoding="utf-8")
        file_res = local_client.post(
            "/api/vault/set-directory",
            json={"directory_path": str(sample_file)},
        )
        assert file_res.status_code == 400

        # 4. Valid Folder A with narrative doc + CSV
        dir_a = tmp_path / "vault_a"
        dir_a.mkdir()
        (dir_a / "policy_alpha.txt").write_text(
            "Alpha Policy: All enterprise backups require AES-256 encryption and 90-day retention.",
            encoding="utf-8",
        )
        (dir_a / "metrics_a.csv").write_text("Service,Latency_Ms\nAuth,12\nSearch,25\n", encoding="utf-8")

        res_a = local_client.post(
            "/api/vault/set-directory",
            json={"directory_path": str(dir_a), "clear_previous": True},
        )
        assert res_a.status_code == 200
        data_a = res_a.json()
        assert data_a["status"] == "ok"
        assert data_a["active_source_dir"] == str(dir_a)
        assert data_a["indexed_files"] == 2
        assert "policy_alpha" in data_a["documents"]
        assert len(data_a["tables"]) >= 1

        # Verify SQLite user_vaults persisted active_source_dir strictly for this user
        assert isolated_auth.get_user_vault_dir(user_id) == str(dir_a)
        assert not vault_state_file.exists()

        # Verify GET /api/documents exposes active_source_dir and per-document source_path
        catalog_a = local_client.get("/api/documents").json()
        assert catalog_a["active_source_dir"] == str(dir_a)
        assert str((dir_a / "policy_alpha.txt").resolve()) in catalog_a["source_paths"].values()

        # 5. Switch to Folder B with clear_previous=True -> old docs and DuckDB tables cleared
        dir_b = tmp_path / "vault_b"
        dir_b.mkdir()
        (dir_b / "spec_beta.txt").write_text(
            "Beta Architecture: Supports distributed vector search across isolated clusters.",
            encoding="utf-8",
        )

        res_b = local_client.post(
            "/api/vault/set-directory",
            json={"directory_path": str(dir_b), "clear_previous": True},
        )
        assert res_b.status_code == 200
        data_b = res_b.json()
        assert data_b["status"] == "ok"
        assert data_b["active_source_dir"] == str(dir_b)
        assert data_b["indexed_files"] == 1
        assert "spec_beta" in data_b["documents"]
        assert "policy_alpha" not in data_b["documents"]
        assert data_b["tables"] == []

        # 6. Restart remembers last selected directory from SQLite user_vaults
        restarted_pipeline = TrustRAGPipeline(
            generator_type="mock",
            qdrant_location=":memory:",
            manifest=IngestionManifest(manifest_path=manifest_file),
            vault_state_path=vault_state_file,
        )
        set_pipeline(restarted_pipeline)
        me_res = local_client.get("/auth/me")
        assert me_res.status_code == 200
        assert me_res.json()["active_source_dir"] == str(dir_b)
        restarted_pipeline.close()
    finally:
        isolated_pipeline.close()
        set_pipeline(previous_pipeline)
        set_auth_store(previous_auth_store)
