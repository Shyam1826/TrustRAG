r"""
================================================================================
1. PURPOSE & ROLE:
   - Module: tests/test_api_simple.py
   - Role: FastAPI integration and regression verification suite for TrustRAG API.
   - Purpose: Verifies `/api/health`, `/api/upload`, `/api/chat`, `/api/history`, and
     `/api/documents` endpoints, ensuring user-facing "Trust Score" metrics and
     provenance coordinates are correctly formatted.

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

from src.api import app, set_pipeline
from src.main import TrustRAGPipeline


@pytest.fixture(scope="module")
def client() -> TestClient:
    """Initialize TestClient with injected mock TrustRAGPipeline."""
    mock_pipeline = TrustRAGPipeline(generator_type="mock")
    set_pipeline(mock_pipeline)
    return TestClient(app)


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
    assert "storage_spec" in docs_data["documents"]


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
