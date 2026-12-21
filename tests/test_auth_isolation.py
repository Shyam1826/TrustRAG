r"""
================================================================================
1. PURPOSE & ROLE:
   - Module: tests/test_auth_isolation.py
   - Role: End-to-End Multi-User Authentication & Per-User Data Isolation Test Suite.
   - Purpose: Verifies SQLite credential hashing, JWT issuance/rejection (401),
     protected API endpoints, and strict isolation of active vault folders,
     document/DuckDB catalogs, RAG retrieval, and chat sessions across 2 separate users.

2. INPUT (IP):
   - Two distinct synthetic users (`alice` and `bob`) registering via `/auth/register`.
   - Separate temporary document vaults (`vault_alice`, `vault_bob`) containing
     disjoint narrative documents and CSV tables.

3. PROCESS UNDER THE HOOD:
   - Initializes isolated `AuthStore` (`users.db` in `tmp_path`) and `TrustRAGPipeline`
     (`:memory:` Qdrant + MockGenerator + Mock NLI).
   - Verifies 401 Unauthorized on unauthenticated and invalid-token requests.
   - Loads distinct folders for User A (`alice`) and User B (`bob`) via `/api/vault/set-directory`.
   - Executes narrative & tabular queries for both users and inspects `/api/documents`,
     `/api/threads`, and `/api/threads/{id}/messages` to prove zero cross-user leakage.

4. OUTPUT (OP):
   - Pytest pass/fail assertions validating complete multi-user isolation.

5. LIBRARIES & DEPENDENCIES:
   - pytest, pathlib.Path, fastapi.testclient.TestClient.
   - src.api (`app`, `get_auth_store`, `get_pipeline`, `set_auth_store`, `set_pipeline`).
   - src.auth (`AuthStore`).
   - src.main (`TrustRAGPipeline`).
   - src.pipeline_1_ingestion.manifest (`IngestionManifest`).
================================================================================
"""

from pathlib import Path
from fastapi.testclient import TestClient

from src.api import app, get_auth_store, get_pipeline, set_auth_store, set_pipeline
from src.auth import AuthStore
from src.main import TrustRAGPipeline
from src.pipeline_1_ingestion.manifest import IngestionManifest


class _FastMockNLI:
    def predict_batch(self, claims, premises, batch_size=32):
        return [
            {
                "verdict": "ENTAILED",
                "probabilities": {"entailment": 0.96, "contradiction": 0.02, "neutral": 0.02},
            }
            for _ in claims
        ]


def test_multi_user_auth_vault_and_chat_isolation(tmp_path: Path) -> None:
    """Register 2 users, load distinct folders and chats for each, and verify complete isolation."""
    prev_pipeline = get_pipeline()
    prev_auth = get_auth_store()

    auth_store = AuthStore(db_path=tmp_path / "users.db")
    pipeline = TrustRAGPipeline(
        generator_type="mock",
        qdrant_location=":memory:",
        manifest=IngestionManifest(manifest_path=tmp_path / "manifest.json"),
        vault_state_path=tmp_path / "vault_state.json",
    )
    pipeline.nli_verifier = _FastMockNLI()
    set_auth_store(auth_store)
    set_pipeline(pipeline)

    client = TestClient(app)

    try:
        # 1. Protected routes reject unauthenticated or invalid Bearer requests with 401
        for method, url in [
            ("GET", "/auth/me"),
            ("GET", "/api/documents"),
            ("POST", "/api/documents/refresh"),
            ("GET", "/api/threads"),
        ]:
            res = client.request(method, url)
            assert res.status_code == 401, f"Expected 401 for unauthenticated {method} {url}, got {res.status_code}"

        bad_chat = client.post(
            "/api/chat",
            json={"query": "hello"},
            headers={"Authorization": "Bearer invalid.jwt.token"},
        )
        assert bad_chat.status_code == 401

        # 2. Register User A (alice) and User B (bob)
        res_alice = client.post(
            "/auth/register",
            json={"username": "alice", "password": "alice_secret_pw", "email": "alice@example.com"},
        )
        assert res_alice.status_code == 200
        alice_token = res_alice.json()["access_token"]
        alice_headers = {"Authorization": f"Bearer {alice_token}"}

        res_bob = client.post(
            "/auth/register",
            json={"username": "bob", "password": "bob_secret_pw", "email": "bob@example.com"},
        )
        assert res_bob.status_code == 200
        bob_token = res_bob.json()["access_token"]
        bob_headers = {"Authorization": f"Bearer {bob_token}"}

        # Duplicate registration fails with 409; bad login fails with 401
        dup_res = client.post(
            "/auth/register",
            json={"username": "alice", "password": "another_password"},
        )
        assert dup_res.status_code == 409
        bad_login = client.post(
            "/auth/login",
            json={"username": "alice", "password": "wrong_password"},
        )
        assert bad_login.status_code == 401

        # Verify /auth/me reflects each user
        assert client.get("/auth/me", headers=alice_headers).json()["username"] == "alice"
        assert client.get("/auth/me", headers=bob_headers).json()["username"] == "bob"

        # 3. Create two disjoint folders with distinct docs and CSV tables
        dir_alice = tmp_path / "vault_alice"
        dir_alice.mkdir()
        (dir_alice / "alice_handbook.txt").write_text(
            "Zephyr Protocol Alpha: All Alice telemetry nodes use AES-512 rotated every 14 days.",
            encoding="utf-8",
        )
        (dir_alice / "alice_budgets.csv").write_text(
            "Team,Allocation\nSecurity,45000\nPlatform,70000\n",
            encoding="utf-8",
        )

        dir_bob = tmp_path / "vault_bob"
        dir_bob.mkdir()
        (dir_bob / "bob_manual.txt").write_text(
            "Orion Cooling Spec: Bob turbine clusters operate at 88C max thermal ceiling.",
            encoding="utf-8",
        )
        (dir_bob / "bob_inventory.csv").write_text(
            "Warehouse,Units\nAustin,320\nDenver,180\n",
            encoding="utf-8",
        )

        # Load Vault A for Alice and Vault B for Bob
        load_a = client.post(
            "/api/vault/set-directory",
            json={"directory_path": str(dir_alice), "clear_previous": True},
            headers=alice_headers,
        )
        assert load_a.status_code == 200
        assert load_a.json()["active_source_dir"] == str(dir_alice)
        assert "alice_handbook" in load_a.json()["documents"]

        load_b = client.post(
            "/api/vault/set-directory",
            json={"directory_path": str(dir_bob), "clear_previous": True},
            headers=bob_headers,
        )
        assert load_b.status_code == 200
        assert load_b.json()["active_source_dir"] == str(dir_bob)
        assert "bob_manual" in load_b.json()["documents"]

        # 4. Verify catalog isolation after BOTH users loaded their folders
        docs_a = client.get("/api/documents", headers=alice_headers).json()
        docs_b = client.get("/api/documents", headers=bob_headers).json()

        assert docs_a["active_source_dir"] == str(dir_alice)
        assert "alice_handbook" in docs_a["documents"]
        assert "bob_manual" not in docs_a["documents"]
        assert any("alice_budgets" in t for t in docs_a["tables"])
        assert not any("bob_inventory" in t for t in docs_a["tables"])

        assert docs_b["active_source_dir"] == str(dir_bob)
        assert "bob_manual" in docs_b["documents"]
        assert "alice_handbook" not in docs_b["documents"]
        assert any("bob_inventory" in t for t in docs_b["tables"])
        assert not any("alice_budgets" in t for t in docs_b["tables"])

        # 5. Verify isolated RAG retrieval & chat thread persistence
        alice_thread = client.post("/api/threads", headers=alice_headers).json()["thread_id"]
        bob_thread = client.post("/api/threads", headers=bob_headers).json()["thread_id"]

        # Alice queries Alice's document -> grounded closed-world
        chat_a_own = client.post(
            "/api/chat",
            json={"query": "What rotation schedule does Zephyr Protocol Alpha use?", "thread_id": alice_thread},
            headers=alice_headers,
        )
        assert chat_a_own.status_code == 200
        data_a_own = chat_a_own.json()
        assert data_a_own["grounding_mode"] == "closed_world"
        assert all(c["doc_id"].startswith("alice") for c in data_a_own["contexts"])

        # Alice queries Bob's private topic -> cannot see Bob's documents (Knowledge Gap Fallback)
        chat_a_bob_topic = client.post(
            "/api/chat",
            json={"query": "What thermal ceiling does Orion Cooling Spec define for Bob turbine clusters?", "thread_id": alice_thread},
            headers=alice_headers,
        )
        assert chat_a_bob_topic.status_code == 200
        assert not any("bob_manual" in c["doc_id"] for c in chat_a_bob_topic.json()["contexts"])

        # Bob queries Bob's document -> grounded closed-world
        chat_b_own = client.post(
            "/api/chat",
            json={"query": "What thermal ceiling does Orion Cooling Spec define?", "thread_id": bob_thread},
            headers=bob_headers,
        )
        assert chat_b_own.status_code == 200
        data_b_own = chat_b_own.json()
        assert data_b_own["grounding_mode"] == "closed_world"
        assert all(c["doc_id"].startswith("bob") for c in data_b_own["contexts"])

        # Thread lists and messages are strictly isolated per user
        alice_threads = client.get("/api/threads", headers=alice_headers).json()
        bob_threads = client.get("/api/threads", headers=bob_headers).json()
        assert any(t["thread_id"] == alice_thread for t in alice_threads)
        assert not any(t["thread_id"] == bob_thread for t in alice_threads)
        assert any(t["thread_id"] == bob_thread for t in bob_threads)
        assert not any(t["thread_id"] == alice_thread for t in bob_threads)

        # Cross-user thread access/delete returns 404
        assert client.get(f"/api/threads/{bob_thread}/messages", headers=alice_headers).status_code == 404
        assert client.delete(f"/api/threads/{bob_thread}", headers=alice_headers).status_code == 404

        # Login flow returns valid JWT and preserved active_source_dir
        login_res = client.post(
            "/auth/login",
            json={"username": "alice", "password": "alice_secret_pw"},
        )
        assert login_res.status_code == 200
        assert login_res.json()["user"]["active_source_dir"] == str(dir_alice)
    finally:
        pipeline.close()
        set_pipeline(prev_pipeline)
        set_auth_store(prev_auth)
