r"""
================================================================================
1. PURPOSE & ROLE:
   - Module: tests/test_api_contract.py
   - Role: FastAPI REST API Contract, Dual-Mode Grounding, & State Isolation Suite.
   - Purpose: Verifies that TrustRAG's query endpoints (/api/chat, /query, /ask)
     serialize the complete TrustAuditReport contract, including Closed-World
     verified responses (trust_score >= 80.0, grounding_mode == "closed_world"),
     Open-World Knowledge Gap fallback responses (trust_score == 0.0,
     grounding_mode == "open_world_fallback", verdict == "UNVERIFIED_OPEN_WORLD",
     non-null gap_reason), turn-level SQL state isolation across sequential turns,
     and robust table metric extraction without false refusal tripping.

2. INPUT (IP):
   - In-Vault query payload with grounded retrieval candidates.
   - Out-of-Vault query payload triggering Knowledge Gap Detection.
   - Sequential multi-turn chat payloads (Turn 1: Tabular SQL, Turn 2: Narrative).
   - Structured Markdown table context payload containing numerical benchmark metrics.
   - FastAPI TestClient initialized with injected Mock pipeline.

3. PROCESS UNDER THE HOOD:
   - Uses `fastapi.testclient.TestClient`.
   - Injects deterministic `MockNLIVerifier` and `MockGenerator` into `TrustRAGPipeline`.
   - Executes Query A: Verifies status 200, closed-world grounding, trust score percentage,
     claim-level audits, context candidate metadata, and tracer latency breakdown.
   - Executes Query B: Simulates retrieval knowledge gap, verifying status 200, open-world
     fallback grounding mode, zero trust score, unverified verdict, and gap reason explanation.
   - Executes Sequential Multi-Turn Test: Confirms that Turn 1 returns DuckDB SQL with populated
     SQL and row artifacts, and Turn 2 strictly isolates state, resetting route to "Hybrid Narrative"
     with sql_query=None and tabular_results=None.
   - Executes Table Metric Extraction Test: Confirms that retrieved Markdown table contexts output
     grounding_mode="closed_world" and verdict="PASS" without triggering CLOSED_WORLD_REFUSAL.

4. OUTPUT (OP):
   - Pytest assertion validation results.

5. LIBRARIES & DEPENDENCIES:
   - pytest, uuid.
   - fastapi.testclient.TestClient.
   - src.api (app, set_pipeline).
   - src.common.schemas (GroundingMode, RetrievalCandidate, ProvenanceCoordinate).
   - src.main (TrustRAGPipeline).
================================================================================
"""

import uuid
import pytest
from fastapi.testclient import TestClient

from src.api import app, set_auth_store, set_pipeline
from src.auth import AuthStore
from src.common.schemas import GroundingMode, ProvenanceCoordinate, RetrievalCandidate
from src.main import TrustRAGPipeline
from src.pipeline_1_ingestion.manifest import IngestionManifest


class MockNLIVerifier:
    """Fast deterministic mock NLI verifier for contract testing."""

    def predict_batch(self, claims, premises, batch_size=32):
        results = []
        for c, p in zip(claims, premises):
            c_words = set(c.lower().split())
            p_words = set(p.lower().split())
            if len(c_words & p_words) >= 2:
                results.append({
                    "verdict": "ENTAILED",
                    "probabilities": {"entailment": 0.98, "contradiction": 0.01, "neutral": 0.01},
                })
            else:
                results.append({
                    "verdict": "NEUTRAL",
                    "probabilities": {"entailment": 0.10, "contradiction": 0.05, "neutral": 0.85},
                })
        return results


@pytest.fixture(scope="module")
def client(tmp_path_factory) -> TestClient:
    """Initialize authenticated TestClient with injected mock TrustRAGPipeline and isolated AuthStore."""
    tmp_dir = tmp_path_factory.mktemp("api_contract_auth")
    auth_store = AuthStore(db_path=tmp_dir / "users.db")
    set_auth_store(auth_store)

    mock_pipeline = TrustRAGPipeline(
        generator_type="mock",
        qdrant_location=":memory:",
        manifest=IngestionManifest(manifest_path=tmp_dir / "manifest.json"),
        vault_state_path=tmp_dir / "vault_state.json",
    )
    mock_pipeline.nli_verifier = MockNLIVerifier()
    set_pipeline(mock_pipeline)

    test_client = TestClient(app)
    reg_res = test_client.post(
        "/auth/register",
        json={"username": "contract_tester", "password": "secret_password_123"},
    )
    assert reg_res.status_code == 200
    token = reg_res.json()["access_token"]
    test_client.headers.update({"Authorization": f"Bearer {token}"})
    yield test_client
    set_auth_store(None)
    mock_pipeline.close()


def test_query_a_in_vault_closed_world_contract(client: TestClient, monkeypatch):
    """Query A (In-Vault): Verifies response status 200, closed_world mode, trust_score >= 80.0, and audits."""
    from src.api import get_pipeline
    pipeline = get_pipeline()

    # Create grounded candidate with structured breadcrumbs and provenance
    cand = RetrievalCandidate(
        parent_id="parent_vault_01",
        doc_id="model_x_spec",
        page_number=1,
        text="The Model-X processor features 16 physical cores and operates at 125W TDP [Doc-1].",
        score=4.85,
        match_type="dense",
        section_name="Hardware | Performance Specifications",
        provenance=ProvenanceCoordinate(
            doc_id="model_x_spec",
            source_type="pdf",
            page=1,
            section_name="Hardware | Performance Specifications",
            bbox=[50.0, 100.0, 450.0, 250.0],
            snippet="features 16 physical cores and operates at 125W TDP",
        ),
    )

    # Mock retrieve to return the in-vault candidate
    monkeypatch.setattr(pipeline, "retrieve", lambda *args, **kwargs: [cand])

    payload = {
        "query": "What is the TDP wattage of Model-X processor?",
        "thread_id": f"test_thread_{uuid.uuid4().hex[:8]}",
    }

    response = client.post("/api/chat", json=payload)
    assert response.status_code == 200, f"Expected 200, got {response.status_code}: {response.text}"
    data = response.json()

    # Core contract checks
    assert "answer" in data
    assert len(data["answer"]) > 0

    assert data["grounding_mode"] == "closed_world"
    assert data["source_attribution"] == "INTERNAL_DOCUMENT_VAULT"
    assert data["gap_reason"] is None

    assert isinstance(data["trust_score"], (int, float))
    assert data["trust_score"] >= 80.0, f"Expected trust_score >= 80.0, got {data['trust_score']}"

    assert data["verdict"] in ("PASS", "WARN")

    # Contexts list check
    assert "contexts" in data
    assert isinstance(data["contexts"], list)
    assert len(data["contexts"]) >= 1
    ctx = data["contexts"][0]
    assert ctx["doc_id"] == "model_x_spec"
    assert ctx["page_number"] == 1
    assert "breadcrumbs" in ctx
    assert ctx["breadcrumbs"] == "Hardware | Performance Specifications"
    assert "snippet" in ctx
    assert ctx["score"] > 0

    # Claim audits check
    assert "audits" in data
    assert isinstance(data["audits"], list)
    assert len(data["audits"]) >= 1
    audit = data["audits"][0]
    assert "claim_text" in audit
    assert "label" in audit
    assert "confidence" in audit
    assert isinstance(audit["confidence"], (int, float))
    assert "cited_doc_id" in audit
    assert "citations" in audit

    # Latency breakdown check
    assert "latency_breakdown" in data
    assert isinstance(data["latency_breakdown"], dict)
    assert len(data["latency_breakdown"]) > 0


def test_query_b_out_of_vault_knowledge_gap_contract(client: TestClient, monkeypatch):
    """Query B (Out-of-Vault / Knowledge Gap): Verifies status 200, open_world_fallback, score 0.0, UNVERIFIED verdict."""
    from src.api import get_pipeline
    pipeline = get_pipeline()

    # Mock retrieve to return zero candidates, triggering Knowledge Gap Detection
    monkeypatch.setattr(pipeline, "retrieve", lambda *args, **kwargs: [])

    rand_topic = f"topic_{uuid.uuid4().hex[:8]}"
    payload = {
        "query": f"What was the agricultural export volume of {rand_topic} in 1450?",
        "thread_id": f"test_thread_{uuid.uuid4().hex[:8]}",
    }

    # Test alternate endpoint /query
    response = client.post("/query", json=payload)
    assert response.status_code == 200, f"Expected 200, got {response.status_code}: {response.text}"
    data = response.json()

    # Core Knowledge Gap Fallback contract checks
    assert "answer" in data
    assert data["grounding_mode"] == "open_world_fallback"
    assert data["source_attribution"] == "OPEN_WORLD_GENERAL_KNOWLEDGE"
    assert data["trust_score"] == 0.0
    assert data["verdict"] == "UNVERIFIED_OPEN_WORLD"

    # Gap reason must be non-null and explain the knowledge gap
    assert data["gap_reason"] is not None
    assert data["gap_reason"] in ("NO_CANDIDATES", "LOW_CONFIDENCE", "CLOSED_WORLD_REFUSAL")

    # In open-world fallback, claim NLI audits are bypassed
    assert isinstance(data["audits"], list)
    assert len(data["audits"]) == 0

    # Latency breakdown is present
    assert "latency_breakdown" in data
    assert isinstance(data["latency_breakdown"], dict)


def test_sequential_multi_turn_turn_level_sql_state_isolation(client: TestClient, monkeypatch):
    """Test 1: Verify turn-level SQL state isolation across sequential turns on the same thread.

    Turn 1 (Tabular SQL): Must return route == 'DuckDB SQL' with populated sql_query and tabular_results.
    Turn 2 (Narrative): Must strictly isolate state, returning route == 'Hybrid Narrative' with
    sql_query is None and tabular_results is None.
    """
    from src.api import get_pipeline
    pipeline = get_pipeline()
    thread_id = f"test_multi_turn_{uuid.uuid4().hex[:8]}"

    # --- Turn 1: Tabular Query ---
    tab_candidate = RetrievalCandidate(
        parent_id="p_tab_turn1",
        doc_id="contracts_catalog",
        page_number=1,
        text="[Section: Table: contracts] Document Name: Master Services | Active: True | Value: $120,000 [Doc-1]",
        score=5.0,
        match_type="tabular_sql",
        section_name="Table: contracts",
    )

    def mock_retrieve_turn1(*args, **kwargs):
        pipeline.last_route = "DuckDB SQL"
        if hasattr(pipeline, "tabular_engine") and pipeline.tabular_engine is not None:
            pipeline.tabular_engine.last_sql = "SELECT filename, active, value FROM contracts WHERE active = true"
            pipeline.tabular_engine.last_rows = [{"filename": "Master Services", "active": True, "value": "$120,000"}]
        return [tab_candidate]

    monkeypatch.setattr(pipeline, "retrieve", mock_retrieve_turn1)

    t1_payload = {
        "query": "Show all contracts where Active is true in the table",
        "thread_id": thread_id,
    }
    t1_res = client.post("/api/chat", json=t1_payload)
    assert t1_res.status_code == 200
    t1_data = t1_res.json()

    assert t1_data["route"] == "DuckDB SQL"
    assert t1_data["sql_query"] is not None
    assert "SELECT" in t1_data["sql_query"]
    assert t1_data["tabular_results"] is not None
    assert len(t1_data["tabular_results"]) >= 1

    # --- Turn 2: Subsequent Narrative Query on the Same Thread ---
    narrative_candidate = RetrievalCandidate(
        parent_id="p_narr_turn2",
        doc_id="model_x_spec",
        page_number=1,
        text="The Model-X processor features 16 physical cores and operates at 125W TDP [Doc-1].",
        score=4.8,
        match_type="dense",
        section_name="Hardware | Performance Specifications",
    )

    def mock_retrieve_turn2(*args, **kwargs):
        # Narrative retrieval does NOT trigger DuckDB SQL
        return [narrative_candidate]

    monkeypatch.setattr(pipeline, "retrieve", mock_retrieve_turn2)

    t2_payload = {
        "query": "What is the TDP wattage of Model-X processor?",
        "thread_id": thread_id,
    }
    t2_res = client.post("/api/chat", json=t2_payload)
    assert t2_res.status_code == 200
    t2_data = t2_res.json()

    # STRICT TURN-LEVEL ISOLATION CHECKS
    assert t2_data["route"] == "Hybrid Narrative"
    assert t2_data["sql_query"] is None, f"Expected sql_query is None in Turn 2, got {t2_data['sql_query']}"
    assert t2_data["tabular_results"] is None, f"Expected tabular_results is None in Turn 2, got {t2_data['tabular_results']}"
    assert t2_data["grounding_mode"] == "closed_world"
    assert t2_data["trust_score"] >= 80.0


def test_closed_world_table_metric_extraction_not_refusal(client: TestClient, monkeypatch):
    """Test 2: Verify that queries seeking table metrics from retrieved Markdown tables do not trip CLOSED_WORLD_REFUSAL."""
    from src.api import get_pipeline
    pipeline = get_pipeline()

    table_markdown = (
        "Evaluation benchmark score summary across architectures:\n"
        "| Architecture Model | Accuracy Score | MMLU Metric | TDP Cooling |\n"
        "| Model-X | 94.5% | 88.2 | 125W |\n"
        "| Model-Y | 91.0% | 84.1 | 95W |\n"
    )

    cand_table = RetrievalCandidate(
        parent_id="p_table_eval_01",
        doc_id="ai_benchmark_report",
        page_number=3,
        text=table_markdown,
        score=4.5,
        match_type="dense",
        section_name="Benchmarking | Model Performance Tables",
    )

    monkeypatch.setattr(pipeline, "retrieve", lambda *args, **kwargs: [cand_table])

    payload = {
        "query": "What is the MMLU metric and accuracy score of Model-X?",
        "thread_id": f"test_table_thread_{uuid.uuid4().hex[:8]}",
    }

    res = client.post("/api/chat", json=payload)
    assert res.status_code == 200
    data = res.json()

    # Must remain grounded in closed_world and PASS, not trip refusal
    assert data["grounding_mode"] == "closed_world"
    assert data["verdict"] == "PASS"
    assert data["gap_reason"] is None
    assert data["trust_score"] >= 80.0
    assert len(data["answer"]) > 0
    assert "Notice: Insufficient Vault Documentation" not in data["answer"]
    assert "⚠️" not in data["answer"]
