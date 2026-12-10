"""
================================================================================
Test Suite: tests/test_terminal_diagnostics.py
Role: Unit and integration tests for PDF table extraction, DuckDB registration,
      and Cross-Encoder soft-floor score fallback resilience.
================================================================================
"""

from unittest.mock import MagicMock, patch
import pandas as pd
import pytest

from src.common.schemas import ChildChunk, ParentChunk, RetrievalCandidate, TrustAuditReport, ClaimAudit
from src.pipeline_1_ingestion.tabular_store import TabularStore
from src.pipeline_1_ingestion.parser import extract_pdf_pages
from src.pipeline_2_retrieval.reranker import CrossEncoderReranker
from demo import render_query_diagnostics, format_citations


def test_table_chunks_serialized_with_column_headers(tmp_path):
    """Verify that table rows are serialized as key-value records with headers preserved,
    and auto-registered into TabularStore (DuckDB)."""
    # Create TabularStore
    store = TabularStore()

    # Create synthetic test table dataframe
    headers = ["Metric", "Threshold", "Severity"]
    data = [
        ["Latency", "< 200ms", "High"],
        ["Availability", "99.9%", "Critical"],
    ]
    df = pd.DataFrame(data, columns=headers)

    table_name = "pdf_service_sla_p1"
    doc_id = "service_sla"
    reg_name = store.register_table_from_dataframe(
        df=df,
        table_name=table_name,
        doc_id=doc_id,
        source_type="pdf_table",
        page_no=1,
    )

    assert reg_name == table_name
    schemas = store.get_table_schemas()
    assert table_name in schemas
    assert "metric" in [c.lower() for c in schemas[table_name]]
    assert "threshold" in [c.lower() for c in schemas[table_name]]

    # Query DuckDB
    res = store.execute_query(f"SELECT * FROM {table_name} WHERE Severity = 'Critical'")
    assert len(res) == 1
    assert res[0]["Metric"] == "Availability"


def test_pdf_table_extraction_integration(tmp_path):
    """Verify extract_pdf_pages extracts tables, serializes key-value strings, and registers into DuckDB."""
    sample_pdf = tmp_path / "table_doc.pdf"

    # Mock pdfplumber to return a table on page 1
    mock_page = MagicMock()
    mock_page.width = 600.0
    mock_page.height = 800.0
    mock_page.extract_text_lines.return_value = [
        {"text": "Service Level Agreement Overview", "x0": 50, "top": 50, "x1": 300, "bottom": 70}
    ]
    mock_page.extract_tables.return_value = [
        [
            ["Service Tier", "Uptime Target", "Support Window"],
            ["Tier 1", "99.99%", "24x7"],
            ["Tier 2", "99.9%", "8x5"],
        ]
    ]

    mock_pdf = MagicMock()
    mock_pdf.pages = [mock_page]

    store = TabularStore()

    with patch("pdfplumber.open") as mock_open:
        mock_open.return_value.__enter__.return_value = mock_pdf
        # Create a dummy file so path.is_file() passes
        sample_pdf.write_text("dummy")

        pages = extract_pdf_pages(
            file_path=str(sample_pdf),
            engine="pdfplumber",
            doc_id="sla_agreement",
            tabular_store=store,
        )

    assert len(pages) == 1
    page = pages[0]
    raw_text = page["raw_text"]

    # Verify column headers are preserved in serialized key-value rows
    assert "[Table: sla_agreement Page 1]" in raw_text
    assert "Service Tier: Tier 1" in raw_text
    assert "Uptime Target: 99.99%" in raw_text
    assert "Support Window: 24x7" in raw_text

    # Verify table auto-registered in TabularStore
    expected_table = "pdf_sla_agreement_p1"
    assert expected_table in store.get_table_schemas()
    rows = store.execute_query(f"SELECT * FROM {expected_table}")
    assert len(rows) == 2


def test_reranker_fallback_preserves_top_candidates_when_scores_low():
    """Verify that when raw cross-encoder scores fall below cutoff, the reranker
    does NOT drop all candidates to 0, but activates soft-floor fallback to preserve top-K."""
    reranker = CrossEncoderReranker.__new__(CrossEncoderReranker)
    reranker.model = MagicMock()

    # Mock model predictions to return very low/negative logit scores
    # candidate 1: -8.5, candidate 2: -15.0, candidate 3: -5.2
    reranker.model.predict.return_value = [-8.5, -15.0, -5.2]

    candidates = [
        RetrievalCandidate(
            parent_id="p1",
            doc_id="doc_a",
            page_number=1,
            text="First candidate passage",
            score=0.0,
            match_type="dense",
            chunk_index=0,
        ),
        RetrievalCandidate(
            parent_id="p2",
            doc_id="doc_b",
            page_number=2,
            text="Second candidate passage",
            score=0.0,
            match_type="dense",
            chunk_index=1,
        ),
        RetrievalCandidate(
            parent_id="p3",
            doc_id="doc_c",
            page_number=3,
            text="Third candidate passage",
            score=0.0,
            match_type="dense",
            chunk_index=2,
        ),
    ]

    # Test CrossEncoderReranker.rerank() with cutoff = 0.0 (all scores are negative)
    reranked = reranker.rerank(
        query="what is the SLA target?",
        candidates=candidates,
        top_k=2,
        score_cutoff=0.0,  # All scores (-8.5, -15.0, -5.2) are below 0.0
    )

    # Must NOT be empty! Must return top-K (2) highest scoring candidates
    assert len(reranked) == 2
    # Highest score is -5.2 (candidate p3), second highest is -8.5 (candidate p1)
    assert reranked[0].parent_id == "p3"
    assert reranked[1].parent_id == "p1"


def test_reranker_and_resolve_soft_floor_fallback():
    """Verify that rerank_and_resolve preserves top candidates under score_cutoff."""
    reranker = CrossEncoderReranker.__new__(CrossEncoderReranker)
    reranker.model = MagicMock()
    reranker.model.predict.return_value = [-12.0, -10.0]

    child1 = ChildChunk(chunk_id="c1", parent_id="p1", doc_id="doc_a", text="Child 1", chunk_index=0, page_number=1)
    child2 = ChildChunk(chunk_id="c2", parent_id="p2", doc_id="doc_b", text="Child 2", chunk_index=1, page_number=2)
    child_map = {"c1": child1, "c2": child2}

    p1 = ParentChunk(parent_id="p1", doc_id="doc_a", text="Parent 1", page_number=1, chunk_index=0)
    p2 = ParentChunk(parent_id="p2", doc_id="doc_b", text="Parent 2", page_number=2, chunk_index=1)

    mock_store = MagicMock()
    mock_store.get_parent.side_effect = lambda pid: p1 if pid == "p1" else p2

    resolved = reranker.rerank_and_resolve(
        query="sample query",
        candidate_child_ids=["c1", "c2"],
        child_chunk_map=child_map,
        local_store=mock_store,
        top_k=2,
        score_cutoff=0.0,  # All scores (-12, -10) fall below 0.0
    )

    assert len(resolved) == 2
    assert resolved[0].parent_id == "p2"  # -10 is higher than -12


def test_terminal_diagnostics_formatting(capsys):
    """Verify render_query_diagnostics formats all sections correctly."""
    mock_pipeline = MagicMock()
    mock_pipeline.last_retrieved_contexts = [
        RetrievalCandidate(
            parent_id="p1",
            doc_id="contract_2024",
            page_number=3,
            text="The governing law is the State of Maryland and exclusive jurisdiction lies in Maryland.",
            score=7.842,
            match_type="cross_encoder_reranked",
            chunk_index=0,
        )
    ]
    mock_pipeline.last_route = "Hybrid Narrative"

    report = TrustAuditReport(
        draft_text="The agreement specifies Maryland law and jurisdiction [Doc-1].",
        faithfulness_score=0.96,
        has_contradiction=False,
        action="PASS",
        audits=[
            ClaimAudit(
                claim_id="cl_1",
                claim_text="The agreement specifies Maryland law and jurisdiction.",
                cited_premise="The governing law is the State of Maryland [Doc-1].",
                probabilities={"entailment": 0.98, "contradiction": 0.01, "neutral": 0.01},
                verdict="ENTAILED",
                confidence=0.98,
            )
        ],
    )

    render_query_diagnostics(
        query="What is the governing law?",
        pipeline=mock_pipeline,
        report=report,
    )

    captured = capsys.readouterr().out
    assert "QUERY: What is the governing law?" in captured
    assert "[RETRIEVAL STAGE]" in captured
    assert "- Route: [Hybrid Narrative]" in captured
    assert "Doc: contract_2024 | Page: 3 | Score: 7.842" in captured
    assert "[GENERATION STAGE]" in captured
    assert "The agreement specifies Maryland law and jurisdiction [Doc-1]." in captured
    assert "[VERIFICATION AUDIT]" in captured
    assert "- Trust Score: 96% | Verdict: PASS" in captured
    assert "Claim 1: \"The agreement specifies Maryland law and jurisdiction.\" -> ENTAILED (conf: 0.98) [Doc-1]" in captured
