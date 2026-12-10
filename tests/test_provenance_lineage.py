r"""
================================================================================
1. PURPOSE & ROLE:
   - Module: tests/test_provenance_lineage.py
   - Role: Test suite for Phase 4: Provenance Lineage Store (Feature 4).
   - Purpose: Validates extraction and attachment of exact document provenance coordinates
     (PDF physical bounding boxes [x0, top, x1, bottom] and tabular sheet/row indices)
     to every cited [Doc-X] candidate reference in TrustAuditReport.

2. INPUT (IP):
   - Synthetic PDF documents created with fitz.
   - Synthetic CSV and Excel tabular data workbooks.
   - Natural language narrative and tabular queries.

3. PROCESS UNDER THE HOOD:
   - Tests PDF coordinate capture in `extract_pdf_pages()` using pdfplumber and fitz.
   - Tests bounding box and ProvenanceCoordinate inheritance during hierarchical chunking.
   - Tests tabular row index, sheet name, and column extraction in TabularQueryEngine.
   - Tests end-to-end `TrustRAGPipeline.ask()` populating `audit_report.provenance_map`
     for both narrative text queries and relational tabular queries.

4. OUTPUT (OP):
   - Pytest execution results validating coordinate schema contracts and lineage integrity.

5. LIBRARIES & DEPENDENCIES:
   - pytest, fitz (PyMuPDF), pandas, tempfile, pathlib.Path.
   - src.common.schemas (ProvenanceCoordinate, RetrievalCandidate, TrustAuditReport).
   - src.pipeline_1_ingestion.parser (extract_pdf_pages).
   - src.pipeline_1_ingestion.chunker (create_hierarchical_chunks).
   - src.pipeline_1_ingestion.tabular_store (TabularStore).
   - src.pipeline_2_retrieval.tabular_engine (TabularQueryEngine).
   - src.main (TrustRAGPipeline).
================================================================================
"""

import os
from pathlib import Path
import tempfile
from typing import Generator
import fitz
import pandas as pd
import pytest

from src.common.schemas import ProvenanceCoordinate, RetrievalCandidate, TrustAuditReport
from src.pipeline_1_ingestion.parser import extract_pdf_pages
from src.pipeline_1_ingestion.chunker import create_hierarchical_chunks
from src.pipeline_1_ingestion.tabular_store import TabularStore
from src.pipeline_2_retrieval.tabular_engine import TabularQueryEngine
from src.pipeline_3_generation.generator import MockGenerator
from src.main import TrustRAGPipeline


@pytest.fixture
def sample_pdf_with_coords() -> Generator[str, None, None]:
    """Create a temporary PDF with text placed at specific physical coordinates."""
    doc = fitz.open()
    page = doc.new_page()

    # Section 1 at top: y=72
    page.insert_text((50, 72), "## Governance Clause\nTrustRAG operates under verifiable governance protocols.", fontsize=11)
    # Section 2 lower down: y=250
    page.insert_text((50, 250), "## Compliance Standards\nThe system guarantees strict mathematical auditability for citations.", fontsize=11)

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp_file:
        tmp_path = tmp_file.name

    doc.save(tmp_path)
    doc.close()

    try:
        yield tmp_path
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def test_pdf_bounding_box_capture_and_serialization(sample_pdf_with_coords: str):
    """Verify that extract_pdf_pages captures line bounding boxes and chunker attaches provenance."""
    # 1. Test extraction with pdfplumber (auto)
    pages = extract_pdf_pages(sample_pdf_with_coords, engine="auto")
    assert len(pages) == 1
    page = pages[0]

    assert page["page_number"] == 1
    assert "Governance Clause" in page["raw_text"]
    assert "Compliance Standards" in page["raw_text"]

    # Verify page-level bbox [x0, top, x1, bottom]
    bbox = page["bbox"]
    assert bbox is not None
    assert len(bbox) == 4
    x0, top, x1, bottom = bbox
    assert x0 < x1
    assert top < bottom

    # Verify line-level coordinates
    assert len(page["lines"]) >= 2
    for line in page["lines"]:
        l_bbox = line["bbox"]
        assert len(l_bbox) == 4
        assert l_bbox[0] < l_bbox[2]
        assert l_bbox[1] < l_bbox[3]

    # 2. Test chunker inheritance of coordinates
    parents, children = create_hierarchical_chunks(pages, doc_id="doc_audit_coords")
    assert len(parents) >= 1
    assert len(children) >= 1

    for p in parents:
        assert p.bbox is not None
        assert len(p.bbox) == 4
        assert p.provenance is not None
        assert isinstance(p.provenance, ProvenanceCoordinate)
        assert p.provenance.doc_id == "doc_audit_coords"
        assert p.provenance.source_type == "pdf"
        assert p.provenance.page == 1
        assert p.provenance.bbox == p.bbox
        assert p.provenance.snippet is not None

    for c in children:
        assert c.bbox is not None
        assert len(c.bbox) == 4
        assert c.provenance is not None
        assert isinstance(c.provenance, ProvenanceCoordinate)
        assert c.provenance.doc_id == "doc_audit_coords"
        assert c.provenance.source_type == "pdf"
        assert c.provenance.page == 1
        assert c.provenance.bbox == c.bbox


def test_tabular_candidate_row_index_provenance_extraction():
    """Verify that tabular queries attach exact sheet, row_index, and column lineage."""
    with tempfile.TemporaryDirectory() as temp_dir:
        # Create CSV file
        csv_file = Path(temp_dir) / "agreements.csv"
        csv_file.write_text(
            "Contract_ID,Vendor_Name,Active,Liability_Cap\n"
            "CNT-101,AlphaCorp,true,$1000000\n"
            "CNT-102,BetaLLC,false,$250000\n"
            "CNT-103,GammaTech,true,$5000000\n",
            encoding="utf-8",
        )

        # Create Excel file with multiple sheets
        excel_file = Path(temp_dir) / "financial_audit.xlsx"
        with pd.ExcelWriter(str(excel_file), engine="openpyxl") as writer:
            df_q1 = pd.DataFrame({
                "Asset": ["Server_Cluster", "Storage_Array"],
                "Cost": [45000, 12000],
                "Approved": [True, True],
            })
            df_q1.to_excel(writer, sheet_name="Q1_Expenses", index=False)

            df_q2 = pd.DataFrame({
                "Asset": ["Workstations", "Network_Switch"],
                "Cost": [8000, 5000],
                "Approved": [False, True],
            })
            df_q2.to_excel(writer, sheet_name="Q2_Expenses", index=False)

        tabular_store = TabularStore()
        generator = MockGenerator()
        tabular_engine = TabularQueryEngine(tabular_store=tabular_store, generator=generator)

        # 1. Ingest CSV
        tabular_store.register_table_from_file(csv_file, doc_id="agreements")
        # Ingest Excel
        tabular_store.register_table_from_file(excel_file, doc_id="financial_audit")

        # 2. Query CSV Table
        csv_rows = tabular_store.execute_query('SELECT * FROM agreements WHERE "Active" = true')
        assert len(csv_rows) == 2
        csv_candidates = tabular_engine.serialize_rows_to_candidates(csv_rows, table_name="agreements", doc_id="agreements")
        assert len(csv_candidates) == 2

        for idx, cand in enumerate(csv_candidates, start=1):
            assert cand.provenance is not None
            assert isinstance(cand.provenance, ProvenanceCoordinate)
            assert cand.provenance.doc_id == "agreements"
            assert cand.provenance.source_type == "tabular_csv"
            assert cand.provenance.row_index == idx
            assert cand.provenance.matched_columns is not None
            assert "Contract_ID" in cand.provenance.matched_columns
            assert "Vendor_Name" in cand.provenance.matched_columns

        # 3. Query Excel Sheet Table
        sheet_table = "financial_audit_Q1_Expenses"
        excel_rows = tabular_store.execute_query(f'SELECT * FROM "{sheet_table}" WHERE "Approved" = true')
        assert len(excel_rows) == 2
        excel_candidates = tabular_engine.serialize_rows_to_candidates(excel_rows, table_name=sheet_table, doc_id="financial_audit")
        assert len(excel_candidates) == 2

        for idx, cand in enumerate(excel_candidates, start=1):
            assert cand.provenance is not None
            assert isinstance(cand.provenance, ProvenanceCoordinate)
            assert cand.provenance.doc_id == "financial_audit"
            assert cand.provenance.source_type == "tabular_excel"
            assert cand.provenance.sheet_name == "Q1_Expenses"
            assert cand.provenance.row_index == idx
            assert "Asset" in cand.provenance.matched_columns
            assert "Cost" in cand.provenance.matched_columns


def test_end_to_end_ask_populating_provenance_map():
    """Verify that TrustRAGPipeline.ask() populates audit_report.provenance_map for narrative and tabular queries."""
    with tempfile.TemporaryDirectory() as temp_dir:
        # 1. Create a PDF document
        pdf_path = Path(temp_dir) / "security_policy.pdf"
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text(
            (50, 72),
            "## Data Encryption\nAll confidential customer records must be encrypted using AES-256-GCM cipher.\n"
            "Encryption keys are rotated every 90 days according to enterprise security standards.",
            fontsize=11,
        )
        doc.save(str(pdf_path))
        doc.close()

        # 2. Create a CSV table
        csv_path = Path(temp_dir) / "cloud_servers.csv"
        csv_path.write_text(
            "Document Name,Compliance_Tier,Active\n"
            "srv-east-1,Tier-3,true\n"
            "srv-west-2,Tier-1,false\n"
            "srv-eu-central,Tier-3,true\n",
            encoding="utf-8",
        )

        pipeline = TrustRAGPipeline(generator_type="mock")

        # Ingest both documents
        pipeline.ingest_document(str(pdf_path), doc_id="sec_policy")
        pipeline.ingest_document(str(csv_path), doc_id="cloud_servers")

        # ----------------------------------------------------------------------
        # Test Case A: Narrative Query on PDF
        # ----------------------------------------------------------------------
        narrative_report = pipeline.ask("What cipher must be used for data encryption in security policy?")
        assert narrative_report.draft_text is not None
        assert narrative_report.action == "PASS"

        # Verify provenance_map is populated
        assert len(narrative_report.provenance_map) > 0
        assert "Doc-1" in narrative_report.provenance_map
        doc1_prov = narrative_report.provenance_map["Doc-1"]
        assert isinstance(doc1_prov, ProvenanceCoordinate)
        assert doc1_prov.doc_id == "sec_policy"
        assert doc1_prov.source_type == "pdf"
        assert doc1_prov.page == 1
        assert doc1_prov.bbox is not None
        assert len(doc1_prov.bbox) == 4
        assert doc1_prov.bbox[0] < doc1_prov.bbox[2]
        assert doc1_prov.bbox[1] < doc1_prov.bbox[3]

        # ----------------------------------------------------------------------
        # Test Case B: Relational Tabular Query on CSV
        # ----------------------------------------------------------------------
        tabular_report = pipeline.ask("Which servers in cloud_servers have Active equal to true?")
        assert tabular_report.draft_text is not None
        assert tabular_report.action in ("PASS", "WARN")

        assert len(tabular_report.provenance_map) > 0
        assert "Doc-1" in tabular_report.provenance_map
        tab_prov = tabular_report.provenance_map["Doc-1"]
        assert isinstance(tab_prov, ProvenanceCoordinate)
        assert tab_prov.doc_id == "cloud_servers"
        assert tab_prov.source_type == "tabular_csv"
        assert tab_prov.row_index is not None
        assert tab_prov.row_index >= 1
        assert tab_prov.matched_columns is not None
        assert "Document Name" in tab_prov.matched_columns
