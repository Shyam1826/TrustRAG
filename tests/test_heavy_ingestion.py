"""Tests for heavy document ingestion, streaming PDF extraction, OCR fallback, and wide DuckDB tables."""

import os
from pathlib import Path
import tempfile
import fitz
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import pytest

from src.pipeline_1_ingestion.chunker import create_hierarchical_chunks
from src.pipeline_1_ingestion.discover import discover_raw_documents
from src.pipeline_1_ingestion.parser import extract_image_document, extract_pdf_pages
from src.pipeline_1_ingestion.reader import read_document
from src.pipeline_1_ingestion.tabular_store import TabularStore


@pytest.fixture
def temp_dir():
    with tempfile.TemporaryDirectory() as td:
        yield Path(td)


def test_large_pdf_streaming_and_hierarchy(temp_dir):
    """Test memory-safe extraction and hierarchical breadcrumb preservation on 50+ page PDFs."""
    pdf_path = temp_dir / "large_dissertation.pdf"
    doc = fitz.open()

    toc = []
    # Build 55-page PDF with 5 chapters and nested sections
    for p in range(1, 56):
        page = doc.new_page(width=595, height=842)
        chap_num = ((p - 1) // 10) + 1
        sec_num = ((p - 1) % 10) + 1

        if (p - 1) % 10 == 0:
            toc.append([1, f"Chapter {chap_num}: Foundations of Multimodal Systems", p])
        toc.append([2, f"Section {chap_num}.{sec_num}: Ingestion Protocol Details", p])

        page_content = (
            f"Chapter {chap_num}: Foundations of Multimodal Systems\n\n"
            f"Section {chap_num}.{sec_num}: Ingestion Protocol Details\n\n"
            f"Page content for page {p}. TrustRAG guarantees stream-based page parsing "
            f"and zero memory leakage across high-volume corpora.\n"
        )
        page.insert_text((50, 72), page_content, fontsize=12)

    doc.set_toc(toc)
    doc.save(str(pdf_path))
    doc.close()

    # 1. Test Fitz memory-safe streaming extraction
    pages = extract_pdf_pages(str(pdf_path), engine="fitz", doc_id="large_dissertation")
    assert len(pages) == 55

    # Verify page numbers are 1-indexed and exact
    page_numbers = [p["page_number"] for p in pages]
    assert page_numbers == list(range(1, 56))

    # Verify TOC breadcrumb extraction
    sample_page_1 = pages[0]
    assert "Chapter 1: Foundations of Multimodal Systems" in sample_page_1["breadcrumb"]
    assert "Section 1.1: Ingestion Protocol Details" in sample_page_1["breadcrumb"]

    sample_page_25 = pages[24]
    assert "Chapter 3: Foundations of Multimodal Systems" in sample_page_25["breadcrumb"]
    assert "Section 3.5: Ingestion Protocol Details" in sample_page_25["breadcrumb"]

    # 2. Test chunking density and breadcrumb propagation into child chunks
    parents, children = create_hierarchical_chunks(pages, doc_id="large_dissertation")
    assert len(parents) >= 55
    assert len(children) >= 55

    # Verify exact page provenance propagates to child chunks
    child_pages = {c.page_number for c in children}
    assert 1 in child_pages
    assert 55 in child_pages

    for c in children[:10]:
        assert c.provenance is not None
        assert c.provenance.page is not None
        assert 1 <= c.provenance.page <= 55
        # Child text inlines the hierarchical breadcrumb
        assert c.text.startswith("[")
        assert "Foundations of Multimodal Systems" in c.text


def test_image_extraction_with_ocr_fallback(temp_dir):
    """Test multimodal image parsing (.png, .jpg) with OCR heuristics and metadata extraction."""
    img_path = temp_dir / "system_architecture.png"

    # Create synthetic test image
    img = Image.new("RGB", (640, 480), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((30, 30), "TrustRAG Neural Architecture", fill=(0, 0, 0))
    draw.text((30, 80), "Multimodal Parsing Engine v2.0", fill=(50, 50, 50))
    img.save(str(img_path))

    # Test direct extract_image_document
    parsed = extract_image_document(img_path, doc_id="system_architecture")
    assert len(parsed) == 1
    page = parsed[0]

    assert page["page_number"] == 1
    assert page["metadata"]["width"] == 640
    assert page["metadata"]["height"] == 480
    assert page["metadata"]["format"].upper() == "PNG"
    assert "system_architecture" in page["raw_text"]

    # Test reading via reader.read_document
    doc_pages = read_document(img_path, doc_id="system_architecture")
    assert len(doc_pages) == 1
    assert doc_pages[0]["page_number"] == 1

    # Test chunking on image document
    parents, children = create_hierarchical_chunks(doc_pages, doc_id="system_architecture")
    assert len(parents) >= 1
    assert len(children) >= 1
    assert children[0].provenance.source_type == "image"
    assert children[0].page_number == 1


def test_wide_csv_ingestion_and_duckdb_reflection(temp_dir):
    """Test wide CSV (100+ columns) header normalization and reflection without truncation."""
    csv_path = temp_dir / "complex_financial_metrics.csv"

    # Create 105 columns with spaces, special characters, and duplicates
    columns = [
        "  Transaction ID #  ",
        "Gross Margin %",
        "Cost (USD)",
        "Sales Rate/Yr",
        "Unnamed: 4",
        "Duplicate Col",
        "Duplicate Col",
    ] + [f"Metric Param #{i} (%)" for i in range(8, 106)]

    assert len(columns) == 105

    rows = [[f"val_{r}_{c}" for c in range(105)] for r in range(10)]
    df = pd.DataFrame(rows, columns=columns)
    df.to_csv(str(csv_path), index=False)

    store = TabularStore()
    registered_tables = store.register_table_from_file(csv_path, doc_id="complex_financial_metrics")

    assert len(registered_tables) == 1
    table_name = registered_tables[0]

    # Reflect schema
    reflected_cols = store.get_table_schemas()[table_name]
    assert len(reflected_cols) == 105  # Verify ZERO column truncation up to 105 columns!

    # Check normalization: no leading/trailing spaces, special characters replaced with underscores
    for col in reflected_cols:
        assert " " not in col
        assert "%" not in col
        assert "#" not in col
        assert "(" not in col
        assert ")" not in col
        assert "/" not in col

    # Verify DuckDB execution on wide table
    res = store.execute_query(f"SELECT * FROM {table_name} LIMIT 3")
    assert len(res) == 3
    assert len(res[0].keys()) == 105

    store.close()


def test_multimodal_file_discovery(temp_dir):
    """Test that discover_raw_documents discovers images, large PDFs, and tabular files."""
    (temp_dir / "report.pdf").write_bytes(b"%PDF-1.4 test")
    (temp_dir / "diagram.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (temp_dir / "photo.jpg").write_bytes(b"\xff\xd8\xff")
    (temp_dir / "data.csv").write_text("a,b\n1,2")

    discovered = discover_raw_documents(raw_dir=temp_dir)
    discovered_ids = {d[1] for d in discovered}

    assert "report" in discovered_ids
    assert "diagram" in discovered_ids
    assert "photo" in discovered_ids
    assert "data" in discovered_ids


def test_multisheet_excel_normalization(temp_dir):
    """Test that multi-sheet Excel workbooks have column headers normalized and registered in DuckDB."""
    excel_path = temp_dir / "multisheet_report.xlsx"

    with pd.ExcelWriter(str(excel_path), engine="openpyxl") as writer:
        df1 = pd.DataFrame({
            "  Region / Market  ": ["EMEA", "APAC"],
            "Q1 Sales ($M)": [12.5, 18.2],
        })
        df1.to_excel(writer, sheet_name="Sales Summary", index=False)

        df2 = pd.DataFrame({
            "Team Member": ["Alice", "Bob"],
            "Target Rate %": [95.0, 98.5],
        })
        df2.to_excel(writer, sheet_name="Team Targets", index=False)

    store = TabularStore()
    tables = store.register_table_from_file(excel_path, doc_id="multisheet_report")
    assert len(tables) >= 2

    for t in tables:
        cols = store.get_table_schemas()[t]
        for col in cols:
            assert " " not in col
            assert "/" not in col
            assert "%" not in col
            assert "$" not in col

    store.close()
