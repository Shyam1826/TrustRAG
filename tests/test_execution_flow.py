r"""
================================================================================
Test Suite: tests/test_execution_flow.py
Role: Validation of Pipeline Execution Tracer, Spacing Boundary Restoration,
      Deduplication, NLI Scaffolding Stripping, and Dynamic Query Generalization.
================================================================================
"""

import os
from pathlib import Path
import random
import re
import tempfile
from typing import List
import fitz
import pytest

from src.common.tracer import PipelineTracer, global_tracer
from src.main import TrustRAGPipeline
from src.pipeline_1_ingestion.parser import extract_pdf_pages, restore_text_spacing_boundaries
from src.pipeline_3_generation.generator import deduplicate_sentences
from src.pipeline_4_verification.adjudicator import AuditAdjudicator


@pytest.fixture
def sample_multiparagraph_pdf() -> str:
    """Create a temporary PDF with multi-paragraph content, formulas, compound names, and attributes."""
    doc = fitz.open()
    page1 = doc.new_page()

    p1 = (
        "Under Section 1: DeepResidualArchitecture Specifications.\n"
        "The NeuralOptimizer architecture operates with learningRate=0.001, batchSize=64, "
        "and weightDecay=0.0001 under gradient clipping norm <= 1.0.\n"
        "The objective loss formulation satisfies Loss=alpha*cross_entropy+beta*l2_norm "
        "where alpha=0.85 and beta=0.15.\n"
    )
    p2 = (
        "Under Section 2: HardwareAccelerator Performance.\n"
        "The TensorProcessingUnit achieves peakThroughput=450TFLOPS with thermalDesignPower=280W.\n"
        "Under maximum load conditions, the memoryBandwidth=900GB/s and clockSpeed=1.85GHz.\n"
    )
    page1.insert_text((50, 72), f"{p1}\n{p2}", fontsize=11)

    page2 = doc.new_page()
    p3 = (
        "Under Section 3: ConvergenceVerification.\n"
        "The ModelArchitecture converges in epochCount=50 with top1Accuracy=94.8% and validationLoss=0.142.\n"
        "Standard inference latency satisfies latencyPerQuery <= 12ms under production concurrency.\n"
    )
    page2.insert_text((50, 72), p3, fontsize=11)

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp_path = tmp.name

    doc.save(tmp_path)
    doc.close()
    try:
        yield tmp_path
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def test_text_spacing_normalization_boundaries():
    """Verify that restore_text_spacing_boundaries preserves spacing across camelCase and mathematical operators."""
    # Test camelCase boundary insertion
    camel_sample = "The DeepResidualLearning framework optimizes NeuralNetworkArchitecture."
    normalized_camel = restore_text_spacing_boundaries(camel_sample)
    assert "Deep Residual Learning" in normalized_camel
    assert "Neural Network Architecture" in normalized_camel

    # Test operator spacing restoration without corrupting standard values
    formula_sample = "The formula states Loss=alpha*loss_fn+beta*reg_fn with value=42."
    normalized_formula = restore_text_spacing_boundaries(formula_sample)
    assert "=" in normalized_formula
    assert "*" in normalized_formula
    assert "Loss = alpha" in normalized_formula or "Loss =alpha" in normalized_formula or " = " in normalized_formula

    # Test protection of markdown links and citations
    bracket_sample = "According to [Doc-1] and [Section 3], the value is 10."
    normalized_bracket = restore_text_spacing_boundaries(bracket_sample)
    assert "[Doc-1]" in normalized_bracket
    assert "[Section 3]" in normalized_bracket


def test_sentence_deduplication():
    """Verify that deduplicate_sentences removes identical and near-duplicate sentences (>0.9 lexical overlap)."""
    text_with_dups = (
        "The NeuralOptimizer architecture operates with learning rate 0.001 [Doc-1].\n"
        "The NeuralOptimizer architecture operates with learning rate 0.001 [Doc-1].\n"
        "The NeuralOptimizer architecture operates with learning rate 0.001 [Doc-2].\n"
        "Peak throughput is 450 TFLOPS with power 280W [Doc-1].\n"
        "The model achieves top-1 accuracy of 94.8% [Doc-2]."
    )
    deduped = deduplicate_sentences(text_with_dups, overlap_threshold=0.9)
    lines = [line.strip() for line in deduped.split("\n") if line.strip()]

    # First sentence should appear only once
    matching_first = [l for l in lines if "learning rate 0.001" in l]
    assert len(matching_first) == 1
    # Other distinct sentences should be preserved
    assert any("450 TFLOPS" in l for l in lines)
    assert any("94.8%" in l for l in lines)
    assert len(lines) == 3


def test_nli_scaffolding_stripping():
    """Verify that _clean_hypothesis_for_nli removes structural boilerplate scaffolding."""
    adjudicator = AuditAdjudicator()

    # Case 1: Under Section X, the document specifies
    claim_1 = "Under Section 1, the document specifies: The learning rate is 0.001."
    clean_1 = adjudicator._clean_hypothesis_for_nli(claim_1)
    assert "Under Section 1" not in clean_1
    assert "document specifies" not in clean_1
    assert "The learning rate is 0.001." in clean_1 or "learning rate is 0.001" in clean_1

    # Case 2: According to [Doc-X]
    claim_2 = "According to [Doc-1], the peak throughput is 450 TFLOPS."
    clean_2 = adjudicator._clean_hypothesis_for_nli(claim_2)
    assert "According to" not in clean_2
    assert "[Doc-1]" not in clean_2
    assert "450 TFLOPS" in clean_2

    # Case 3: Compound nested framing
    claim_3 = "Under Hardware Specs, the documented item is: thermalDesignPower is 280W."
    clean_3 = adjudicator._clean_hypothesis_for_nli(claim_3)
    assert "Under Hardware Specs" not in clean_3
    assert "documented item is" not in clean_3
    assert "280W" in clean_3


def test_pipeline_execution_tracer_and_dynamic_queries(sample_multiparagraph_pdf: str):
    """Ingest multi-paragraph document and test 3 randomized dynamically generated probe queries,
    verifying ordered pipeline execution trace and claim deduplication."""
    # 1. Initialize Pipeline
    pipeline = TrustRAGPipeline(generator_type="mock", qdrant_location=":memory:")

    # Ingest sample multi-paragraph document
    chunks = pipeline.ingest_document(sample_multiparagraph_pdf, doc_id="architecture_specs")
    assert len(chunks) > 0

    # 2. Extract dynamic tokens from the ingested text
    all_text = " ".join(c.text for c in chunks)
    # Extract substantive tokens (identifiers, numbers, formula components)
    candidate_tokens = list(set(re.findall(r"\b[a-zA-Z]{5,}\b", all_text)))
    assert len(candidate_tokens) >= 5

    # 3. Dynamically and programmatically generate 3 randomized probe questions
    rng = random.Random(42)  # Deterministic seed for reproducible dynamic synthesis
    probe_queries: List[str] = []

    templates = [
        "What are the specifications of {0} and {1}?",
        "Can you describe {0} and detail {1}?",
        "What values are recorded for {0} and {1} in the system?",
        "Explain the configuration of {0} including {1}?",
    ]

    for _ in range(3):
        picked_tokens = rng.sample(candidate_tokens, 2)
        template = rng.choice(templates)
        query = template.format(picked_tokens[0], picked_tokens[1])
        probe_queries.append(query)

    assert len(probe_queries) == 3
    # Verify queries are dynamic and non-identical
    assert len(set(probe_queries)) >= 2

    # 4. Execute queries through pipeline and verify tracer & output properties
    for q_idx, query in enumerate(probe_queries, start=1):
        report = pipeline.ask(query)

        # Verify PipelineTracer captured the trace events
        trace = pipeline.tracer.get_trace()
        assert len(trace) >= 4, f"Trace should record pipeline stages for query {query}"

        # Verify the stages and source file paths recorded
        stage_names = [event["stage_name"] for event in trace]
        source_files = [event["source_file"] for event in trace]

        # Must record Query Analysis, Dense/Sparse Search, Rank Fusion, Reranking
        assert "Query Analysis" in stage_names
        assert "Dense/Sparse Search" in stage_names
        assert "Rank Fusion" in stage_names
        assert "Reranking" in stage_names

        # When contexts are retrieved, Context Compaction, Answer Generation, and NLI Verification must be present
        if getattr(pipeline, "last_retrieved_contexts", None):
            assert "Context Compaction" in stage_names
            assert "Answer Generation" in stage_names
            assert "NLI Verification" in stage_names

            # Verify source files match architecture
            assert any("rewriter.py" in src for src in source_files)
            assert any("search_dense.py" in src for src in source_files)
            assert any("fusion.py" in src for src in source_files)
            assert any("reranker.py" in src for src in source_files)
            assert any("compaction.py" in src for src in source_files)
            assert any("generator.py" in src for src in source_files)
            assert any("adjudicator.py" in src for src in source_files)

        # Verify trace formatting
        formatted_trace = pipeline.tracer.format_trace()
        assert "[PIPELINE EXECUTION CALL TRACE]" in formatted_trace
        assert "Step 1" in formatted_trace

        # Verify generated draft text does not contain duplicate lines
        draft_lines = [l.strip() for l in report.draft_text.split("\n") if l.strip()]
        if len(draft_lines) > 1:
            # Check pairwise lexical overlap
            for i in range(len(draft_lines)):
                for j in range(i + 1, len(draft_lines)):
                    tokens_i = set(re.findall(r"\b[a-zA-Z0-9_]+\b", draft_lines[i].lower()))
                    tokens_j = set(re.findall(r"\b[a-zA-Z0-9_]+\b", draft_lines[j].lower()))
                    if tokens_i and tokens_j:
                        overlap = len(tokens_i & tokens_j) / len(tokens_i | tokens_j)
                        assert overlap < 0.95, f"Found duplicate sentences in output: '{draft_lines[i]}' and '{draft_lines[j]}'"
