r"""
================================================================================
1. PURPOSE & ROLE:
   - Module: tests/test_engine_hardening.py
   - Role: Comprehensive test suite for the TrustRAG engine hardening directives.
   - Purpose: Verifies dynamic tabular ingestion sanity gates, quantitative intent routing,
     query-aware adaptive context compaction, comparative candidate diversification,
     robust rightmost citation resolution, and pure-Python image OCR fallback.

2. INPUT (IP):
   - Programmatically generated synthetic DataFrames, randomized queries, multi-source chunk pools,
     synthetic candidate passages, and mock OCR extractors.

3. PROCESS UNDER THE HOOD:
   - Test 1: Dynamic Tabular Ingestion Gate & Intent Classification:
     * Verifies clean multi-column, multi-row DataFrames are registered into DuckDB.
     * Verifies degenerate single-column tables, single-row tables, and fused underscore text runs are rejected.
     * Verifies `is_tabular_query` routes quantitative aggregations to DuckDB while rejecting general descriptive questions.
   - Test 2: Dynamic Candidate Diversification for Comparative Queries:
     * Verifies anti-starvation quotas ensure candidates from each distinct matched source document
       are preserved in the top candidate pool during RRF fusion without a single document monopolizing slots.
   - Test 3: Robust Rightmost Citation Target Resolution:
     * Verifies that when an atomic claim contains multiple citation tokens or prefix scaffolding,
       the adjudicator binds the proposition to the terminal (rightmost) citation chunk.
   - Test 4: Query-Aware Adaptive Context Compaction:
     * Verifies sentence-window extraction bounds total token payloads within the configured token budget
       while preserving exact coordinate breadcrumbs (`[Doc-k]`).
   - Test 5: Generalized Image & Diagram OCR Fallback:
     * Verifies that pure-Python OCR fallback extracts diagram text when binary OCR is absent or mocked.
   - Test 6: Adjudicator Citation Tracking, Premise Routing & Wrapper Stripping:
     * Verifies that an atomic claim with [Doc-3] evaluates against context 3, its premise is strictly contexts[2],
       and the hypothesis sent to NLI has zero prompt wrappers or section prefixes.
   - Test 7: Markdown Table Preservation in Context Compaction:
     * Verifies that a synthetic context containing a Markdown table retains its headers, delimiters,
       and queried data rows as an intact atomic unit through `compact_contexts()`.

4. OUTPUT (OP):
   - Pytest execution results and assertion validations.

5. LIBRARIES & DEPENDENCIES:
   - pytest, pandas, uuid, random, re, pathlib.
   - PIL (Image).
   - src.common.schemas (AtomicClaim, RetrievalCandidate, ChildChunk).
   - src.pipeline_1_ingestion.tabular_store (TabularStore).
   - src.pipeline_1_ingestion.parser (extract_image_document, set_pure_python_ocr_engine).
   - src.pipeline_2_retrieval.tabular_engine (TabularQueryEngine).
   - src.pipeline_2_retrieval.fusion (apply_rrf, is_comparative_or_multi_entity_query).
   - src.pipeline_3_generation.compaction (compact).
   - src.pipeline_3_generation.compactor (ContextCompactor).
   - src.pipeline_4_verification.adjudicator (AuditAdjudicator).
================================================================================
"""

from pathlib import Path
import random
import uuid
import pandas as pd
import pytest
from PIL import Image

from src.common.schemas import AtomicClaim, ChildChunk, RetrievalCandidate
from src.pipeline_1_ingestion.parser import extract_image_document, set_pure_python_ocr_engine
from src.pipeline_1_ingestion.tabular_store import TabularStore
from src.pipeline_2_retrieval.fusion import apply_rrf, is_comparative_or_multi_entity_query
from src.pipeline_2_retrieval.tabular_engine import TabularQueryEngine
from src.pipeline_3_generation.compaction import compact
from src.pipeline_3_generation.compactor import ContextCompactor
from src.pipeline_4_verification.adjudicator import AuditAdjudicator


class FastMockNLIVerifier:
    """Fast deterministic mock NLI verifier for test assertion validation."""

    def predict_batch(self, claims, premises, batch_size=32):
        results = []
        for c, p in zip(claims, premises):
            c_lower = c.lower()
            p_lower = p.lower()
            overlap = set(c_lower.split()) & set(p_lower.split())
            if len(overlap) >= 2:
                results.append({"probabilities": {"entailment": 0.95, "neutral": 0.04, "contradiction": 0.01}})
            else:
                results.append({"probabilities": {"entailment": 0.10, "neutral": 0.85, "contradiction": 0.05}})
        return results


def test_tabular_ingestion_sanity_and_intent_routing():
    """Verify degenerate tables are rejected from DuckDB and SQL execution is strictly reserved for quantitative queries."""
    store = TabularStore(db_path=":memory:")

    # 1. Valid multi-column relational table
    clean_data = {
        "Metric_Name": [f"metric_{i}" for i in range(5)],
        "Value": [random.randint(10, 100) for _ in range(5)],
        "Status": ["active", "pending", "active", "completed", "active"],
    }
    clean_df = pd.DataFrame(clean_data)
    assert TabularStore.is_valid_relational_dataframe(clean_df) is True
    reg_name = store.register_table_from_dataframe(clean_df, table_name="test_metrics", doc_id="doc_metrics")
    assert reg_name != ""
    assert "test_metrics" in store.get_table_names()

    # 2. Degenerate single-column table (should be rejected)
    single_col_df = pd.DataFrame({"Notes": ["text run 1", "text run 2", "text run 3"]})
    assert TabularStore.is_valid_relational_dataframe(single_col_df) is False
    rejected_name = store.register_table_from_dataframe(single_col_df, table_name="test_single", doc_id="doc_single")
    assert rejected_name == ""
    assert "test_single" not in store.get_table_names()

    # 3. Degenerate single-row table (should be rejected)
    single_row_df = pd.DataFrame({"Col_A": [1], "Col_B": [2]})
    assert TabularStore.is_valid_relational_dataframe(single_row_df) is False
    assert store.register_table_from_dataframe(single_row_df, table_name="test_single_row", doc_id="doc_sr") == ""

    # 4. Fused underscore narrative run without proper delimiters (should be rejected)
    fused_df = pd.DataFrame({
        "train_N_d_d_h_d_d_P_model_ff_k_v_drop_ls_steps": ["val1", "val2", "val3"],
        "Col_B": ["b1", "b2", "b3"],
    })
    assert TabularStore.is_valid_relational_dataframe(fused_df) is False
    assert store.register_table_from_dataframe(fused_df, table_name="test_fused", doc_id="doc_fused") == ""

    # 5. Intent routing check with TabularQueryEngine
    engine = TabularQueryEngine(tabular_store=store)

    # Quantitative aggregation queries targeting the registered table -> True
    quant_queries = [
        "What is the total count of metrics in test_metrics?",
        "How many rows where Status is active?",
        "What is the average Value in test_metrics?",
        "filter test_metrics by Status = active",
    ]
    for q in quant_queries:
        assert engine.is_tabular_query(q) is True, f"Expected quantitative query to route to SQL: {q}"

    # General descriptive or architectural questions targeting the same subject -> False
    descriptive_queries = [
        "Explain the architecture of the metrics collection pipeline",
        "Describe how metric values are computed across services",
        "Overview of test_metrics system design",
        "What is the general concept behind metric thresholds?",
    ]
    for q in descriptive_queries:
        assert engine.is_tabular_query(q) is False, f"Expected descriptive query NOT to route to SQL: {q}"


def test_candidate_diversification_comparative_anti_starvation():
    """Verify candidate diversification preserves passages from multiple distinct sources on multi-subject queries."""
    doc_a = "doc_alpha"
    doc_b = "doc_beta"
    doc_c = "doc_gamma"

    child_map = {}
    dense_ranks = []
    sparse_ranks = []

    # Doc A has many high-scoring chunks (would monopolize top-k without anti-starvation)
    for i in range(12):
        cid = f"cid_a_{i}"
        child_map[cid] = ChildChunk(
            chunk_id=cid,
            parent_id=f"parent_a_{i}",
            doc_id=doc_a,
            text=f"Alpha candidate content number {i}",
            chunk_index=i,
            page_number=1,
            user_id="default_user",
        )
        dense_ranks.append((cid, i + 1, 0.95 - (i * 0.01)))

    # Doc B has only 2 chunks, ranked lower
    for j in range(2):
        cid = f"cid_b_{j}"
        child_map[cid] = ChildChunk(
            chunk_id=cid,
            parent_id=f"parent_b_{j}",
            doc_id=doc_b,
            text=f"Beta candidate comparison specification {j}",
            chunk_index=j,
            page_number=1,
            user_id="default_user",
        )
        dense_ranks.append((cid, 15 + j, 0.70 - (j * 0.01)))

    # Doc C has 2 chunks, ranked lower
    for k in range(2):
        cid = f"cid_c_{k}"
        child_map[cid] = ChildChunk(
            chunk_id=cid,
            parent_id=f"parent_c_{k}",
            doc_id=doc_c,
            text=f"Gamma candidate specification {k}",
            chunk_index=k,
            page_number=1,
            user_id="default_user",
        )
        dense_ranks.append((cid, 20 + k, 0.60 - (k * 0.01)))

    # Query contrasting Doc A and Doc B
    comp_query = f"Compare the specifications between {doc_a} and {doc_b}"
    assert is_comparative_or_multi_entity_query(comp_query, matched_entities=[doc_a, doc_b]) is True

    # Execute RRF fusion with top_n = 5
    fused = apply_rrf(
        dense_ranks=dense_ranks,
        sparse_ranks=sparse_ranks,
        top_n=5,
        child_chunk_map=child_map,
        query=comp_query,
        is_comparative=True,
    )

    fused_cids = [item[0] for item in fused]
    fused_docs = {child_map[cid].doc_id for cid in fused_cids}

    # Verify anti-starvation: both Doc A and Doc B MUST be present in top candidate pool!
    assert doc_a in fused_docs, "Doc A must be represented in fused candidates"
    assert doc_b in fused_docs, "Doc B must NOT be starved out by Doc A's monopolization"
    assert len(fused_cids) <= 5


def test_robust_rightmost_citation_target_resolution():
    """Verify rightmost citation parsing resolves the intended chunk index when multiple tags or prefix scaffolding exist."""
    adjudicator = AuditAdjudicator()
    verifier = FastMockNLIVerifier()

    rand_tag_1 = f"token_one_{uuid.uuid4().hex[:8]}"
    rand_tag_2 = f"token_two_{uuid.uuid4().hex[:8]}"
    rand_tag_3 = f"token_three_{uuid.uuid4().hex[:8]}"

    ctx_1 = RetrievalCandidate(
        parent_id="p1",
        doc_id="doc_alpha",
        page_number=1,
        text=f"[Document: doc_alpha]\nSubsystem architecture overview and introductory framing {rand_tag_1}.",
        score=0.99,
        match_type="dense",
    )
    ctx_2 = RetrievalCandidate(
        parent_id="p2",
        doc_id="doc_beta",
        page_number=2,
        text=f"[Document: doc_beta]\nMiddle intermediate layer buffer specifications {rand_tag_2}.",
        score=0.90,
        match_type="dense",
    )
    ctx_3 = RetrievalCandidate(
        parent_id="p3",
        doc_id="doc_gamma",
        page_number=3,
        text=f"[Document: doc_gamma]\nThe critical operating clock frequency is configured at 250MHz {rand_tag_3}.",
        score=0.85,
        match_type="dense",
    )

    # Claim has prefix citation scaffolding [Doc-1] from prompt/intro, but the terminal assertion targets [Doc-3]
    claim_with_prefix = AtomicClaim(
        claim_id="claim_terminal_test",
        claim_text=f"According to [Doc-1], the critical operating clock frequency is configured at 250MHz {rand_tag_3} [Doc-3]",
    )

    report = adjudicator.adjudicate(
        claims=[claim_with_prefix],
        contexts=[ctx_1, ctx_2, ctx_3],
        nli_verifier=verifier,
    )

    assert len(report.audits) == 1
    audit = report.audits[0]

    # Verify premise alignment: The proposition MUST be bound to Doc-3 (the terminal citation index), NOT Doc-1
    assert "doc_gamma" in audit.cited_premise, f"Expected premise to be resolved from Doc-3 (doc_gamma), but got: {audit.cited_premise}"
    assert "250MHz" in audit.cited_premise
    assert audit.verdict == "ENTAILED"


def test_query_aware_adaptive_context_compaction_budgeting():
    """Verify context compaction bounds token size to configured threshold without dropping coordinate breadcrumbs."""
    compactor = ContextCompactor()

    # Generate a massive synthetic candidate passage (> 3,000 characters)
    query_keyword = "hyperparameter_learning_rate_opt"
    sentences = [
        "In this dissertation section we discuss the history of optimization algorithms.",
        "Traditional gradient descent methods have been employed across numerous domains.",
        "Momentum based optimizers accelerate progress along relevant search trajectories.",
        f"The primary configuration uses {query_keyword} set precisely to 0.00035 with cosine scheduling.",
        "Batch normalization layers stabilize intermediate activation distributions during forward execution.",
        "Weight decay regularization prevents over-fitting to stochastic training artifacts.",
        "Early stopping terminates execution when validation loss plateaus for 10 epochs.",
        "The model architecture contains thirty-two attention heads with head dimension of sixty-four.",
        "Positional encodings provide sequence order coordinates for autoregressive generation.",
        "Evaluation metrics include perplexity, exact match accuracy, and normalized F1 scores.",
    ]
    # Multiply to simulate a heavy document passage
    full_body = " ".join(sentences * 3)
    breadcrumb = "[Doc-1] [Section: Hyperparameter Tuning Page 14]"
    candidate_text = f"{breadcrumb}\n{full_body}"

    cand = RetrievalCandidate(
        parent_id="p_heavy",
        doc_id="heavy_spec",
        page_number=14,
        text=candidate_text,
        score=0.95,
        match_type="dense",
    )

    # 1. Compact individual candidate
    compacted = compactor.compact_candidate(query=f"What is the {query_keyword}?", candidate=cand)

    # Verify query-aware windowing: matching sentence is retained
    assert query_keyword in compacted.text
    # Verify coordinate breadcrumb is preserved intact at the start
    assert compacted.text.startswith(breadcrumb)
    # Verify significant compaction occurred
    assert len(compacted.text) < len(candidate_text)

    # 2. Test aggregated context compaction bounding within token budget
    many_candidates = [
        RetrievalCandidate(
            parent_id=f"p_{i}",
            doc_id=f"doc_{i}",
            page_number=i,
            text=f"[Doc-{i+1}] [Section: Tuning {i}]\n{full_body}",
            score=0.9 - (i * 0.05),
            match_type="dense",
        )
        for i in range(8)
    ]

    budget_tokens = 500
    compacted_list = compact(
        query=query_keyword,
        contexts=many_candidates,
        max_token_budget=budget_tokens,
    )

    total_tokens = sum(compactor.estimate_tokens(c.text) for c in compacted_list)
    assert total_tokens <= budget_tokens + 50, f"Total tokens {total_tokens} exceeded budget {budget_tokens}"
    assert len(compacted_list) >= 1
    for c in compacted_list:
        assert "[Doc-" in c.text, f"Candidate lost its [Doc-k] breadcrumb: {c.text[:40]}"


def test_image_and_diagram_pure_python_ocr_fallback(tmp_path: Path):
    """Verify generalized pure-Python OCR fallback extracts diagram text when system OCR is absent."""
    # Create a synthetic diagram image artifact
    img_path = tmp_path / "system_architecture_diagram.png"
    img = Image.new("RGB", (400, 200), color=(255, 255, 255))
    img.save(str(img_path))

    # Inject mock pure-Python OCR callable simulating extracted diagram labels
    diagram_text = "Ingestion Pipeline -> DuckDB SQL Engine -> Verification Adjudicator"

    def mock_pure_python_ocr(image_obj):
        return diagram_text

    set_pure_python_ocr_engine(mock_pure_python_ocr)

    try:
        pages = extract_image_document(file_path=str(img_path), doc_id="arch_diagram")
        assert len(pages) == 1
        page_doc = pages[0]
        assert page_doc["metadata"]["has_ocr"] is True
        assert diagram_text in page_doc["raw_text"]
        assert "[OCR Extracted Text]" in page_doc["raw_text"]
    finally:
        set_pure_python_ocr_engine(None)


def test_adjudicator_citation_premise_routing_and_wrapper_stripping():
    """Verify that a claim with [Doc-3] evaluates against context 3, its premise is strictly contexts[2],

    and the hypothesis sent to NLI has zero prompt wrappers or section prefixes.
    """
    class SpyNLIVerifier:
        def __init__(self):
            self.recorded_claims = []
            self.recorded_premises = []

        def predict_batch(self, claims, premises, batch_size=32):
            self.recorded_claims.extend(claims)
            self.recorded_premises.extend(premises)
            return [
                {"probabilities": {"entailment": 0.95, "neutral": 0.04, "contradiction": 0.01}}
                for _ in claims
            ]

    spy_verifier = SpyNLIVerifier()
    adjudicator = AuditAdjudicator()

    ctx_1 = "Subsystem architecture overview and introductory framing."
    ctx_2 = "Middle intermediate layer buffer specifications."
    ctx_3 = "The specific scalar reward for a flip (C_flip) is +0.5."

    contexts = [ctx_1, ctx_2, ctx_3]

    raw_claim = "Under GRPO Reward Design, the document specifies: The specific scalar reward for a flip (C_flip) is +0.5 [Doc-3]."
    claim = AtomicClaim(
        claim_id="claim_routing_test",
        claim_text=raw_claim,
        cited_doc_id="Doc-3",
        cited_doc_ids=["Doc-3"],
    )

    # 1. Evaluate via adjudicate
    report = adjudicator.adjudicate(
        claims=[claim],
        contexts=contexts,
        nli_verifier=spy_verifier,
    )

    assert len(report.audits) == 1
    audit = report.audits[0]

    # Premise must be strictly contexts[2]
    assert audit.cited_premise == contexts[2], f"Expected premise strictly contexts[2], got {audit.cited_premise}"
    assert len(spy_verifier.recorded_premises) == 1
    assert spy_verifier.recorded_premises[0] == contexts[2]

    # Hypothesis sent to NLI must have zero prompt wrappers or section prefixes
    assert len(spy_verifier.recorded_claims) == 1
    sent_hyp = spy_verifier.recorded_claims[0]
    assert "Under GRPO Reward Design" not in sent_hyp, f"Wrapper not stripped: {sent_hyp}"
    assert "the document specifies:" not in sent_hyp.lower(), f"Prefix not stripped: {sent_hyp}"
    assert "[Doc-3]" not in sent_hyp, f"Citation tag not stripped: {sent_hyp}"
    assert sent_hyp == "The specific scalar reward for a flip (C_flip) is +0.5."

    # Citation lineage preserved
    assert audit.verdict == "ENTAILED"
    assert getattr(audit, "citations", []) == ["Doc-3"]

    # 2. Evaluate via verify_claims
    spy_verifier_2 = SpyNLIVerifier()
    report2 = adjudicator.verify_claims(
        claims=[claim],
        contexts=contexts,
        nli_verifier=spy_verifier_2,
    )
    assert len(report2.audits) == 1
    assert report2.audits[0].cited_premise == contexts[2]
    assert spy_verifier_2.recorded_claims[0] == "The specific scalar reward for a flip (C_flip) is +0.5."
    assert spy_verifier_2.recorded_premises[0] == contexts[2]


def test_markdown_table_preservation_in_context_compaction():
    """Verify that a synthetic context containing a Markdown table retains its headers, delimiters, and rows through compact_contexts()."""
    compactor = ContextCompactor()

    breadcrumb = "[Doc-1] [Section: Benchmark Results Page 6]"
    intro_sentences = [
        "In this section we report quantitative benchmark evaluations across several fine-tuned models.",
        "All trials were executed on identical hardware configurations to ensure equitable comparisons.",
    ]
    table_text = (
        "| Model | Syntax Score | Overall Score |\n"
        "| :--- | :--- | :--- |\n"
        "| Sigma-Hunter-Mistral | 9.29 | 8.17 |\n"
        "| untuned mistral:latest | 3.84 | 4.61 |\n"
        "| GPT-4o-baseline | 9.15 | 8.02 |"
    )
    outro_sentences = [
        "Further qualitative investigations into reasoning trajectories are detailed in subsequent appendices.",
        "Error analysis highlights common failure modes in syntax translation pipelines.",
    ]

    full_text = f"{breadcrumb}\n{' '.join(intro_sentences)}\n\n{table_text}\n\n{' '.join(outro_sentences)}"

    cand = RetrievalCandidate(
        parent_id="p_table_1",
        doc_id="sigma_hunter_eval",
        page_number=6,
        text=full_text,
        score=0.98,
        match_type="dense",
    )

    query = "According to Table IV, what is the syntax score of Sigma-Hunter-Mistral compared to untuned mistral:latest?"

    # Execute compact_contexts
    compacted_list = compactor.compact_contexts(query=query, contexts=[cand])

    assert len(compacted_list) == 1
    compacted_cand = compacted_list[0]

    # Verify breadcrumb prefix preserved
    assert compacted_cand.text.startswith(breadcrumb)

    # Verify table header and delimiter are preserved intact
    assert "| Model | Syntax Score | Overall Score |" in compacted_cand.text
    assert "| :--- | :--- | :--- |" in compacted_cand.text

    # Verify matching rows are preserved intact
    assert "| Sigma-Hunter-Mistral | 9.29 | 8.17 |" in compacted_cand.text
    assert "| untuned mistral:latest | 3.84 | 4.61 |" in compacted_cand.text

    # Verify table structure is atomic (all rows contiguous in table block)
    lines = [line.strip() for line in compacted_cand.text.split("\n") if line.strip().startswith("|")]
    assert len(lines) >= 3, f"Expected table lines intact, got: {lines}"
    assert lines[0] == "| Model | Syntax Score | Overall Score |"

