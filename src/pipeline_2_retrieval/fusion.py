r"""
================================================================================
1. PURPOSE & ROLE:
   - Module: src/pipeline_2_retrieval/fusion.py
   - Role: Hybrid rank fusion and intent-adaptive document diversification engine.
   - Purpose: Combines dense semantic and sparse lexical ranking lists into a single,
     robust candidate list using Reciprocal Rank Fusion (RRF), eliminating the need for
     arbitrary score calibration across disparate scoring scales, with dynamic anti-starvation
     quotas for comparative and multi-subject queries to ensure candidate diversity across sources.

2. INPUT (IP):
   - dense_ranks (list[tuple[str, int, float]]): Ranked dense results from `src/pipeline_2_retrieval/search_dense.py`.
   - sparse_ranks (list[tuple[str, int, float]]): Ranked sparse results from `src/pipeline_2_retrieval/search_sparse.py`.
   - k (int): RRF smoothing constant (default 60 from `src/common/config.py`).
   - top_n (int): Number of top fused candidates to return (default 20).
   - child_chunk_map (dict[str, Any], optional): Map of chunk IDs to ChildChunk instances for per-doc quota.
   - max_chunks_per_doc (int, optional): Maximum allowed chunks per document during fusion.
   - query (str, optional): Cleaned query string for intent-adaptive allocation.
   - is_comparative (bool, optional): Explicit override for comparative diversification intent.
   - doc_filter (str or list[str], optional): Explicit document routing filter.
   - user_id, thread_id (str, optional): Tenant scoping filters.

3. PROCESS UNDER THE HOOD:
   - Evaluates standard Reciprocal Rank Fusion:
     `RRF_Score(d) = sum_{s in systems} (1.0 / (k + rank_s(d)))`
   - Maintains an accumulator dictionary and sums inverted rank reciprocals for dense and sparse results.
   - Sorts candidates descending by cumulative RRF score.
   - Dynamic Anti-Starvation & Diversification Quotas:
     * Analyzes query for comparative, contrasting, or multi-subject patterns dynamically.
     * When multiple distinct entities or source documents match, executes an anti-starvation
       pass to ensure the top candidate pool includes top-ranked passages from each distinct
       matched source rather than allowing a single document to monopolize all top-K slots.
     * Enforces per-document quota ceilings (`effective_quota`) to balance representation.
     * Backfills remaining slots from highest-scoring unselected candidates.

4. OUTPUT (OP):
   - list[tuple[str, float]]: List of `(child_id, rrf_score)` candidate tuples.
   - bool: Query intent and high-signal section detection flags (`is_comparative_or_multi_entity_query`, `is_overview_query`, `is_overview_chunk`).
   - Consumed by: `src/pipeline_2_retrieval/reranker.py` and `src/main.py`.

5. LIBRARIES & DEPENDENCIES:
   - collections.defaultdict: Dictionary with default float values for fast score accumulation.
   - re: Regex pattern matching for comparative and multi-subject intent classification.
   - typing (Dict, List, Optional, Tuple, Any, Union): Standard type hints.
   - src.common.config: Central configuration instance.
================================================================================
"""

from collections import defaultdict
import re
from typing import Any, Dict, List, Optional, Tuple, Union

from src.common.config import config

_COMPARATIVE_QUERY_REGEX = re.compile(
    r"\b(?:"
    r"compare|comparing|comparison|difference|differences|versus|vs\.?|both|"
    r"contrast|contrasting|contrasted|across|between|each|all\s+(?:candidates|documents|resumes|specs|papers|files|records|sources|models)|"
    r"trade-offs?|tradeoffs?|distinguish|relative\s+to|differ(?:s|ent|ently)?|"
    r"while|whereas|better\s+than|worse\s+than|as\s+opposed\s+to|"
    r"(?:which|who)\s+(?:candidate|one|model|document|system|applicant)\s+is|"
    r"\b(?:[a-zA-Z0-9_-]+)\s+(?:vs\.?|versus|compared\s+to|contrasted\s+with)\s+(?:[a-zA-Z0-9_-]+)\b"
    r")\b",
    re.IGNORECASE,
)


def is_comparative_query(query: Optional[str]) -> bool:
    """Detect if a user query demonstrates comparative or cross-document intent.

    Args:
        query: Query string to evaluate.

    Returns:
        True if comparative intent is detected, False otherwise.
    """
    if not query:
        return False
    return bool(_COMPARATIVE_QUERY_REGEX.search(query))


def is_comparative_or_multi_entity_query(
    query: Optional[str],
    matched_entities: Optional[List[str]] = None,
) -> bool:
    """Detect if a query demonstrates comparative or multi-subject intent.

    Args:
        query: Query string to evaluate.
        matched_entities: Optional list of identified entities/documents.

    Returns:
        True if comparative regex matches or if multiple discrete entities are matched.
    """
    if matched_entities and len(matched_entities) >= 2:
        return True
    if not query:
        return False
    return bool(_COMPARATIVE_QUERY_REGEX.search(query))


_OVERVIEW_QUERY_REGEX = re.compile(
    r"\b("
    r"core\s+objectives?|primary\s+objectives?|main\s+objectives?|objectives?|"
    r"overview|high[-\s]?level|summary|summarize|summarise|"
    r"methodology|evaluation\s+methodology|architecture|framework|"
    r"purpose|abstract|introduction|conclusion|key\s+contributions?"
    r")\b",
    re.IGNORECASE,
)

_OVERVIEW_CHUNK_REGEX = re.compile(
    r"(?:"
    r"\[Section:\s*[^\]]*(?:abstract|introduction|overview|objective|methodology|method|evaluation|conclusion|architecture|summary)[^\]]*\]"
    r"|(?:^|\n)\s*(?:#{1,4}\s*)?(?:\d+(?:\.\d+)?\.?\s*)?(?:abstract|introduction|overview|core\s+objectives?|methodology|evaluation(?:\s+methodology)?|conclusion)\b"
    r")",
    re.IGNORECASE,
)


def is_overview_query(query: Optional[str]) -> bool:
    """Detect broad conceptual, structural, or multi-document comparison queries."""
    if not query:
        return False
    return bool(_OVERVIEW_QUERY_REGEX.search(query))


def is_overview_chunk(text: Optional[str]) -> bool:
    """Detect high-signal structural sections (Abstract, Introduction, Methodology, etc.)."""
    if not text:
        return False
    return bool(_OVERVIEW_CHUNK_REGEX.search(text))


def apply_rrf(
    dense_ranks: List[Tuple[str, int, float]],
    sparse_ranks: List[Tuple[str, int, float]],
    k: int = 60,
    top_n: int = 20,
    child_chunk_map: Optional[Dict[str, Any]] = None,
    max_chunks_per_doc: Optional[int] = None,
    query: Optional[str] = None,
    is_comparative: Optional[bool] = None,
    doc_filter: Optional[Union[str, List[str]]] = None,
    user_id: Optional[str] = None,
    thread_id: Optional[str] = None,
) -> List[Tuple[str, float]]:
    """Combine dense and sparse ranked lists using Reciprocal Rank Fusion (RRF) with anti-starvation diversification.

    Formula:
        RRF_Score(d) = sum_{s in systems} (1.0 / (k + rank_s(d)))

    Args:
        dense_ranks: List of (child_id, rank, score) from dense search.
        sparse_ranks: List of (child_id, rank, score) from sparse search.
        k: Smoothing parameter mitigating the impact of high-ranking outliers (default 60).
        top_n: Maximum number of fused candidate tuples to return.
        child_chunk_map: Optional mapping of child_id to ChildChunk for document-level diversification.
        max_chunks_per_doc: Optional override for max chunks per document.
        query: Optional user query string for intent-adaptive allocation.
        is_comparative: Optional explicit boolean flag declaring comparative intent.
        doc_filter: Optional document routing filter to evaluate solitary document scope.
        user_id: Optional tenant user_id filter.
        thread_id: Optional tenant thread_id filter.

    Returns:
        List of tuples sorted descending by RRF score: [(child_id, rrf_score), ...].
    """
    rrf_scores: defaultdict[str, float] = defaultdict(float)

    # Accumulate RRF contributions from dense retrieval
    for child_id, rank, _ in dense_ranks:
        rrf_scores[child_id] += 1.0 / (k + rank)

    # Accumulate RRF contributions from sparse retrieval
    for child_id, rank, _ in sparse_ranks:
        rrf_scores[child_id] += 1.0 / (k + rank)

    # Sort descending by cumulative RRF score
    sorted_candidates = sorted(
        rrf_scores.items(),
        key=lambda item: item[1],
        reverse=True,
    )

    # Filter by tenant coordinates if child_chunk_map is provided
    if child_chunk_map and user_id is not None:
        sorted_candidates = [
            item for item in sorted_candidates
            if item[0] not in child_chunk_map
            or getattr(child_chunk_map[item[0]], "user_id", None) is None
            or getattr(child_chunk_map[item[0]], "user_id", None) == user_id
        ]

    # Apply strict document diversification and anti-starvation if child_chunk_map is provided
    if child_chunk_map and getattr(config.retrieval, "enable_document_diversification", True):
        matching_docs = {
            getattr(child_chunk_map[cid], "doc_id", None)
            for cid, _ in sorted_candidates
            if cid in child_chunk_map and hasattr(child_chunk_map[cid], "doc_id")
        }
        matching_docs.discard(None)
        num_docs = len(matching_docs)

        if num_docs > 1:
            # Exception rule: solitary document targeted by scope router -> no quota suppression
            if isinstance(doc_filter, str) and doc_filter.strip():
                return sorted_candidates[:top_n]

            # Determine comparative vs general multi-document intent
            comparative_intent = (
                is_comparative
                if is_comparative is not None
                else (is_comparative_or_multi_entity_query(query) if query is not None else True)
            )

            configured_cap = (
                max_chunks_per_doc
                if max_chunks_per_doc is not None
                else getattr(config.retrieval, "max_chunks_per_doc", 3)
            )

            if comparative_intent:
                dynamic_quota = max(1, top_n // min(num_docs, 4))
                effective_quota = min(configured_cap, dynamic_quota) if configured_cap > 0 else dynamic_quota
            else:
                effective_quota = configured_cap if configured_cap > 0 else max(1, top_n // min(num_docs, 4))

            effective_quota = max(1, effective_quota)

            selected: List[Tuple[str, float]] = []
            doc_counts: Dict[str, int] = defaultdict(int)
            remaining: List[Tuple[str, float]] = []

            # Anti-Starvation Quota Pass:
            # For comparative or multi-subject queries, guarantee each matched document has at least
            # its top-ranked candidate selected first to prevent a single document monopolizing top slots.
            if comparative_intent:
                for doc in matching_docs:
                    for cid, score in sorted_candidates:
                        d_id = getattr(child_chunk_map[cid], "doc_id", None) if cid in child_chunk_map else None
                        if d_id == doc and doc_counts[d_id] == 0:
                            selected.append((cid, score))
                            doc_counts[d_id] += 1
                            break

            selected_cids = {c[0] for c in selected}

            # 1. Main Quota-based diversification pass
            for cid, score in sorted_candidates:
                if cid in selected_cids:
                    continue
                doc_id = getattr(child_chunk_map[cid], "doc_id", None) if cid in child_chunk_map else None
                if doc_id and doc_counts[doc_id] < effective_quota and len(selected) < top_n:
                    selected.append((cid, score))
                    selected_cids.add(cid)
                    doc_counts[doc_id] += 1
                elif not doc_id and len(selected) < top_n:
                    selected.append((cid, score))
                    selected_cids.add(cid)
                else:
                    remaining.append((cid, score))

            # 2. Backfill pass from remaining highest-scoring candidates if under top_n
            if len(selected) < top_n:
                for item in remaining:
                    if len(selected) >= top_n:
                        break
                    selected.append(item)

            return selected

    return sorted_candidates[:top_n]


# Functional alias for unified interface naming
apply_rrf_fusion = apply_rrf
