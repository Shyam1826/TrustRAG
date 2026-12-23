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
   - str: Domain-agnostic expanded query string (`expand_query_terms`).
   - bool: Query intent and high-signal section detection flags (`is_comparative_or_multi_entity_query`, `is_overview_query`, `is_overview_chunk`).
   - Consumed by: `src/pipeline_2_retrieval/reranker.py` and `src/main.py`.

5. LIBRARIES & DEPENDENCIES:
   - collections.defaultdict: Dictionary with default float values for fast score accumulation.
   - difflib, re: Fuzzy matching and regex pattern matching for query expansion & intent checks.
   - typing (Dict, List, Optional, Sequence, Tuple, Any, Union): Standard type hints.
   - src.common.config: Central configuration instance.
================================================================================
"""

from collections import defaultdict
import difflib
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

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


_ORDINAL_MAP = {
    "1st": 1, "first": 1, "1": 1, "i": 1,
    "2nd": 2, "second": 2, "2": 2, "ii": 2,
    "3rd": 3, "third": 3, "3": 3, "iii": 3,
    "4th": 4, "fourth": 4, "4": 4, "iv": 4,
    "5th": 5, "fifth": 5, "5": 5, "v": 5,
    "6th": 6, "sixth": 6, "6": 6, "vi": 6,
    "7th": 7, "seventh": 7, "7": 7, "vii": 7,
    "8th": 8, "eighth": 8, "8": 8, "viii": 8,
}
_INT_TO_ROMAN = {1: "I", 2: "II", 3: "III", 4: "IV", 5: "V", 6: "VI", 7: "VII", 8: "VIII"}
_INT_TO_ORDINAL = {1: "1st", 2: "2nd", 3: "3rd", 4: "4th", 5: "5th", 6: "6th", 7: "7th", 8: "8th"}

_YEAR_SEM_REGEX = re.compile(
    r"\b(?:(?P<y1>1st|2nd|3rd|4th|first|second|third|fourth|[1-4]|I{1,3}|IV)\s+year"
    r"\s+(?P<s1>1st|2nd|first|second|[1-2]|I{1,2})\s+sem(?:ester)?"
    r"|year\s+(?P<y2>[1-4]|I{1,3}|IV)\s+sem(?:ester)?\s+(?P<s2>[1-2]|I{1,2}))\b",
    re.IGNORECASE,
)
_DASH_YEAR_SEM_REGEX = re.compile(r"\b(?P<y>[1-4]|I{1,3}|IV)-(?P<s>[1-2]|I{1,2})\b")
_SINGLE_SEM_REGEX = re.compile(
    r"\b(?:sem(?:ester)?\s*(?P<sn>[1-8]|VIII|VII|VI|V|IV|III|II|I)"
    r"|(?P<sr>VIII|VII|VI|V|IV|III|II|I|1st|2nd|3rd|[4-8]th)\s+sem(?:ester)?)\b",
    re.IGNORECASE,
)
_ACADEMIC_CONTEXT_REGEX = re.compile(
    r"\b(?:sem(?:ester)?|year|gpa|sgpa|cgpa|grade|marks|credit|subject|course|transcript|result|backlog)\b",
    re.IGNORECASE,
)


def expand_query_terms(
    query: str,
    indexed_doc_ids: Optional[Sequence[str]] = None,
    extra_vocab: Optional[Sequence[str]] = None,
) -> str:
    """Expand academic/ordinal shorthand and fuzzy-match document typos against vault vocabulary.

    Domain-agnostic expansion appended after the original query text so semantic and lexical
    retrievers boost recall without altering explicit entities.
    """
    if not query or not query.strip():
        return query or ""

    additions: List[str] = []
    seen_lower: Set[str] = set(re.findall(r"[a-z0-9_-]+", query.lower()))

    def _add(term: str) -> None:
        t = term.strip()
        if t and t.lower() not in seen_lower:
            additions.append(t)
            seen_lower.add(t.lower())

    # 1. Academic / ordinal year & semester shorthand equivalence
    for m in _YEAR_SEM_REGEX.finditer(query):
        raw_y = (m.group("y1") or m.group("y2") or "").lower()
        raw_s = (m.group("s1") or m.group("s2") or "").lower()
        y = _ORDINAL_MAP.get(raw_y)
        s = _ORDINAL_MAP.get(raw_s)
        if y and s and 1 <= y <= 4 and 1 <= s <= 2:
            sem_num = (y - 1) * 2 + s
            _add(f"{y}-{s}")
            _add(f"{_INT_TO_ROMAN[y]}-{_INT_TO_ROMAN[s]}")
            _add(f"Sem {sem_num}")
            _add(f"Semester {sem_num}")
            _add(f"{_INT_TO_ROMAN[sem_num]} semester")

    if _ACADEMIC_CONTEXT_REGEX.search(query):
        for m in _DASH_YEAR_SEM_REGEX.finditer(query):
            y = _ORDINAL_MAP.get(m.group("y").lower())
            s = _ORDINAL_MAP.get(m.group("s").lower())
            if y and s and 1 <= y <= 4 and 1 <= s <= 2:
                sem_num = (y - 1) * 2 + s
                _add(f"{_INT_TO_ORDINAL[y]} year {_INT_TO_ORDINAL[s]} semester")
                _add(f"{y}-{s}")
                _add(f"{_INT_TO_ROMAN[y]}-{_INT_TO_ROMAN[s]}")
                _add(f"Sem {sem_num}")
                _add(f"{_INT_TO_ROMAN[sem_num]} semester")

    for m in _SINGLE_SEM_REGEX.finditer(query):
        raw_sem = (m.group("sn") or m.group("sr") or "").lower()
        sem_num = _ORDINAL_MAP.get(raw_sem)
        if sem_num and 1 <= sem_num <= 8:
            y = (sem_num - 1) // 2 + 1
            s = 2 if sem_num % 2 == 0 else 1
            _add(f"Sem {sem_num}")
            _add(f"Semester {sem_num}")
            _add(f"{_INT_TO_ROMAN[sem_num]} semester")
            _add(f"{y}-{s}")
            _add(f"{_INT_TO_ROMAN[y]}-{_INT_TO_ROMAN[s]}")
            _add(f"{_INT_TO_ORDINAL[y]} year {_INT_TO_ORDINAL[s]} semester")

    # 2. Fuzzy typo correction against indexed doc_ids and optional corpus vocabulary
    vocab: Set[str] = set()
    if indexed_doc_ids:
        for doc_id in indexed_doc_ids:
            for tok in re.findall(r"[a-zA-Z]{4,}", str(doc_id).lower()):
                vocab.add(tok)
    if extra_vocab:
        for tok in extra_vocab:
            clean_tok = str(tok).strip().lower()
            if len(clean_tok) >= 4 and clean_tok.isalpha():
                vocab.add(clean_tok)

    if vocab:
        vocab_list = sorted(vocab)
        alpha_tokens = re.findall(r"[a-zA-Z]{3,}", query.lower())
        for idx in range(len(alpha_tokens) - 1):
            joined = f"{alpha_tokens[idx]}{alpha_tokens[idx + 1]}"
            if len(joined) >= 6 and joined in vocab:
                _add(joined)
        for q_tok in re.findall(r"[a-zA-Z]{4,}", query.lower()):
            if q_tok in vocab:
                continue
            matches = difflib.get_close_matches(q_tok, vocab_list, n=1, cutoff=0.80)
            if matches:
                _add(matches[0])

    if not additions:
        return query
    return f"{query.strip()} {' '.join(additions)}"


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
            # When building a wide pre-rerank candidate pool (top_n >= 25) without an explicit
            # caller quota override, keep a generous per-document allowance so CrossEncoderReranker
            # can score deep sections of large PDFs/RTFs before final diversification.
            if max_chunks_per_doc is None and top_n >= 25:
                configured_cap = max(configured_cap * 3, 20)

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
