r"""
================================================================================
1. PURPOSE & ROLE:
   - Module: src/pipeline_3_generation/compaction.py
   - Role: Context Compaction interface for TrustRAG.
   - Purpose: Minimizes prompt token payloads and eliminates non-informative boilerplate
     by dynamically compacting narrative text candidates to target sentence spans and
     their immediate bounding contexts. Enforces configurable token budget ceilings
     (1,500 - 2,000 tokens) while strictly preserving coordinate breadcrumbs (`[Doc-k]`).

2. INPUT (IP):
   - query (str): Natural language search query for relevance scoring.
   - contexts (List[RetrievalCandidate]): Candidate retrieval models from Pipeline 2.
   - max_total_chars (int): Hard safety ceiling on aggregate context characters.
   - max_token_budget (int): Hard safety ceiling on aggregate token budget (default 1800).

3. PROCESS UNDER THE HOOD:
   - Initializes `ContextCompactor` with configured stop words.
   - Extracts query-relevant sentence windows (±1 sentence) around matching tokens.
   - Preserves invariant breadcrumbs (`[Doc-k]`, `[Section: ...]`) at the head of every chunk.
   - Bounds total context payload within token budget (1,500 - 2,000 tokens) to prevent
     upstream LLM provider TPM rate limiting.

4. OUTPUT (OP):
   - List[RetrievalCandidate]: Compacted retrieval candidates ready for prompt formatting.
   - Consumed by: `src/main.py`, `src/pipeline_3_generation/prompt.py`.

5. LIBRARIES & DEPENDENCIES:
   - typing (List, Optional).
   - src.common.schemas (RetrievalCandidate).
   - src.pipeline_3_generation.compactor (ContextCompactor, DEFAULT_MAX_COMPACT_CHARS, DEFAULT_MAX_TOKEN_BUDGET).
================================================================================
"""

from typing import List, Optional
from src.common.schemas import RetrievalCandidate
from src.pipeline_3_generation.compactor import (
    ContextCompactor,
    DEFAULT_MAX_COMPACT_CHARS,
    DEFAULT_MAX_TOKEN_BUDGET,
)


def compact(
    query: str,
    contexts: List[RetrievalCandidate],
    max_total_chars: int = DEFAULT_MAX_COMPACT_CHARS,
    max_token_budget: int = DEFAULT_MAX_TOKEN_BUDGET,
) -> List[RetrievalCandidate]:
    """Compact retrieval candidates to target sentence spans fitting within token and character budgets.

    Args:
        query: User search query for relevance scoring.
        contexts: List of candidate retrieval models.
        max_total_chars: Maximum character budget.
        max_token_budget: Maximum token ceiling (default 1800).

    Returns:
        List of compacted RetrievalCandidate objects with preserved coordinate breadcrumbs.
    """
    compactor = ContextCompactor()
    return compactor.compact_contexts(
        query=query,
        contexts=contexts,
        max_total_chars=max_total_chars,
        max_token_budget=max_token_budget,
    )
