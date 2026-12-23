r"""
================================================================================
1. PURPOSE & ROLE:
   - Module: src/pipeline_3_generation/compactor.py
   - Role: Query-Aware Adaptive Context Compaction engine for TrustRAG.
   - Purpose: Minimizes prompt token payloads and eliminates non-informative boilerplate
     by dynamically compacting narrative text candidates to target sentence spans and
     their immediate bounding contexts. Enforces a strict, configurable token ceiling
     (1,500 - 2,000 tokens) while preserving exact coordinate breadcrumbs (`[Doc-k]`,
     `[Section: ...]`), preventing upstream LLM rate-limit stalls (TPM throttling).

2. INPUT (IP):
   - query (str): Natural language query used to score salient sentence spans.
   - candidates (list[RetrievalCandidate]): Candidate retrieval models from Pipeline 2.
   - max_total_chars (int): Hard safety ceiling on aggregate context characters.
   - max_token_budget (int): Configurable token budget ceiling (default 1800 tokens).

3. PROCESS UNDER THE HOOD:
   - Tabular Candidate Bypass:
     * Retains structured tabular candidates (`[Section: Table: ...]` or `match_type="tabular_sql"`)
       verbatim to prevent disrupting structured key-value alignment.
   - Contiguous Markdown Table Block Preservation:
     * Detects contiguous Markdown table blocks (`| ... |`) prior to sentence boundary splitting.
     * Treats each full Markdown table as an un-splittable atomic segment preserving header rows,
       delimiters, and data rows intact so table structure is never decoupled.
     * Retains the complete table block whenever any row exhibits query term overlap.
   - Query-Aware Dynamic Sentence-Window Extraction:
     * Extracts all coordinate breadcrumbs (`[Doc-k]`, `[Section: ...]`) as an invariant prefix.
     * Segments non-table body text into sentence boundaries using syntactic boundary regex.
     * Extracts significant non-stop query tokens (length >= 3).
     * Scores each sentence by query token overlap and density.
     * Expands top-scoring matches by ±1 bounding sentence and merges overlapping intervals.
     * Preserves exact coordinate breadcrumbs at the head of every compacted passage.
   - Adaptive Token Budget Bounding:
     * Approximates token counts dynamically using BPE/word estimators.
     * Enforces aggregate token budget ceilings (default 1,800 tokens for single-doc queries,
       scaling dynamically up to 2,800 tokens when `is_comparative_or_multi_entity_query` is True)
       across all passages so dual-paper comparisons retain core sections from both sources.
     * Employs tight-window compaction on boundary candidates to preserve evidence without
       dropping citations or exceeding provider TPM limits.

4. OUTPUT (OP):
   - List[RetrievalCandidate]: Compacted retrieval candidates ready for prompt serialization.
   - Consumed by: `src/pipeline_3_generation/compaction.py`, `src/pipeline_3_generation/prompt.py`.

5. LIBRARIES & DEPENDENCIES:
   - re: Regex boundary splitting and token extraction.
   - typing (List, Optional, Set, Tuple).
   - sklearn.feature_extraction.text.ENGLISH_STOP_WORDS: Standard NLP stop words.
   - src.common.config: Configurable stop words and parameters.
   - src.common.schemas.RetrievalCandidate: Candidate schema.
================================================================================
"""

import re
from typing import List, Optional, Set, Tuple
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src.common.config import config
from src.common.schemas import RetrievalCandidate
from src.pipeline_2_retrieval.fusion import is_comparative_or_multi_entity_query

DEFAULT_MAX_COMPACT_CHARS = 7500
DEFAULT_MAX_TOKEN_BUDGET = 1800
COMPARATIVE_MAX_TOKEN_BUDGET = 2800
TABULAR_MAX_COMPACT_CHARS = 12000
TABULAR_MAX_TOKEN_BUDGET = 3200


class ContextCompactor:
    """Dynamically compacts retrieval candidates to targeted sentence spans and bounding context."""

    _MARKDOWN_TABLE_BLOCK_REGEX = re.compile(
        r"(?:^[ \t]*\|.*\|[ \t]*(?:\r?\n|$)){2,}",
        re.MULTILINE,
    )
    _SENTENCE_BOUNDARY_REGEX = re.compile(
        r"(?<=[.!?])\s+(?=[A-Z0-9\"'•\-])|\n+",
        re.MULTILINE,
    )
    _BREADCRUMB_PREFIX_REGEX = re.compile(r"^((?:\[[^\]]+\]\s*)+)(.*)$", re.DOTALL)

    def __init__(self, custom_stop_words: Optional[Set[str]] = None) -> None:
        """Initialize compactor with stop words configuration."""
        configured_stops = set(config.retrieval.custom_stop_words) if hasattr(config, "retrieval") else set()
        self.stop_words: Set[str] = ENGLISH_STOP_WORDS | configured_stops | (custom_stop_words or set())

    @staticmethod
    def estimate_tokens(text: str) -> int:
        """Approximate token count for a text string using standard sub-word heuristics."""
        if not text:
            return 0
        words = len(text.split())
        chars_est = int(len(text) / 3.8)
        return max(words, chars_est)

    def _extract_query_tokens(self, query: str) -> Set[str]:
        """Extract significant lowercase alphanumeric query tokens plus joined PDF compound pairs."""
        if not query:
            return set()
        raw_tokens = re.findall(r"[a-zA-Z0-9_-]+", query.lower())
        result = {t for t in raw_tokens if len(t) >= 3 and t not in self.stop_words}
        alpha = [t for t in raw_tokens if t.isalpha() and len(t) >= 3]
        for idx in range(len(alpha) - 1):
            joined = f"{alpha[idx]}{alpha[idx + 1]}"
            if len(joined) >= 6:
                result.add(joined)
        return result

    def compact_candidate(
        self,
        query: str,
        candidate: RetrievalCandidate,
        tight: bool = False,
    ) -> RetrievalCandidate:
        """Compact a single retrieval candidate's text while strictly preserving coordinate breadcrumbs and Markdown tables.

        Args:
            query: Target query string.
            candidate: Candidate model to compact.
            tight: If True, uses a tighter window to fit within strict token budgets.

        Returns:
            New or modified RetrievalCandidate with compacted text, preserved breadcrumbs, and intact tables.
        """
        raw_text = candidate.text.strip() if candidate.text else ""

        # 1. Retain Tabular Candidates Verbatim
        if (
            candidate.match_type == "tabular_sql"
            or "[Section: Table:" in raw_text
            or (candidate.section_name and candidate.section_name.startswith("Table:"))
        ):
            return candidate

        # 2. Skip compaction if candidate is already short (<= 350 chars) and not tight
        if len(raw_text) <= 350 and not tight:
            return candidate

        # 3. Separate coordinate breadcrumb prefix (e.g. [Doc-1], [Section: ...]) if present
        prefix = ""
        body = raw_text
        prefix_match = self._BREADCRUMB_PREFIX_REGEX.match(raw_text)
        if prefix_match:
            prefix = prefix_match.group(1).strip()
            body = prefix_match.group(2).strip()

        # 4. Detect contiguous Markdown table blocks before sentence splitting
        table_matches = list(self._MARKDOWN_TABLE_BLOCK_REGEX.finditer(body))
        segments: List[Tuple[str, bool]] = []  # (segment_text, is_table)

        if table_matches:
            last_end = 0
            for tm in table_matches:
                start, end = tm.span()
                if start > last_end:
                    narrative_slice = body[last_end:start].strip()
                    if narrative_slice:
                        for s in self._SENTENCE_BOUNDARY_REGEX.split(narrative_slice):
                            s_clean = s.strip()
                            if s_clean:
                                segments.append((s_clean, False))
                table_clean = tm.group(0).strip()
                if table_clean:
                    segments.append((table_clean, True))
                last_end = end

            if last_end < len(body):
                narrative_slice = body[last_end:].strip()
                if narrative_slice:
                    for s in self._SENTENCE_BOUNDARY_REGEX.split(narrative_slice):
                        s_clean = s.strip()
                        if s_clean:
                            segments.append((s_clean, False))
        else:
            for s in self._SENTENCE_BOUNDARY_REGEX.split(body):
                s_clean = s.strip()
                if s_clean:
                    segments.append((s_clean, False))

        if not segments:
            return candidate

        # If candidate consists solely of 1-2 short sentences and not tight, preserve verbatim
        if len(segments) <= 2 and not tight and not any(is_t for _, is_t in segments):
            return candidate

        # 5. Score segments based on query token overlap
        query_tokens = self._extract_query_tokens(query)
        scored_matches: List[Tuple[float, int, bool]] = []

        for idx, (seg_text, is_table) in enumerate(segments):
            seg_tokens = {t.lower() for t in re.findall(r"[a-zA-Z0-9_-]+", seg_text)}
            overlap = seg_tokens & query_tokens
            if overlap:
                if is_table:
                    # Give table matches high priority so the table block is selected if any row has overlap
                    score = float(len(overlap)) * 3.0 + 10.0
                else:
                    score = float(len(overlap)) + (float(len(overlap)) / (len(seg_tokens) + 1.0))
                scored_matches.append((score, idx, is_table))

        # 6. Extract dynamic window while treating Markdown tables as un-splittable atomic units
        if scored_matches:
            selected_indices: Set[int] = set()

            # Retain any table block that has term overlap
            for _, idx, is_table in scored_matches:
                if is_table:
                    selected_indices.add(idx)

            # Select top-scoring narrative sentences
            narrative_matches = [m for m in scored_matches if not m[2]]
            if narrative_matches:
                narrative_matches.sort(key=lambda x: x[0], reverse=True)
                max_match_count = min(2, len(narrative_matches)) if tight else min(7, len(narrative_matches))
                top_narrative = narrative_matches[:max_match_count]
                for _, m_idx, _ in top_narrative:
                    selected_indices.add(m_idx)
                    if not tight:
                        if m_idx - 1 >= 0 and not segments[m_idx - 1][1]:
                            selected_indices.add(m_idx - 1)
                        if m_idx + 1 < len(segments) and not segments[m_idx + 1][1]:
                            selected_indices.add(m_idx + 1)

            # Assemble compacted body preserving table formatting
            body_parts: List[str] = []
            for i in sorted(selected_indices):
                seg_text, is_table = segments[i]
                if is_table:
                    body_parts.append(f"\n\n{seg_text}\n\n")
                else:
                    body_parts.append(seg_text)
            compacted_body = " ".join(body_parts)
            compacted_body = re.sub(r"[ \t]+", " ", compacted_body)
            compacted_body = re.sub(r"\n{3,}", "\n\n", compacted_body).strip()
        else:
            # Fallback for purely dense semantic match without lexical overlap
            ceiling = 250 if tight else 450
            accumulated: List[str] = []
            curr_len = 0
            for seg_text, is_table in segments:
                if is_table:
                    accumulated.append(f"\n\n{seg_text}\n\n")
                else:
                    accumulated.append(seg_text)
                curr_len += len(seg_text)
                if curr_len >= ceiling:
                    break
            compacted_body = " ".join(accumulated)
            compacted_body = re.sub(r"[ \t]+", " ", compacted_body)
            compacted_body = re.sub(r"\n{3,}", "\n\n", compacted_body).strip()

        # Re-attach coordinate breadcrumb prefix if present
        compacted_text = f"{prefix}\n{compacted_body}".strip() if prefix else compacted_body

        return candidate.model_copy(update={"text": compacted_text})

    _ENTITY_IGNORE = {
        "What", "How", "Why", "When", "Where", "Who", "Which", "Whose",
        "Can", "Could", "Would", "Should", "Will", "Do", "Does", "Did",
        "Is", "Are", "Was", "Were", "Compare", "Explain", "Describe",
        "List", "Show", "Tell", "The", "A", "An", "In", "On", "For", "Between",
    }

    def resolve_token_budget(
        self,
        query: str,
        contexts: List[RetrievalCandidate],
        max_token_budget: int = DEFAULT_MAX_TOKEN_BUDGET,
    ) -> int:
        """Resolve effective token ceiling, scaling up to 2800 tokens for comparative/multi-entity queries."""
        if max_token_budget != DEFAULT_MAX_TOKEN_BUDGET:
            return max_token_budget

        query_lower = (query or "").lower()
        distinct_docs = {c.doc_id for c in contexts if getattr(c, "doc_id", None)}
        matched_entities = [
            d for d in distinct_docs
            if any(tok in query_lower for tok in re.findall(r"[a-zA-Z0-9_-]{3,}", d.lower()))
        ]
        if len(matched_entities) < 2:
            cap_entities = re.findall(
                r"\b(?:[A-Z][a-z0-9]+(?:-[A-Z0-9][a-zA-Z0-9]*)*|[A-Z][A-Za-z0-9]*-[A-Z0-9][a-zA-Z0-9]*)\b",
                query or "",
            )
            filtered_caps = list(dict.fromkeys(e for e in cap_entities if e not in self._ENTITY_IGNORE))
            if len(filtered_caps) >= 2:
                matched_entities = filtered_caps

        if is_comparative_or_multi_entity_query(query, matched_entities=matched_entities):
            return COMPARATIVE_MAX_TOKEN_BUDGET
        return max_token_budget

    def compact_contexts(
        self,
        query: str,
        contexts: List[RetrievalCandidate],
        max_total_chars: int = DEFAULT_MAX_COMPACT_CHARS,
        max_token_budget: int = DEFAULT_MAX_TOKEN_BUDGET,
    ) -> List[RetrievalCandidate]:
        """Compact a list of retrieval candidates and enforce maximum aggregate token and character budgets.

        Args:
            query: Target query string.
            contexts: List of candidate retrieval models.
            max_total_chars: Maximum character budget across all formatted candidates.
            max_token_budget: Maximum token ceiling across all candidates (default 1800, scaling to 2800 for comparative).

        Returns:
            List of compacted RetrievalCandidate objects fitting within token and character budgets.
        """
        if not contexts:
            return []

        effective_token_budget = self.resolve_token_budget(query, contexts, max_token_budget=max_token_budget)
        has_tabular = any(
            getattr(c, "match_type", None) == "tabular_sql"
            or (c.section_name and c.section_name.startswith("Table:"))
            for c in contexts
        )
        if has_tabular:
            effective_token_budget = max(effective_token_budget, TABULAR_MAX_TOKEN_BUDGET)
            effective_max_chars = max(max_total_chars, TABULAR_MAX_COMPACT_CHARS)
        else:
            effective_max_chars = (
                max(max_total_chars, effective_token_budget * 4)
                if (effective_token_budget > DEFAULT_MAX_TOKEN_BUDGET and max_total_chars == DEFAULT_MAX_COMPACT_CHARS)
                else max_total_chars
            )

        compacted_list: List[RetrievalCandidate] = []
        current_chars = 0
        current_tokens = 0

        for idx, candidate in enumerate(contexts, start=1):
            compacted = self.compact_candidate(query, candidate)
            cand_len = len(compacted.text)
            cand_tok = self.estimate_tokens(compacted.text)

            # Check if adding this candidate exceeds budget
            if current_tokens + cand_tok > effective_token_budget or current_chars + cand_len > effective_max_chars:
                if idx == 1:
                    tight_cand = self.compact_candidate(query, candidate, tight=True)
                    compacted_list.append(tight_cand)
                    current_chars += len(tight_cand.text)
                    current_tokens += self.estimate_tokens(tight_cand.text)
                    continue

                tight_cand = self.compact_candidate(query, candidate, tight=True)
                t_len = len(tight_cand.text)
                t_tok = self.estimate_tokens(tight_cand.text)
                if current_tokens + t_tok <= effective_token_budget and current_chars + t_len <= effective_max_chars:
                    compacted_list.append(tight_cand)
                    current_chars += t_len
                    current_tokens += t_tok
                    continue
                break

            compacted_list.append(compacted)
            current_chars += cand_len
            current_tokens += cand_tok

        return compacted_list
