r"""
================================================================================
1. PURPOSE & ROLE:
   - Module: src/pipeline_2_retrieval/tabular_engine.py
   - Role: Relational query detection, schema-aware SQL generation, and candidate serialization.
   - Purpose: Identifies natural language queries targeting structured tabular documents
     (CSV, TSV, Excel), constructs safe, syntax-valid DuckDB SQL queries under zero-hardcoding
     principles, executes them with safety limits, and serializes output rows into standard
     RetrievalCandidate objects consumable by generation and verification pipelines.
     Tightens intent classification to reserve SQL execution strictly for quantitative/relational
     queries and avoids misrouting general descriptive or architectural inquiries.

2. INPUT (IP):
   - query (str): Natural language search query or decomposed sub-query.
   - tabular_store (TabularStore): Initialized DuckDB tabular store with registered tables.
   - generator (Optional[BaseGenerator]): Optional LLM generator for schema-aware SQL synthesis.

3. PROCESS UNDER THE HOOD:
   - Dynamic Quantitative & Schema-Driven Intent Routing (`is_tabular_query`, `detect_target_table`):
     * Detects general quantitative aggregation (count, sum, average/mean, min, max, total,
       percentage/ratio), grouped breakdowns & cross-tabulations ("per <col>", "by <col>",
       "breakdown", "distribution", "pivot"), row/column/schema probes, and relational filters.
     * Disqualifies general descriptive/architectural queries unless explicit quantitative
       aggregations or schema probes are present.
     * Scores candidate tables dynamically against the active DuckDB catalog's unprefixed
       table names, document/sheet names, and actual registered column schemas (ignoring
       boilerplate tenant/file prefixes).
   - Schema-Aware SQL Generation (`generate_sql`):
     * Reflects the target table's columns and data types dynamically.
     * Tier 1 (LLM-Assisted Synthesis): When an external LLM is available, formats schema context
       and rules to generate valid DuckDB SQL.
     * Tier 2 (Universal Deterministic Parser): If LLM is unavailable or fails, extracts relational
       conditions using domain-agnostic regex, matches column names via canonical normalization
       and boolean `-Answer` preference, resolves projection columns based on query tokens and
       table identifier columns, and synthesizes syntactically valid SQL.
   - Safe Execution (`execute_safe`):
     * Enforces read-only statements (rejects `DROP`, `DELETE`, `UPDATE`, `INSERT`, `ALTER`, etc.).
     * Enforces a strict safety limit (`LIMIT 15`).
   - Candidate Serialization (`serialize_rows_to_candidates`):
     * Emits natural-language prose sentences alongside structured key-value metadata
       (e.g., `In table 'sla_classifications', for Department = 'IT Infrastructure', the count of entries is 3.`)
       so DeBERTa-v3 NLI reliably evaluates SQL rows as ENTAILED rather than NEUTRAL.
     * Wraps each row in a standard `RetrievalCandidate` model with `match_type="tabular_sql"`.

4. OUTPUT (OP):
   - List[RetrievalCandidate]: Standard candidate models ready for generation and verification.
   - Consumed by: `src/main.py`, `src/pipeline_3_generation/prompt.py`, `src/pipeline_4_verification/adjudicator.py`.

5. LIBRARIES & DEPENDENCIES:
   - difflib, re, typing (Dict, List, Optional, Tuple, Any, Union).
   - src.common.schemas (RetrievalCandidate).
   - src.pipeline_1_ingestion.tabular_store (TabularStore).
================================================================================
"""

import difflib
import math
import re
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from src.common.schemas import ProvenanceCoordinate, RetrievalCandidate
from src.pipeline_1_ingestion.tabular_store import TabularStore


class TabularQueryEngine:
    """Detects relational tabular queries, synthesizes schema-aware SQL, and emits RetrievalCandidates."""

    _QUANTITATIVE_INTENT_MARKERS = [
        # Aggregation operators, summary statistics & ratios
        re.compile(r"\b(?:count|sum|average|avg|mean|minimum|min|maximum|max|total|median|aggregate|calculate|percentage|ratio|proportion)\b", re.IGNORECASE),
        re.compile(r"\b(?:how\s+many|number\s+of|total\s+number\s+of|amount\s+of)\b", re.IGNORECASE),
        # Grouped breakdowns & cross-tabulations
        re.compile(r"\b(?:breakdown|distribution)\s+(?:of|by|per|across)\b", re.IGNORECASE),
        re.compile(r"\b(?:cross[-\s]?tab(?:ulation)?|crosstab|pivot)\b", re.IGNORECASE),
        re.compile(r"\b(?:per|grouped\s+by|group\s+by|for\s+each|across\s+each)\s+[a-zA-Z_][a-zA-Z0-9_\s-]{1,40}\b", re.IGNORECASE),
        # Row / column / schema & structural probes
        re.compile(r"\b(?:how\s+many|number\s+of|count\s+of|total(?:\s+number\s+of)?)\s+(?:rows?|columns?|cols?|records?|entries|fields|attributes)\b", re.IGNORECASE),
        re.compile(r"\b(?:row|column|record|entry)\s+count\b", re.IGNORECASE),
        re.compile(r"\b(?:total\s+(?:rows?|columns?|records?|entries))\b", re.IGNORECASE),
        re.compile(r"\b(?:first|last|top|bottom)\s+\d+\s+(?:rows?|records?|entries|items)\b", re.IGNORECASE),
        re.compile(r"\b(?:list|show|get|display|what\s+are|describe)\s+(?:all\s+|the\s+)?(?:columns?|column\s+names|fields|schema)\b", re.IGNORECASE),
        # Numerical comparisons & ordering / ranking (require numeric bound after above/below)
        re.compile(r"\b(?:highest|lowest|top\s+\d+|bottom\s+\d+|rank(?:ed)?|ordered\s+by|sorted\s+by|greater\s+than|less\s+than|more\s+than|fewer\s+than|at\s+least|at\s+most|(?:above|below)\s+[0-9.$%-]+|[><]=?\s*[0-9.]+)\b", re.IGNORECASE),
        # Explicit tabular syntax / filtering
        re.compile(r"\b(?:filter(?:ed)?|rows?\s+where|clauses?\s+where|records?\s+where|entries?\s+where)\b", re.IGNORECASE),
        re.compile(r"\b(?:in\s+the\s+table|from\s+the\s+table|in\s+the\s+sheet|spreadsheet|csv\s+table|tsv\s+table)\b", re.IGNORECASE),
        re.compile(r"\b(?:where|whose|by|with|have|having)\s+[a-zA-Z0-9_]+(?:\s+[a-zA-Z0-9_]+){0,3}\s*(?:is\s+not|does\s+not\s+equal|is|equals|equal\s+to|contains?|=|!=|>|<)\s*['\"]?[a-zA-Z0-9_.-]+['\"]?", re.IGNORECASE),
        re.compile(r"\b[a-zA-Z0-9_]+(?:\s+[a-zA-Z0-9_]+){0,2}\s*(?:=|!=|>|<)\s*['\"]?[a-zA-Z0-9_.-]+['\"]?", re.IGNORECASE),
        re.compile(r"\b(?:having\s+both|with\s+both)\s+[a-zA-Z0-9_]+", re.IGNORECASE),
    ]

    _SCHEMA_STOP_TOKENS: Set[str] = {
        "the", "and", "for", "are", "was", "were", "with", "per", "from", "into",
        "that", "this", "has", "have", "had", "all", "any", "each", "both", "between",
        "more", "less", "most", "many", "how", "what", "which", "who", "whom",
        "where", "when", "why", "does", "did", "can", "could", "would", "should",
        "show", "list", "give", "find", "get", "display", "tell", "describe",
        "count", "sum", "avg", "average", "mean", "min", "minimum", "max", "maximum",
        "total", "median", "aggregate", "breakdown", "distribution", "grouped", "group",
        "row", "rows", "col", "cols", "column", "columns", "record", "records",
        "entry", "entries", "item", "items", "table", "tables", "sheet", "sheets",
        "spreadsheet", "csv", "tsv", "excel", "data", "value", "values", "number",
        "first", "last", "top", "bottom", "highest", "lowest", "greater", "less",
        "than", "above", "below", "equals", "equal",
    }

    _BOILERPLATE_ID_TOKENS: Set[str] = {
        "default", "user", "anon", "main", "pdf", "csv", "tsv", "xlsx", "xls",
        "sheet", "sheet1", "table", "page", "doc",
    }

    _RELATIONAL_MARKERS = _QUANTITATIVE_INTENT_MARKERS

    _DESCRIPTIVE_DISQUALIFIERS = re.compile(
        r"^(?:explain|describe|summarize|overview\s+of|architecture\s+of|how\s+does|what\s+is|what\s+are|why\s+does|walk\s+through)\b",
        re.IGNORECASE,
    )

    _MUTATING_KEYWORDS_REGEX = re.compile(
        r"\b(?:DROP|DELETE|UPDATE|INSERT|ALTER|ATTACH|DETACH|COPY|PRAGMA|EXECUTE|CREATE)\b",
        re.IGNORECASE,
    )

    def __init__(
        self,
        tabular_store: TabularStore,
        generator: Optional[Any] = None,
    ) -> None:
        """Initialize TabularQueryEngine with store reference and optional LLM generator.

        Args:
            tabular_store: Initialized TabularStore instance.
            generator: Optional generator instance for LLM-assisted SQL synthesis.
        """
        self.tabular_store = tabular_store
        self.generator = generator
        self.last_sql: Optional[str] = None
        self.last_rows: List[Dict[str, Any]] = []

    def is_tabular_query(
        self,
        query: str,
        user_id: Optional[str] = None,
        thread_id: Optional[str] = None,
    ) -> bool:
        """Determine if a query targets structured tabular data and relational operations.

        Args:
            query: User search query or sub-query string.
            user_id: Optional tenant user_id.
            thread_id: Optional tenant thread_id.

        Returns:
            True if query demonstrates quantitative or relational filtering intent and targets a registered table.
        """
        if not query or not query.strip():
            return False

        table_names = self.tabular_store.get_table_names(user_id=user_id, thread_id=thread_id)
        if not table_names:
            return False

        # Disqualify general descriptive or architectural inquiries unless an explicit quantitative aggregation is present
        has_quantitative = any(pat.search(query) for pat in self._QUANTITATIVE_INTENT_MARKERS)
        is_descriptive = bool(self._DESCRIPTIVE_DISQUALIFIERS.search(query.strip()))

        if is_descriptive and not has_quantitative:
            return False

        # Only route to DuckDB SQL when query demonstrates quantitative or relational filtering intent
        if not has_quantitative:
            return False

        target_table = self.detect_target_table(query, user_id=user_id, thread_id=thread_id)
        if not target_table:
            return False

        return True

    @staticmethod
    def _strip_tenant_prefix(table_name: str, user_id: Optional[str] = None, thread_id: Optional[str] = None) -> str:
        """Remove known tenant prefixes (`<user>_<thread>_` or `default_user_main_`) from a table name."""
        candidates = []
        if user_id or thread_id:
            u = TabularStore.sanitize_identifier(user_id or "anon")
            t = TabularStore.sanitize_identifier(thread_id or "main")
            candidates.append(f"{u}_{t}_")
        candidates.extend(["default_user_main_", "anon_main_"])
        for prefix in candidates:
            if table_name.startswith(prefix) and len(table_name) > len(prefix):
                return table_name[len(prefix):]
        return table_name

    def _clean_identifier_tokens(
        self,
        identifier: str,
        extra_ignore: Optional[Set[str]] = None,
    ) -> Set[str]:
        """Extract meaningful identifier tokens while ignoring boilerplate and numeric page suffixes."""
        ignore = self._BOILERPLATE_ID_TOKENS | self._SCHEMA_STOP_TOKENS | (extra_ignore or set())
        tokens: Set[str] = set()
        for tok in re.findall(r"[a-zA-Z0-9]+", identifier.lower()):
            if len(tok) < 3 or tok in ignore:
                continue
            if re.fullmatch(r"(?:p|t)\d+", tok) or tok.isdigit():
                continue
            tokens.add(tok)
        return tokens

    def detect_target_table(
        self,
        query: str,
        user_id: Optional[str] = None,
        thread_id: Optional[str] = None,
    ) -> Optional[str]:
        """Identify which registered table best matches the query using schema and catalog signals.

        Combines unprefixed table/document/sheet name matching with dynamic matching against
        each registered table's actual column names, avoiding false hits on boilerplate prefixes.
        """
        schemas = self.tabular_store.get_table_schemas(user_id=user_id, thread_id=thread_id)
        if not schemas:
            return None

        q_clean = query.lower()
        canonical_q = re.sub(r"[^a-z0-9]", "", q_clean)
        spaced_q = f" {re.sub(r'[^a-z0-9]+', ' ', q_clean).strip()} "
        q_tokens = {
            tok for tok in re.findall(r"[a-z0-9]+", q_clean)
            if len(tok) >= 3 and tok not in self._SCHEMA_STOP_TOKENS
        }

        tenant_tokens: Set[str] = set()
        if user_id:
            tenant_tokens.update(re.findall(r"[a-z0-9]+", user_id.lower()))
        if thread_id:
            tenant_tokens.update(re.findall(r"[a-z0-9]+", thread_id.lower()))

        best_table: Optional[str] = None
        best_score: float = 0.0

        for table_name, cols in schemas.items():
            score = 0.0
            unprefixed = self._strip_tenant_prefix(table_name, user_id=user_id, thread_id=thread_id)
            doc_id = self.tabular_store.get_doc_for_table(table_name, user_id=user_id, thread_id=thread_id)
            sheet_name = self.tabular_store.get_sheet_name_for_table(table_name)

            # 1. Exact/canonical match against unprefixed table, originating doc_id, or sheet name
            t_canonical = re.sub(r"[^a-z0-9]", "", unprefixed.lower())
            if len(t_canonical) >= 3 and t_canonical in canonical_q:
                score += 100.0 + min(len(t_canonical), 40)

            if doc_id:
                doc_canonical = re.sub(r"[^a-z0-9]", "", doc_id.lower())
                if len(doc_canonical) >= 3 and doc_canonical in canonical_q:
                    score += 100.0 + min(len(doc_canonical), 40)

            if sheet_name:
                sheet_canonical = re.sub(r"[^a-z0-9]", "", sheet_name.lower())
                if len(sheet_canonical) >= 3 and sheet_canonical not in self._BOILERPLATE_ID_TOKENS and sheet_canonical in canonical_q:
                    score += 60.0 + min(len(sheet_canonical), 30)

            # 2. Meaningful token overlap against unprefixed table, doc_id, and sheet_name
            id_tokens = self._clean_identifier_tokens(unprefixed, extra_ignore=tenant_tokens)
            if doc_id:
                id_tokens |= self._clean_identifier_tokens(doc_id, extra_ignore=tenant_tokens)
            if sheet_name:
                id_tokens |= self._clean_identifier_tokens(sheet_name, extra_ignore=tenant_tokens)
            id_overlap = len(q_tokens & id_tokens)
            if id_overlap > 0:
                score += id_overlap * 15.0

            # 3. Dynamic schema column matching against actual registered columns
            matched_col_phrases: Set[str] = set()
            matched_col_tokens: Set[str] = set()
            for col in cols:
                base_col = col[:-7] if col.lower().endswith("-answer") else col
                col_spaced = re.sub(r"[^a-z0-9]+", " ", base_col.lower()).strip()
                col_canon = col_spaced.replace(" ", "")
                if len(col_spaced) >= 4 and (f" {col_spaced} " in spaced_q or col_canon in canonical_q):
                    matched_col_phrases.add(col_spaced)
                for c_tok in re.findall(r"[a-z0-9]+", col_spaced):
                    if len(c_tok) >= 3 and c_tok not in self._SCHEMA_STOP_TOKENS and c_tok in q_tokens:
                        matched_col_tokens.add(c_tok)

            score += len(matched_col_phrases) * 25.0 + len(matched_col_tokens) * 8.0

            # Prefer explicit table over tenant-prefixed duplicate only via clean deterministic tie-break
            if score > best_score:
                best_score = score
                best_table = table_name

        return best_table if best_score > 0.0 else None

    def generate_sql(
        self,
        query: str,
        target_table: Optional[str] = None,
        user_id: Optional[str] = None,
        thread_id: Optional[str] = None,
    ) -> str:
        """Synthesize a safe, schema-aware DuckDB SQL query matching user conditions.

        Args:
            query: User query string.
            target_table: Optional target table name.
            user_id: Optional tenant user_id.
            thread_id: Optional tenant thread_id.

        Returns:
            DuckDB SQL query string with LIMIT 15 bound.
        """
        table_name = target_table or self.detect_target_table(query, user_id=user_id, thread_id=thread_id)
        if not table_name:
            raise ValueError("No matching registered table found for tabular query.")

        # Attempt Tier 1: LLM-Assisted Generation if generator is functional
        if self.generator and not self._is_mock_generator(self.generator):
            try:
                llm_sql = self._generate_sql_with_llm(query, table_name)
                if llm_sql:
                    llm_sql = self._ensure_condition_columns_projected(llm_sql, table_name)
                    # Validate by explaining query in DuckDB
                    self.tabular_store.con.execute(f"EXPLAIN {llm_sql}")
                    return llm_sql
            except Exception as e:
                print(f"[TabularQueryEngine] LLM SQL generation failed ({e}), falling back to deterministic parser.")

        # Tier 2: Universal Deterministic Parser
        sql = self._generate_sql_deterministic(query, table_name)
        return self._ensure_condition_columns_projected(sql, table_name)

    @staticmethod
    def _is_mock_generator(gen: Any) -> bool:
        """Detect if the configured generator is an offline MockGenerator."""
        return gen.__class__.__name__ == "MockGenerator"

    def _ensure_condition_columns_projected(self, sql: str, table_name: str) -> str:
        """Ensure all columns referenced in the WHERE clause are included in the SELECT projection."""
        cols_with_types = self.tabular_store.get_table_columns_with_types(table_name)
        all_cols = set(cols_with_types.keys())

        where_match = re.search(r"\bWHERE\b([\s\S]+?)(?:\bLIMIT\b|;|$)", sql, re.IGNORECASE)
        if not where_match:
            return sql

        where_text = where_match.group(1)
        quoted_cols = set(re.findall(r'"([^"]+)"', where_text))
        referenced_cols = {c for c in quoted_cols if c in all_cols}

        select_match = re.search(r"SELECT\b([\s\S]+?)\bFROM\b", sql, re.IGNORECASE)
        if not select_match:
            return sql

        select_text = select_match.group(1).strip()
        if select_text == "*":
            return sql

        existing_cols = set(re.findall(r'"([^"]+)"', select_text))
        missing_cols = [c for c in referenced_cols if c not in existing_cols]

        # Also check for base columns (e.g. "X" if "X-Answer" is referenced)
        for c in list(missing_cols):
            base_c = c[:-7] if c.endswith("-Answer") else c
            if base_c in all_cols and base_c not in existing_cols and base_c not in missing_cols:
                missing_cols.append(base_c)

        if not missing_cols:
            return sql

        new_select_cols = select_text + ", " + ", ".join(f'"{c}"' for c in missing_cols)
        new_sql = sql[:select_match.start(1)] + " " + new_select_cols + " " + sql[select_match.end(1):]
        return new_sql

    def _generate_sql_with_llm(self, query: str, table_name: str) -> Optional[str]:
        """Prompt active LLM generator to construct schema-aware DuckDB SQL."""
        cols_with_types = self.tabular_store.get_table_columns_with_types(table_name)
        schema_lines = [f'- "{col}" ({col_type})' for col, col_type in cols_with_types.items()]
        schema_str = "\n".join(schema_lines)

        sql_prompt = (
            "You are an expert SQL engineer. Generate a single, valid DuckDB SQL query to answer the user question.\n\n"
            f"TABLE NAME: {table_name}\n"
            "COLUMNS:\n"
            f"{schema_str}\n\n"
            "RULES:\n"
            "1. Return ONLY executable SQL in a ```sql ... ``` block or plain text without explanations.\n"
            "2. Always double-quote column names (e.g., \"Document Name\") as columns contain spaces.\n"
            "3. For BOOLEAN columns, use = true or = false (do NOT compare boolean columns to 'Yes' or 'No').\n"
            "4. If a concept has both a text column (e.g. \"X\") and a boolean answer column (e.g. \"X-Answer\") and the query checks for Yes/No or presence/absence, filter on the boolean answer column.\n"
            "5. In the SELECT clause, ALWAYS include the filter condition columns (and their corresponding base/answer columns) along with the identifier columns (Document Name, Filename, etc.) and any requested attributes, so that the retrieved rows explicitly substantiate the filter conditions.\n"
            "6. Always append LIMIT 15.\n\n"
            f"USER QUESTION: {query.strip()}\n\n"
            "SQL Query:"
        )

        response = self.generator.generate(sql_prompt)
        if not response or response.strip() == "":
            return None

        # Extract SQL from code block if present
        sql_match = re.search(r"```(?:sql)?\s*([\s\S]+?)\s*```", response, re.IGNORECASE)
        sql = sql_match.group(1).strip() if sql_match else response.strip()

        # Sanitize and ensure LIMIT 15
        sql = self._enforce_limit(sql)
        return sql

    def _generate_sql_deterministic(self, query: str, table_name: str) -> str:
        """Universal, domain-agnostic deterministic SQL generator matching conditions and columns."""
        cols_with_types = self.tabular_store.get_table_columns_with_types(table_name)
        cols = list(cols_with_types.keys())
        canonical_cols = {re.sub(r"[^a-zA-Z0-9]", "", c).lower(): c for c in cols}

        # Regex pattern matching relational condition clauses
        cond_pattern = re.compile(
            r"\b(?P<conj>where|and|but|or|with|have|having|whose|for\s+which)\s+"
            r"(?P<col>[A-Za-z0-9_\s/-]+?)\s+"
            r"(?P<op>is\s+not|does\s+not\s+equal|is|equals|=|equal\s+to|contains?|>|>=|<|<=)\s+"
            r"['\"]?(?P<val>[A-Za-z0-9_.-]+)['\"]?",
            re.IGNORECASE,
        )

        where_parts: List[Tuple[str, str]] = []
        condition_cols: List[str] = []

        for m in cond_pattern.finditer(query):
            d = m.groupdict()
            raw_col = d["col"].strip()
            val = d["val"].strip()
            conj = "OR" if d["conj"].lower() == "or" else "AND"
            op = d["op"].lower().strip()

            c_target = re.sub(r"[^a-zA-Z0-9]", "", raw_col).lower()
            matched_col: Optional[str] = None

            # Check boolean condition preference: e.g. 'Cap On Liability' is 'Yes' -> 'Cap On Liability-Answer' = true
            if val.lower() in ("yes", "no", "true", "false"):
                ans_cand = f"{c_target}answer"
                if ans_cand in canonical_cols and cols_with_types.get(canonical_cols[ans_cand]) == "BOOLEAN":
                    matched_col = canonical_cols[ans_cand]
                elif c_target in canonical_cols and cols_with_types.get(canonical_cols[c_target]) == "BOOLEAN":
                    matched_col = canonical_cols[c_target]

            if not matched_col:
                if c_target in canonical_cols:
                    matched_col = canonical_cols[c_target]
                else:
                    best = difflib.get_close_matches(c_target, list(canonical_cols.keys()), n=1, cutoff=0.7)
                    if best:
                        matched_col = canonical_cols[best[0]]

            if matched_col:
                condition_cols.append(matched_col)
                col_type = cols_with_types.get(matched_col, "VARCHAR")

                if col_type == "BOOLEAN":
                    b_val = "true" if val.lower() in ("yes", "true", "1") else "false"
                    if "not" in op or "!=" in op:
                        b_val = "false" if b_val == "true" else "true"
                    cond_str = f'"{matched_col}" = {b_val}'

                elif col_type in ("INTEGER", "BIGINT", "FLOAT", "DOUBLE", "HUGEINT") and val.replace(".", "", 1).isdigit():
                    num_op = op if op in (">", ">=", "<", "<=", "=") else "="
                    cond_str = f'"{matched_col}" {num_op} {val}'

                else:
                    # Text column matching
                    if "not" in op or "!=" in op:
                        cond_str = f'LOWER("{matched_col}") != \'{val.lower()}\''
                    elif "contain" in op:
                        cond_str = f'"{matched_col}" ILIKE \'%{val}%\''
                    else:
                        cond_str = f'LOWER("{matched_col}") = \'{val.lower()}\''

                where_parts.append((conj, cond_str))

        # Build WHERE SQL
        where_sql = ""
        for idx, (conj, c_str) in enumerate(where_parts):
            if idx == 0:
                where_sql += c_str
            else:
                where_sql += f" {conj} {c_str}"

        # Resolve Projection Columns
        select_cols: List[str] = []

        # 1. Preferred identifier columns
        for c in cols:
            c_l = c.lower()
            if any(id_term in c_l for id_term in ("document name", "document_name", "title", "name", "filename", "id")) and not c_l.endswith("-answer"):
                if c not in select_cols:
                    select_cols.append(c)

        # 2. Query words matching columns (e.g., 'renewal or term periods' matches 'Renewal Term')
        q_tokens = set(re.findall(r"[a-zA-Z0-9]+", query.lower()))
        for c in cols:
            c_tokens = set(re.findall(r"[a-zA-Z0-9]+", c.lower()))
            overlap = len(c_tokens & q_tokens)
            if overlap >= 2 or (len(c_tokens) == 1 and overlap == 1 and len(next(iter(c_tokens))) >= 4):
                if c not in select_cols and not c.endswith("-Answer"):
                    select_cols.append(c)

        # 3. Add base condition columns and their answer companions
        for cc in condition_cols:
            base_cc = cc[:-7] if cc.endswith("-Answer") else cc
            if base_cc in cols and base_cc not in select_cols:
                select_cols.append(base_cc)
            if cc in cols and cc not in select_cols:
                select_cols.append(cc)

        if not select_cols:
            select_str = "*"
        else:
            select_str = ", ".join(f'"{c}"' for c in select_cols)

        where_clause = f"WHERE {where_sql}" if where_sql else ""

        # Schema-driven aggregate / grouped breakdown SQL synthesis when no explicit row filter forces detail listing
        if not where_parts:
            agg_sql = self._synthesize_aggregate_sql(query, table_name, cols_with_types)
            if agg_sql:
                return agg_sql

        sql = f'SELECT {select_str}\nFROM {table_name}\n{where_clause or "WHERE 1=1"}\nLIMIT 15;'
        return sql

    def _synthesize_aggregate_sql(
        self,
        query: str,
        table_name: str,
        cols_with_types: Dict[str, str],
    ) -> Optional[str]:
        """Synthesize general aggregation or GROUP BY SQL from catalog column names and types."""
        q_lower = query.lower()
        q_spaced = f" {re.sub(r'[^a-z0-9]+', ' ', q_lower).strip()} "
        q_tokens = {t for t in re.findall(r"[a-z0-9]+", q_lower) if len(t) >= 2}

        agg_fn: Optional[str] = None
        if re.search(r"\b(?:average|avg|mean)\b", q_lower):
            agg_fn = "AVG"
        elif re.search(r"\b(?:sum|total)\b", q_lower) and not re.search(r"\btotal\s+(?:rows?|records?|entries|count)\b", q_lower):
            agg_fn = "SUM"
        elif re.search(r"\b(?:minimum|min|lowest)\b", q_lower):
            agg_fn = "MIN"
        elif re.search(r"\b(?:maximum|max|highest)\b", q_lower):
            agg_fn = "MAX"
        elif re.search(r"\b(?:count|how\s+many|number\s+of|total\s+(?:rows?|records?|entries|count)|breakdown|distribution)\b", q_lower):
            agg_fn = "COUNT"

        if not agg_fn:
            return None

        numeric_types = ("INTEGER", "BIGINT", "FLOAT", "DOUBLE", "DECIMAL", "HUGEINT", "SMALLINT", "TINYINT")
        cols = list(cols_with_types.keys())

        def _col_match_score(col: str) -> int:
            c_spaced = re.sub(r"[^a-z0-9]+", " ", col.lower()).strip()
            if len(c_spaced) >= 3 and f" {c_spaced} " in q_spaced:
                return 50 + len(c_spaced)
            c_toks = {t for t in c_spaced.split() if len(t) >= 3 and t not in self._SCHEMA_STOP_TOKENS}
            return len(c_toks & q_tokens) * 10

        # Identify explicit grouping column(s) via "per/by/for each <col>" or matched categorical column
        group_cols: List[str] = []
        group_phrase_match = re.search(r"\b(?:per|grouped\s+by|group\s+by|by|for\s+each|across\s+each)\s+([a-z0-9_\s-]{2,40})", q_lower)
        if group_phrase_match:
            phrase = group_phrase_match.group(1).strip()
            phrase_tokens = {t for t in re.findall(r"[a-z0-9]+", phrase) if len(t) >= 3 and t not in self._SCHEMA_STOP_TOKENS}
            scored_groups = []
            for c in cols:
                c_spaced = re.sub(r"[^a-z0-9]+", " ", c.lower()).strip()
                c_toks = {t for t in c_spaced.split() if len(t) >= 3}
                score = 0
                if c_spaced and c_spaced in phrase:
                    score += 50
                score += len(c_toks & phrase_tokens) * 10
                if score > 0:
                    scored_groups.append((score, c))
            scored_groups.sort(key=lambda x: x[0], reverse=True)
            if scored_groups:
                group_cols.append(scored_groups[0][1])

        # Identify target numeric metric column for SUM/AVG/MIN/MAX
        metric_col: Optional[str] = None
        if agg_fn in ("SUM", "AVG", "MIN", "MAX"):
            numeric_candidates = [
                (_col_match_score(c), c)
                for c in cols
                if any(nt in cols_with_types.get(c, "").upper() for nt in numeric_types) and c not in group_cols
            ]
            numeric_candidates.sort(key=lambda x: x[0], reverse=True)
            if numeric_candidates and numeric_candidates[0][0] > 0:
                metric_col = numeric_candidates[0][1]
            elif agg_fn == "SUM":
                # "total" without a numeric column in query falls back cleanly to row count
                agg_fn = "COUNT"
            else:
                return None

        if agg_fn == "COUNT":
            agg_expr = 'COUNT(*) AS "count_of_entries"'
        else:
            alias_prefix = {"AVG": "average", "SUM": "sum", "MIN": "minimum", "MAX": "maximum"}[agg_fn]
            safe_col_alias = re.sub(r"[^a-zA-Z0-9]+", "_", metric_col).strip("_")
            agg_expr = f'{agg_fn}("{metric_col}") AS "{alias_prefix}_of_{safe_col_alias}"'

        if group_cols:
            grp_select = ", ".join(f'"{g}"' for g in group_cols)
            return f"SELECT {grp_select}, {agg_expr}\nFROM {table_name}\nGROUP BY {grp_select}\nLIMIT 15;"
        return f"SELECT {agg_expr}\nFROM {table_name}\nLIMIT 15;"

    def _enforce_limit(self, sql: str, max_limit: int = 15) -> str:
        """Ensure SQL query contains a safe LIMIT <= max_limit."""
        clean_sql = sql.rstrip("; \t\n")
        limit_match = re.search(r"\bLIMIT\s+(\d+)", clean_sql, re.IGNORECASE)
        if limit_match:
            existing_limit = int(limit_match.group(1))
            if existing_limit > max_limit:
                clean_sql = re.sub(r"\bLIMIT\s+\d+", f"LIMIT {max_limit}", clean_sql, flags=re.IGNORECASE)
        else:
            clean_sql = f"{clean_sql}\nLIMIT {max_limit}"
        return f"{clean_sql};"

    def execute_safe(
        self,
        sql: str,
        user_id: Optional[str] = None,
        thread_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Validate and execute read-only SQL query safely via TabularStore.

        Args:
            sql: SQL statement to execute.
            user_id: Optional requesting tenant user_id.
            thread_id: Optional requesting tenant thread_id.

        Returns:
            List of row dictionaries.

        Raises:
            ValueError: If query contains mutating or unsafe statements.
        """
        if self._MUTATING_KEYWORDS_REGEX.search(sql):
            raise ValueError(f"Unsafe SQL rejected: Mutating keywords detected in query: {sql}")

        safe_sql = self._enforce_limit(sql, max_limit=15)
        return self.tabular_store.execute_query(safe_sql, user_id=user_id, thread_id=thread_id)

    @staticmethod
    def _format_aggregate_label(col_name: str) -> Optional[str]:
        """Convert SQL aggregate expression or aggregate alias column name into readable prose."""
        col_clean = col_name.strip()
        col_lower = col_clean.lower()

        if col_lower in ("count_star()", "count(*)", "count", "entry_count", "row_count", "num_entries", "num_rows"):
            return "the count of entries"
        if col_lower in ("total_entries", "total_rows", "total_records", "total_count"):
            return "the total entries"

        fn_match = re.match(r"^(count|sum|avg|average|min|minimum|max|maximum)\s*\((.+)\)$", col_clean, re.IGNORECASE)
        if fn_match:
            fn = fn_match.group(1).lower()
            arg = fn_match.group(2).strip().strip('"\'')
            fn_word = {
                "count": "count",
                "sum": "sum",
                "avg": "average",
                "average": "average",
                "min": "minimum",
                "minimum": "minimum",
                "max": "maximum",
                "maximum": "maximum",
            }[fn]
            if arg == "*" or arg == "":
                return f"the {fn_word} of entries"
            return f"the {fn_word} of {arg}"

        alias_match = re.match(r"^(count|sum|avg|average|min|minimum|max|maximum|total)_of_(.+)$", col_lower)
        if alias_match:
            fn_raw = alias_match.group(1)
            fn_word = {"avg": "average", "min": "minimum", "max": "maximum"}.get(fn_raw, fn_raw)
            target = alias_match.group(2).replace("_", " ").strip()
            return f"the {fn_word} of {target}"

        return None

    def _format_row_as_prose(
        self,
        table_name: str,
        row_idx: int,
        clean_items: List[Tuple[str, str]],
    ) -> str:
        """Format a structured SQL result row into a clean natural-language sentence for NLI verification."""
        agg_parts: List[Tuple[str, str]] = []
        attr_parts: List[Tuple[str, str]] = []

        for col_name, val_str in clean_items:
            agg_label = self._format_aggregate_label(col_name)
            if agg_label is not None:
                agg_parts.append((agg_label, val_str))
            else:
                attr_parts.append((col_name, val_str))

        if agg_parts:
            agg_clauses = [f"{label} is {val}" for label, val in agg_parts]
            agg_str = ", and ".join(agg_clauses)
            if attr_parts:
                cond_str = ", ".join(f"{col} = '{val}'" for col, val in attr_parts)
                return f"In table '{table_name}', for {cond_str}, {agg_str}."
            return f"In table '{table_name}', {agg_str}."

        attr_clauses = ", ".join(f"{col} is {val}" for col, val in attr_parts)
        return f"In table '{table_name}', record {row_idx} specifies that {attr_clauses}."

    def serialize_rows_to_candidates(
        self,
        rows: List[Dict[str, Any]],
        table_name: str,
        doc_id: Optional[str] = None,
        user_id: Optional[str] = None,
        thread_id: Optional[str] = None,
    ) -> List[RetrievalCandidate]:
        """Serialize returned tabular rows into standard RetrievalCandidate objects.

        Args:
            rows: List of column-value row dictionaries returned by DuckDB.
            table_name: Name of queried table.
            doc_id: Originating document identifier.
            user_id: Optional tenant user_id.
            thread_id: Optional tenant thread_id.

        Returns:
            List of RetrievalCandidate models formatted for prompt and verification.
        """
        effective_doc_id = doc_id or self.tabular_store.get_doc_for_table(table_name, user_id=user_id, thread_id=thread_id) or table_name
        source_type = self.tabular_store.get_source_type_for_table(table_name)
        sheet_name = self.tabular_store.get_sheet_name_for_table(table_name)
        candidates: List[RetrievalCandidate] = []

        for idx, row in enumerate(rows, start=1):
            clean_items: List[Tuple[str, str]] = []
            row_items: List[str] = []
            for col_name, val in row.items():
                if val is None:
                    continue
                if isinstance(val, float) and math.isnan(val):
                    continue

                val_str = str(val).strip()
                if val_str.lower() in ("", "[]", "nan", "nat", "<na>", "none"):
                    continue

                # Clean up stringified python lists e.g. "['content']" -> "content"
                if (val_str.startswith("['") and val_str.endswith("']")) or (val_str.startswith('["') and val_str.endswith('"]')):
                    val_str = val_str[2:-2].strip().replace("\\'", "'")

                # Format boolean values cleanly
                if isinstance(val, bool):
                    val_str = "Yes" if val else "No"
                elif val_str.lower() == "true":
                    val_str = "Yes"
                elif val_str.lower() == "false":
                    val_str = "No"

                clean_items.append((col_name, val_str))
                row_items.append(f"{col_name}: {val_str}")

            if not row_items:
                continue

            row_line = " | ".join(row_items)
            prose_sentence = self._format_row_as_prose(table_name=table_name, row_idx=idx, clean_items=clean_items)
            text = f"[Section: Table: {table_name} | Row: {idx}] {prose_sentence} ({row_line})"

            prov = ProvenanceCoordinate(
                doc_id=effective_doc_id,
                source_type=source_type,
                page=1,
                section_name=f"Table: {table_name} | Row: {idx}",
                bbox=None,
                sheet_name=sheet_name,
                row_index=idx,
                matched_columns=list(row.keys()),
                snippet=row_line,
            )

            candidate = RetrievalCandidate(
                parent_id=f"{effective_doc_id}_row_{idx}",
                doc_id=effective_doc_id,
                page_number=1,
                chunk_index=idx - 1,
                section_name=f"Table: {table_name} | Row: {idx}",
                text=text,
                score=1.0,
                match_type="tabular_sql",
                user_id=user_id,
                thread_id=thread_id,
                provenance=prov,
            )
            candidates.append(candidate)

        return candidates

    def query(
        self,
        query: str,
        user_id: Optional[str] = None,
        thread_id: Optional[str] = None,
    ) -> List[RetrievalCandidate]:
        """End-to-end execution of natural language relational query to RetrievalCandidates with tenant isolation.

        Args:
            query: User search query string.
            user_id: Optional tenant user_id.
            thread_id: Optional tenant thread_id.

        Returns:
            List of RetrievalCandidate models representing matching table rows.
        """
        table_name = self.detect_target_table(query, user_id=user_id, thread_id=thread_id)
        if not table_name:
            self.last_sql = None
            self.last_rows = []
            return []

        sql = self.generate_sql(query, target_table=table_name, user_id=user_id, thread_id=thread_id)
        self.last_sql = sql
        print(f"[TabularEngine] Executing generated DuckDB SQL on '{table_name}':\n{sql}")

        rows = self.execute_safe(sql, user_id=user_id, thread_id=thread_id)
        self.last_rows = rows
        print(f"[TabularEngine] Query returned {len(rows)} row(s).")

        doc_id = self.tabular_store.get_doc_for_table(table_name, user_id=user_id, thread_id=thread_id) or table_name
        return self.serialize_rows_to_candidates(
            rows,
            table_name=table_name,
            doc_id=doc_id,
            user_id=user_id,
            thread_id=thread_id,
        )
