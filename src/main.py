r"""
================================================================================
1. PURPOSE & ROLE:
   - Module: src/main.py
   - Role: End-to-end System Orchestrator, Dual-Mode Grounding, and Ingestion Controller for TrustRAG.
   - Purpose: Coordinates all modular pipelines (Ingestion & DuckDB Tabular Store,
     Hybrid Retrieval & Tabular SQL Routing, Closed-World Generation, Claim-Level
     NLI Verification, Automated Self-Correction, and Dynamic Knowledge Gap Detection) into
     a unified, enterprise-scale, high-assurance RAG engine supporting incremental SHA-256
     manifest caching, dynamic cache invalidation, and Dual-Mode Open-World Fallback routing.

2. INPUT (IP):
   - Ingestion: pdf_path (str) or raw_dir (str) pointing to document files or subfolder trees.
   - Querying: user_query (str) representing natural language user questions.

3. PROCESS UNDER THE HOOD:
   - Dynamic Knowledge Gap Detection & Dual-Mode Routing:
     * Evaluates candidate retrieval density, score confidence floors, and lexical overlap
       prior to generation via `KnowledgeGapDetector`.
     * Closed-World Mode: Executes context compaction, XML-constrained synthesis, inline citation
       parsing, and claim-level DeBERTa NLI audits when candidate confidence is sufficient.
     * Open-World Fallback Mode: Triggers when retrieval produces no candidates, when candidate scores
       fall below the empirical floor (-6.0) lacking query overlap, or when closed-world generation
       yields an uninformative refusal. Generates disclaimed parametric answers and marks reports
       as unverified (Trust Score 0.0).
   - Incremental & Recursive Ingestion Flow:
     * Maintains persistent `active_source_dir` in `data/processed/vault_state.json`.
     * Supports dynamic folder switching (`clear_previous=True`) wiping stale Qdrant chunks,
       BM25 indexes, and DuckDB tables before ingesting the new target directory.
     * Recursively traverses subfolders across supported formats (PDF, CSV, XLSX, TXT, PNG).
     * Registers structured tabular files into in-process DuckDB tables.
     * Tracks full per-document `source_path` lineage for provenance and API reflection.
     * Inspects `IngestionManifest`: skips unchanged files based on SHA-256 fingerprinting and parser version.
     * Dynamic Cache Invalidation: invalidates stale cache when parser version evolves or when
       `data/processed/ingestion_manifest.json` is reset/deleted, clearing stale Qdrant points.
   - Query, Tabular Routing & Verification Flow:
     * Dispatches query via `retrieve()`: detects relational tabular intent targeting DuckDB.
     * Emits structured rows as standard `RetrievalCandidate` objects.
     * Multi-faceted query decomposition and concurrent dense/sparse/tabular search.
     * Synthesizes draft response, extracts section-anchored claims, and verifies via DeBERTa.
     * If ungrounded or contradictory claims exist: executes 1-pass automated self-correction.
     * Enriches report with exact physical PDF bounding boxes and table lineage.

   - Output & Stage Latency Tracing:
     * Measures `rewrite`, `retrieve`, `rerank`, `generate`, `verify`, `self_correct`, and `total`
       using `time.perf_counter()`, attaches `stage_timings_ms` to `TrustAuditReport`, and emits
       a compact `[Trace]` summary line.

4. OUTPUT (OP):
   - TrustAuditReport: Strictly typed Pydantic audit report containing draft text,
     faithfulness score, per-claim NLI audits, automated safety gate action, grounding_mode
     (CLOSED_WORLD or OPEN_WORLD_FALLBACK), trust_score, verdict, provenance_map, and stage_timings_ms.

5. LIBRARIES & DEPENDENCIES:
   - concurrent.futures: Parallel dense/sparse execution.
   - pathlib.Path: File operations and recursive directory traversal.
   - re: Regex pattern matching and alias extraction.
   - threading, time: Thread-safe stage timing accumulation and `perf_counter()` telemetry.
   - sklearn.feature_extraction.text (ENGLISH_STOP_WORDS): Standard NLP stop words.
   - src.common.config, src.common.schemas: Configurations and schemas.
   - src.pipeline_1_ingestion.*, src.pipeline_2_retrieval.*,
     src.pipeline_3_generation.*, src.pipeline_4_verification.*,
     src.pipeline_5_self_correction.*: Pipeline modules.
================================================================================
"""

import concurrent.futures
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Dict, List, Optional, Set, Tuple, Union
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src.common.config import config
from src.common.schemas import ChildChunk, GroundingMode, ParentChunk, ProvenanceCoordinate, RetrievalCandidate, TrustAuditReport
from src.common.tracer import global_tracer
from src.pipeline_1_ingestion.chunker import create_hierarchical_chunks
from src.pipeline_1_ingestion.discover import discover_raw_documents
from src.pipeline_1_ingestion.embedder import DualEmbedder
from src.pipeline_1_ingestion.indexer import LocalStore
from src.pipeline_1_ingestion.manifest import IngestionManifest
from src.pipeline_1_ingestion.parser import extract_pdf_pages
from src.pipeline_1_ingestion.reader import read_document
from src.pipeline_1_ingestion.tabular_store import TabularStore
from src.database.connection import init_db
from src.database.repository import DatabaseRepository
from src.pipeline_2_retrieval.conversational_rewriter import ConversationalQueryRewriter
from src.pipeline_2_retrieval.fusion import (
    apply_rrf,
    expand_query_terms,
    is_comparative_or_multi_entity_query,
    is_comparative_query,
)
from src.pipeline_2_retrieval.gap_detector import KnowledgeGapDetector
from src.pipeline_2_retrieval.reranker import CrossEncoderReranker
from src.pipeline_2_retrieval.rewriter import QueryTransformer
from src.pipeline_2_retrieval.search_dense import retrieve_dense
from src.pipeline_2_retrieval.search_sparse import BM25Searcher
from src.pipeline_2_retrieval.tabular_engine import TabularQueryEngine
from src.pipeline_3_generation.citation_check import validate_and_parse_citations
from src.pipeline_3_generation.generator import BaseGenerator, get_generator
from src.pipeline_3_generation.prompt import build_correction_prompt, build_rag_prompt
from src.pipeline_4_verification.adjudicator import AuditAdjudicator
from src.pipeline_4_verification.claim_extractor import AtomicClaimExtractor
from src.pipeline_4_verification.nli_model import DebertaNLIVerifier
from src.pipeline_5_self_correction.corrector import SelfCorrector
from src.pipeline_5_self_correction.decomposer import QueryDecomposer


SUPPORTED_DOCUMENT_EXTENSIONS: Set[str] = set(config.ingestion.supported_extensions)


class TrustRAGPipeline:
    """End-to-end TrustRAG pipeline orchestrator with claim-level verification."""

    def __init__(
        self,
        generator_type: Optional[str] = None,
        qdrant_location: Optional[str] = None,
        qdrant_path: Optional[str] = None,
        manifest: Optional[IngestionManifest] = None,
        db_repo: Optional[DatabaseRepository] = None,
        vault_state_path: Optional[Union[str, Path]] = None,
    ) -> None:
        """Initialize all pipeline components and models.

        Args:
            generator_type: Type of generation engine ('groq', 'gemini', 'mock', 'hf').
            qdrant_location: Optional Qdrant database location (e.g. ':memory:' or remote URL).
            qdrant_path: Optional on-disk directory path for local Qdrant storage (default: 'data/qdrant_db').
            manifest: Optional IngestionManifest instance for incremental tracking.
            db_repo: Optional DatabaseRepository instance for chat session persistence.
            vault_state_path: Optional path to persist active vault source directory JSON.
        """
        # Pipeline 1: Ingestion & Storage
        self.manifest = manifest or IngestionManifest()
        self.vault_state_path = Path(vault_state_path) if vault_state_path else Path("data/processed/vault_state.json")
        self.active_source_dir: Path = self._load_vault_state()
        self.embedder = DualEmbedder()
        self.local_store = LocalStore(
            location=qdrant_location,
            path=qdrant_path,
            vector_size=384,
        )
        self.all_child_chunks: List[ChildChunk] = []
        self.child_chunk_map: Dict[str, ChildChunk] = {}
        self.known_doc_ids: Set[str] = set()
        self.doc_entity_map: Dict[str, str] = {}
        self.doc_source_paths: Dict[str, str] = {}
        # Per-user isolated state registries (keyed by authenticated user_id)
        self._user_active_dirs: Dict[str, Path] = {}
        self._user_doc_ids: Dict[str, Set[str]] = {}
        self._user_source_paths: Dict[str, Dict[str, str]] = {}
        self._user_entity_maps: Dict[str, Dict[str, str]] = {}
        self.last_indexed_file_count: int = 0
        self.last_scanned_file_count: int = 0
        self.last_retrieved_contexts: List[RetrievalCandidate] = []

        # Tabular Store & Relational Engine (DuckDB in-process tabular execution)
        self.tabular_store = TabularStore()

        # Pipeline 2: Retrieval & Reranking
        self.rewriter = QueryTransformer()
        self.bm25_searcher: Optional[BM25Searcher] = None
        self.reranker = CrossEncoderReranker()

        # Pipeline 3: Generation & Citation
        self.generator_type = generator_type or config.GENERATOR_PROVIDER
        self.generator: BaseGenerator = get_generator(generator_type=self.generator_type)

        # Tabular Query Engine (using registered tables and active generator)
        self.tabular_engine = TabularQueryEngine(
            tabular_store=self.tabular_store,
            generator=self.generator,
        )

        # Knowledge Gap Detector (Dual-Mode Safety Gating)
        self.gap_detector = KnowledgeGapDetector()

        # Pipeline 4: Verification & Adjudication
        self.claim_extractor = AtomicClaimExtractor()
        self.nli_verifier = DebertaNLIVerifier()
        self.adjudicator = AuditAdjudicator()

        # Pipeline 5: Self-Correction & Sub-Query Decomposition
        self.decomposer = QueryDecomposer()
        self.corrector = SelfCorrector()

        # Database Ledger & Multi-Turn Persistence
        init_db()
        self.db_repo = db_repo or DatabaseRepository()

        # Conversational Query Reformulation
        self.conversational_rewriter = ConversationalQueryRewriter(generator=self.generator)

        # Retrieval Diagnostics & Execution Tracer State
        self.last_route = "Hybrid Narrative"
        self.tracer = global_tracer
        self.last_trace: List[Dict[str, Any]] = []
        self.startup_trace: List[Dict[str, Any]] = []
        self.last_stage_timings_ms: Dict[str, float] = {}
        self._timing_lock = threading.Lock()
        self._pending_conv_rewrite_ms: float = 0.0
        self._stage_query_rewrite_ms: float = 0.0
        self._stage_rerank_ms: float = 0.0

    def _load_vault_state(self) -> Path:
        """Load last active source directory from persistent vault state if valid."""
        default_dir = Path(getattr(config.ingestion, "raw_dir", "data/raw"))
        if self.vault_state_path.is_file():
            try:
                with open(self.vault_state_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                saved = data.get("active_source_dir")
                if saved and Path(saved).exists() and Path(saved).is_dir():
                    return Path(saved)
            except Exception:
                pass
        return default_dir

    def _save_vault_state(self, source_dir: Path) -> None:
        """Persist active source directory atomically to vault_state.json."""
        try:
            self.vault_state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.vault_state_path.with_suffix(".json.tmp")
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump({"active_source_dir": str(source_dir)}, f, indent=2)
            os.replace(tmp_path, self.vault_state_path)
        except Exception as e:
            print(f"[VaultState] Warning: Failed to persist active directory state: {e}")

    @staticmethod
    def _is_scoped_user(user_id: Optional[str]) -> bool:
        """Return True when user_id represents an isolated non-default user account."""
        return bool(user_id and user_id != "default_user")

    @staticmethod
    def _manifest_key(doc_id: str, user_id: Optional[str]) -> str:
        """Namespace incremental manifest keys for isolated user accounts."""
        if user_id and user_id != "default_user":
            return f"{user_id}::{doc_id}"
        return doc_id

    def get_user_active_dir(self, user_id: Optional[str]) -> Optional[Path]:
        """Return the active vault directory for a user (or global active_source_dir for default_user)."""
        if self._is_scoped_user(user_id):
            return self._user_active_dirs.get(str(user_id))
        return self.active_source_dir

    def set_user_active_dir(self, user_id: Optional[str], source_dir: Path) -> None:
        """Set the active vault directory for a specific user."""
        if self._is_scoped_user(user_id):
            self._user_active_dirs[str(user_id)] = source_dir
        else:
            self.active_source_dir = source_dir
            self._save_vault_state(source_dir)

    def get_user_doc_ids(self, user_id: Optional[str]) -> Set[str]:
        """Return indexed doc_ids visible to the given user."""
        if self._is_scoped_user(user_id):
            return self._user_doc_ids.setdefault(str(user_id), set())
        return self.known_doc_ids

    def get_user_source_paths(self, user_id: Optional[str]) -> Dict[str, str]:
        """Return doc_id -> source_path mapping visible to the given user."""
        if self._is_scoped_user(user_id):
            return self._user_source_paths.setdefault(str(user_id), {})
        return self.doc_source_paths

    def _get_user_entity_map(self, user_id: Optional[str]) -> Dict[str, str]:
        """Return doc_entity_map scoped to the given user."""
        if self._is_scoped_user(user_id):
            return self._user_entity_maps.setdefault(str(user_id), {})
        return self.doc_entity_map

    def _drop_tabular_user_tables(self, user_id: str) -> None:
        """Remove only the specified user's tables from the shared TabularStore without touching other tenants."""
        if not hasattr(self, "tabular_store") or self.tabular_store is None:
            return
        store = self.tabular_store
        target_tables = [
            tbl for tbl, tenant in list(store._table_to_tenant.items())
            if tenant[0] == user_id
        ]
        for tbl in target_tables:
            try:
                store.con.execute(f'DROP TABLE IF EXISTS "{tbl}"')
            except Exception:
                try:
                    store.con.execute(f'DROP VIEW IF EXISTS "{tbl}"')
                except Exception:
                    pass
            doc_id = store._table_to_doc.pop(tbl, None)
            store._table_schemas.pop(tbl, None)
            store._table_types.pop(tbl, None)
            store._table_to_tenant.pop(tbl, None)
            store._table_source_types.pop(tbl, None)
            store._table_sheets.pop(tbl, None)
            if doc_id and doc_id in store._doc_to_tables:
                store._doc_to_tables[doc_id] = [t for t in store._doc_to_tables[doc_id] if t != tbl]
                if not store._doc_to_tables[doc_id]:
                    store._doc_to_tables.pop(doc_id, None)

    def _clear_user_index_state(self, user_id: Optional[str], thread_id: Optional[str] = None) -> None:
        """Clear indexed chunks, parents, doc metadata, and DuckDB tables for a single user."""
        if not self._is_scoped_user(user_id):
            for old_doc_id in list(self.known_doc_ids):
                self.local_store.delete_document(old_doc_id, user_id=user_id, thread_id=thread_id)
            if hasattr(self.local_store, "_parent_store"):
                self.local_store._parent_store.clear()
            self.all_child_chunks.clear()
            self.child_chunk_map.clear()
            self.known_doc_ids.clear()
            self.doc_entity_map.clear()
            self.doc_source_paths.clear()
            self.last_retrieved_contexts = []
            self.bm25_searcher = None
            if hasattr(self, "tabular_store") and self.tabular_store is not None:
                self.tabular_store.close()
            self.tabular_store = TabularStore()
            if hasattr(self, "tabular_engine") and self.tabular_engine is not None:
                self.tabular_engine.tabular_store = self.tabular_store
                self.tabular_engine.last_sql = None
                self.tabular_engine.last_rows = []
            if user_id is None or user_id == "default_user":
                self.manifest.invalidate()
            return

        uid = str(user_id)
        for old_doc_id in list(self.get_user_doc_ids(uid)):
            self.local_store.delete_document(old_doc_id, user_id=uid, thread_id=thread_id)
            self.manifest.remove_entry(self._manifest_key(old_doc_id, uid))
        if hasattr(self.local_store, "_parent_store"):
            for pid in [
                pid for pid, parent in list(self.local_store._parent_store.items())
                if getattr(parent, "user_id", None) == uid
            ]:
                self.local_store._parent_store.pop(pid, None)
        self.all_child_chunks = [c for c in self.all_child_chunks if getattr(c, "user_id", None) != uid]
        self.child_chunk_map = {c.chunk_id: c for c in self.all_child_chunks}
        self._user_doc_ids[uid] = set()
        self._user_source_paths[uid] = {}
        self._user_entity_maps[uid] = {}
        self.bm25_searcher = BM25Searcher(self.all_child_chunks) if self.all_child_chunks else None
        self._drop_tabular_user_tables(uid)
        if hasattr(self, "tabular_engine") and self.tabular_engine is not None:
            self.tabular_engine.last_sql = None
            self.tabular_engine.last_rows = []

    def _extract_entity_aliases(self, pages: List[Dict], assigned_doc_id: str) -> List[str]:
        """Extract candidate entity identifiers and document aliases using domain-agnostic NLP filtering."""
        custom_stops = set(config.retrieval.custom_stop_words)
        all_stops = ENGLISH_STOP_WORDS | custom_stops
        aliases = set()

        # Path and token aliases
        for token in re.split(r"[/\\__ -]+", assigned_doc_id):
            t_clean = token.lower().strip()
            if len(t_clean) >= 3 and t_clean not in all_stops and t_clean.isalnum():
                aliases.add(t_clean)

        # Sanitized double-underscore alias
        sanitized_doc_id = assigned_doc_id.replace("/", "__").replace("\\", "__").lower()
        if len(sanitized_doc_id) >= 3 and sanitized_doc_id not in all_stops:
            aliases.add(sanitized_doc_id)

        if pages:
            first_page_text = pages[0].get("raw_text", "")
            lines = [l.strip() for l in first_page_text.split("\n") if l.strip()]

            # Extract from emails (e.g. user@domain.com -> domain keywords)
            emails = re.findall(r"([a-zA-Z0-9_.+-]+)@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+", first_page_text)
            for email in emails:
                for part in re.split(r"[0-9_.]+", email.lower()):
                    if len(part) >= 3 and part not in all_stops and part.isalpha():
                        aliases.add(part)

            # Prominent standalone entity names and titles from header lines
            for line in lines[:5]:
                clean_title_line = re.sub(r"^#+\s*", "", line)
                main_title_part = clean_title_line.split(":")[0].strip()
                # Compound terms and hyphenated phrases (e.g. "Sigma-Hunter" -> "sigma-hunter", "sigma hunter")
                for token in re.findall(r"[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)*", main_title_part):
                    t_lower = token.lower()
                    if len(t_lower) >= 3 and t_lower not in all_stops:
                        aliases.add(t_lower)
                        if "-" in t_lower:
                            aliases.add(t_lower.replace("-", " "))
                            for sub_part in t_lower.split("-"):
                                if len(sub_part) >= 3 and sub_part not in all_stops:
                                    aliases.add(sub_part)

                # Standard author or header tokens
                if not any(c.isdigit() for c in line) and len(line.split()) <= 5:
                    for w in line.split():
                        w_l = w.lower().strip(".,;:()")
                        if len(w_l) >= 3 and w_l not in all_stops and w_l.isalpha():
                            aliases.add(w_l)

        return list(aliases)

    def ingest_document(
        self,
        file_path: str,
        doc_id: Optional[str] = None,
        relative_path: Optional[str] = None,
        folder_hierarchy: Optional[List[str]] = None,
        force_reindex: bool = False,
        user_id: Optional[str] = None,
        thread_id: Optional[str] = None,
    ) -> List[ChildChunk]:
        """Ingest, chunk, embed, and index a document (PDF, Excel .xlsx/.xls, CSV, TXT) with manifest caching and tenant isolation.

        Args:
            file_path: File system path to the document.
            doc_id: Optional unique identifier for the document (defaults to relative stem).
            relative_path: Optional full relative subfolder path.
            folder_hierarchy: Optional list of parent folder categories.
            force_reindex: If True, bypass manifest check and re-index.
            user_id: Optional tenant user_id.
            thread_id: Optional tenant thread_id.

        Returns:
            List of indexed ChildChunk models.
        """
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"Document file not found at: {file_path}")

        try:
            rel = path.relative_to("data/raw")
            computed_doc_id = str(rel.with_suffix("")).replace("\\", "/")
            computed_rel_str = str(rel).replace("\\", "/")
            computed_folders = [p for p in rel.parent.parts if p and p != "."]
        except (ValueError, Exception):
            try:
                rel = path.relative_to("data")
                if rel.parts and rel.parts[0] == "raw" and len(rel.parts) > 1:
                    rel_for_doc = Path(*rel.parts[1:])
                else:
                    rel_for_doc = rel
                computed_doc_id = str(rel_for_doc.with_suffix("")).replace("\\", "/")
                computed_rel_str = str(rel_for_doc).replace("\\", "/")
                computed_folders = [p for p in rel_for_doc.parent.parts if p and p != "."]
            except Exception:
                computed_doc_id = path.stem
                computed_rel_str = path.name
                computed_folders = []

        assigned_doc_id = doc_id or computed_doc_id
        doc_rel_path = relative_path or computed_rel_str
        doc_folders = folder_hierarchy if folder_hierarchy is not None else computed_folders

        # Step 0: Register in TabularStore if tabular file (hydrate DuckDB in-memory tables)
        ext = path.suffix.lower()
        if ext in (".csv", ".tsv", ".xlsx", ".xls"):
            try:
                self.tabular_store.register_table_from_file(
                    path,
                    assigned_doc_id,
                    user_id=user_id,
                    thread_id=thread_id,
                )
            except Exception as e:
                print(f"[TabularStore] Warning: Failed to register {path.name} in DuckDB: {e}")

        # Step 0b: Check Incremental Manifest Fingerprint
        m_key = self._manifest_key(assigned_doc_id, user_id)
        if not force_reindex and self.manifest.is_indexed_and_current(path, m_key):
            print(f"[Ingestion] '{assigned_doc_id}' unchanged (already indexed) -> Skipping.")
            self.get_user_doc_ids(user_id).add(assigned_doc_id)
            self.get_user_source_paths(user_id)[assigned_doc_id] = str(path.resolve())
            return []

        # If document was previously indexed with different content, clear stale points
        self.local_store.delete_document(assigned_doc_id, user_id=user_id, thread_id=thread_id)
        # Clear local child chunks for this doc_id and tenant
        self.all_child_chunks = [
            c for c in self.all_child_chunks
            if not (c.doc_id == assigned_doc_id and (user_id is None or getattr(c, "user_id", None) == user_id))
        ]
        self.child_chunk_map = {
            cid: c for cid, c in self.child_chunk_map.items()
            if not (c.doc_id == assigned_doc_id and (user_id is None or getattr(c, "user_id", None) == user_id))
        }

        # Step 1: Extract pages/sheets via format-specific reader
        pages = read_document(
            path,
            doc_id=assigned_doc_id,
            tabular_store=self.tabular_store,
            user_id=user_id,
            thread_id=thread_id,
        )
        if not pages:
            print(f"Warning: No readable text extracted from {path.name}.")
            return []

        # Extract entity aliases
        entity_aliases = self._extract_entity_aliases(pages, assigned_doc_id)
        for alias in entity_aliases:
            self.doc_entity_map[alias] = assigned_doc_id

        # Step 2: Hierarchical Structural Chunking
        parents, children = create_hierarchical_chunks(
            pages=pages,
            doc_id=assigned_doc_id,
            parent_size=config.chunking.parent_size,
            parent_overlap=config.chunking.parent_overlap,
            child_size=config.chunking.child_size,
            overlap=config.chunking.overlap,
        )

        if not children:
            return []

        # Attach folder hierarchy, relative paths & tenant coordinates to chunk metadata
        for p in parents:
            p.relative_path = doc_rel_path
            p.folder_hierarchy = doc_folders
            p.user_id = user_id
            p.thread_id = thread_id
        for c in children:
            c.relative_path = doc_rel_path
            c.folder_hierarchy = doc_folders
            c.user_id = user_id
            c.thread_id = thread_id

        # Step 3: Embed Dense and Sparse
        child_texts = [child.text for child in children]
        dense_vectors = self.embedder.embed_dense(child_texts)

        for child, vector in zip(children, dense_vectors):
            child.vector = vector
            child.sparse_tokens = self.embedder.tokenize_sparse(child.text)
            self.child_chunk_map[child.chunk_id] = child

        self.all_child_chunks.extend(children)
        self.get_user_doc_ids(user_id).add(assigned_doc_id)
        self.get_user_source_paths(user_id)[assigned_doc_id] = str(path.resolve())

        # Step 4: Index into Qdrant & Parent Cache
        self.local_store.upsert(children, parents=parents)

        # Step 5: Update BM25 Inverted Index
        self.bm25_searcher = BM25Searcher(self.all_child_chunks)

        # Step 6: Record in Manifest
        self.manifest.record_indexed(
            path=path,
            doc_id=self._manifest_key(assigned_doc_id, user_id),
            chunk_count=len(children),
            metadata={"relative_path": doc_rel_path, "folders": doc_folders, "user_id": user_id},
        )

        print(f"Successfully indexed {len(children)} chunks from {path.name} (doc_id: '{assigned_doc_id}').")
        return children

    def ingest_pdf(
        self,
        pdf_path: str,
        doc_id: Optional[str] = None,
        relative_path: Optional[str] = None,
        folder_hierarchy: Optional[List[str]] = None,
        force_reindex: bool = False,
        user_id: Optional[str] = None,
        thread_id: Optional[str] = None,
    ) -> List[ChildChunk]:
        """Backward-compatible alias for ingest_document."""
        return self.ingest_document(
            file_path=pdf_path,
            doc_id=doc_id,
            relative_path=relative_path,
            folder_hierarchy=folder_hierarchy,
            force_reindex=force_reindex,
            user_id=user_id,
            thread_id=thread_id,
        )

    def ingest_directory(
        self,
        directory_path: Optional[Union[str, Path]] = None,
        supported_extensions: Optional[Set[str]] = None,
        force_reindex: bool = False,
        clear_previous: bool = False,
        user_id: Optional[str] = None,
        thread_id: Optional[str] = None,
        raw_dir: Optional[Union[str, Path]] = None,
    ) -> List[ChildChunk]:
        """Recursively discover and ingest all supported document files across subfolders in directory_path with tenant scoping.

        Args:
            directory_path: Target directory path (defaults to active_source_dir if omitted).
            supported_extensions: Optional set of allowed file extensions.
            force_reindex: If True, bypass manifest and re-index all files.
            clear_previous: If True and switching to a different folder, clear stale chunks, BM25, and DuckDB tables.
            user_id: Optional tenant user_id.
            thread_id: Optional tenant thread_id.
            raw_dir: Backward-compatible alias for directory_path.

        Returns:
            List of all indexed ChildChunk models.
        """
        target_raw = directory_path if directory_path is not None else raw_dir
        if target_raw is None:
            target_raw = self.get_user_active_dir(user_id) or self.active_source_dir

        if not str(target_raw).strip():
            raise ValueError("Source directory path cannot be empty.")

        target_path = Path(target_raw).expanduser()
        if not target_path.exists():
            raise FileNotFoundError(f"Source directory does not exist: {target_path}")
        if not target_path.is_dir():
            raise ValueError(f"Source path is not a directory: {target_path}")
        if not os.access(target_path, os.R_OK):
            raise ValueError(f"Source directory is not readable: {target_path}")

        prev_dir = self.get_user_active_dir(user_id)
        try:
            is_different_folder = prev_dir is None or (prev_dir.resolve() != target_path.resolve())
        except Exception:
            is_different_folder = str(prev_dir) != str(target_path)

        if clear_previous and is_different_folder:
            print(f"[Ingestion] Switching vault directory for user '{user_id or 'default'}' from '{prev_dir}' to '{target_path}'; clearing previous index state.")
            self._clear_user_index_state(user_id=user_id, thread_id=thread_id)

        self.set_user_active_dir(user_id, target_path)

        exts = supported_extensions or set(config.ingestion.supported_extensions)
        with self.tracer.trace_step("Document Discovery", "src/pipeline_1_ingestion/reader.py", "discover_raw_documents"):
            discovered = discover_raw_documents(raw_dir=str(target_path), supported_extensions=exts)
        print(f"[Ingestion] Discovered {len(discovered)} document(s) across subfolders in '{target_path}'.")

        if force_reindex:
            print("[Ingestion] Force re-index requested: invalidating manifest cache.")
            self._clear_user_index_state(user_id=user_id, thread_id=thread_id)

        user_docs = self.get_user_doc_ids(user_id)
        user_paths = self.get_user_source_paths(user_id)
        user_entity_map = self._get_user_entity_map(user_id)

        all_indexed: List[ChildChunk] = []
        indexed_count = 0
        skipped_count = 0

        for file_path, doc_id, rel_str, folders in discovered:
            if file_path.suffix.lower() in exts:
                user_paths[doc_id] = str(file_path.resolve())
                # Ensure tabular file is registered in DuckDB in-memory store
                if file_path.suffix.lower() in (".csv", ".tsv", ".xlsx", ".xls"):
                    try:
                        self.tabular_store.register_table_from_file(
                            file_path,
                            doc_id,
                            user_id=user_id,
                            thread_id=thread_id,
                        )
                    except Exception as e:
                        print(f"[TabularStore] Warning: Failed to register {file_path.name} in DuckDB: {e}")

                m_key = self._manifest_key(doc_id, user_id)
                if not force_reindex and self.manifest.is_indexed_and_current(file_path, m_key):
                    print(f"[Ingestion] '{doc_id}' unchanged (already indexed) -> Skipping.")
                    user_docs.add(doc_id)
                    skipped_count += 1
                    if file_path.suffix.lower() == ".pdf":
                        try:
                            pdf_pages = extract_pdf_pages(
                                str(file_path),
                                doc_id=doc_id,
                                tabular_store=self.tabular_store,
                                user_id=user_id,
                                thread_id=thread_id,
                            )
                            if pdf_pages:
                                for alias in self._extract_entity_aliases(pdf_pages, doc_id):
                                    user_entity_map[alias] = doc_id
                        except Exception:
                            for alias in self._extract_entity_aliases([], doc_id):
                                user_entity_map[alias] = doc_id
                    else:
                        for alias in self._extract_entity_aliases([], doc_id):
                            user_entity_map[alias] = doc_id
                else:
                    chunks = self.ingest_document(
                        str(file_path),
                        doc_id=doc_id,
                        relative_path=rel_str,
                        folder_hierarchy=folders,
                        force_reindex=force_reindex,
                        user_id=user_id,
                        thread_id=thread_id,
                    )
                    all_indexed.extend(chunks)
                    indexed_count += 1

        # If any files were skipped or in-memory chunks are empty, hydrate from persistent vector store
        has_user_chunks = any(
            (getattr(c, "user_id", None) == user_id) if self._is_scoped_user(user_id) else True
            for c in self.all_child_chunks
        )
        if (skipped_count > 0 or not has_user_chunks) and not (clear_previous and is_different_folder and len(discovered) == 0):
            stored_chunks = self.local_store.load_all_child_chunks(user_id=user_id, thread_id=thread_id)
            if self._is_scoped_user(user_id):
                stored_chunks = [c for c in stored_chunks if getattr(c, "user_id", None) == str(user_id)]
            if stored_chunks:
                if self._is_scoped_user(user_id):
                    uid = str(user_id)
                    other_chunks = [c for c in self.all_child_chunks if getattr(c, "user_id", None) != uid]
                    self.all_child_chunks = other_chunks + stored_chunks
                    self.child_chunk_map = {c.chunk_id: c for c in self.all_child_chunks}
                else:
                    self.all_child_chunks = stored_chunks
                    self.child_chunk_map = {c.chunk_id: c for c in stored_chunks}

                for c in stored_chunks:
                    user_docs.add(c.doc_id)
                    if c.doc_id not in user_paths:
                        if c.relative_path:
                            user_paths[c.doc_id] = str((target_path / c.relative_path).resolve())
                        else:
                            user_paths[c.doc_id] = c.doc_id
                if self.bm25_searcher is None:
                    self.bm25_searcher = BM25Searcher(self.all_child_chunks)
                else:
                    self.bm25_searcher.index_documents(self.all_child_chunks)
                print(f"[State Hydration] Hydrated {len(stored_chunks)} chunks and BM25 index from persistent vector store.")
        elif self.bm25_searcher is None and len(self.all_child_chunks) > 0:
            self.bm25_searcher = BM25Searcher(self.all_child_chunks)

        self.last_indexed_file_count = indexed_count
        self.last_scanned_file_count = len(discovered)
        print(f"[Ingestion] Ingestion summary: {len(discovered)} scanned, {indexed_count} indexed/re-indexed, {skipped_count} unchanged.")
        self.startup_trace = self.tracer.get_trace()
        return all_indexed

    def _get_user_corpus_vocab(self, user_id: Optional[str] = None) -> List[str]:
        """Collect distinct alpha tokens from chunks accessible to the given user for fuzzy BM25 fallback."""
        vocab: Set[str] = set()
        for chunk in self.all_child_chunks:
            chunk_uid = getattr(chunk, "user_id", None)
            if user_id is not None and chunk_uid is not None and chunk_uid != user_id:
                continue
            for tok in re.findall(r"[a-zA-Z]{4,}", (chunk.text or "").lower()):
                vocab.add(tok)
        return sorted(vocab)

    def _search_sparse_with_expansion(
        self,
        clean_query: str,
        top_k: int,
        doc_filter: Optional[Union[str, List[str]]],
        user_id: Optional[str] = None,
        thread_id: Optional[str] = None,
    ) -> Tuple[str, List[Tuple[str, int, float]]]:
        """Run query expansion and sparse BM25 search, retrying with corpus fuzzy matching when BM25 score is low."""
        doc_ids = list(self.get_user_doc_ids(user_id))
        expanded_q = expand_query_terms(clean_query, indexed_doc_ids=doc_ids)
        tokens = [t.lower() for t in re.findall(r"\b\w+\b", expanded_q) if t.strip()]

        if not self.bm25_searcher or not tokens:
            return expanded_q, []

        sparse_ranks = self.bm25_searcher.search(
            tokens,
            top_k=top_k,
            doc_filter=doc_filter,
            user_id=user_id,
            thread_id=thread_id,
        )
        max_bm25 = max((score for _, _, score in sparse_ranks), default=0.0)
        if max_bm25 <= 0.5:
            corpus_vocab = self._get_user_corpus_vocab(user_id=user_id)
            fuzzy_q = expand_query_terms(clean_query, indexed_doc_ids=doc_ids, extra_vocab=corpus_vocab)
            if fuzzy_q != expanded_q:
                expanded_q = fuzzy_q
                fuzzy_tokens = [t.lower() for t in re.findall(r"\b\w+\b", fuzzy_q) if t.strip()]
                sparse_ranks = self.bm25_searcher.search(
                    fuzzy_tokens,
                    top_k=top_k,
                    doc_filter=doc_filter,
                    user_id=user_id,
                    thread_id=thread_id,
                )
        return expanded_q, sparse_ranks

    def _execute_sub_query(
        self,
        sub_q: str,
        top_k: int,
        user_id: Optional[str] = None,
        thread_id: Optional[str] = None,
    ) -> Tuple[List[RetrievalCandidate], List[Tuple[str, int, float]], List[Tuple[str, int, float]]]:
        """Execute concurrent tabular check, dense search, and sparse search for an individual sub-query."""
        sub_tabular_cands: List[RetrievalCandidate] = []
        if self.tabular_engine.is_tabular_query(sub_q, user_id=user_id, thread_id=thread_id):
            try:
                sub_tabular_cands = self.tabular_engine.query(sub_q, user_id=user_id, thread_id=thread_id)
            except Exception as e:
                print(f"[TabularEngine] Sub-query execution error: {e}")

        sub_doc_filter, sub_matched_entities = self.rewriter.extract_doc_filter(
            sub_q,
            list(self.get_user_doc_ids(user_id)),
            doc_entity_map=self._get_user_entity_map(user_id),
        )
        sub_clean_q = self.rewriter.transform(sub_q, entities_to_strip=sub_matched_entities)
        expanded_sub_q, sparse_ranks = self._search_sparse_with_expansion(
            sub_clean_q,
            top_k=top_k,
            doc_filter=sub_doc_filter,
            user_id=user_id,
            thread_id=thread_id,
        )

        dense_ranks: List[Tuple[str, int, float]] = []
        if self.all_child_chunks or (self.local_store and self.local_store.client):
            dense_ranks = retrieve_dense(
                expanded_sub_q,
                self.embedder,
                self.local_store.client,
                top_k=top_k,
                doc_filter=sub_doc_filter,
                user_id=user_id,
                thread_id=thread_id,
            )

        return sub_tabular_cands, dense_ranks, sparse_ranks

    def _retrieve_narrative(
        self,
        user_query: str,
        user_id: Optional[str] = None,
        thread_id: Optional[str] = None,
    ) -> List[RetrievalCandidate]:
        """Execute hybrid dense-sparse retrieval, RRF fusion, and cross-encoder reranking on narrative chunks.

        Args:
            user_query: User search query.
            user_id: Optional tenant user identifier for isolation.
            thread_id: Optional session thread identifier for isolation.

        Returns:
            List of reranked RetrievalCandidate models.
        """
        top_k_dense = config.retrieval.top_k_dense
        with self.tracer.trace_step("Query Analysis", "src/pipeline_2_retrieval/rewriter.py", "rewrite_query"):
            t_qrw = time.perf_counter()
            doc_filter, matched_entities = self.rewriter.extract_doc_filter(
                user_query,
                list(self.get_user_doc_ids(user_id)),
                doc_entity_map=self._get_user_entity_map(user_id),
            )
            clean_query = self.rewriter.transform(user_query, entities_to_strip=matched_entities)
            with self._timing_lock:
                self._stage_query_rewrite_ms += (time.perf_counter() - t_qrw) * 1000.0

        dense_results: List[Tuple[str, int, float]] = []
        sparse_results: List[Tuple[str, int, float]] = []

        with self.tracer.trace_step("Dense/Sparse Search", "src/pipeline_2_retrieval/search_dense.py", "search"):
            expanded_query, sparse_results = self._search_sparse_with_expansion(
                clean_query,
                top_k=top_k_dense,
                doc_filter=doc_filter,
                user_id=user_id,
                thread_id=thread_id,
            )
            if self.all_child_chunks or (self.local_store and self.local_store.client):
                dense_results = retrieve_dense(
                    expanded_query,
                    self.embedder,
                    self.local_store.client,
                    top_k=top_k_dense,
                    doc_filter=doc_filter,
                    user_id=user_id,
                    thread_id=thread_id,
                )

        with self.tracer.trace_step("Rank Fusion", "src/pipeline_2_retrieval/fusion.py", "fuse_rankings"):
            is_comp = is_comparative_or_multi_entity_query(user_query, matched_entities=matched_entities)
            fused_candidates = apply_rrf(
                dense_ranks=dense_results,
                sparse_ranks=sparse_results,
                k=config.retrieval.rrf_k,
                top_n=top_k_dense,
                child_chunk_map=self.child_chunk_map,
                query=clean_query,
                is_comparative=is_comp,
                doc_filter=doc_filter,
                user_id=user_id,
                thread_id=thread_id,
            )
            candidate_cids = [cid for cid, _ in fused_candidates]

        with self.tracer.trace_step("Reranking", "src/pipeline_2_retrieval/reranker.py", "rerank"):
            t_rerank = time.perf_counter()
            reranked = self.reranker.rerank_and_resolve(
                query=clean_query,
                candidate_child_ids=candidate_cids,
                child_chunk_map=self.child_chunk_map,
                local_store=self.local_store,
                top_k=config.retrieval.top_k_rerank,
                doc_filter=doc_filter,
                is_comparative=is_comp,
                user_id=user_id,
                thread_id=thread_id,
            )
            with self._timing_lock:
                self._stage_rerank_ms += (time.perf_counter() - t_rerank) * 1000.0
            return reranked

    def retrieve(
        self,
        user_query: str,
        user_id: Optional[str] = None,
        thread_id: Optional[str] = None,
    ) -> List[RetrievalCandidate]:
        """Retrieve relevant context candidates across relational tabular and narrative documents using concurrent execution.

        Args:
            user_query: Natural language query string.
            user_id: Optional tenant user identifier for isolation.
            thread_id: Optional session thread identifier for isolation.

        Returns:
            List of RetrievalCandidate models.
        """
        if not user_query or not user_query.strip():
            return []

        # 1. Multi-Faceted Query Decomposition
        t_decomp = time.perf_counter()
        sub_queries = self.decomposer.decompose(user_query)
        with self._timing_lock:
            self._stage_query_rewrite_ms += (time.perf_counter() - t_decomp) * 1000.0
        top_k_dense = config.retrieval.top_k_dense
        top_k_rerank = config.retrieval.top_k_rerank
        max_per_doc = config.retrieval.max_chunks_per_doc or 3

        # Branch A: Multi-Faceted Compound Queries (Parallel Retrieval & Round-Robin Allocation)
        if len(sub_queries) > 1:
            sub_results: List[List[RetrievalCandidate]] = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
                def _fetch_sub_intent(sq: str) -> List[RetrievalCandidate]:
                    if self.tabular_engine.is_tabular_query(sq, user_id=user_id, thread_id=thread_id):
                        try:
                            tab = self.tabular_engine.query(sq, user_id=user_id, thread_id=thread_id)
                            if tab:
                                return tab
                        except Exception as ex:
                            print(f"[TabularEngine] Sub-query error: {ex}")
                    return self._retrieve_narrative(sq, user_id=user_id, thread_id=thread_id)

                futures = {executor.submit(_fetch_sub_intent, sq): sq for sq in sub_queries}
                for future in concurrent.futures.as_completed(futures):
                    try:
                        cands = future.result()
                        if cands:
                            sub_results.append(cands)
                    except Exception as e:
                        sq_name = futures[future]
                        print(f"[ConcurrentRetrieval] Error executing sub-query '{sq_name}': {e}")

            # Interleave / Round-Robin selection guarantees each sub-query contributes its top match
            merged_candidates: List[RetrievalCandidate] = []
            seen_ids: Set[str] = set()
            doc_counts: Dict[str, int] = {}

            max_depth = max((len(r) for r in sub_results), default=0)
            for depth in range(max_depth):
                for r_list in sub_results:
                    if depth < len(r_list):
                        cand = r_list[depth]
                        cid = cand.parent_id or cand.text
                        d_id = cand.doc_id
                        if cid not in seen_ids and doc_counts.get(d_id, 0) < max_per_doc:
                            seen_ids.add(cid)
                            doc_counts[d_id] = doc_counts.get(d_id, 0) + 1
                            merged_candidates.append(cand)
                            if len(merged_candidates) >= top_k_rerank:
                                return merged_candidates

            # Backfill if quota restrictions leave available top-k slots unfilled
            if len(merged_candidates) < top_k_rerank:
                for r_list in sub_results:
                    for cand in r_list:
                        cid = cand.parent_id or cand.text
                        if cid not in seen_ids:
                            seen_ids.add(cid)
                            merged_candidates.append(cand)
                            if len(merged_candidates) >= top_k_rerank:
                                self.last_route = "DuckDB SQL | Hybrid Narrative" if any(c.match_type == "tabular_sql" for c in merged_candidates) else "Hybrid Narrative"
                                return merged_candidates

            self.last_route = "DuckDB SQL | Hybrid Narrative" if any(c.match_type == "tabular_sql" for c in merged_candidates) else "Hybrid Narrative"
            return merged_candidates[:top_k_rerank]

        with self.tracer.trace_step("Query Analysis", "src/pipeline_2_retrieval/rewriter.py", "rewrite_query"):
            t_qrw = time.perf_counter()
            doc_filter, matched_entities = self.rewriter.extract_doc_filter(
                user_query,
                list(self.get_user_doc_ids(user_id)),
                doc_entity_map=self._get_user_entity_map(user_id),
            )
            clean_query = self.rewriter.transform(user_query, entities_to_strip=matched_entities)
            with self._timing_lock:
                self._stage_query_rewrite_ms += (time.perf_counter() - t_qrw) * 1000.0

        is_comp = is_comparative_or_multi_entity_query(user_query, matched_entities=matched_entities)
        # Check tabular intent first (if pure relational tabular query, execute directly)
        is_tabular = self.tabular_engine.is_tabular_query(user_query, user_id=user_id, thread_id=thread_id)
        if is_tabular and not is_comp:
            try:
                tab_candidates = self.tabular_engine.query(user_query, user_id=user_id, thread_id=thread_id)
                if tab_candidates:
                    self.last_route = "DuckDB SQL"
                    return tab_candidates
            except Exception as e:
                print(f"[TabularEngine] Query execution failed: {e}. Falling back to narrative search.")

        all_tabular_candidates: List[RetrievalCandidate] = []
        all_dense_ranks: List[Tuple[str, int, float]] = []
        all_sparse_ranks: List[Tuple[str, int, float]] = []

        # Execute dense, sparse, and tabular checks concurrently
        with self.tracer.trace_step("Dense/Sparse Search", "src/pipeline_2_retrieval/search_dense.py", "search"):
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
                fut = executor.submit(self._execute_sub_query, user_query, top_k_dense, user_id, thread_id)
                tab_cands, dense_r, sparse_r = fut.result()
                all_tabular_candidates.extend(tab_cands)
                all_dense_ranks.extend(dense_r)
                all_sparse_ranks.extend(sparse_r)

        # Thread-safe quota deduplication of tabular candidates
        deduped_tabular: List[RetrievalCandidate] = []
        seen_tabular_ids: Set[str] = set()
        for cand in all_tabular_candidates:
            cid = cand.parent_id or cand.text
            if cid not in seen_tabular_ids:
                seen_tabular_ids.add(cid)
                deduped_tabular.append(cand)

        # Reciprocal Rank Fusion on narrative dense/sparse ranks
        narrative_candidates: List[RetrievalCandidate] = []
        if all_dense_ranks or all_sparse_ranks:
            with self.tracer.trace_step("Rank Fusion", "src/pipeline_2_retrieval/fusion.py", "fuse_rankings"):
                fused_candidates = apply_rrf(
                    dense_ranks=all_dense_ranks,
                    sparse_ranks=all_sparse_ranks,
                    k=config.retrieval.rrf_k,
                    top_n=top_k_dense,
                    child_chunk_map=self.child_chunk_map,
                    query=clean_query,
                    is_comparative=is_comp,
                    doc_filter=doc_filter,
                    user_id=user_id,
                    thread_id=thread_id,
                )
                candidate_cids = [cid for cid, _ in fused_candidates]

            # Cross-Encoder Reranking and Neighbor Expansion
            with self.tracer.trace_step("Reranking", "src/pipeline_2_retrieval/reranker.py", "rerank"):
                t_rerank = time.perf_counter()
                narrative_candidates = self.reranker.rerank_and_resolve(
                    query=clean_query,
                    candidate_child_ids=candidate_cids,
                    child_chunk_map=self.child_chunk_map,
                    local_store=self.local_store,
                    top_k=top_k_rerank,
                    doc_filter=doc_filter,
                    is_comparative=is_comp,
                    user_id=user_id,
                    thread_id=thread_id,
                )
                with self._timing_lock:
                    self._stage_rerank_ms += (time.perf_counter() - t_rerank) * 1000.0

        # Guard against single-token filename/image lockouts (e.g. "transformer.png" shadowing paper PDF):
        # if scoped retrieval returned weak or insufficient evidence, widen to global unconstrained search.
        max_scoped_score = max((c.score for c in narrative_candidates), default=-10.0)
        if doc_filter and (not narrative_candidates or max_scoped_score < 0.5 or (len(narrative_candidates) == 1 and max_scoped_score < 2.5)):
            global_query = self.rewriter.transform(user_query)
            expanded_global_q, g_sparse = self._search_sparse_with_expansion(
                global_query,
                top_k=top_k_dense,
                doc_filter=None,
                user_id=user_id,
                thread_id=thread_id,
            )
            g_dense: List[Tuple[str, int, float]] = []
            if self.all_child_chunks or (self.local_store and self.local_store.client):
                g_dense = retrieve_dense(
                    expanded_global_q,
                    self.embedder,
                    self.local_store.client,
                    top_k=top_k_dense,
                    doc_filter=None,
                    user_id=user_id,
                    thread_id=thread_id,
                )
            if g_dense or g_sparse:
                g_fused = apply_rrf(
                    dense_ranks=g_dense,
                    sparse_ranks=g_sparse,
                    k=config.retrieval.rrf_k,
                    top_n=top_k_dense,
                    child_chunk_map=self.child_chunk_map,
                    query=global_query,
                    is_comparative=is_comp,
                    doc_filter=None,
                    user_id=user_id,
                    thread_id=thread_id,
                )
                g_cids = [cid for cid, _ in g_fused]
                g_reranked = self.reranker.rerank_and_resolve(
                    query=global_query,
                    candidate_child_ids=g_cids,
                    child_chunk_map=self.child_chunk_map,
                    local_store=self.local_store,
                    top_k=top_k_rerank,
                    doc_filter=None,
                    is_comparative=is_comp,
                    user_id=user_id,
                    thread_id=thread_id,
                )
                if g_reranked and max((c.score for c in g_reranked), default=-10.0) > max_scoped_score:
                    narrative_candidates = g_reranked

        # Merge candidates: tabular candidates + narrative candidates
        if deduped_tabular and narrative_candidates:
            self.last_route = "DuckDB SQL | Hybrid Narrative"
            merged = deduped_tabular + narrative_candidates
            return merged[:max(top_k_rerank, len(deduped_tabular))]
        elif deduped_tabular:
            self.last_route = "DuckDB SQL"
            return deduped_tabular[:15]
        else:
            self.last_route = "Hybrid Narrative"
            return narrative_candidates

    def _finalize_stage_timings(
        self,
        report: TrustAuditReport,
        rewrite_ms: float,
        retrieve_ms: float,
        rerank_ms: float,
        generate_ms: float,
        verify_ms: float,
        self_correct_ms: float,
        total_ms: float,
    ) -> TrustAuditReport:
        """Attach rounded stage_timings_ms to TrustAuditReport and print compact [Trace] summary."""
        stage_timings_ms: Dict[str, float] = {
            "rewrite": round(float(rewrite_ms), 1),
            "retrieve": round(float(retrieve_ms), 1),
            "rerank": round(float(rerank_ms), 1),
            "generate": round(float(generate_ms), 1),
            "verify": round(float(verify_ms), 1),
            "self_correct": round(float(self_correct_ms), 1),
            "total": round(float(total_ms), 1),
        }
        report.stage_timings_ms = stage_timings_ms
        self.last_stage_timings_ms = stage_timings_ms
        self.last_trace = self.tracer.get_trace()
        print(
            "[Trace] "
            f"rewrite={stage_timings_ms['rewrite']:.1f}ms "
            f"retrieve={stage_timings_ms['retrieve']:.1f}ms "
            f"rerank={stage_timings_ms['rerank']:.1f}ms "
            f"generate={stage_timings_ms['generate']:.1f}ms "
            f"verify={stage_timings_ms['verify']:.1f}ms "
            f"self_correct={stage_timings_ms['self_correct']:.1f}ms "
            f"total={stage_timings_ms['total']:.1f}ms"
        )
        return report

    def ask(
        self,
        user_query: str,
        user_id: Optional[str] = None,
        thread_id: Optional[str] = None,
    ) -> TrustAuditReport:
        """Process a user query with dynamic scope routing, neighbor expansion, and NLI verification.

        Args:
            user_query: Raw user search query.
            user_id: Optional tenant user identifier for isolation.
            thread_id: Optional session thread identifier for isolation.

        Returns:
            TrustAuditReport containing draft text, per-claim audits, safety action, and stage_timings_ms.
        """
        t_total_start = time.perf_counter()
        conv_rewrite_ms = float(getattr(self, "_pending_conv_rewrite_ms", 0.0) or 0.0)
        self._pending_conv_rewrite_ms = 0.0
        self._stage_query_rewrite_ms = 0.0
        self._stage_rerank_ms = 0.0

        self.tracer.clear()

        # Turn-level state isolation: reset tabular engine state and route for this query
        if hasattr(self, "tabular_engine") and self.tabular_engine is not None:
            self.tabular_engine.last_sql = None
            self.tabular_engine.last_rows = []
        self.last_route = "Hybrid Narrative"

        if not user_query or not user_query.strip():
            empty_report = TrustAuditReport(
                draft_text="",
                faithfulness_score=1.0,
                has_contradiction=False,
                action="PASS",
                audits=[],
                grounding_mode=GroundingMode.CLOSED_WORLD,
                trust_score=1.0,
                verdict="PASS",
                source_attribution="EMPTY_QUERY",
            )
            return self._finalize_stage_timings(
                empty_report,
                rewrite_ms=conv_rewrite_ms,
                retrieve_ms=0.0,
                rerank_ms=0.0,
                generate_ms=0.0,
                verify_ms=0.0,
                self_correct_ms=0.0,
                total_ms=(time.perf_counter() - t_total_start) * 1000.0 + conv_rewrite_ms,
            )

        # 1. Execute Unified Retrieval (Tabular + Narrative Fusion with Sub-Query Decomp)
        t_retrieve_start = time.perf_counter()
        top_contexts = self.retrieve(user_query, user_id=user_id, thread_id=thread_id)
        retrieve_wall_ms = (time.perf_counter() - t_retrieve_start) * 1000.0
        self.last_retrieved_contexts = top_contexts

        rewrite_ms = conv_rewrite_ms + self._stage_query_rewrite_ms
        rerank_ms = self._stage_rerank_ms
        retrieve_ms = max(0.0, retrieve_wall_ms - min(self._stage_query_rewrite_ms + rerank_ms, retrieve_wall_ms))

        # Dynamic Knowledge Gap Detection & Dual-Mode Routing
        gap_detected, gap_reason = self.gap_detector.detect_gap(user_query, top_contexts)

        draft_text = ""
        generate_ms = 0.0
        if not gap_detected:
            t_gen_start = time.perf_counter()
            # 2. Taxonomy-Strict Prompt Construction & Context Compaction
            with self.tracer.trace_step("Context Compaction", "src/pipeline_3_generation/compaction.py", "compact"):
                prompt = build_rag_prompt(
                    query=user_query.strip(),
                    contexts=top_contexts,
                    max_context_chars=getattr(config.generation, "max_context_chars", 8000),
                )

            # 3. Closed-World Draft Generation
            with self.tracer.trace_step("Answer Generation", "src/pipeline_3_generation/generator.py", "generate_answer"):
                draft_text = self.generator.generate_answer(prompt)

            # Check if closed-world generator outputs an uninformative refusal response
            if self.gap_detector.is_refusal_response(draft_text, query=user_query, contexts=top_contexts):
                gap_detected = True
                gap_reason = "CLOSED_WORLD_REFUSAL"
            generate_ms += (time.perf_counter() - t_gen_start) * 1000.0

        if gap_detected:
            # Open-World Fallback Mode
            t_ow_start = time.perf_counter()
            with self.tracer.trace_step("Open-World Generation", "src/pipeline_3_generation/generator.py", "generate_open_world"):
                open_world_draft = self.generator.generate_open_world(user_query)
            generate_ms += (time.perf_counter() - t_ow_start) * 1000.0

            audit_report = TrustAuditReport(
                draft_text=open_world_draft,
                faithfulness_score=0.0,
                has_contradiction=False,
                action="UNVERIFIED_OPEN_WORLD",
                audits=[],
                grounding_mode=GroundingMode.OPEN_WORLD_FALLBACK,
                trust_score=0.0,
                verdict="UNVERIFIED_OPEN_WORLD",
                source_attribution="OPEN_WORLD_GENERAL_KNOWLEDGE",
                gap_reason=gap_reason,
            )
            return self._finalize_stage_timings(
                audit_report,
                rewrite_ms=rewrite_ms,
                retrieve_ms=retrieve_ms,
                rerank_ms=rerank_ms,
                generate_ms=generate_ms,
                verify_ms=0.0,
                self_correct_ms=0.0,
                total_ms=(time.perf_counter() - t_total_start) * 1000.0 + conv_rewrite_ms,
            )

        # 4-7. Citation Validation, Claim Extraction, Premise Mapping & NLI Adjudication
        t_verify_start = time.perf_counter()
        generated_draft = validate_and_parse_citations(
            draft_text=draft_text,
            max_valid_doc_id=len(top_contexts),
        )

        default_section = top_contexts[0].section_name if top_contexts else None
        claims = self.claim_extractor.extract_claims(generated_draft, default_section=default_section)

        context_map: Dict[str, Any] = {
            f"Doc-{idx}": context
            for idx, context in enumerate(top_contexts, start=1)
        }

        with self.tracer.trace_step("NLI Verification", "src/pipeline_4_verification/adjudicator.py", "verify"):
            audit_report = self.adjudicator.verify(
                claims=claims,
                context_map=context_map,
                nli_verifier=self.nli_verifier,
                draft_text=draft_text,
                contexts=top_contexts,
            )
        verify_ms = (time.perf_counter() - t_verify_start) * 1000.0

        # 8. Automated Self-Correction Rewrite Loop (1-pass) with Selective Claim Pruning
        t_correct_start = time.perf_counter()
        audit_report = self.corrector.correct(
            query=user_query,
            draft_text=draft_text,
            audit_report=audit_report,
            top_contexts=top_contexts,
            generator=self.generator,
            claim_extractor=self.claim_extractor,
            adjudicator=self.adjudicator,
            nli_verifier=self.nli_verifier,
            context_map=context_map,
            default_section=default_section,
        )
        self_correct_ms = (time.perf_counter() - t_correct_start) * 1000.0

        # Check if corrected draft is an uninformative refusal response
        if self.gap_detector.is_refusal_response(audit_report.draft_text):
            t_ow_post = time.perf_counter()
            with self.tracer.trace_step("Open-World Generation", "src/pipeline_3_generation/generator.py", "generate_open_world"):
                open_world_draft = self.generator.generate_open_world(user_query)
            generate_ms += (time.perf_counter() - t_ow_post) * 1000.0
            audit_report = TrustAuditReport(
                draft_text=open_world_draft,
                faithfulness_score=0.0,
                has_contradiction=False,
                action="UNVERIFIED_OPEN_WORLD",
                audits=[],
                grounding_mode=GroundingMode.OPEN_WORLD_FALLBACK,
                trust_score=0.0,
                verdict="UNVERIFIED_OPEN_WORLD",
                source_attribution="OPEN_WORLD_GENERAL_KNOWLEDGE",
                gap_reason="CLOSED_WORLD_REFUSAL",
            )
            return self._finalize_stage_timings(
                audit_report,
                rewrite_ms=rewrite_ms,
                retrieve_ms=retrieve_ms,
                rerank_ms=rerank_ms,
                generate_ms=generate_ms,
                verify_ms=verify_ms,
                self_correct_ms=self_correct_ms,
                total_ms=(time.perf_counter() - t_total_start) * 1000.0 + conv_rewrite_ms,
            )

        # 9. Enrich Audit Report with Exact Provenance Lineage Coordinates
        provenance_map: Dict[str, ProvenanceCoordinate] = {}
        for idx, context in enumerate(top_contexts, start=1):
            doc_key = f"Doc-{idx}"
            if hasattr(context, "provenance") and context.provenance is not None:
                provenance_map[doc_key] = context.provenance
            else:
                provenance_map[doc_key] = ProvenanceCoordinate(
                    doc_id=context.doc_id,
                    source_type="pdf" if getattr(context, "bbox", None) else "text",
                    page=context.page_number,
                    section_name=context.section_name,
                    bbox=getattr(context, "bbox", None),
                    snippet=context.text[:200] if context.text else None,
                )
        audit_report.provenance_map = provenance_map

        # 10. Record Closed-World Grounding State and Trust Metrics
        audit_report.grounding_mode = GroundingMode.CLOSED_WORLD
        audit_report.trust_score = audit_report.faithfulness_score
        audit_report.verdict = audit_report.action
        audit_report.source_attribution = "INTERNAL_DOCUMENT_VAULT"
        audit_report.gap_reason = None
        audit_report.route = self.last_route
        if self.last_route == "DuckDB SQL":
            audit_report.sql_query = getattr(self.tabular_engine, "last_sql", None)
            audit_report.tabular_results = getattr(self.tabular_engine, "last_rows", None)
        else:
            audit_report.sql_query = None
            audit_report.tabular_results = None

        return self._finalize_stage_timings(
            audit_report,
            rewrite_ms=rewrite_ms,
            retrieve_ms=retrieve_ms,
            rerank_ms=rerank_ms,
            generate_ms=generate_ms,
            verify_ms=verify_ms,
            self_correct_ms=self_correct_ms,
            total_ms=(time.perf_counter() - t_total_start) * 1000.0 + conv_rewrite_ms,
        )

    def chat(
        self,
        user_query: str,
        user_id: str,
        thread_id: str,
    ) -> TrustAuditReport:
        """Process a conversational multi-turn query with coreference reformulation and ledger persistence.

        Args:
            user_query: Natural language query or follow-up from user.
            user_id: Tenant user identifier.
            thread_id: Conversational thread session identifier.

        Returns:
            TrustAuditReport containing draft text, per-claim audits, and safety action.

        Raises:
            ValueError: If user_id or thread_id is missing or empty.
        """
        if not user_id or not str(user_id).strip():
            raise ValueError("user_id must be provided for conversational chat.")
        if not thread_id or not str(thread_id).strip():
            raise ValueError("thread_id must be provided for conversational chat.")

        clean_user_id = str(user_id).strip()
        clean_thread_id = str(thread_id).strip()

        if not user_query or not user_query.strip():
            return TrustAuditReport(
                draft_text="",
                faithfulness_score=1.0,
                has_contradiction=False,
                action="PASS",
                audits=[],
            )

        # 1. Ensure user and thread exist in database ledger
        user = self.db_repo.get_user_by_id(clean_user_id)
        if not user:
            user = self.db_repo.create_user(
                email=f"{clean_user_id}@tenant.trustrag",
                password="tenant_default_password",
                full_name=f"Tenant {clean_user_id}",
                user_id=clean_user_id,
            )

        thread = self.db_repo.get_thread(clean_thread_id, clean_user_id)
        if not thread:
            thread = self.db_repo.create_thread(
                user_id=clean_user_id,
                title=user_query[:50],
                thread_id=clean_thread_id,
            )

        # 2. Fetch recent message history for thread_id
        raw_messages = self.db_repo.get_thread_messages(clean_thread_id, clean_user_id, limit=6)
        chat_history = [{"role": m.role, "content": m.content} for m in raw_messages]

        # 3. Log the incoming user message
        self.db_repo.add_message(
            thread_id=clean_thread_id,
            user_id=clean_user_id,
            role="user",
            content=user_query,
        )

        # 4. Invoke ConversationalQueryRewriter to produce standalone search query
        t_conv_rw = time.perf_counter()
        standalone_query = self.conversational_rewriter.rewrite_query(user_query, chat_history)
        self._pending_conv_rewrite_ms = (time.perf_counter() - t_conv_rw) * 1000.0

        # 5. Execute unified retrieval, prompt construction, and verification via ask()
        try:
            report = self.ask(standalone_query, user_id=clean_user_id, thread_id=clean_thread_id)
        finally:
            self._pending_conv_rewrite_ms = 0.0

        # 6. Log final assistant response and its full audit report into database ledger
        self.db_repo.add_message(
            thread_id=clean_thread_id,
            user_id=clean_user_id,
            role="assistant",
            content=report.draft_text,
            citations=self.last_retrieved_contexts,
            audit_report=report,
        )

        return report

    def close(self) -> None:
        """Close storage handles and clean up pipeline resources."""
        if hasattr(self, "tabular_store") and self.tabular_store is not None:
            self.tabular_store.close()
        if hasattr(self, "local_store") and self.local_store is not None:
            self.local_store.close()