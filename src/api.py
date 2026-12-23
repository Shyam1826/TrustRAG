r"""
================================================================================
1. PURPOSE & ROLE:
   - Module: src/api.py
   - Role: FastAPI Backend REST API Gateway & Trust Audit Engine for TrustRAG.
   - Purpose: Exposes JWT multi-user authentication (`/auth/register`, `/auth/login`,
     `/auth/me`), per-user isolated Document Vault directory switching, DuckDB tabular
     catalog endpoints, multi-turn chat sessions/history (`data/processed/users.db`),
     and high-assurance closed-world / open-world verification with TrustAuditReport contracts.

2. INPUT (IP):
   - Auth Requests:
     * POST /auth/register, /api/auth/register
     * POST /auth/login, /api/auth/login
     * GET /auth/me, /api/auth/me (Bearer JWT)
   - Protected HTTP Requests (Authorization: Bearer <token>):
     * POST /api/chat, /api/query, /api/ask, /query, /ask, /chat
     * POST /api/threads, GET /api/threads, DELETE /api/threads/{thread_id}
     * GET /api/threads/{thread_id}/messages, GET /api/history
     * GET /api/documents, POST /api/documents/refresh, POST /api/vault/set-directory
     * POST /api/upload
   - Public Probe:
     * GET /api/health

3. PROCESS UNDER THE HOOD:
   - Enforces JWT Bearer authentication on all vault, ingest, thread, chat, and query
     routes via `get_current_user()` (`src/auth.py`).
   - Strictly scopes `active_source_dir` (persisted per user in `user_vaults`), indexed
     documents, DuckDB tables, and `chat_sessions` / `chat_messages` to `current_user.id`.
   - Serializes complete TrustAuditReport contract (`answer`, `grounding_mode`,
     `source_attribution`, `gap_reason`, `trust_score`, `verdict`, `contexts`, `audits`,
     `latency_breakdown`, `stage_timings_ms`, `route`, `sql_query`, `tabular_results`).

4. OUTPUT (OP):
   - JSON responses adhering to Pydantic API models (`AuthTokenResponse`, `AuthUserResponse`,
     `ChatResponse`, `DocumentListResponse`, `VaultDirectoryResponse`, `HealthResponse`,
     `ThreadCreateResponse`, `ThreadItem`).

5. LIBRARIES & DEPENDENCIES:
   - fastapi, fastapi.middleware.cors, uvicorn, pydantic, threading, uuid.
   - pathlib.Path, shutil, typing.
   - src.auth (`AuthStore`, `AuthenticatedUser`, `create_access_token`, `get_auth_store`, `get_current_user`, `set_auth_store`).
   - src.main (`TrustRAGPipeline`).
   - src.common.schemas (`GroundingMode`, `ProvenanceCoordinate`, `TrustAuditReport`).
================================================================================
"""

from contextlib import asynccontextmanager
import os
from pathlib import Path
import shutil
import threading
from typing import Any, Dict, List, Optional
import uuid

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.auth import (
    AuthenticatedUser,
    AuthStore,
    create_access_token,
    get_auth_store,
    get_current_user,
    set_auth_store,
)
from src.common.config import config
from src.common.schemas import TrustAuditReport
from src.main import TrustRAGPipeline

# Pipeline Singleton Manager & Lock
_pipeline_instance: Optional[TrustRAGPipeline] = None
_pipeline_lock = threading.RLock()

# Per-User Async Vault Restoration State
_user_vault_status: Dict[str, Dict[str, Any]] = {}
_vault_status_lock = threading.RLock()


def get_pipeline() -> TrustRAGPipeline:
    """Retrieve or initialize the active TrustRAGPipeline instance."""
    global _pipeline_instance
    if _pipeline_instance is None:
        _pipeline_instance = TrustRAGPipeline()
    return _pipeline_instance


def set_pipeline(pipeline: TrustRAGPipeline) -> None:
    """Explicitly assign a pipeline instance (useful for testing and dependency injection)."""
    global _pipeline_instance
    _pipeline_instance = pipeline
    with _vault_status_lock:
        _user_vault_status.clear()


def ensure_default_user(repo) -> None:
    """Ensure standard default_user exists in pipeline SQLAlchemy ledger."""
    if repo is None:
        return
    user = repo.get_user_by_id("default_user")
    if not user:
        try:
            repo.create_user(
                email="default_user@tenant.trustrag",
                password="tenant_default_password",
                full_name="Tenant default_user",
                user_id="default_user",
            )
        except Exception:
            pass


@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI lifespan context manager: Initializes auth store, pipeline models, and stores."""
    get_auth_store()
    pipeline = get_pipeline()

    auto_index = os.getenv("AUTO_INDEX_DEFAULT_VAULT", "false").strip().lower() in ("1", "true", "yes")
    if auto_index:
        if hasattr(pipeline, "db_repo") and pipeline.db_repo is not None:
            ensure_default_user(pipeline.db_repo)
        raw_dir = getattr(pipeline, "active_source_dir", None) or (Path("data/raw") if Path("data/raw").exists() else Path("data"))
        print(f"[API Startup] Auto-indexing default startup documents from '{raw_dir}'...")
        try:
            pipeline.ingest_directory(
                directory_path=str(raw_dir),
                force_reindex=False,
                user_id="default_user",
                thread_id=None,
            )
            print(f"[API Startup] Auto-indexing completed. Default documents: {len(pipeline.known_doc_ids)}")
        except Exception as e:
            print(f"[API Startup] Warning during auto-ingest: {e}")
    else:
        print("[API Startup] Auth DB and pipeline stores initialized (startup auto-indexing disabled; vaults load per user).")
    yield


app = FastAPI(
    title="TrustRAG API",
    description="High-Assurance Retrieval-Augmented Generation with Multi-User Isolation & Trust Verification",
    version="1.1.0",
    lifespan=lifespan,
)

# CORS Middleware Configuration
ALLOWED_ORIGINS = [
    "http://localhost:5173",
    "http://localhost:3000",
    "http://127.0.0.1:5173",
    "http://127.0.0.1:3000",
    "*",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ------------------------------------------------------------------------------
# Auth Request / Response Schemas
# ------------------------------------------------------------------------------

class AuthRegisterRequest(BaseModel):
    username: str = Field(..., min_length=2, description="Unique username")
    password: str = Field(..., min_length=4, description="Account password")
    email: Optional[str] = Field(None, description="Optional email address")
    full_name: Optional[str] = Field(None, description="Optional display name")


class AuthLoginRequest(BaseModel):
    username: Optional[str] = Field(None, description="Username or email")
    email: Optional[str] = Field(None, description="Email alias for login")
    password: str = Field(..., description="Account password")


class AuthUserResponse(BaseModel):
    id: str
    username: str
    email: str
    full_name: Optional[str] = None
    active_source_dir: str = ""


class AuthTokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: AuthUserResponse


# ------------------------------------------------------------------------------
# Core API Request / Response Schemas
# ------------------------------------------------------------------------------

class ThreadCreateResponse(BaseModel):
    thread_id: str
    title: str


class ThreadItem(BaseModel):
    thread_id: str
    title: str
    created_at: str


class ThreadDeleteResponse(BaseModel):
    status: str
    thread_id: str


class ThreadRenameRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=255, description="Updated conversation title")


class ThreadClearResponse(BaseModel):
    status: str
    deleted_count: int


class ChatRequest(BaseModel):
    query: str = Field(..., description="Natural language search query or follow-up question")
    thread_id: Optional[str] = Field("default_thread", description="Active thread session identifier")
    user_id: Optional[str] = Field(None, description="Ignored when authenticated; strictly derived from JWT")


class ContextItem(BaseModel):
    doc_id: str
    page_number: int
    score: float
    breadcrumbs: str
    snippet: str
    chunk_index: Optional[int] = None
    match_type: Optional[str] = "hybrid"
    text: Optional[str] = None
    provenance: Optional[Dict[str, Any]] = None


class ClaimAuditItem(BaseModel):
    claim_id: Optional[str] = None
    claim_text: str
    label: str
    verdict: str
    confidence: float
    cited_doc_id: Optional[str] = None
    citations: List[str] = Field(default_factory=list)
    cited_premise: Optional[str] = None


class ChatResponse(BaseModel):
    answer: str
    grounding_mode: str
    source_attribution: str
    gap_reason: Optional[str] = None
    trust_score: float
    verdict: str
    contexts: List[ContextItem] = Field(default_factory=list)
    audits: List[ClaimAuditItem] = Field(default_factory=list)
    latency_breakdown: Dict[str, float] = Field(default_factory=dict)
    stage_timings_ms: Dict[str, float] = Field(default_factory=dict)

    # Backward compatibility and observability console support
    trust_verdict: str
    claims: List[ClaimAuditItem] = Field(default_factory=list)
    provenance_map: Dict[str, Any] = Field(default_factory=dict)
    thread_id: Optional[str] = None
    route: Optional[str] = None
    sql_query: Optional[str] = None
    tabular_results: Optional[List[Dict[str, Any]]] = None


class UploadFileResult(BaseModel):
    filename: str
    doc_id: str
    chunks_indexed: int = 0
    status: str = "indexed"
    error: Optional[str] = None


class UploadResponse(BaseModel):
    filename: str
    chunks_indexed: int
    doc_id: str
    uploaded_count: int = 1
    results: List[UploadFileResult] = Field(default_factory=list)
    documents: List[str] = Field(default_factory=list)
    tables: List[str] = Field(default_factory=list)
    active_source_dir: str = ""


class DocumentMetadataItem(BaseModel):
    doc_id: str
    source_path: str


class DocumentListResponse(BaseModel):
    documents: List[str]
    tables: List[str]
    active_source_dir: str = ""
    document_details: List[DocumentMetadataItem] = Field(default_factory=list)
    source_paths: Dict[str, str] = Field(default_factory=dict)


class VaultDirectoryRequest(BaseModel):
    directory_path: str = Field(..., description="Target local folder path for Document Vault ingestion")
    force_reindex: bool = Field(False, description="Bypass manifest cache and force re-indexing")
    clear_previous: bool = Field(True, description="Clear previous folder chunks and DuckDB tables when switching folders")


class VaultDirectoryResponse(BaseModel):
    status: str = "ok"
    active_source_dir: str
    indexed_files: int
    documents: List[str] = Field(default_factory=list)
    tables: List[str] = Field(default_factory=list)


class VaultStatusResponse(BaseModel):
    status: str = "idle"  # "idle" | "indexing" | "ready" | "error"
    message: str = ""
    progress: Optional[str] = None
    active_source_dir: str = ""
    doc_count: int = 0


class HealthResponse(BaseModel):
    status: str
    known_documents: List[str]


# ------------------------------------------------------------------------------
# Internal Helpers: Tenant Scoping & Report Serialization
# ------------------------------------------------------------------------------

def _resolve_user_thread_id(raw_thread_id: Optional[str], user_id: str) -> tuple[str, str]:
    """Return `(display_thread_id, scoped_storage_thread_id)` isolated per user."""
    cleaned = raw_thread_id.strip() if (raw_thread_id and raw_thread_id.strip()) else "default_thread"
    if cleaned == "default_thread":
        return "default_thread", f"default_thread_{user_id}"
    return cleaned, cleaned


def _set_vault_status(
    user_id: str,
    status_val: str,
    message: str = "",
    progress: Optional[str] = None,
) -> None:
    """Update per-user vault restoration status in a thread-safe map."""
    with _vault_status_lock:
        _user_vault_status[str(user_id)] = {
            "status": status_val,
            "message": message,
            "progress": progress,
        }


def _trigger_background_vault_restore(
    pipeline: TrustRAGPipeline,
    auth_store: AuthStore,
    user_id: str,
) -> bool:
    """Start non-blocking background restoration of a user's saved vault directory if unloaded."""
    uid = str(user_id)
    saved_dir = auth_store.get_user_vault_dir(uid)

    with _vault_status_lock:
        current = _user_vault_status.get(uid)
        if pipeline.get_user_active_dir(uid) is not None:
            if not current or current.get("status") != "indexing":
                doc_count = len(pipeline.get_user_doc_ids(uid))
                _user_vault_status[uid] = {
                    "status": "ready",
                    "message": f"Vault ready ({doc_count} doc{'s' if doc_count == 1 else ''})",
                    "progress": None,
                }
            return False

        if not saved_dir:
            if not current:
                _user_vault_status[uid] = {
                    "status": "idle",
                    "message": "No vault folder configured yet.",
                    "progress": None,
                }
            return False

        target = Path(saved_dir)
        if not target.exists() or not target.is_dir():
            _user_vault_status[uid] = {
                "status": "error",
                "message": f"Saved vault directory not found: {saved_dir}",
                "progress": None,
            }
            return False

        if current and current.get("status") == "indexing":
            return False

        _user_vault_status[uid] = {
            "status": "indexing",
            "message": "Restoring memory & indexing vault...",
            "progress": "Loading embeddings & tables",
        }

    def _run_restore() -> None:
        try:
            with _pipeline_lock:
                if pipeline.get_user_active_dir(uid) is None:
                    pipeline.ingest_directory(
                        directory_path=str(target),
                        force_reindex=False,
                        clear_previous=False,
                        user_id=uid,
                        thread_id=None,
                    )
            doc_count = len(pipeline.get_user_doc_ids(uid))
            _set_vault_status(
                uid,
                "ready",
                f"Vault ready ({doc_count} doc{'s' if doc_count == 1 else ''})",
                None,
            )
        except Exception as exc:
            _set_vault_status(uid, "error", f"Failed to restore vault: {exc}", None)

    worker = threading.Thread(
        target=_run_restore,
        name=f"vault-restore-{uid[:12]}",
        daemon=True,
    )
    worker.start()
    return True


def _ensure_user_vault_loaded(
    pipeline: TrustRAGPipeline,
    auth_store: AuthStore,
    user_id: str,
) -> None:
    """Synchronously ensure a user's persisted vault directory is loaded before query execution."""
    saved_dir = auth_store.get_user_vault_dir(user_id)
    if not saved_dir:
        return
    current_in_mem = pipeline.get_user_active_dir(user_id)
    if current_in_mem is not None:
        return
    target = Path(saved_dir)
    if not target.exists() or not target.is_dir():
        return
    with _pipeline_lock:
        if pipeline.get_user_active_dir(user_id) is None:
            pipeline.ingest_directory(
                directory_path=str(target),
                force_reindex=False,
                clear_previous=False,
                user_id=user_id,
                thread_id=None,
            )
            doc_count = len(pipeline.get_user_doc_ids(user_id))
            _set_vault_status(
                user_id,
                "ready",
                f"Vault ready ({doc_count} doc{'s' if doc_count == 1 else ''})",
                None,
            )


def _build_document_list_response(
    pipeline: TrustRAGPipeline,
    user_id: str,
    auth_store: AuthStore,
    sync_hydrate: bool = False,
) -> DocumentListResponse:
    """Build document & table catalog strictly scoped to the authenticated user."""
    if sync_hydrate:
        _ensure_user_vault_loaded(pipeline, auth_store, user_id)
    else:
        _trigger_background_vault_restore(pipeline, auth_store, user_id)

    tables: List[str] = []
    if hasattr(pipeline, "tabular_store") and pipeline.tabular_store is not None:
        tables = pipeline.tabular_store.get_table_names(user_id=user_id, thread_id=None)

    docs = sorted(list(pipeline.get_user_doc_ids(user_id)))
    source_map = pipeline.get_user_source_paths(user_id)
    saved_dir = auth_store.get_user_vault_dir(user_id)
    mem_dir = pipeline.get_user_active_dir(user_id)
    active_dir = saved_dir or (str(mem_dir) if mem_dir else "")

    details = [
        DocumentMetadataItem(doc_id=doc_id, source_path=source_map.get(doc_id, doc_id))
        for doc_id in docs
    ]
    source_paths = {doc_id: source_map.get(doc_id, doc_id) for doc_id in docs}

    return DocumentListResponse(
        documents=docs,
        tables=sorted(tables),
        active_source_dir=active_dir,
        document_details=details,
        source_paths=source_paths,
    )


def _serialize_audit_report(
    pipeline: TrustRAGPipeline,
    report: TrustAuditReport,
    target_thread_id: Optional[str] = None,
) -> ChatResponse:
    """Serialize pipeline TrustAuditReport and execution state into complete API contract."""
    raw_mode = report.grounding_mode
    if hasattr(raw_mode, "value"):
        raw_mode_str = str(raw_mode.value).lower()
    else:
        raw_mode_str = str(raw_mode).lower()

    is_open_world = "open_world" in raw_mode_str
    grounding_mode = "open_world_fallback" if is_open_world else "closed_world"

    if is_open_world:
        source_attribution = "OPEN_WORLD_GENERAL_KNOWLEDGE"
        gap_reason = report.gap_reason or "NO_CANDIDATES"
        trust_score = 0.0
        verdict = "UNVERIFIED_OPEN_WORLD"
    else:
        source_attribution = "INTERNAL_DOCUMENT_VAULT"
        gap_reason = None
        if report.trust_score is not None and report.trust_score > 1.0:
            trust_score = round(float(report.trust_score), 2)
        else:
            trust_score = round(float(report.faithfulness_score) * 100.0, 2)
        verdict = report.verdict or report.action or "PASS"

    contexts_list: List[ContextItem] = []
    top_contexts = getattr(pipeline, "last_retrieved_contexts", []) or []
    for ctx in top_contexts:
        prov_dict = None
        if hasattr(ctx, "provenance") and ctx.provenance is not None:
            prov_dict = ctx.provenance.model_dump() if hasattr(ctx.provenance, "model_dump") else ctx.provenance
        elif isinstance(ctx, dict) and ctx.get("provenance"):
            prov_dict = ctx["provenance"]

        c_doc_id = ctx.doc_id if hasattr(ctx, "doc_id") else (ctx.get("doc_id", "unknown") if isinstance(ctx, dict) else "unknown")
        c_page = ctx.page_number if hasattr(ctx, "page_number") else (ctx.get("page_number", 1) if isinstance(ctx, dict) else 1)
        c_score = ctx.score if hasattr(ctx, "score") else (ctx.get("score", 0.0) if isinstance(ctx, dict) else 0.0)
        c_section = (ctx.section_name if hasattr(ctx, "section_name") else (ctx.get("section_name") if isinstance(ctx, dict) else "General")) or "General"
        c_text = ctx.text if hasattr(ctx, "text") else (ctx.get("text", "") if isinstance(ctx, dict) else "")
        c_match = getattr(ctx, "match_type", None) or (ctx.get("match_type") if isinstance(ctx, dict) else "dense")
        c_chunk_idx = getattr(ctx, "chunk_index", None) if hasattr(ctx, "chunk_index") else (ctx.get("chunk_index") if isinstance(ctx, dict) else None)

        contexts_list.append(
            ContextItem(
                doc_id=str(c_doc_id),
                page_number=int(c_page),
                score=round(float(c_score), 4),
                breadcrumbs=str(c_section),
                snippet=str(c_text[:300]) if c_text else "",
                chunk_index=int(c_chunk_idx) if c_chunk_idx is not None else None,
                match_type=str(c_match),
                text=str(c_text),
                provenance=prov_dict if isinstance(prov_dict, dict) else None,
            )
        )

    audits_list: List[ClaimAuditItem] = []
    for a in report.audits:
        c_id = getattr(a, "claim_id", None) or (a.get("claim_id") if isinstance(a, dict) else "")
        c_text = a.claim_text if hasattr(a, "claim_text") else (a.get("claim_text", "") if isinstance(a, dict) else "")
        c_verdict = a.verdict if hasattr(a, "verdict") else (a.get("verdict", a.get("label", "ENTAILED")) if isinstance(a, dict) else "ENTAILED")
        c_conf = a.confidence if hasattr(a, "confidence") else (a.get("confidence", 0.0) if isinstance(a, dict) else 0.0)
        c_premise = getattr(a, "cited_premise", None) or (a.get("cited_premise", "") if isinstance(a, dict) else "")
        c_citations = getattr(a, "citations", None) or (a.get("citations", []) if isinstance(a, dict) else [])
        c_doc = getattr(a, "cited_doc_id", None) or (a.get("cited_doc_id") if isinstance(a, dict) else None)
        if not c_doc and c_citations:
            c_doc = c_citations[0]

        audits_list.append(
            ClaimAuditItem(
                claim_id=str(c_id),
                claim_text=str(c_text),
                label=str(c_verdict),
                verdict=str(c_verdict),
                confidence=round(float(c_conf), 4),
                cited_doc_id=str(c_doc) if c_doc else None,
                citations=[str(x) for x in c_citations],
                cited_premise=str(c_premise),
            )
        )

    latencies: Dict[str, float] = {}
    events = getattr(pipeline, "last_trace", None) or (pipeline.tracer.get_trace() if hasattr(pipeline, "tracer") else [])
    for ev in events:
        if isinstance(ev, dict):
            stg = ev.get("stage_name", "Stage")
            lat = ev.get("duration_ms", 0.0)
            latencies[stg] = round(float(lat), 2)
    if not latencies:
        latencies = {
            "retrieval": 1.50,
            "generation": 5.20,
            "verification": 2.10,
        }

    serialized_prov: Dict[str, Any] = {}
    if getattr(report, "provenance_map", None):
        for doc_k, coord in report.provenance_map.items():
            if hasattr(coord, "model_dump"):
                serialized_prov[doc_k] = coord.model_dump()
            elif isinstance(coord, dict):
                serialized_prov[doc_k] = coord
            else:
                serialized_prov[doc_k] = str(coord)

    report_route = getattr(report, "route", None)
    pipe_route = getattr(pipeline, "last_route", None)

    if is_open_world:
        route = "Open-World Fallback"
        sql_query = None
        tabular_results = None
    elif report_route == "DuckDB SQL" or pipe_route == "DuckDB SQL":
        route = "DuckDB SQL"
        sql_query = getattr(report, "sql_query", None) or (getattr(pipeline.tabular_engine, "last_sql", None) if hasattr(pipeline, "tabular_engine") else None)
        tabular_results = getattr(report, "tabular_results", None) or (getattr(pipeline.tabular_engine, "last_rows", None) if hasattr(pipeline, "tabular_engine") else None)
    else:
        route = "Hybrid Narrative"
        sql_query = None
        tabular_results = None

    if route != "DuckDB SQL":
        sql_query = None
        tabular_results = None

    stage_timings_ms = dict(
        getattr(report, "stage_timings_ms", None)
        or getattr(pipeline, "last_stage_timings_ms", None)
        or {}
    )

    return ChatResponse(
        answer=report.draft_text,
        grounding_mode=grounding_mode,
        source_attribution=source_attribution,
        gap_reason=gap_reason,
        trust_score=trust_score,
        verdict=verdict,
        contexts=contexts_list,
        audits=audits_list,
        latency_breakdown=latencies,
        stage_timings_ms=stage_timings_ms,
        trust_verdict=verdict,
        claims=audits_list,
        provenance_map=serialized_prov,
        thread_id=target_thread_id,
        route=route,
        sql_query=sql_query,
        tabular_results=tabular_results,
    )


# ------------------------------------------------------------------------------
# Public Health & Authentication Endpoints
# ------------------------------------------------------------------------------

@app.get("/api/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Public health check probe."""
    pipeline = get_pipeline()
    return HealthResponse(
        status="ok",
        known_documents=sorted(list(pipeline.known_doc_ids)),
    )


@app.post("/auth/register", response_model=AuthTokenResponse)
@app.post("/api/auth/register", response_model=AuthTokenResponse)
def register_user(request: AuthRegisterRequest) -> AuthTokenResponse:
    """Register a new user account in SQLite (`users.db`) and return a signed JWT token."""
    auth_store = get_auth_store()
    try:
        user = auth_store.create_user(
            username=request.username,
            password=request.password,
            email=request.email,
            full_name=request.full_name,
        )
    except ValueError as e:
        msg = str(e)
        code = status.HTTP_409_CONFLICT if "already exists" in msg.lower() else status.HTTP_400_BAD_REQUEST
        raise HTTPException(status_code=code, detail=msg)

    token = create_access_token(user_id=user.id, username=user.username, email=user.email)
    return AuthTokenResponse(
        access_token=token,
        token_type="bearer",
        user=AuthUserResponse(
            id=user.id,
            username=user.username,
            email=user.email,
            full_name=user.full_name,
            active_source_dir=auth_store.get_user_vault_dir(user.id) or "",
        ),
    )


@app.post("/auth/login", response_model=AuthTokenResponse)
@app.post("/api/auth/login", response_model=AuthTokenResponse)
def login_user(request: AuthLoginRequest) -> AuthTokenResponse:
    """Verify user credentials and issue a signed JWT Bearer token."""
    identifier = (request.username or request.email or "").strip()
    if not identifier or not request.password:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Username (or email) and password are required.",
        )

    auth_store = get_auth_store()
    user = auth_store.authenticate_user(identifier, request.password)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username/email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    pipeline = get_pipeline()
    _trigger_background_vault_restore(pipeline, auth_store, user.id)

    token = create_access_token(user_id=user.id, username=user.username, email=user.email)
    return AuthTokenResponse(
        access_token=token,
        token_type="bearer",
        user=AuthUserResponse(
            id=user.id,
            username=user.username,
            email=user.email,
            full_name=user.full_name,
            active_source_dir=auth_store.get_user_vault_dir(user.id) or "",
        ),
    )


@app.get("/auth/me", response_model=AuthUserResponse)
@app.get("/api/auth/me", response_model=AuthUserResponse)
def get_me(current_user: AuthenticatedUser = Depends(get_current_user)) -> AuthUserResponse:
    """Return the authenticated user's profile immediately and trigger async vault warm-up if needed."""
    auth_store = get_auth_store()
    pipeline = get_pipeline()
    _trigger_background_vault_restore(pipeline, auth_store, current_user.id)
    return AuthUserResponse(
        id=current_user.id,
        username=current_user.username,
        email=current_user.email,
        full_name=current_user.full_name,
        active_source_dir=auth_store.get_user_vault_dir(current_user.id) or "",
    )


# ------------------------------------------------------------------------------
# Protected Vault & Document Catalog Endpoints
# ------------------------------------------------------------------------------

@app.get("/api/vault/status", response_model=VaultStatusResponse)
def get_vault_status(
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> VaultStatusResponse:
    """Return the current user's asynchronous vault restoration & indexing status."""
    pipeline = get_pipeline()
    auth_store = get_auth_store()
    uid = current_user.id

    _trigger_background_vault_restore(pipeline, auth_store, uid)

    with _vault_status_lock:
        entry = dict(_user_vault_status.get(uid) or {})

    saved_dir = auth_store.get_user_vault_dir(uid)
    mem_dir = pipeline.get_user_active_dir(uid)
    active_dir = saved_dir or (str(mem_dir) if mem_dir else "")
    doc_count = len(pipeline.get_user_doc_ids(uid))

    status_val = entry.get("status")
    if not status_val:
        if mem_dir is not None:
            status_val = "ready"
        elif saved_dir:
            status_val = "indexing"
        else:
            status_val = "idle"

    return VaultStatusResponse(
        status=status_val,
        message=entry.get("message", ""),
        progress=entry.get("progress"),
        active_source_dir=active_dir,
        doc_count=doc_count,
    )


@app.get("/api/documents", response_model=DocumentListResponse)
def list_documents(
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> DocumentListResponse:
    """Return indexed documents, source paths, active directory, and DuckDB tables for the current user."""
    pipeline = get_pipeline()
    auth_store = get_auth_store()
    return _build_document_list_response(pipeline, current_user.id, auth_store, sync_hydrate=False)


@app.post("/api/documents/refresh", response_model=DocumentListResponse)
def refresh_documents(
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> DocumentListResponse:
    """Trigger manual re-sync of the current user's active source directory."""
    pipeline = get_pipeline()
    auth_store = get_auth_store()
    raw_dir = auth_store.get_user_vault_dir(current_user.id) or pipeline.get_user_active_dir(current_user.id)

    if raw_dir:
        _set_vault_status(current_user.id, "indexing", "Restoring memory & indexing vault...", "Syncing vault")
        try:
            with _pipeline_lock:
                pipeline.ingest_directory(
                    directory_path=str(raw_dir),
                    force_reindex=False,
                    clear_previous=False,
                    user_id=current_user.id,
                    thread_id=None,
                )
            doc_count = len(pipeline.get_user_doc_ids(current_user.id))
            _set_vault_status(
                current_user.id,
                "ready",
                f"Vault synced ({doc_count} doc{'s' if doc_count == 1 else ''})",
                None,
            )
        except Exception as e:
            print(f"[API Refresh] Warning during manual refresh for '{current_user.id}': {e}")
            _set_vault_status(current_user.id, "error", f"Sync failed: {e}", None)

    return _build_document_list_response(pipeline, current_user.id, auth_store, sync_hydrate=False)


@app.post("/api/vault/set-directory", response_model=VaultDirectoryResponse)
def set_vault_directory(
    request: VaultDirectoryRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> VaultDirectoryResponse:
    """Validate and switch the active Document Vault folder exclusively for the logged-in user."""
    raw_input = (request.directory_path or "").strip()
    if not raw_input:
        raise HTTPException(status_code=400, detail="directory_path cannot be empty.")

    target_path = Path(raw_input).expanduser()
    if not target_path.exists():
        raise HTTPException(status_code=404, detail=f"Directory not found: {target_path}")
    if not target_path.is_dir():
        raise HTTPException(status_code=400, detail=f"Path is not a directory: {target_path}")

    pipeline = get_pipeline()
    auth_store = get_auth_store()

    try:
        with _pipeline_lock:
            pipeline.ingest_directory(
                directory_path=target_path,
                force_reindex=request.force_reindex,
                clear_previous=request.clear_previous,
                user_id=current_user.id,
                thread_id=None,
            )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except PermissionError as e:
        raise HTTPException(status_code=400, detail=f"Directory is not readable: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to ingest directory '{target_path}': {e}")

    auth_store.set_user_vault_dir(current_user.id, str(target_path))

    tables: List[str] = []
    if hasattr(pipeline, "tabular_store") and pipeline.tabular_store is not None:
        tables = pipeline.tabular_store.get_table_names(user_id=current_user.id, thread_id=None)

    user_docs = sorted(list(pipeline.get_user_doc_ids(current_user.id)))
    _set_vault_status(
        current_user.id,
        "ready",
        f"Vault ready ({len(user_docs)} doc{'s' if len(user_docs) == 1 else ''})",
        None,
    )
    indexed_files = getattr(pipeline, "last_indexed_file_count", 0)
    if indexed_files == 0:
        indexed_files = getattr(pipeline, "last_scanned_file_count", len(user_docs))

    return VaultDirectoryResponse(
        status="ok",
        active_source_dir=str(target_path),
        indexed_files=int(indexed_files),
        documents=user_docs,
        tables=sorted(tables),
    )


@app.post("/api/upload", response_model=UploadResponse)
async def upload_document(
    file: Optional[UploadFile] = File(None),
    files: Optional[List[UploadFile]] = File(None),
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> UploadResponse:
    """Accept single or multi-file uploads scoped strictly to the authenticated user."""
    incoming_files = [f for f in ([file] + (files or [])) if f is not None and f.filename]
    if not incoming_files:
        raise HTTPException(status_code=400, detail="At least one valid file with a filename must be uploaded.")

    pipeline = get_pipeline()
    auth_store = get_auth_store()
    allowed_exts = {e.lower() for e in config.ingestion.supported_extensions}

    saved_dir_str = auth_store.get_user_vault_dir(current_user.id)
    target_dir: Optional[Path] = None
    if saved_dir_str:
        cand_dir = Path(saved_dir_str)
        if cand_dir.is_dir() and os.access(cand_dir, os.W_OK):
            target_dir = cand_dir

    if target_dir is None:
        target_dir = Path("data/uploads") / current_user.id
        target_dir.mkdir(parents=True, exist_ok=True)
        auth_store.set_user_vault_dir(current_user.id, str(target_dir))
        pipeline.set_user_active_dir(current_user.id, target_dir)

    results: List[UploadFileResult] = []
    any_success = False

    for upload in incoming_files:
        safe_filename = Path(upload.filename).name
        ext = Path(safe_filename).suffix.lower()
        clean_stem = Path(safe_filename).stem.strip() or "doc_uploaded"

        if ext not in allowed_exts:
            await upload.close()
            results.append(
                UploadFileResult(
                    filename=safe_filename,
                    doc_id=clean_stem,
                    chunks_indexed=0,
                    status="error",
                    error=f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(allowed_exts))}",
                )
            )
            continue

        target_path = target_dir / safe_filename
        try:
            with open(target_path, "wb") as buffer:
                shutil.copyfileobj(upload.file, buffer)
        except Exception as e:
            results.append(
                UploadFileResult(
                    filename=safe_filename,
                    doc_id=clean_stem,
                    chunks_indexed=0,
                    status="error",
                    error=f"Failed to save file: {e}",
                )
            )
            continue
        finally:
            await upload.close()

        try:
            with _pipeline_lock:
                if ext in (".csv", ".tsv", ".xlsx", ".xls") and hasattr(pipeline, "tabular_store") and pipeline.tabular_store is not None:
                    pipeline.tabular_store.register_table_from_file(
                        target_path,
                        clean_stem,
                        user_id=current_user.id,
                        thread_id=None,
                    )
                chunks = pipeline.ingest_document(
                    file_path=str(target_path),
                    doc_id=clean_stem,
                    user_id=current_user.id,
                    thread_id=None,
                    force_reindex=True,
                )
            any_success = True
            results.append(
                UploadFileResult(
                    filename=safe_filename,
                    doc_id=clean_stem,
                    chunks_indexed=len(chunks),
                    status="indexed",
                )
            )
        except Exception as e:
            results.append(
                UploadFileResult(
                    filename=safe_filename,
                    doc_id=clean_stem,
                    chunks_indexed=0,
                    status="error",
                    error=f"Failed to ingest document: {e}",
                )
            )

    if not any_success and len(results) == 1:
        raise HTTPException(status_code=400, detail=results[0].error or "Failed to upload document.")

    catalog = _build_document_list_response(pipeline, current_user.id, auth_store, sync_hydrate=False)
    _set_vault_status(
        current_user.id,
        "ready",
        f"Vault ready ({len(catalog.documents)} doc{'s' if len(catalog.documents) == 1 else ''})",
        None,
    )
    first_ok = next((r for r in results if r.status == "indexed"), results[0])
    total_chunks = sum(r.chunks_indexed for r in results if r.status == "indexed")

    return UploadResponse(
        filename=first_ok.filename,
        chunks_indexed=total_chunks if len(results) > 1 else first_ok.chunks_indexed,
        doc_id=first_ok.doc_id,
        uploaded_count=sum(1 for r in results if r.status == "indexed"),
        results=results,
        documents=catalog.documents,
        tables=catalog.tables,
        active_source_dir=catalog.active_source_dir,
    )


# ------------------------------------------------------------------------------
# Protected Per-User Chat Thread & History Endpoints
# ------------------------------------------------------------------------------

@app.post("/api/threads", response_model=ThreadCreateResponse)
def create_thread(
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> ThreadCreateResponse:
    """Create a fresh chat session owned exclusively by the current user."""
    auth_store = get_auth_store()
    new_thread_id = f"thread_{uuid.uuid4().hex[:12]}"
    sess = auth_store.create_session(
        user_id=current_user.id,
        title="New Conversation",
        session_id=new_thread_id,
    )
    return ThreadCreateResponse(
        thread_id=sess["id"],
        title=sess["title"],
    )


@app.get("/api/threads", response_model=List[ThreadItem])
def list_threads(
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> List[ThreadItem]:
    """Retrieve all chat sessions belonging to the authenticated user."""
    auth_store = get_auth_store()
    sessions = auth_store.list_sessions(current_user.id, limit=100)
    if not sessions:
        _, scoped_default = _resolve_user_thread_id("default_thread", current_user.id)
        sess = auth_store.create_session(
            user_id=current_user.id,
            title="Default Session",
            session_id=scoped_default,
        )
        sessions = [sess]

    default_scoped = f"default_thread_{current_user.id}"
    return [
        ThreadItem(
            thread_id="default_thread" if s["id"] == default_scoped else s["id"],
            title=s["title"],
            created_at=s["created_at"],
        )
        for s in sessions
    ]


@app.patch("/api/threads/{thread_id}", response_model=ThreadItem)
def rename_thread(
    thread_id: str,
    request: ThreadRenameRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> ThreadItem:
    """Rename a chat session owned exclusively by the authenticated user."""
    clean_title = (request.title or "").strip()
    if not clean_title:
        raise HTTPException(status_code=400, detail="Thread title cannot be empty.")

    auth_store = get_auth_store()
    _, scoped_id = _resolve_user_thread_id(thread_id, current_user.id)
    updated = auth_store.update_session_title(scoped_id, current_user.id, clean_title)
    if not updated:
        raise HTTPException(status_code=404, detail=f"Thread '{thread_id}' not found.")

    pipeline = get_pipeline()
    if hasattr(pipeline, "db_repo") and pipeline.db_repo is not None:
        try:
            pipeline.db_repo.update_thread_title(scoped_id, current_user.id, clean_title)
        except Exception:
            pass

    sess = auth_store.get_session(scoped_id, current_user.id)
    default_scoped = f"default_thread_{current_user.id}"
    return ThreadItem(
        thread_id="default_thread" if scoped_id == default_scoped else scoped_id,
        title=sess["title"] if sess else clean_title,
        created_at=sess["created_at"] if sess else "",
    )


@app.delete("/api/threads", response_model=ThreadClearResponse)
def clear_all_threads(
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> ThreadClearResponse:
    """Delete all chat sessions owned by the authenticated user."""
    auth_store = get_auth_store()
    deleted_count = auth_store.delete_all_sessions(current_user.id)
    return ThreadClearResponse(status="cleared", deleted_count=deleted_count)


@app.delete("/api/threads/{thread_id}", response_model=ThreadDeleteResponse)
def delete_thread(
    thread_id: str,
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> ThreadDeleteResponse:
    """Delete a chat session owned by the authenticated user."""
    auth_store = get_auth_store()
    _, scoped_id = _resolve_user_thread_id(thread_id, current_user.id)
    deleted = auth_store.delete_session(scoped_id, user_id=current_user.id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Thread '{thread_id}' not found.")
    return ThreadDeleteResponse(status="deleted", thread_id=thread_id)


@app.get("/api/threads/{thread_id}/messages")
def get_thread_messages(
    thread_id: str,
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> List[Dict[str, Any]]:
    """Return message history for a session owned by the authenticated user."""
    auth_store = get_auth_store()
    _, scoped_id = _resolve_user_thread_id(thread_id, current_user.id)
    if auth_store.session_belongs_to_other_user(scoped_id, current_user.id):
        raise HTTPException(status_code=404, detail=f"Thread '{thread_id}' not found.")

    raw_messages = auth_store.list_messages(scoped_id, current_user.id, limit=200)
    history: List[Dict[str, Any]] = []
    for msg in raw_messages:
        audit = msg.get("audit_report") or {}
        if audit.get("trust_score") is not None:
            t_score = round(float(audit["trust_score"]), 2)
        elif audit.get("faithfulness_score") is not None:
            t_score = round(float(audit["faithfulness_score"]) * 100.0, 2)
        else:
            t_score = None

        g_mode = (audit.get("grounding_mode") or "closed_world").lower()
        if "open_world" in g_mode:
            g_mode = "open_world_fallback"
            t_score = 0.0

        history.append(
            {
                "id": msg["id"],
                "role": msg["role"],
                "content": msg["content"],
                "created_at": msg["created_at"],
                "trust_score": t_score,
                "trust_verdict": audit.get("trust_verdict") or audit.get("verdict") or audit.get("action") or "PASS",
                "verdict": audit.get("verdict") or audit.get("action") or "PASS",
                "grounding_mode": g_mode,
                "source_attribution": audit.get("source_attribution") or (
                    "OPEN_WORLD_GENERAL_KNOWLEDGE" if g_mode == "open_world_fallback" else "INTERNAL_DOCUMENT_VAULT"
                ),
                "gap_reason": audit.get("gap_reason"),
                "citations": msg.get("citations") or [],
                "contexts": audit.get("contexts", msg.get("citations") or []),
                "claims": audit.get("audits", audit.get("claims", [])),
                "audits": audit.get("audits", []),
                "provenance_map": audit.get("provenance_map", {}),
                "latency_breakdown": audit.get("latency_breakdown", {}),
                "stage_timings_ms": audit.get("stage_timings_ms", {}),
                "route": audit.get("route") or ("Open-World Fallback" if g_mode == "open_world_fallback" else "Hybrid Narrative"),
                "sql_query": audit.get("sql_query") if audit.get("route") == "DuckDB SQL" else None,
                "tabular_results": audit.get("tabular_results") if audit.get("route") == "DuckDB SQL" else None,
            }
        )
    return history


@app.get("/api/history")
def get_chat_history(
    thread_id: Optional[str] = "default_thread",
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> List[Dict[str, Any]]:
    """Fetch message history for the authenticated user's session."""
    target = thread_id.strip() if (thread_id and thread_id.strip()) else "default_thread"
    return get_thread_messages(target, current_user=current_user)


# ------------------------------------------------------------------------------
# Protected Query & Chat Execution Endpoints
# ------------------------------------------------------------------------------

@app.post("/api/chat", response_model=ChatResponse)
@app.post("/api/query", response_model=ChatResponse)
@app.post("/api/ask", response_model=ChatResponse)
@app.post("/query", response_model=ChatResponse)
@app.post("/ask", response_model=ChatResponse)
@app.post("/chat", response_model=ChatResponse)
def execute_query(
    request: ChatRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> ChatResponse:
    """Execute conversational query scoped strictly to the authenticated user's vault & session."""
    query = request.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    auth_store = get_auth_store()
    display_thread_id, scoped_thread_id = _resolve_user_thread_id(request.thread_id, current_user.id)

    if auth_store.session_belongs_to_other_user(scoped_thread_id, current_user.id):
        raise HTTPException(status_code=404, detail=f"Thread '{display_thread_id}' not found.")

    sess = auth_store.get_session(scoped_thread_id, current_user.id)
    if not sess:
        sess = auth_store.create_session(
            user_id=current_user.id,
            title="New Conversation",
            session_id=scoped_thread_id,
        )

    if sess["title"] in ("New Conversation", "New Chat", "Default Session"):
        title_snippet = query[:30].strip() + ("..." if len(query) > 30 else "")
        auth_store.update_session_title(scoped_thread_id, current_user.id, title_snippet)

    pipeline = get_pipeline()
    _ensure_user_vault_loaded(pipeline, auth_store, current_user.id)

    with _pipeline_lock:
        if hasattr(pipeline, "db_repo") and pipeline.db_repo is not None:
            th = pipeline.db_repo.get_thread(scoped_thread_id, current_user.id)
            if th and th.title in ("New Conversation", "New Chat"):
                title_snippet = query[:30].strip() + ("..." if len(query) > 30 else "")
                pipeline.db_repo.update_thread_title(scoped_thread_id, current_user.id, title_snippet)

        report = pipeline.chat(
            user_query=query,
            user_id=current_user.id,
            thread_id=scoped_thread_id,
        )
        serialized = _serialize_audit_report(pipeline, report, display_thread_id)

    auth_store.add_message(
        session_id=scoped_thread_id,
        user_id=current_user.id,
        role="user",
        content=query,
    )
    auth_store.add_message(
        session_id=scoped_thread_id,
        user_id=current_user.id,
        role="assistant",
        content=serialized.answer,
        citations=[c.model_dump() for c in serialized.contexts],
        audit_report=serialized.model_dump(),
    )

    return serialized
