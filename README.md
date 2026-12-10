# TrustRAG — High-Assurance Enterprise RAG & Faithfulness Verification Engine

**TrustRAG** is a verifiable Retrieval-Augmented Generation (RAG) platform engineered for enterprise document intelligence, quantitative SQL analytics, and deterministic claim-level faithfulness auditing. Every synthesized response is either verified sentence-by-sentence against retrieved parent coordinates using **DeBERTa-v3 Natural Language Inference (NLI)** or dynamically routed through **Knowledge Gap Detection** into an explicitly disclaimed **Open-World Fallback** mode.

---

## Project Overview & Dual-Mode Grounding Architecture

Standard RAG pipelines frequently hallucinate confident answers when retrieved context is sparse or out-of-domain, and struggle when user queries combine narrative policies with structured tables. TrustRAG eliminates silent ungrounded generation via a dual-mode safety architecture:

### 1. Closed-World Vault Grounding (`grounding_mode: "closed_world"`)
- **Attribution**: `INTERNAL_DOCUMENT_VAULT`
- **How It Works**:
  1. **Hybrid + Relational Retrieval**: Combines Qdrant dense semantic search (`BAAI/bge-small-en-v1.5`), Okapi BM25 sparse search, Reciprocal Rank Fusion (RRF) with comparative anti-starvation, and cross-encoder reranking (`ms-marco-MiniLM-L-6-v2`) with adjacent parent-chunk neighbor expansion—or routes quantitative queries directly to **DuckDB SQL** (`match_type: "tabular_sql"`).
  2. **Adaptive Context Compaction & Table Preservation**: Trims verbose narrative passages to query-salient sentence windows while keeping tabular SQL rows verbatim and preserving contiguous Markdown table blocks (`| ... |`) as atomic un-splittable units.
  3. **Citation-Constrained Synthesis**: Formats retrieved passages into `<document id="Doc-X">` XML blocks and enforces inline `[Doc-X]` citation markers normalized across Unicode bracket variants.
  4. **DeBERTa-v3 NLI Verification & 1-Pass Self-Correction**: Decomposes drafts into section-anchored `AtomicClaim` propositions (`AtomicClaimExtractor`), maps each claim to its cited premise window (`AuditAdjudicator`), scores `ENTAILED` / `NEUTRAL` / `CONTRADICTION` probabilities with `cross-encoder/nli-deberta-v3-base`, and triggers a 1-pass corrective rewrite or selective claim pruning (`SelfCorrector`) if faithfulness falls below threshold (`0.85`) or a contradiction is flagged.

### 2. Knowledge Gap Fallback (`grounding_mode: "open_world_fallback"`)
- **Attribution**: `OPEN_WORLD_GENERAL_KNOWLEDGE` (`trust_score: 0.0`, `verdict: "UNVERIFIED_OPEN_WORLD"`)
- **Trigger Conditions** (`KnowledgeGapDetector` in `src/pipeline_2_retrieval/gap_detector.py`):
  - `NO_CANDIDATES`: Zero candidate chunks retrieved for the inquiry.
  - `LOW_CONFIDENCE`: All candidate reranker scores fall below `-6.0` *and* lack sufficient query-term lexical overlap.
  - `CLOSED_WORLD_REFUSAL`: Closed-world synthesis (or post-correction output) produces an uninformative refusal lacking extracted numeric metrics or cited substantive evidence.
- **Safety Behavior**: Bypasses closed-world NLI claim verification and generates a general-knowledge response prepended with an explicit unverified disclaimer banner rendered prominently in the console UI.

---

## End-to-End 5-Pipeline System Diagram

```text
                         +---------------------------------------------------+
                         |   React 19 + Vite Observability Console           |
                         |   (Dual-Mode Cards, [Doc-k] Pills, Audit Drawer,  |
                         |    Evidence Inspector, DuckDB SQL Table Viewer)   |
                         +-------------------------+-------------------------+
                                                   | HTTP /api/* (Vite -> FastAPI :8000)
                                                   v
+---------------------------------------------------------------------------------------------------+
| FastAPI Gateway (src/api.py) & SQLite Ledger (src/database/: User, ChatThread, Message, Auth)     |
+--------------------------------------------------+------------------------------------------------+
                                                   |
                                                   v
+---------------------------------------------------------------------------------------------------+
| TrustRAGPipeline Orchestrator (src/main.py)                                                       |
|                                                                                                   |
| [PIPELINE 1: INGESTION & STORAGE] (src/pipeline_1_ingestion/)                                     |
|  discover.py -> manifest.py (SHA-256) -> reader.py / parser.py (PyMuPDF, pdfplumber, PIL/OCR)     |
|       |-> chunker.py (StructuralChunker: ParentChunk + ChildChunk w/ breadcrumbs & bbox)          |
|       |-> embedder.py (BAAI/bge-small-en-v1.5 + TF sparse) -> vector_store.py (Qdrant)            |
|       +-> tabular_store.py (DuckDB relational tables w/ sanity gates & tenant isolation)           |
|                                                                                                   |
| [PIPELINE 2: RETRIEVAL, SQL ROUTING & GAP DETECTION] (src/pipeline_2_retrieval/)                  |
|  conversational_rewriter.py -> [Pipeline 5: decomposer.py] -> router.py (ScopeRouter)             |
|       +--> Quantitative Intent? --YES--> tabular_engine.py (LLM/Deterministic SQL -> DuckDB)      |
|       +--> Hybrid Narrative?    --YES--> search_dense.py (Qdrant) + search_sparse.py (BM25)       |
|                                            -> fusion.py (RRF) -> reranker.py (MiniLM + ±1 Parent) |
|                                                   |                                               |
|                                                   v                                               |
|                                         gap_detector.py (NO_CANDIDATES / LOW_CONFIDENCE?)         |
|                                            |                                  |                   |
|                                      [Gap Detected]                    [Sufficient Evidence]      |
|                                            |                                  |                   |
| [PIPELINE 3: GENERATION]                   v                                  v                   |
|  generator.py -------------------> generate_open_world()         compactor.py -> prompt.py (XML)  |
|  (Groq / Gemini / HF / Mock)       (Disclaimed Fallback)         -> generate_answer()             |
|                                            |                     -> citation_check.py             |
|                                            |                     (Refusal? -> Fallback)           |
|                                            |                                  |                   |
| [PIPELINE 4: NLI VERIFICATION]             |                                  v                   |
|  claim_extractor.py -> adjudicator.py -> nli_model.py (DeBERTa-v3 NLI) -> TrustAuditReport        |
|                                                                               |                   |
| [PIPELINE 5: SELF-CORRECTION]                                                 v                   |
|  corrector.py (If score < 0.85 or CONTRADICTION -> 1-pass rewrite or selective claim pruning)     |
+---------------------------------------------------------------------------------------------------+
```

---

## Tech Stack

| Layer | Technology / Model | Module(s) | Purpose |
| :--- | :--- | :--- | :--- |
| **Document Parsing & OCR** | `PyMuPDF` (`fitz`), `pdfplumber`, `pandas`, `openpyxl`, `Pillow`, `pytesseract` | `src/pipeline_1_ingestion/parser.py`, `reader.py` | Layout-aware multi-column PDF reading order, bounding-box capture, TOC breadcrumbs, table extraction, Excel/CSV/image ingestion |
| **Hierarchical Chunking** | `StructuralChunker` (custom Python hierarchical Parent-Child chunker) | `src/pipeline_1_ingestion/chunker.py` | Structural section tracking, syntactic boundary slicing, 15-word min chunk merging, parent-child linkage |
| **Dense Embeddings** | `BAAI/bge-small-en-v1.5` (`sentence-transformers`, PyTorch) | `src/pipeline_1_ingestion/embedder.py` | 384-dimensional L2-normalized semantic embeddings (`cuda` / `mps` / `cpu`) |
| **Vector Store** | `Qdrant` (`qdrant-client`) | `src/pipeline_1_ingestion/vector_store.py` | Persistent/in-memory cosine similarity search, UUIDv5 points, metadata filtering, startup scroll hydration |
| **Sparse Lexical Search** | `rank-bm25` (`BM25Okapi`) | `src/pipeline_2_retrieval/search_sparse.py` | Exact keyword, acronym, and entity matching with dynamic re-indexing and tenant filtering |
| **Rank Fusion & Reranking** | Reciprocal Rank Fusion + `cross-encoder/ms-marco-MiniLM-L-6-v2` | `src/pipeline_2_retrieval/fusion.py`, `reranker.py` | Anti-starvation hybrid fusion, cross-encoder scoring, and `±1` adjacent `ParentChunk` neighbor expansion |
| **Relational SQL Engine** | `DuckDB` (`duckdb==1.5.6`) | `src/pipeline_1_ingestion/tabular_store.py`, `src/pipeline_2_retrieval/tabular_engine.py` | In-process SQL analytics over CSV, Excel, and PDF tables with read-only guardrails and `LIMIT 15` |
| **LLM Generation** | `Groq` (`qwen/qwen3.8-27b` / Llama), `Google Gemini` (`gemini-1.5-flash`), local HuggingFace (`google/gemma-2b-it`), `MockGenerator` | `src/pipeline_3_generation/generator.py` | Closed-world citation-constrained synthesis, coreference/SQL generation, and disclaimed open-world fallback |
| **Faithfulness Verification** | `cross-encoder/nli-deberta-v3-base` (`transformers` + `torch`) | `src/pipeline_4_verification/nli_model.py`, `adjudicator.py`, `claim_extractor.py` | Batched atomic claim NLI classification (`ENTAILED`, `NEUTRAL`, `CONTRADICTION`) and Trust Score grading |
| **API & Relational Ledger** | `FastAPI`, `Uvicorn`, `Pydantic v2`, `SQLAlchemy 2.0`, `SQLite`, `bcrypt`, `PyJWT` | `src/api.py`, `src/common/schemas.py`, `src/database/` | Strict contract validation, multi-turn thread/audit persistence, tenant isolation, REST endpoints |
| **Frontend Observability UI** | `React 19`, `Vite 8`, `lucide-react`, pure custom CSS3 | `frontend/src/` | Dark-mode audit console with dual-mode grounding cards, interactive `[Doc-k]` pills, drawers, and DuckDB inspector |

---

## Repository Structure

```text
TrustRAG/
├── .gitignore                        # Excludes secrets, .venv, DBs, Qdrant blobs, manifest, scratch
├── configs/
│   └── config.yaml                   # Central ingestion, chunking, retrieval, model, NLI, & DB settings
├── data/
│   └── raw/
│       └── .gitkeep                  # Vault drop-zone for PDFs, CSVs, XLSX, TXT, and images
├── demo.py                           # CLI diagnostics (--check, --query, --stress, interactive REPL)
├── requirements.txt                  # Python dependencies
├── src/
│   ├── __init__.py
│   ├── api.py                        # FastAPI server & TrustAuditReport serialization gateway
│   ├── main.py                       # TrustRAGPipeline end-to-end orchestrator
│   ├── common/
│   │   ├── config.py                 # YAML + .env Pydantic BaseSettings loader
│   │   ├── schemas.py                # Strict Pydantic v2 contracts (GroundingMode, TrustAuditReport, etc.)
│   │   └── tracer.py                 # Stage-by-stage execution & latency call tracer
│   ├── database/
│   │   ├── auth.py                   # Bcrypt hashing & HS256 JWT token utilities
│   │   ├── connection.py             # SQLAlchemy engine, SQLite FK pragmas, & session management
│   │   ├── models.py                 # User, ChatThread, & Message ORM models
│   │   └── repository.py             # Tenant-isolated DAO & TrustAuditReport ledger persistence
│   ├── pipeline_1_ingestion/         # Discover, manifest, PDF/image/tabular readers, chunker, embedder, Qdrant, DuckDB
│   ├── pipeline_2_retrieval/         # Conversational rewriter, scope router, dense/BM25, RRF, MiniLM reranker, DuckDB SQL, gap detector
│   ├── pipeline_3_generation/        # Adaptive context compactor (with table block preservation), XML prompts, LLM adapters, citation validator
│   ├── pipeline_4_verification/      # AtomicClaimExtractor, DeBERTa-v3 NLI model, AuditAdjudicator
│   └── pipeline_5_self_correction/   # Rule-based QueryDecomposer & 1-pass SelfCorrector w/ selective pruning
├── frontend/
│   ├── .oxlintrc.json                # Oxlint configuration
│   ├── index.html                    # SPA root shell
│   ├── package.json                  # React 19 + Vite 8 + Lucide scripts & dependencies
│   ├── vite.config.js                # Vite dev server (:5173) & /api proxy to FastAPI (:8000)
│   └── src/
│       ├── App.jsx                   # Root state & FastAPI integration
│       ├── App.css & index.css       # Dark observability styling & layout tokens
│       ├── Sidebar.jsx               # Thread history & collapsible Document/DuckDB Vault
│       ├── ChatArea.jsx              # Chat viewport & auto-expanding query composer
│       ├── MessageItem.jsx           # Dual-mode cards, clickable [Doc-k] pills, & DuckDB guard
│       ├── DuckDBInspector.jsx       # Executed SQL viewer & formatted tabular result grid
│       ├── EvidenceInspectorDrawer.jsx # Chunk snippet, score, breadcrumb, & match-type inspector
│       ├── TrustAuditDrawer.jsx      # Claim-level DeBERTa-v3 NLI & latency breakdown drawer
│       └── ProvenanceModal.jsx       # Coordinate provenance modal component
└── tests/                            # 21 pytest unit & integration suites (API, hardening, isolation, pipelines 1–5)
```

---

## Quickstart Installation & Local Deployment

### Prerequisites
- **Python 3.11+**
- **Node.js 20+** and **npm**
- (Optional) API key for **Groq** or **Google Gemini** (`MockGenerator` works offline without API keys for deterministic testing).

---

### 1. Backend Setup

```bash
# Clone repository and navigate to root
cd TrustRAG

# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# Install Python dependencies
pip install -r requirements.txt
```

### 2. Environment Configuration (`.env`)

Create a `.env` file at the repository root (already gitignored):

```ini
# LLM Provider: groq | gemini | hf | mock
GENERATOR_PROVIDER=groq
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=qwen/qwen3.8-27b

# Optional Gemini alternative
GEMINI_API_KEY=
GEMINI_MODEL=gemini-1.5-flash

# Optional database & JWT security overrides
DATABASE_URL=sqlite:///data/trustrag.db
JWT_SECRET=change-this-in-production
```

Place source documents (`.pdf`, `.csv`, `.xlsx`, `.txt`, `.png`, `.jpg`) inside `data/raw/`. On startup, TrustRAG automatically scans `data/`, registers structured tables into DuckDB, computes SHA-256 fingerprints in `data/processed/ingestion_manifest.json`, and indexes chunk embeddings into `data/qdrant_db/`.

### 3. Run the FastAPI Backend

```bash
PYTHONPATH=. .venv/bin/uvicorn src.api:app --host 127.0.0.1 --port 8000 --reload
```

### 4. Frontend Setup & Launch

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open **`http://localhost:5173`** in your browser. Vite automatically proxies `/api/*` requests to `http://127.0.0.1:8000`.

To lint or create a production bundle:

```bash
cd frontend
npm run lint
npm run build
```

---

### 5. CLI Diagnostics (`demo.py`)

Run startup verification, single-query audits, stress benchmarks, or the interactive terminal REPL directly from the repository root:

```bash
# Verify document vault, Qdrant hydration, and DuckDB schemas
PYTHONPATH=. .venv/bin/python demo.py --check

# Execute a single closed-world or tabular query
PYTHONPATH=. .venv/bin/python demo.py --query "According to Table IV in Sigma-Hunter, what is the syntax score and overall score of Sigma-Hunter-Mistral compared to untuned mistral:latest?"

# Force full re-indexing across data/
PYTHONPATH=. .venv/bin/python demo.py --force-reindex --check

# Run extraction latency, chunk density, and recall stress benchmark
PYTHONPATH=. .venv/bin/python demo.py --stress

# Launch interactive diagnostic REPL
PYTHONPATH=. .venv/bin/python demo.py
```

---

### 6. Running the Test Suite (`pytest`)

```bash
# Run full test suite
PYTHONPATH=. .venv/bin/pytest tests/ -v

# Run targeted fast suites
PYTHONPATH=. .venv/bin/pytest tests/test_api_contract.py -v
PYTHONPATH=. .venv/bin/pytest tests/test_engine_hardening.py -v
```
