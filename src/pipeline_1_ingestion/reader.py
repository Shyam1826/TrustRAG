r"""
================================================================================
1. PURPOSE & ROLE:
   - Module: src/pipeline_1_ingestion/reader.py
   - Role: Multi-format document reader and tabular serialization engine for TrustRAG.
   - Purpose: Ingests unstructured documents (PDFs, Markdown, plain text, RTF, DOCX) and
     structured tabular workbooks (Excel `.xlsx`, `.xls`, CSV, TSV) into standardized
     page/sheet-level text representations with structural section headers and semantic
     key-value row serialization.

2. INPUT (IP):
   - file_path (str | Path): Absolute or relative filesystem path to the target document.
   - doc_id (str, optional): Target document identifier derived from relative filepath.

3. PROCESS UNDER THE HOOD:
   - Validates existence and supported file extension.
   - Excel Workbook Processing (`read_excel`):
     * Dynamically verifies optional dependencies (`pandas`, `openpyxl`). If missing, raises
       a descriptive runtime error directing the user to install them.
     * Iterates through every sheet in the workbook using `pd.ExcelFile`.
     * Drops completely empty rows and columns (`df.dropna(how='all')`).
     * Handles duplicated or unlabelled headers cleanly (e.g. `Unnamed:` columns or duplicate names).
     * Serializes each non-empty data row into a semantic key-value record:
       `[Sheet: <SheetName>] <Col1>: <Val1> | <Col2>: <Val2> | ...`
     * Prepend structural Markdown section headers `## Sheet: <SheetName>` to ensure
       compatibility with downstream hierarchical chunking and metadata preservation.
     * Emits a dictionary per sheet containing 1-indexed `page_number` and `raw_text`.
   - Unified Reader Dispatcher (`read_document`):
     * Routes `.xlsx` and `.xls` to `read_excel()`.
     * Routes `.pdf` to `extract_pdf_pages()` in `parser.py`.
     * Routes `.docx` to `_read_docx()` (stdlib ZIP/XML fallback when `python-docx` is absent).
     * Routes `.rtf` to `_strip_rtf()` stdlib RTF control-word/group stripper.
     * Routes `.txt` and `.md` to UTF-8 reading preserving Markdown heading structure.
     * Routes `.csv` and `.tsv` to tabular row serializer handling nulls and arbitrary headers.

4. OUTPUT (OP):
   - list[dict[str, Any]]: Standardized list of page/sheet dictionaries containing:
     * "page_number" (int): 1-indexed physical page or sheet sequence number.
     * "raw_text" (str): Normalized, section-tagged text content ready for chunking.
   - Consumed by: `src/pipeline_1_ingestion/chunker.py` and `src/main.py`.

5. LIBRARIES & DEPENDENCIES:
   - pathlib.Path, re, unicodedata, xml.etree.ElementTree, zipfile: Stdlib readers and text normalizers.
   - typing: Type hints (List, Dict, Any, Optional, Union).
   - pandas, openpyxl: Tabular workbook ingestion.
   - src.pipeline_1_ingestion.parser: PDF page extraction fallback.
================================================================================
"""

from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple, Union
import unicodedata
import xml.etree.ElementTree as ET
import zipfile

from src.pipeline_1_ingestion.parser import extract_image_document, extract_pdf_pages


_RTF_SKIP_DESTINATIONS = frozenset({
    "fonttbl",
    "colortbl",
    "stylesheet",
    "info",
    "pict",
    "object",
    "header",
    "footer",
    "headerl",
    "headerr",
    "headerf",
    "footerl",
    "footerr",
    "footerf",
    "footnote",
    "listtable",
    "listoverridetable",
    "revtbl",
    "rsidtbl",
    "mmathpr",
    "fldinst",
    "themedata",
    "colorschememapping",
    "datastore",
    "xmlopen",
})

_RTF_CHAR_MAP = {
    "par": "\n",
    "line": "\n",
    "page": "\n\n",
    "sect": "\n\n",
    "row": "\n",
    "cell": " | ",
    "tab": "\t",
    "emdash": "—",
    "endash": "–",
    "emspace": " ",
    "enspace": " ",
    "qmspace": " ",
    "bullet": "•",
    "lquote": "‘",
    "rquote": "’",
    "ldblquote": "“",
    "rdblquote": "”",
}


def _strip_rtf(raw_rtf: str) -> str:
    """Strip RTF control words, escape codes, and non-body destination groups into plain text."""
    if not raw_rtf:
        return ""

    out: List[str] = []
    # Stack entries: [uc_skip_count, skip_group_bool]
    stack: List[List[Any]] = [[1, False]]
    skip_chars = 0
    i = 0
    n = len(raw_rtf)

    while i < n:
        ch = raw_rtf[i]
        if ch == "{":
            parent_uc, parent_skip = stack[-1]
            stack.append([parent_uc, parent_skip])
            i += 1
        elif ch == "}":
            if len(stack) > 1:
                stack.pop()
            skip_chars = 0
            i += 1
        elif ch == "\\":
            i += 1
            if i >= n:
                break
            nxt = raw_rtf[i]
            if nxt in ("\\", "{", "}"):
                if not stack[-1][1]:
                    if skip_chars > 0:
                        skip_chars -= 1
                    else:
                        out.append(nxt)
                i += 1
            elif nxt == "*":
                stack[-1][1] = True
                i += 1
            elif nxt == "~":
                if not stack[-1][1] and skip_chars == 0:
                    out.append(" ")
                skip_chars = max(0, skip_chars - 1)
                i += 1
            elif nxt == "_":
                if not stack[-1][1] and skip_chars == 0:
                    out.append("-")
                skip_chars = max(0, skip_chars - 1)
                i += 1
            elif nxt in ("-", "\r", "\n"):
                if nxt in ("\r", "\n") and not stack[-1][1]:
                    out.append("\n")
                i += 1
            elif nxt == "'":
                hex_bytes = bytearray()
                while i < n and raw_rtf[i] == "'" and i + 2 < n:
                    hex_pair = raw_rtf[i + 1:i + 3]
                    if re.fullmatch(r"[0-9a-fA-F]{2}", hex_pair):
                        hex_bytes.append(int(hex_pair, 16))
                        i += 3
                    else:
                        break
                    # Check if next char is another escaped hex byte
                    if i + 1 < n and raw_rtf[i] == "\\" and raw_rtf[i + 1] == "'":
                        i += 1
                    else:
                        break
                if hex_bytes and not stack[-1][1]:
                    if skip_chars > 0:
                        skip_chars = max(0, skip_chars - 1)
                    else:
                        out.append(hex_bytes.decode("cp1252", errors="ignore"))
                if not hex_bytes:
                    i += 1
            elif nxt.isalpha():
                word_start = i
                while i < n and raw_rtf[i].isalpha():
                    i += 1
                word = raw_rtf[word_start:i].lower()

                param_start = i
                if i < n and raw_rtf[i] == "-":
                    i += 1
                while i < n and raw_rtf[i].isdigit():
                    i += 1
                param_str = raw_rtf[param_start:i]
                if i < n and raw_rtf[i] == " ":
                    i += 1

                if word in _RTF_SKIP_DESTINATIONS:
                    stack[-1][1] = True
                elif word == "bin" and param_str and param_str != "-":
                    i += max(0, int(param_str))
                elif word == "pard" and not stack[-1][1]:
                    if out and not out[-1].endswith("\n"):
                        out.append("\n")
                elif word == "uc" and param_str and param_str != "-":
                    stack[-1][0] = max(0, int(param_str))
                elif word == "u" and param_str and param_str != "-":
                    codepoint = int(param_str)
                    if codepoint < 0:
                        codepoint += 65536
                    if not stack[-1][1] and 0 <= codepoint <= 0x10FFFF:
                        out.append(chr(codepoint))
                    skip_chars = stack[-1][0]
                elif not stack[-1][1] and word in _RTF_CHAR_MAP:
                    out.append(_RTF_CHAR_MAP[word])
            else:
                i += 1
        elif ch in ("\r", "\n"):
            i += 1
        else:
            if not stack[-1][1]:
                if skip_chars > 0:
                    skip_chars -= 1
                else:
                    out.append(ch)
            i += 1

    text = "".join(out)
    text = unicodedata.normalize("NFKC", text)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned


def _read_text_with_fallback(path: Path) -> str:
    """Read text files cleanly as UTF-8 with cp1252/ignore fallback."""
    raw_bytes = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-8", "cp1252"):
        try:
            text = raw_bytes.decode(encoding)
            text = text.replace("\r\n", "\n").replace("\r", "\n")
            return unicodedata.normalize("NFKC", text)
        except UnicodeDecodeError:
            continue
    text = raw_bytes.decode("utf-8", errors="ignore").replace("\r\n", "\n").replace("\r", "\n")
    return unicodedata.normalize("NFKC", text)


def _read_docx(path: Path) -> str:
    """Extract paragraphs and tables from a .docx file via python-docx or stdlib XML fallback."""
    try:
        import docx  # type: ignore

        doc = docx.Document(str(path))
        parts: List[str] = []
        for para in doc.paragraphs:
            t = para.text.strip()
            if not t:
                continue
            style_name = (para.style.name or "").lower() if para.style else ""
            if style_name.startswith("heading"):
                level_digits = "".join(ch for ch in style_name if ch.isdigit())
                level = min(4, max(1, int(level_digits))) if level_digits else 2
                parts.append(f"{'#' * level} {t}")
            else:
                parts.append(t)
        for table in doc.tables:
            for row in table.rows:
                cells = [c.text.strip().replace("\n", " ") for c in row.cells]
                if any(cells):
                    parts.append(" | ".join(cells))
        return unicodedata.normalize("NFKC", "\n\n".join(parts))
    except ImportError:
        pass
    except Exception:
        pass

    # Stdlib ZIP/XML fallback (zero extra dependencies)
    ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    parts = []
    with zipfile.ZipFile(str(path), "r") as zf:
        if "word/document.xml" not in zf.namelist():
            return ""
        root = ET.fromstring(zf.read("word/document.xml"))
        for p in root.iter(f"{ns}p"):
            texts = [t.text for t in p.iter(f"{ns}t") if t.text]
            line = "".join(texts).strip()
            if line:
                parts.append(line)
    return unicodedata.normalize("NFKC", "\n\n".join(parts))


def read_excel(file_path: Union[str, Path], doc_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """Parse and serialize all sheets in an Excel workbook into structured text blocks.

    Args:
        file_path: Path to the target Excel (.xlsx, .xls) file.
        doc_id: Optional unique identifier for the document.

    Returns:
        List of dictionaries with 'page_number' (sheet index) and 'raw_text'.

    Raises:
        FileNotFoundError: If the file does not exist.
        ImportError: If pandas or openpyxl dependencies are missing.
        RuntimeError: If workbook parsing encounters an unrecoverable error.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Excel workbook not found at path: {file_path}")

    try:
        import pandas as pd
    except ImportError as e:
        raise ImportError(
            "Optional Excel ingestion dependencies missing. "
            "Please install openpyxl and pandas using: pip install openpyxl pandas"
        ) from e

    try:
        engine = "openpyxl" if path.suffix.lower() == ".xlsx" else None
        excel_file = pd.ExcelFile(str(path), engine=engine)
    except Exception as e:
        raise RuntimeError(f"Failed to load Excel workbook '{path.name}': {e}") from e

    sheet_pages: List[Dict[str, Any]] = []

    for sheet_idx, sheet_name in enumerate(excel_file.sheet_names, start=1):
        try:
            df = excel_file.parse(sheet_name)
        except Exception as e:
            print(f"Warning: Could not parse sheet '{sheet_name}' in {path.name}: {e}")
            continue

        # 1. Discard completely empty rows and columns
        df = df.dropna(how="all").dropna(axis=1, how="all")
        if df.empty:
            continue

        # 2. Detect and clean header columns
        raw_cols = list(df.columns)
        clean_cols: List[str] = []
        for c_idx, col in enumerate(raw_cols):
            col_str = str(col).strip()
            if col_str.startswith("Unnamed:") or not col_str:
                clean_cols.append(f"Column_{c_idx + 1}")
            else:
                clean_cols.append(col_str)

        # 3. Serialize each row into semantic key-value records
        row_records: List[str] = []
        for _, row in df.iterrows():
            row_items: List[str] = []
            for col_name, val in zip(clean_cols, row):
                if pd.isna(val) or val is None:
                    continue
                val_str = str(val).strip()
                if not val_str or val_str.lower() == "nan":
                    continue
                # Format floating integers cleanly (e.g., 2026.0 -> 2026)
                if isinstance(val, float) and val.is_integer():
                    val_str = str(int(val))
                row_items.append(f"{col_name}: {val_str}")

            if row_items:
                row_line = f"[Sheet: {sheet_name}] " + " | ".join(row_items)
                row_records.append(row_line)

        if not row_records:
            continue

        # 4. Prepend structural Markdown section header
        sheet_text = f"## Sheet: {sheet_name}\n" + "\n".join(row_records)

        sheet_pages.append({
            "page_number": sheet_idx,
            "raw_text": sheet_text,
        })

    return sheet_pages


def read_document(
    file_path: Union[str, Path],
    doc_id: Optional[str] = None,
    tabular_store: Optional[Any] = None,
    user_id: Optional[str] = None,
    thread_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Universal document reader routing files to appropriate format serializers.

    Args:
        file_path: Path to target document file.
        doc_id: Optional unique identifier for the document.
        tabular_store: Optional TabularStore instance for registering PDF tables.
        user_id: Optional tenant user_id.
        thread_id: Optional tenant thread_id.

    Returns:
        List of dictionaries with 'page_number' and 'raw_text'.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Document file not found at path: {file_path}")

    ext = path.suffix.lower()

    if ext in (".xlsx", ".xls"):
        return read_excel(path, doc_id=doc_id)
    elif ext == ".pdf":
        return extract_pdf_pages(
            str(path),
            doc_id=doc_id,
            tabular_store=tabular_store,
            user_id=user_id,
            thread_id=thread_id,
        )
    elif ext in (".jpg", ".jpeg", ".png"):
        return extract_image_document(path, doc_id=doc_id)
    elif ext in (".csv", ".tsv"):
        delimiter = "\t" if ext == ".tsv" else ","
        try:
            import pandas as pd
            df = None
            for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
                try:
                    df = pd.read_csv(str(path), delimiter=delimiter, encoding=enc)
                    break
                except UnicodeDecodeError:
                    continue
            if df is None:
                df = pd.read_csv(str(path), delimiter=delimiter, encoding="utf-8", encoding_errors="ignore")
            df = df.dropna(how="all").dropna(axis=1, how="all")
            if df.empty:
                return []
            cols = [
                f"Column_{idx + 1}" if (pd.isna(c) or not str(c).strip() or str(c).strip().startswith("Unnamed:")) else str(c).strip()
                for idx, c in enumerate(df.columns)
            ]
            rows: List[str] = []
            for _, r in df.iterrows():
                items = []
                for raw_c, col_label in zip(df.columns, cols):
                    val = r[raw_c]
                    if pd.isna(val) or val is None:
                        continue
                    val_str = str(val).strip()
                    if not val_str or val_str.lower() == "nan":
                        continue
                    if isinstance(val, float) and val.is_integer():
                        val_str = str(int(val))
                    items.append(f"{col_label}: {val_str}")
                if items:
                    rows.append(" | ".join(items))
            if not rows:
                return []
            text = f"## Table: {path.stem}\n" + "\n".join(rows)
            return [{"page_number": 1, "raw_text": text}]
        except Exception:
            raw_text = _read_text_with_fallback(path)
            return [{"page_number": 1, "raw_text": raw_text}] if raw_text.strip() else []
    elif ext == ".rtf":
        raw_rtf = _read_text_with_fallback(path)
        cleaned = _strip_rtf(raw_rtf)
        return [{"page_number": 1, "raw_text": cleaned}] if cleaned.strip() else []
    elif ext == ".docx":
        cleaned = _read_docx(path)
        return [{"page_number": 1, "raw_text": cleaned}] if cleaned.strip() else []
    elif ext in (".txt", ".md"):
        cleaned = _read_text_with_fallback(path)
        return [{"page_number": 1, "raw_text": cleaned}] if cleaned.strip() else []
    else:
        # Fallback raw text reader
        raw_text = _read_text_with_fallback(path)
        return [{"page_number": 1, "raw_text": raw_text}] if raw_text.strip() else []
