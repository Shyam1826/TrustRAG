r"""
================================================================================
1. PURPOSE & ROLE:
   - Module: src/auth.py
   - Role: Self-contained Multi-User Authentication, Vault State, & Session Store.
   - Purpose: Manages persistent SQLite user accounts, per-user active document vault
     paths (`user_vaults`), per-user conversational sessions/messages (`chat_sessions`,
     `chat_messages`), salted bcrypt/scrypt password hashing, PyJWT token minting &
     verification, and the FastAPI `get_current_user()` dependency.

2. INPUT (IP):
   - User registration and login credentials (username, email, password, full_name).
   - User vault directory updates and chat thread/message persistence payloads.
   - HTTP Bearer JWT tokens extracted by FastAPI security dependencies.

3. PROCESS UNDER THE HOOD:
   - Initializes SQLite database (`data/processed/users.db` by default) with foreign-key
     enforcement (`PRAGMA foreign_keys = ON`) and tables: `users`, `user_vaults`,
     `chat_sessions`, and `chat_messages`.
   - Hashes and verifies passwords via `bcrypt`, automatically falling back to stdlib
     `hashlib.scrypt` if `bcrypt` is unavailable.
   - Mints and validates HS256 JWT tokens via `PyJWT` using `JWT_SECRET` from environment
     (defaulting to a local development fallback key).
   - Provides FastAPI dependency `get_current_user()` validating `Authorization: Bearer <token>`
     and returning an `AuthenticatedUser` model or raising HTTP 401 Unauthorized.

4. OUTPUT (OP):
   - `AuthenticatedUser`, `AuthStore`, password/JWT helpers, and `get_current_user()`.
   - Consumed by: `src/api.py` and authentication/isolation test suites.

5. LIBRARIES & DEPENDENCIES:
   - sqlite3, hashlib, hmac, json, os, secrets, threading, uuid, datetime, pathlib.Path.
   - jwt (PyJWT), bcrypt (optional with stdlib scrypt fallback).
   - fastapi (Depends, HTTPException, status), fastapi.security (HTTPBearer, HTTPAuthorizationCredentials).
   - pydantic (BaseModel).
================================================================================
"""

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import sqlite3
import threading
from typing import Any, Dict, Iterator, List, Optional, Union
import uuid

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
import jwt
from pydantic import BaseModel

try:
    import bcrypt  # type: ignore
    _HAS_BCRYPT = True
except ImportError:
    bcrypt = None  # type: ignore
    _HAS_BCRYPT = False


DEFAULT_AUTH_DB_PATH = Path(os.getenv("AUTH_DB_PATH", "data/processed/users.db"))
_DEV_JWT_FALLBACK = "trustrag_dev_jwt_secret_fallback_change_in_prod_2026"
_JWT_ALGORITHM = os.getenv("JWT_ALGORITHM", "HS256")
_JWT_EXPIRE_MINUTES = int(os.getenv("JWT_EXPIRE_MINUTES", "1440"))

_bearer_scheme = HTTPBearer(auto_error=False)


class AuthenticatedUser(BaseModel):
    """Authenticated user profile returned by auth endpoints and get_current_user."""

    id: str
    username: str
    email: str
    full_name: Optional[str] = None
    is_active: bool = True
    created_at: Optional[str] = None


def _utcnow_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def get_jwt_secret() -> str:
    """Return JWT signing secret from JWT_SECRET env var or dev fallback."""
    secret = os.getenv("JWT_SECRET", "").strip()
    return secret if secret else _DEV_JWT_FALLBACK


def hash_password(plain_password: str) -> str:
    """Hash a plaintext password using bcrypt (or stdlib scrypt fallback)."""
    if not plain_password:
        raise ValueError("Password cannot be empty.")

    if _HAS_BCRYPT:
        salt = bcrypt.gensalt()
        return bcrypt.hashpw(plain_password.encode("utf-8"), salt).decode("utf-8")

    salt_hex = secrets.token_hex(16)
    derived = hashlib.scrypt(
        plain_password.encode("utf-8"),
        salt=bytes.fromhex(salt_hex),
        n=16384,
        r=8,
        p=1,
        dklen=32,
    )
    return f"scrypt${salt_hex}${derived.hex()}"


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify a plaintext password against a stored bcrypt or scrypt hash."""
    if not plain_password or not hashed_password:
        return False

    if hashed_password.startswith("scrypt$"):
        parts = hashed_password.split("$")
        if len(parts) != 3:
            return False
        _, salt_hex, expected_hex = parts
        try:
            derived = hashlib.scrypt(
                plain_password.encode("utf-8"),
                salt=bytes.fromhex(salt_hex),
                n=16384,
                r=8,
                p=1,
                dklen=32,
            )
            return hmac.compare_digest(derived.hex(), expected_hex)
        except (ValueError, TypeError):
            return False

    if _HAS_BCRYPT:
        try:
            return bcrypt.checkpw(
                plain_password.encode("utf-8"),
                hashed_password.encode("utf-8"),
            )
        except (ValueError, TypeError):
            return False

    return False


def create_access_token(
    user_id: str,
    username: str,
    email: str,
    expires_delta: Optional[timedelta] = None,
) -> str:
    """Mint a signed JWT access token for an authenticated user."""
    now = datetime.now(timezone.utc)
    delta = expires_delta if expires_delta is not None else timedelta(minutes=_JWT_EXPIRE_MINUTES)
    expire = now + delta

    payload: Dict[str, Any] = {
        "sub": str(user_id),
        "username": str(username),
        "email": str(email),
        "iat": int(now.timestamp()),
        "exp": int(expire.timestamp()),
    }
    return jwt.encode(payload, get_jwt_secret(), algorithm=_JWT_ALGORITHM)


def decode_access_token(token: str) -> Dict[str, Any]:
    """Decode and verify a JWT access token."""
    if not token or not token.strip():
        raise ValueError("Authentication token is missing.")
    try:
        return jwt.decode(token.strip(), get_jwt_secret(), algorithms=[_JWT_ALGORITHM])
    except jwt.ExpiredSignatureError as e:
        raise ValueError("Authentication token has expired.") from e
    except jwt.InvalidTokenError as e:
        raise ValueError("Invalid authentication token.") from e


class AuthStore:
    """Thread-safe SQLite store for users, per-user vault directories, and chat sessions/messages."""

    def __init__(self, db_path: Optional[Union[str, Path]] = None) -> None:
        self.db_path = Path(db_path) if db_path else Path(os.getenv("AUTH_DB_PATH", str(DEFAULT_AUTH_DB_PATH)))
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY,
                    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    hashed_password TEXT NOT NULL,
                    full_name TEXT,
                    is_active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS user_vaults (
                    user_id TEXT PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
                    active_source_dir TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chat_sessions (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    title TEXT NOT NULL DEFAULT 'New Conversation',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_chat_sessions_user_updated
                    ON chat_sessions(user_id, updated_at DESC);

                CREATE TABLE IF NOT EXISTS chat_messages (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL REFERENCES chat_sessions(id) ON DELETE CASCADE,
                    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    citations_json TEXT,
                    audit_report_json TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_chat_messages_session_created
                    ON chat_messages(session_id, created_at ASC);
                """
            )

    @staticmethod
    def _row_to_user(row: sqlite3.Row) -> AuthenticatedUser:
        return AuthenticatedUser(
            id=row["id"],
            username=row["username"],
            email=row["email"],
            full_name=row["full_name"],
            is_active=bool(row["is_active"]),
            created_at=row["created_at"],
        )

    # ------------------------------------------------------------------
    # Users
    # ------------------------------------------------------------------

    def create_user(
        self,
        username: str,
        password: str,
        email: Optional[str] = None,
        full_name: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> AuthenticatedUser:
        clean_username = (username or "").strip()
        if len(clean_username) < 2:
            raise ValueError("Username must be at least 2 characters long.")
        if not password or len(password) < 4:
            raise ValueError("Password must be at least 4 characters long.")

        clean_email = (email or "").strip().lower()
        if not clean_email:
            clean_email = clean_username.lower() if "@" in clean_username else f"{clean_username.lower()}@trustrag.local"

        uid = str(user_id) if user_id else f"usr_{uuid.uuid4().hex[:12]}"
        hashed_pw = hash_password(password)
        now = _utcnow_iso()

        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id FROM users WHERE username = ? OR email = ?;",
                (clean_username, clean_email),
            ).fetchone()
            if existing:
                raise ValueError(f"An account with username '{clean_username}' or email '{clean_email}' already exists.")

            conn.execute(
                """
                INSERT INTO users (id, username, email, hashed_password, full_name, is_active, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, 1, ?, ?);
                """,
                (
                    uid,
                    clean_username,
                    clean_email,
                    hashed_pw,
                    full_name.strip() if full_name else None,
                    now,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM users WHERE id = ?;", (uid,)).fetchone()
            return self._row_to_user(row)

    def authenticate_user(self, username_or_email: str, password: str) -> Optional[AuthenticatedUser]:
        identifier = (username_or_email or "").strip()
        if not identifier or not password:
            return None

        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE username = ? OR email = ?;",
                (identifier, identifier.lower()),
            ).fetchone()
            if not row or not bool(row["is_active"]):
                return None
            if not verify_password(password, row["hashed_password"]):
                return None
            return self._row_to_user(row)

    def get_user_by_id(self, user_id: str) -> Optional[AuthenticatedUser]:
        if not user_id:
            return None
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE id = ?;", (str(user_id),)).fetchone()
            return self._row_to_user(row) if row else None

    # ------------------------------------------------------------------
    # Per-User Vault State (`user_vaults`)
    # ------------------------------------------------------------------

    def get_user_vault_dir(self, user_id: str) -> Optional[str]:
        if not user_id:
            return None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT active_source_dir FROM user_vaults WHERE user_id = ?;",
                (str(user_id),),
            ).fetchone()
            return row["active_source_dir"] if row else None

    def set_user_vault_dir(self, user_id: str, active_source_dir: str) -> None:
        if not user_id:
            raise ValueError("user_id is required to update vault state.")
        now = _utcnow_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO user_vaults (user_id, active_source_dir, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    active_source_dir = excluded.active_source_dir,
                    updated_at = excluded.updated_at;
                """,
                (str(user_id), str(active_source_dir), now),
            )

    # ------------------------------------------------------------------
    # Per-User Chat Sessions & Messages (`chat_sessions`, `chat_messages`)
    # ------------------------------------------------------------------

    def create_session(
        self,
        user_id: str,
        title: str = "New Conversation",
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        sid = str(session_id) if session_id else f"thread_{uuid.uuid4().hex[:12]}"
        now = _utcnow_iso()
        clean_title = (title or "New Conversation").strip()[:255] or "New Conversation"

        with self._connect() as conn:
            existing = conn.execute("SELECT id, user_id FROM chat_sessions WHERE id = ?;", (sid,)).fetchone()
            if existing and existing["user_id"] != str(user_id):
                raise PermissionError(f"Session '{sid}' belongs to another user.")
            if not existing:
                conn.execute(
                    """
                    INSERT INTO chat_sessions (id, user_id, title, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?);
                    """,
                    (sid, str(user_id), clean_title, now, now),
                )
            row = conn.execute(
                "SELECT * FROM chat_sessions WHERE id = ? AND user_id = ?;",
                (sid, str(user_id)),
            ).fetchone()
            return dict(row)

    def get_session(self, session_id: str, user_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM chat_sessions WHERE id = ? AND user_id = ?;",
                (str(session_id), str(user_id)),
            ).fetchone()
            return dict(row) if row else None

    def session_belongs_to_other_user(self, session_id: str, user_id: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT user_id FROM chat_sessions WHERE id = ?;",
                (str(session_id),),
            ).fetchone()
            return bool(row and row["user_id"] != str(user_id))

    def list_sessions(self, user_id: str, limit: int = 100) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM chat_sessions
                WHERE user_id = ?
                ORDER BY updated_at DESC, created_at DESC
                LIMIT ?;
                """,
                (str(user_id), int(limit)),
            ).fetchall()
            return [dict(r) for r in rows]

    def update_session_title(self, session_id: str, user_id: str, title: str) -> bool:
        now = _utcnow_iso()
        clean_title = (title or "New Conversation").strip()[:255] or "New Conversation"
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE chat_sessions
                SET title = ?, updated_at = ?
                WHERE id = ? AND user_id = ?;
                """,
                (clean_title, now, str(session_id), str(user_id)),
            )
            return cur.rowcount > 0

    def delete_session(self, session_id: str, user_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM chat_sessions WHERE id = ? AND user_id = ?;",
                (str(session_id), str(user_id)),
            )
            return cur.rowcount > 0

    def delete_all_sessions(self, user_id: str) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM chat_sessions WHERE user_id = ?;",
                (str(user_id),),
            )
            return int(cur.rowcount)

    def add_message(
        self,
        session_id: str,
        user_id: str,
        role: str,
        content: str,
        citations: Optional[Any] = None,
        audit_report: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        mid = f"msg_{uuid.uuid4().hex[:12]}"
        now = _utcnow_iso()
        cit_json = json.dumps(citations, default=str) if citations is not None else None
        audit_json = json.dumps(audit_report, default=str) if audit_report is not None else None

        with self._connect() as conn:
            sess = conn.execute(
                "SELECT id, user_id FROM chat_sessions WHERE id = ?;",
                (str(session_id),),
            ).fetchone()
            if sess and sess["user_id"] != str(user_id):
                raise PermissionError("Cannot append message to another user's session.")
            if not sess:
                conn.execute(
                    """
                    INSERT INTO chat_sessions (id, user_id, title, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?);
                    """,
                    (str(session_id), str(user_id), "New Conversation", now, now),
                )

            conn.execute(
                """
                INSERT INTO chat_messages (id, session_id, user_id, role, content, citations_json, audit_report_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (mid, str(session_id), str(user_id), str(role), str(content), cit_json, audit_json, now),
            )
            conn.execute(
                "UPDATE chat_sessions SET updated_at = ? WHERE id = ? AND user_id = ?;",
                (now, str(session_id), str(user_id)),
            )
            row = conn.execute("SELECT * FROM chat_messages WHERE id = ?;", (mid,)).fetchone()
            return self._row_to_message(row)

    def list_messages(self, session_id: str, user_id: str, limit: int = 200) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            sess = conn.execute(
                "SELECT user_id FROM chat_sessions WHERE id = ?;",
                (str(session_id),),
            ).fetchone()
            if not sess or sess["user_id"] != str(user_id):
                return []
            rows = conn.execute(
                """
                SELECT * FROM chat_messages
                WHERE session_id = ? AND user_id = ?
                ORDER BY created_at ASC, rowid ASC
                LIMIT ?;
                """,
                (str(session_id), str(user_id), int(limit)),
            ).fetchall()
            return [self._row_to_message(r) for r in rows]

    @staticmethod
    def _row_to_message(row: sqlite3.Row) -> Dict[str, Any]:
        citations = json.loads(row["citations_json"]) if row["citations_json"] else []
        audit_report = json.loads(row["audit_report_json"]) if row["audit_report_json"] else {}
        return {
            "id": row["id"],
            "session_id": row["session_id"],
            "user_id": row["user_id"],
            "role": row["role"],
            "content": row["content"],
            "citations": citations,
            "audit_report": audit_report,
            "created_at": row["created_at"],
        }


# Singleton AuthStore Manager
_auth_store_instance: Optional[AuthStore] = None


def get_auth_store() -> AuthStore:
    """Retrieve or initialize the active AuthStore SQLite singleton."""
    global _auth_store_instance
    if _auth_store_instance is None:
        _auth_store_instance = AuthStore()
    return _auth_store_instance


def set_auth_store(store: Optional[AuthStore]) -> None:
    """Assign an explicit AuthStore instance (useful for isolated tests)."""
    global _auth_store_instance
    _auth_store_instance = store


def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer_scheme),
) -> AuthenticatedUser:
    """FastAPI dependency validating Bearer JWT and returning the authenticated user."""
    auth_exc = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Not authenticated. Valid Bearer token required.",
        headers={"WWW-Authenticate": "Bearer"},
    )
    if credentials is None or credentials.scheme.lower() != "bearer" or not credentials.credentials:
        raise auth_exc

    try:
        payload = decode_access_token(credentials.credentials)
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(e),
            headers={"WWW-Authenticate": "Bearer"},
        ) from e

    user_id = payload.get("sub")
    if not user_id:
        raise auth_exc

    user = get_auth_store().get_user_by_id(str(user_id))
    if user is None or not user.is_active:
        raise auth_exc

    return user
