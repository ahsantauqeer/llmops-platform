"""API-key authentication. Only SHA-256 hashes of keys are stored."""
import hashlib
import hmac
import secrets
import uuid
from dataclasses import dataclass, field

from fastapi import Depends, Request
from sqlalchemy import select

from app.core.errors import PlatformError
from app.db.models import ApiKey

KEY_PREFIX = "llmops_"


@dataclass
class Principal:
    key_id: str | None
    owner: str
    scopes: set[str] = field(default_factory=set)


def hash_key(raw: str) -> str:
    # Keys are 256-bit random tokens, so a fast hash is appropriate (no password stretching needed).
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def generate_key() -> str:
    return KEY_PREFIX + secrets.token_urlsafe(32)


async def ensure_bootstrap_admin(db, raw_key: str) -> None:
    """Store the hash of LLMOPS_ADMIN_API_KEY so the operator can call admin endpoints."""
    if not raw_key:
        return
    h = hash_key(raw_key)
    async with db.sessionmaker() as session:
        existing = await session.scalar(select(ApiKey).where(ApiKey.key_hash == h))
        if existing:
            return
        session.add(ApiKey(id="bootstrap-admin-" + uuid.uuid4().hex[:8], owner="bootstrap-admin", key_hash=h,
                           key_prefix=raw_key[:10], scopes=["admin", "inference"], enabled=True))
        await session.commit()


async def create_api_key(db, owner: str, scopes: list[str]) -> tuple[ApiKey, str]:
    raw = generate_key()
    record = ApiKey(id="key-" + uuid.uuid4().hex[:12], owner=owner, key_hash=hash_key(raw),
                    key_prefix=raw[:12], scopes=list(scopes), enabled=True)
    async with db.sessionmaker() as session:
        session.add(record)
        await session.commit()
    return record, raw


async def authenticate(request: Request) -> Principal:
    c = request.app.state.container
    if not c.settings.auth_enabled:
        return Principal(key_id=None, owner="anonymous", scopes={"admin", "inference"})
    header = request.headers.get("authorization", "")
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise PlatformError("unauthorized", "Missing or malformed Authorization: Bearer <API_KEY> header", 401)
    h = hash_key(token.strip())
    try:
        async with c.db.sessionmaker() as session:
            record = await session.scalar(select(ApiKey).where(ApiKey.key_hash == h))
    except Exception:
        # Fail closed: keys cannot be verified without the database.
        raise PlatformError("auth_unavailable", "Authentication store unavailable; try again later", 503)
    if record is None or not record.enabled or not hmac.compare_digest(record.key_hash, h):
        raise PlatformError("unauthorized", "Invalid or disabled API key", 401)
    principal = Principal(key_id=record.id, owner=record.owner, scopes=set(record.scopes or []))
    request.state.principal = principal
    return principal


def require_scope(scope: str):
    async def dep(principal: Principal = Depends(authenticate)) -> Principal:
        if scope not in principal.scopes:
            raise PlatformError("forbidden", f"API key lacks the '{scope}' scope", 403)
        return principal

    return dep
