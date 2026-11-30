from fastapi import APIRouter, Depends, Query, Request
from sqlalchemy import select

from app.api.v1 import serialize_record
from app.core.auth import Principal, create_api_key, require_scope
from app.core.errors import PlatformError
from app.db.models import ApiKey, Model, Provider
from app.schemas.admin import ApiKeyCreate, ApiKeyCreated, ModelIn, ModelOut, ModelPatch, ProviderIn, ProviderOut

router = APIRouter(prefix="/admin", tags=["admin"], dependencies=[Depends(require_scope("admin"))])


@router.get("/providers", response_model=list[ProviderOut])
async def list_providers(request: Request):
    c = request.app.state.container
    async with c.db.sessionmaker() as s:
        rows = (await s.scalars(select(Provider).order_by(Provider.id))).all()
    out = []
    for p in rows:
        item = ProviderOut.model_validate(p)
        item.healthy = c.health.is_healthy(p.id) if p.enabled else None
        out.append(item)
    return out


@router.post("/providers", response_model=ProviderOut)
async def upsert_provider(body: ProviderIn, request: Request):
    """Register a provider, or update it if the id already exists."""
    c = request.app.state.container
    async with c.db.sessionmaker() as s:
        row = await s.get(Provider, body.id)
        if row is None:
            row = Provider(**body.model_dump())
            s.add(row)
        else:
            for k, v in body.model_dump().items():
                setattr(row, k, v)
        await s.commit()
        await s.refresh(row)
    await c.reload_registry()
    return ProviderOut.model_validate(row)


@router.get("/models", response_model=list[ModelOut])
async def list_all_models(request: Request):
    c = request.app.state.container
    async with c.db.sessionmaker() as s:
        return (await s.scalars(select(Model).order_by(Model.alias, Model.priority.desc()))).all()


@router.post("/models", response_model=ModelOut, status_code=201)
async def create_model(body: ModelIn, request: Request):
    c = request.app.state.container
    async with c.db.sessionmaker() as s:
        if await s.get(Model, body.id):
            raise PlatformError("conflict", f"Model '{body.id}' already exists; use PATCH", 409)
        if not await s.get(Provider, body.provider_id):
            raise PlatformError("invalid_request", f"Unknown provider '{body.provider_id}'", 400)
        data = body.model_dump()
        data["display_name"] = data["display_name"] or body.id
        row = Model(**data)
        s.add(row)
        await s.commit()
        await s.refresh(row)
    await c.reload_registry()
    return row


@router.patch("/models/{model_id}", response_model=ModelOut)
async def patch_model(model_id: str, body: ModelPatch, request: Request):
    """Enable/disable or update a model. Takes effect immediately (registry reload)."""
    c = request.app.state.container
    async with c.db.sessionmaker() as s:
        row = await s.get(Model, model_id)
        if row is None:
            raise PlatformError("not_found", f"Model '{model_id}' not found", 404)
        for k, v in body.model_dump(exclude_unset=True).items():
            setattr(row, k, v)
        await s.commit()
        await s.refresh(row)
    await c.reload_registry()
    return row


@router.post("/api-keys", response_model=ApiKeyCreated, status_code=201)
async def new_api_key(body: ApiKeyCreate, request: Request):
    c = request.app.state.container
    rec, raw = await create_api_key(c.db, body.owner, body.scopes)
    return ApiKeyCreated(id=rec.id, owner=rec.owner, scopes=rec.scopes, api_key=raw)


@router.get("/api-keys")
async def list_api_keys(request: Request):
    c = request.app.state.container
    async with c.db.sessionmaker() as s:
        rows = (await s.scalars(select(ApiKey).order_by(ApiKey.created_at))).all()
    return [{"id": r.id, "owner": r.owner, "key_prefix": r.key_prefix, "scopes": r.scopes,
             "enabled": r.enabled, "created_at": r.created_at.isoformat()} for r in rows]


@router.patch("/api-keys/{key_id}")
async def set_api_key_enabled(key_id: str, request: Request, enabled: bool = Query(...)):
    c = request.app.state.container
    async with c.db.sessionmaker() as s:
        row = await s.get(ApiKey, key_id)
        if row is None:
            raise PlatformError("not_found", "API key not found", 404)
        row.enabled = enabled
        await s.commit()
    return {"id": key_id, "enabled": enabled}


@router.get("/stats")
async def stats(request: Request, window_minutes: int = Query(60, ge=1, le=10080)):
    c = request.app.state.container
    data = await c.request_log.stats(window_minutes)
    data["providers"] = {
        pid: {"healthy": c.health.is_healthy(pid), "type": p.type,
              "last_error": c.health.states[pid].last_error if pid in c.health.states else None}
        for pid, p in c.registry.providers.items() if p.enabled
    }
    data["cache_backend"] = getattr(c.cache_backend, "backend", None)
    data["persistence_write_failures"] = c.request_log.write_failures
    return data


@router.get("/requests")
async def recent_requests(request: Request, limit: int = Query(50, ge=1, le=500)):
    c = request.app.state.container
    return [serialize_record(r) for r in await c.request_log.recent(limit)]
