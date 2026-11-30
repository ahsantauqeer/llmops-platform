from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

router = APIRouter(tags=["health"])


@router.get("/health")
async def health() -> dict:
    """Liveness: the API process is up."""
    return {"status": "ok"}


@router.get("/ready")
async def ready(request: Request):
    """Readiness: required dependencies reachable. Providers are reported but not required."""
    c = request.app.state.container
    db_ok = await c.db.ping()
    cache_ok = await c.cache_backend.ping() if c.cache_backend else None
    providers = {
        pid: {"healthy": c.health.is_healthy(pid), "last_error": c.health.states.get(pid).last_error
              if pid in c.health.states else None}
        for pid, p in c.registry.providers.items() if p.enabled
    }
    ok = db_ok
    body = {
        "status": "ready" if ok else "not_ready",
        "database": "ok" if db_ok else "down",
        "cache": {"backend": getattr(c.cache_backend, "backend", None), "ok": cache_ok},
        "providers": providers,
    }
    return JSONResponse(status_code=200 if ok else 503, content=body)


@router.get("/metrics", include_in_schema=False)
async def prometheus_metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
