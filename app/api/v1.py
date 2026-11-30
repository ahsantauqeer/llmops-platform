from datetime import timezone

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from app.core.auth import Principal, require_scope
from app.core.errors import PlatformError
from app.schemas.chat import ChatCompletionRequest, ChatCompletionResponse

router = APIRouter(prefix="/v1", tags=["inference"])


@router.get("/models")
async def list_models(request: Request, _: Principal = Depends(require_scope("inference"))) -> dict:
    """Enabled aliases with public metadata only (no endpoints or credentials)."""
    c = request.app.state.container
    data = []
    for alias in sorted(c.registry.all_aliases()):
        models = c.registry.models_for_alias(alias)
        if not models:
            continue
        limits = [m.context_limit for m in models if m.context_limit]
        data.append({
            "id": alias,
            "object": "model",
            "backends": len(models),
            "context_limit": max(limits) if limits else None,
            "default": alias == c.settings.default_model_alias,
            "tags": sorted({t for m in models for t in m.tags}),
        })
    return {"object": "list", "data": data}


@router.post("/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(body: ChatCompletionRequest, request: Request,
                           principal: Principal = Depends(require_scope("inference"))):
    """Non-streaming returns JSON. With `"stream": true` returns Server-Sent Events in the OpenAI
    chunk format; the last data chunk carries `usage` and `llmops` (incl. ttft_ms), then `[DONE]`."""
    c = request.app.state.container
    if principal.key_id:
        await c.rate_limiter.check(principal.key_id)
    if body.stream:
        # Errors before the first token raise here and become normal JSON error responses.
        stream = await c.inference.start_stream(body, principal, request_id=request.state.request_id)
        return StreamingResponse(stream, media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
    return await c.inference.complete(body, principal, request_id=request.state.request_id)


@router.get("/requests/{request_id}")
async def get_request(request_id: str, request: Request,
                      principal: Principal = Depends(require_scope("inference"))) -> dict:
    c = request.app.state.container
    rec = await c.request_log.get(request_id)
    # Non-admin keys may only see their own requests; 404 either way to avoid leaking IDs.
    if rec is None or ("admin" not in principal.scopes and rec.api_key_id != principal.key_id):
        raise PlatformError("not_found", "Request not found", 404)
    return serialize_record(rec)


def _iso_utc(dt) -> str | None:
    if dt is None:
        return None
    if dt.tzinfo is None:  # SQLite drops tz info; values are stored in UTC
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.isoformat()


def serialize_record(rec) -> dict:
    return {
        "id": rec.id,
        "created_at": _iso_utc(rec.created_at),
        "requested_alias": rec.requested_alias,
        "resolved_alias": rec.resolved_alias,
        "model_id": rec.model_id,
        "provider": rec.provider_id,
        "provider_model": rec.provider_model,
        "status": rec.status,
        "http_status": rec.http_status,
        "latency_ms": rec.latency_ms,
        "prompt_tokens": rec.prompt_tokens,
        "completion_tokens": rec.completion_tokens,
        "cache_hit": rec.cache_hit,
        "streamed": bool(rec.streamed),
        "ttft_ms": rec.ttft_ms,
        "fallback_used": rec.fallback_used,
        "attempts": rec.attempts,
        "route_reason": rec.route_reason,
        "error_code": rec.error_code,
        "error_message": rec.error_message,
    }
