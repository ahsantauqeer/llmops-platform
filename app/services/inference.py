"""The request path: route -> cache -> provider (retries/fallback) -> record -> respond.

Two entry points share validation, routing, caching and recording:
  complete()      -- normal JSON response
  start_stream()  -- Server-Sent Events (OpenAI chunk format)

Request deadline: every request gets one time budget (settings.request_deadline_s, or the
client's smaller `deadline_s`). Queue waits, attempts, retry backoff and fallbacks all draw on
it, and each attempt is capped at the time remaining, so fallbacks can no longer add up to
several times a model's timeout (the 771 s incident). When it runs out: 504 request_deadline_exceeded.

Streaming failure semantics:
  * Before the first token, retries and fallback work exactly as for normal
    requests, and a total failure is returned as a normal HTTP error (JSON).
  * After the first token, the text already sent cannot be retracted, so a
    failure ends the stream with an `error` event and is recorded as
    `provider_stream_interrupted`. No fallback is attempted mid-stream.
"""
import asyncio
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass

from app.core.auth import Principal
from app.core.config import Settings
from app.core.errors import PlatformError
from app.core.logging import log_event
from app.providers.base import ProviderError, ProviderRequest, ProviderResponse, StreamChunk
from app.providers.registry import ModelConfig, Registry
from app.routing.router import RoutePlan, estimate_tokens, plan_route
from app.schemas.chat import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    Choice,
    PlatformMeta,
    Usage,
)
from app.services import metrics
from app.services.cache import ResponseCache, build_cache_key, is_cacheable
from app.services.health import HealthTracker
from app.services.request_log import RequestLog

logger = logging.getLogger(__name__)

# Final error category -> (HTTP status, public error code)
ERROR_MAP = {
    "timeout": (504, "provider_timeout"),
    "deadline": (504, "request_deadline_exceeded"),
    "queue_timeout": (503, "provider_busy"),
    "connection": (503, "provider_unavailable"),
    "rate_limited": (503, "provider_rate_limited"),
    "server_error": (502, "provider_error"),
    "malformed_response": (502, "provider_malformed_response"),
    "model_not_found": (502, "provider_model_not_found"),
    "auth": (502, "provider_auth_failed"),
    "bad_request": (400, "provider_rejected_request"),
}
# Categories where trying the next candidate makes sense.
FALLBACK_OK = {"timeout", "queue_timeout", "connection", "rate_limited", "server_error",
               "malformed_response", "model_not_found", "auth"}


class Deadline:
    """Absolute monotonic deadline for one request. A `None` budget means no deadline."""

    def __init__(self, budget_s: float | None):
        self.budget_s = budget_s
        self.at = time.monotonic() + budget_s if budget_s else None

    def remaining(self) -> float | None:
        return None if self.at is None else self.at - time.monotonic()

    def cap(self, timeout_s: float) -> tuple[float, bool]:
        """(timeout to use for the next step, whether the deadline is what limits it)."""
        rem = self.remaining()
        if rem is None or rem >= timeout_s:
            return timeout_s, False
        if rem <= 0:
            raise self.exceeded()
        return rem, True

    def exceeded(self) -> ProviderError:
        return ProviderError("deadline", f"request deadline of {self.budget_s:g}s exceeded")


@dataclass
class Outcome:
    response: ProviderResponse
    model: ModelConfig
    attempts: int
    fallback_used: bool


def backoff_s(category: str, attempt: int) -> float:
    base = 1.0 if category == "rate_limited" else 0.25
    return min(8.0, base * (2 ** attempt))


def to_platform_error(err: ProviderError, attempts: int) -> PlatformError:
    status, code = ERROR_MAP.get(err.category, (502, "provider_error"))
    return PlatformError(code, err.message, status, {"attempts": attempts, "category": err.category})


def sse(obj) -> bytes:
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")


SSE_DONE = b"data: [DONE]\n\n"


class InferenceService:
    def __init__(self, settings: Settings, registry: Registry, health: HealthTracker,
                 cache: ResponseCache | None, request_log: RequestLog):
        self.settings = settings
        self.registry = registry
        self.health = health
        self.cache = cache
        self.request_log = request_log
        self._background: set[asyncio.Task] = set()

    # ------------------------------------------------------------------ shared steps

    def _validate(self, chat: ChatCompletionRequest, messages: list[dict]) -> None:
        total_chars = sum(len(m["content"]) for m in messages)
        if total_chars > self.settings.max_input_chars:
            raise PlatformError("input_too_large",
                                f"Total message content {total_chars} chars exceeds {self.settings.max_input_chars}",
                                413)
        if chat.max_tokens and chat.max_tokens > self.settings.max_output_tokens:
            raise PlatformError("invalid_request", f"max_tokens must be <= {self.settings.max_output_tokens}", 400)

    def _plan(self, chat: ChatCompletionRequest, messages: list[dict], record: dict) -> RoutePlan:
        plan = plan_route(self.registry, self.health, chat.model, self.settings.default_model_alias,
                          estimate_tokens(messages, chat.max_tokens), chat.allow_fallback)
        record["resolved_alias"] = plan.resolved_alias
        record["route_reason"] = plan.reason
        return plan

    def _cache_key(self, chat: ChatCompletionRequest, plan: RoutePlan, messages: list[dict],
                   principal: Principal) -> str | None:
        """Key on the configured primary; None when the request is not cacheable."""
        if self.cache is None:
            return None
        if not is_cacheable(enabled=self.settings.cache_enabled, cache_flag=chat.cache,
                            temperature=chat.temperature, seed=chat.seed,
                            max_temperature=self.settings.cache_max_temperature):
            metrics.CACHE_REQUESTS.labels(result="bypass").inc()
            return None
        p = plan.primary
        return build_cache_key(model_id=p.id, provider_model=p.provider_model, model_options=p.options,
                               messages=messages, params=chat.generation_params(),
                               tenant=principal.key_id or "anonymous")

    @staticmethod
    def _observe_tokens(model_id: str, prompt: int | None, completion: int | None, tps: float | None) -> None:
        if tps:
            metrics.TOKENS_PER_SECOND.labels(model=model_id).observe(tps)
        if prompt is not None:
            metrics.TOKENS_TOTAL.labels(model=model_id, direction="input").inc(prompt)
        if completion is not None:
            metrics.TOKENS_TOTAL.labels(model=model_id, direction="output").inc(completion)

    @staticmethod
    def _payload(content: str, finish_reason: str | None, prompt: int | None, completion: int | None,
                 model: ModelConfig, attempts: int, fallback_used: bool) -> dict:
        """Provider-independent result; also the cache value."""
        return {
            "content": content, "finish_reason": finish_reason,
            "prompt_tokens": prompt, "completion_tokens": completion,
            "model_id": model.id, "provider": model.provider_id, "provider_model": model.provider_model,
            "attempts": attempts, "fallback_used": fallback_used,
        }

    async def _record_success(self, request_id: str, start: float, plan: RoutePlan, record: dict, p: dict,
                              cache_hit: bool, streamed: bool = False, ttft_ms: float | None = None) -> PlatformMeta:
        latency_ms = (time.perf_counter() - start) * 1000
        attempts = 0 if cache_hit else p["attempts"]
        fallback_used = False if cache_hit else p["fallback_used"]
        metrics.REQUESTS_TOTAL.labels(alias=plan.resolved_alias, provider=p["provider"], model=p["model_id"],
                                      status="success").inc()
        metrics.REQUEST_DURATION.labels(alias=plan.resolved_alias, model=p["model_id"],
                                        cache="hit" if cache_hit else "miss").observe(latency_ms / 1000)
        if fallback_used:
            metrics.FALLBACKS_TOTAL.labels(alias=plan.resolved_alias).inc()
        record.update(
            status="success", http_status=200, latency_ms=round(latency_ms, 2),
            model_id=p["model_id"], provider_id=p["provider"], provider_model=p["provider_model"],
            prompt_tokens=p["prompt_tokens"], completion_tokens=p["completion_tokens"],
            cache_hit=cache_hit, fallback_used=fallback_used, attempts=attempts,
            streamed=streamed, ttft_ms=round(ttft_ms, 2) if ttft_ms is not None else None,
        )
        await self.request_log.record(**record)
        log_event(logger, "request completed", request_id=request_id, alias=plan.resolved_alias,
                  model=p["model_id"], cache_hit=cache_hit, fallback=fallback_used, streamed=streamed,
                  ttft_ms=round(ttft_ms, 1) if ttft_ms is not None else None, latency_ms=round(latency_ms, 1))
        return PlatformMeta(
            request_id=request_id, requested_alias=plan.requested_alias, resolved_alias=plan.resolved_alias,
            model_id=p["model_id"], provider=p["provider"], provider_model=p["provider_model"],
            cache_hit=cache_hit, fallback_used=fallback_used, attempts=attempts,
            latency_ms=round(latency_ms, 1), route_reason=plan.reason, streamed=streamed,
            ttft_ms=round(ttft_ms, 1) if ttft_ms is not None else None,
        )

    async def _record_failure(self, request_id: str, start: float, plan: RoutePlan | None, chat_alias: str | None,
                              record: dict, exc: PlatformError, model: ModelConfig | None = None,
                              streamed: bool = False, ttft_ms: float | None = None,
                              status: str = "error") -> None:
        latency_ms = (time.perf_counter() - start) * 1000
        alias = plan.resolved_alias if plan else (chat_alias or self.settings.default_model_alias)
        m = model or (plan.primary if plan else None)
        metrics.REQUESTS_TOTAL.labels(alias=alias, provider=m.provider_id if m else "none",
                                      model=m.id if m else "none", status=status).inc()
        metrics.REQUEST_DURATION.labels(alias=alias, model=m.id if m else "none",
                                        cache="miss").observe(latency_ms / 1000)
        record.update(status=status, http_status=exc.status_code, latency_ms=round(latency_ms, 2),
                      error_code=exc.code, error_message=exc.message[:500],
                      attempts=exc.details.get("attempts", 0),
                      model_id=m.id if m else None, provider_id=m.provider_id if m else None,
                      provider_model=m.provider_model if m else None,
                      streamed=streamed, ttft_ms=round(ttft_ms, 2) if ttft_ms is not None else None)
        await self.request_log.record(**record)
        log_event(logger, "request failed", logging.WARNING, request_id=request_id, code=exc.code,
                  streamed=streamed, latency_ms=round(latency_ms, 1))

    def _in_background(self, coro) -> None:
        """Run a coroutine detached (e.g. recording after the client disconnected)."""
        task = asyncio.create_task(coro)
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    def _deadline(self, chat: ChatCompletionRequest) -> Deadline:
        budgets = [b for b in (self.settings.request_deadline_s, chat.deadline_s) if b]
        return Deadline(min(budgets) if budgets else None)

    async def _acquire(self, model: ModelConfig, deadline: Deadline | None = None) -> asyncio.Semaphore:
        """Wait (bounded) for a free slot on a concurrency-limited provider."""
        sem = self.registry.semaphore(model.provider_id)
        wait_s, by_deadline = deadline.cap(model.timeout_s) if deadline else (model.timeout_s, False)
        try:
            await asyncio.wait_for(sem.acquire(), timeout=wait_s)
        except TimeoutError:
            if by_deadline:
                raise deadline.exceeded()
            raise ProviderError("queue_timeout", "timed out waiting for a free provider slot")
        return sem

    def _note_provider_error(self, model: ModelConfig, err: ProviderError) -> None:
        metrics.PROVIDER_ERRORS.labels(provider=model.provider_id, category=err.category).inc()
        if err.marks_unhealthy:
            self.health.mark_failure(model.provider_id, err.category)

    def _provider_request(self, model: ModelConfig, chat: ChatCompletionRequest, messages: list[dict]):
        return ProviderRequest(provider_model=model.provider_model, messages=messages,
                               params=chat.generation_params(), options=model.options, timeout_s=model.timeout_s)

    # ------------------------------------------------------------------ non-streaming

    async def _call_with_retries(self, model: ModelConfig, req: ProviderRequest,
                                 deadline: Deadline | None = None) -> tuple[ProviderResponse, int]:
        adapter = self.registry.adapter(model.provider_id)
        deadline = deadline or Deadline(None)
        attempts = 0
        while True:
            attempts += 1
            start = time.monotonic()
            try:
                sem = await self._acquire(model, deadline)
                try:
                    remaining = max(0.05, model.timeout_s - (time.monotonic() - start))
                    remaining, by_deadline = deadline.cap(remaining)
                    req.timeout_s = remaining
                    try:
                        resp = await asyncio.wait_for(adapter.chat(req), timeout=remaining + 1)
                    except TimeoutError:
                        if by_deadline:
                            raise deadline.exceeded()
                        raise ProviderError("timeout", f"no response within {model.timeout_s}s")
                    except ProviderError as err:
                        if err.category == "timeout" and by_deadline:
                            raise deadline.exceeded() from err
                        raise
                finally:
                    sem.release()
                self.health.mark_success(model.provider_id)
                return resp, attempts
            except ProviderError as err:
                err.attempts = attempts
                self._note_provider_error(model, err)
                if err.retryable and attempts <= model.max_retries:
                    wait = backoff_s(err.category, attempts - 1)
                    rem = deadline.remaining()
                    if rem is not None and rem <= wait:
                        raise  # no budget left for another attempt; report the real failure
                    await asyncio.sleep(wait)
                    continue
                raise

    async def _execute(self, plan: RoutePlan, chat: ChatCompletionRequest, messages: list[dict]) -> Outcome:
        total_attempts = 0
        last_err: ProviderError | None = None
        deadline = self._deadline(chat)
        for model in plan.candidates:
            try:
                resp, n = await self._call_with_retries(model, self._provider_request(model, chat, messages),
                                                        deadline)
                return Outcome(resp, model, total_attempts + n, fallback_used=model.id != plan.primary.id)
            except ProviderError as err:
                total_attempts += getattr(err, "attempts", 1)
                last_err = err
                log_event(logger, "candidate failed", logging.WARNING, model=model.id,
                          provider=model.provider_id, category=err.category)
                if err.category not in FALLBACK_OK:
                    break
        assert last_err is not None
        raise to_platform_error(last_err, total_attempts)

    async def complete(self, chat: ChatCompletionRequest, principal: Principal,
                       request_id: str | None = None) -> ChatCompletionResponse:
        request_id = request_id or uuid.uuid4().hex
        start = time.perf_counter()
        messages = [m.model_dump() for m in chat.messages]
        record = {"id": request_id, "api_key_id": principal.key_id, "requested_alias": chat.model}
        plan: RoutePlan | None = None
        metrics.IN_FLIGHT.inc()
        try:
            self._validate(chat, messages)
            plan = self._plan(chat, messages, record)
            cache_key = self._cache_key(chat, plan, messages, principal)
            if cache_key:
                cached = await self.cache.get(cache_key)
                if cached:
                    meta = await self._record_success(request_id, start, plan, record, cached, cache_hit=True)
                    return self._response(request_id, plan, cached, meta)

            outcome = await self._execute(plan, chat, messages)
            r, m = outcome.response, outcome.model
            self._observe_tokens(m.id, r.prompt_tokens, r.completion_tokens, r.tokens_per_second)
            p = self._payload(r.content, r.finish_reason, r.prompt_tokens, r.completion_tokens, m,
                              outcome.attempts, outcome.fallback_used)
            # Only cache primary answers, so a fallback answer is never served under the primary's key.
            if cache_key and not outcome.fallback_used:
                await self.cache.set(cache_key, p)
            meta = await self._record_success(request_id, start, plan, record, p, cache_hit=False)
            return self._response(request_id, plan, p, meta)
        except PlatformError as exc:
            await self._record_failure(request_id, start, plan, chat.model, record, exc)
            raise
        finally:
            metrics.IN_FLIGHT.dec()

    @staticmethod
    def _usage(p: dict) -> Usage:
        pt, ct = p["prompt_tokens"], p["completion_tokens"]
        ok = pt is not None and ct is not None
        return Usage(prompt_tokens=pt, completion_tokens=ct, total_tokens=(pt + ct) if ok else None, available=ok)

    def _response(self, request_id: str, plan: RoutePlan, p: dict, meta: PlatformMeta) -> ChatCompletionResponse:
        return ChatCompletionResponse(
            id=request_id, created=int(time.time()), model=plan.resolved_alias,
            choices=[Choice(message=ChatMessage(role="assistant", content=p["content"]),
                            finish_reason=p["finish_reason"])],
            usage=self._usage(p), llmops=meta,
        )

    # ------------------------------------------------------------------ streaming

    async def start_stream(self, chat: ChatCompletionRequest, principal: Principal,
                           request_id: str | None = None) -> AsyncIterator[bytes]:
        """Validate, route and wait for the first token; then return the SSE body iterator.

        Raises PlatformError (-> normal JSON error response) if nothing could be streamed.
        """
        request_id = request_id or uuid.uuid4().hex
        start = time.perf_counter()
        messages = [m.model_dump() for m in chat.messages]
        record = {"id": request_id, "api_key_id": principal.key_id, "requested_alias": chat.model}
        plan: RoutePlan | None = None
        producer: asyncio.Task | None = None
        handed_off = False
        metrics.IN_FLIGHT.inc()
        try:
            self._validate(chat, messages)
            plan = self._plan(chat, messages, record)
            cache_key = self._cache_key(chat, plan, messages, principal)
            if cache_key:
                cached = await self.cache.get(cache_key)
                if cached:
                    handed_off = True
                    return self._stream_cached(request_id, start, plan, record, cached)

            # The producer task owns the provider connection and the concurrency slot;
            # this request talks to it through a queue.
            queue: asyncio.Queue = asyncio.Queue()
            producer = asyncio.create_task(self._produce(plan, chat, messages, queue))
            kind, item = await queue.get()
            if kind == "fail":
                raise item
            handed_off = True
            return self._stream_live(request_id, start, plan, record, queue, producer, item, cache_key)
        except PlatformError as exc:
            await self._record_failure(request_id, start, plan, chat.model, record, exc, streamed=True)
            raise
        finally:
            if not handed_off:
                if producer is not None:
                    producer.cancel()
                metrics.IN_FLIGHT.dec()

    async def _produce(self, plan: RoutePlan, chat: ChatCompletionRequest, messages: list[dict],
                       queue: asyncio.Queue) -> None:
        """Try candidates until one yields a first token, then pump the rest of its stream into the queue.

        Queue protocol: ("start", info) then ("chunk", StreamChunk)* then ("end", None) | ("error", ProviderError);
        or a single ("fail", PlatformError) if no candidate produced output.
        """
        total_attempts = 0
        last_err: ProviderError | None = None
        started = False
        deadline = self._deadline(chat)
        try:
            for model in plan.candidates:
                adapter = self.registry.adapter(model.provider_id)
                attempts = 0
                while True:
                    attempts += 1
                    t0 = time.monotonic()
                    try:
                        sem = await self._acquire(model, deadline)
                        req = self._provider_request(model, chat, messages)
                        try:
                            req.timeout_s, by_deadline = deadline.cap(
                                max(0.05, model.timeout_s - (time.monotonic() - t0)))
                        except ProviderError:
                            sem.release()
                            raise
                        agen = adapter.stream(req)
                        try:
                            try:
                                chunk = await asyncio.wait_for(anext(agen), timeout=req.timeout_s + 1)
                            except TimeoutError:
                                if by_deadline:
                                    raise deadline.exceeded()
                                raise ProviderError("timeout", f"no first token within {model.timeout_s}s")
                            except StopAsyncIteration:
                                raise ProviderError("malformed_response", "stream ended before any output")
                            self.health.mark_success(model.provider_id)
                            started = True
                            await queue.put(("start", {"model": model, "attempts": total_attempts + attempts,
                                                       "fallback_used": model.id != plan.primary.id}))
                            while True:
                                await queue.put(("chunk", chunk))
                                if chunk.done:
                                    break
                                # Idle timeout between chunks, also capped by the request deadline.
                                gap_s, gap_by_deadline = deadline.cap(model.timeout_s)
                                try:
                                    chunk = await asyncio.wait_for(anext(agen), timeout=gap_s)
                                except TimeoutError:
                                    if gap_by_deadline:
                                        raise deadline.exceeded()
                                    raise ProviderError("timeout", f"stream stalled for {model.timeout_s}s")
                                except StopAsyncIteration:
                                    raise ProviderError("malformed_response", "stream ended without completion")
                            await queue.put(("end", None))
                            return
                        finally:
                            await agen.aclose()
                            sem.release()
                    except ProviderError as err:
                        self._note_provider_error(model, err)
                        if started:
                            await queue.put(("error", err))
                            return
                        rem = deadline.remaining()
                        wait = backoff_s(err.category, attempts - 1)
                        if err.retryable and attempts <= model.max_retries and (rem is None or rem > wait):
                            await asyncio.sleep(wait)
                            continue
                        total_attempts += attempts
                        last_err = err
                        log_event(logger, "candidate failed", logging.WARNING, model=model.id,
                                  provider=model.provider_id, category=err.category, streamed=True)
                        break
                if last_err is not None and last_err.category not in FALLBACK_OK:
                    break
            assert last_err is not None
            await queue.put(("fail", to_platform_error(last_err, total_attempts)))
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # never leave the consumer waiting forever
            logger.exception("stream producer crashed")
            if started:
                await queue.put(("error", ProviderError("server_error", f"internal stream error: {type(exc).__name__}")))
            else:
                await queue.put(("fail", PlatformError("internal_error", "Internal error while streaming", 500)))

    @staticmethod
    def _chunk(request_id: str, created: int, alias: str, delta: dict, finish_reason: str | None) -> bytes:
        return sse({"id": request_id, "object": "chat.completion.chunk", "created": created, "model": alias,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]})

    def _final_chunks(self, request_id: str, created: int, plan: RoutePlan, p: dict, meta: PlatformMeta):
        yield self._chunk(request_id, created, plan.resolved_alias, {}, p["finish_reason"] or "stop")
        # Like OpenAI's stream_options.include_usage: a last chunk with empty choices + usage (+ platform meta).
        yield sse({"id": request_id, "object": "chat.completion.chunk", "created": created,
                   "model": plan.resolved_alias, "choices": [],
                   "usage": self._usage(p).model_dump(), "llmops": meta.model_dump()})
        yield SSE_DONE

    async def _stream_live(self, request_id: str, start: float, plan: RoutePlan, record: dict,
                           queue: asyncio.Queue, producer: asyncio.Task, info: dict,
                           cache_key: str | None) -> AsyncIterator[bytes]:
        model: ModelConfig = info["model"]
        created = int(time.time())
        ttft_ms = (time.perf_counter() - start) * 1000
        t_first = time.perf_counter()
        metrics.TIME_TO_FIRST_TOKEN.labels(model=model.id, cache="miss").observe(ttft_ms / 1000)
        parts: list[str] = []
        final: StreamChunk | None = None
        finished = False
        try:
            yield self._chunk(request_id, created, plan.resolved_alias, {"role": "assistant", "content": ""}, None)
            while True:
                kind, item = await queue.get()
                if kind == "chunk":
                    if item.content:
                        parts.append(item.content)
                        yield self._chunk(request_id, created, plan.resolved_alias, {"content": item.content}, None)
                    if item.done:
                        final = item
                elif kind == "end":
                    break
                elif kind == "error":
                    exc = PlatformError("provider_stream_interrupted",
                                        f"Stream interrupted after output began: {item.message}", 502,
                                        {"category": item.category, "attempts": info["attempts"]})
                    finished = True
                    await self._record_failure(request_id, start, plan, plan.requested_alias, record, exc,
                                               model=model, streamed=True, ttft_ms=ttft_ms)
                    yield sse({"error": {"code": exc.code, "message": exc.message, "request_id": request_id,
                                         "details": exc.details}})
                    yield SSE_DONE
                    return

            completion = final.completion_tokens if final else None
            tps = final.tokens_per_second if final else None
            gen_s = time.perf_counter() - t_first
            if tps is None and completion and gen_s > 0:
                tps = completion / gen_s
            self._observe_tokens(model.id, final.prompt_tokens if final else None, completion, tps)
            p = self._payload("".join(parts), final.finish_reason if final else None,
                              final.prompt_tokens if final else None, completion, model,
                              info["attempts"], info["fallback_used"])
            if cache_key and not info["fallback_used"]:
                await self.cache.set(cache_key, p)
            finished = True
            meta = await self._record_success(request_id, start, plan, record, p, cache_hit=False,
                                              streamed=True, ttft_ms=ttft_ms)
            for b in self._final_chunks(request_id, created, plan, p, meta):
                yield b
        finally:
            producer.cancel()
            metrics.IN_FLIGHT.dec()
            if not finished:
                # Client went away mid-stream. Record it without blocking the cancelled task.
                exc = PlatformError("client_disconnected", "Client closed the connection during streaming", 499,
                                    {"attempts": info["attempts"]})
                self._in_background(self._record_failure(
                    request_id, start, plan, plan.requested_alias, record, exc, model=model,
                    streamed=True, ttft_ms=ttft_ms, status="cancelled"))

    async def _stream_cached(self, request_id: str, start: float, plan: RoutePlan, record: dict,
                             p: dict) -> AsyncIterator[bytes]:
        created = int(time.time())
        try:
            yield self._chunk(request_id, created, plan.resolved_alias, {"role": "assistant", "content": ""}, None)
            ttft_ms = (time.perf_counter() - start) * 1000
            metrics.TIME_TO_FIRST_TOKEN.labels(model=p["model_id"], cache="hit").observe(ttft_ms / 1000)
            if p["content"]:
                yield self._chunk(request_id, created, plan.resolved_alias, {"content": p["content"]}, None)
            meta = await self._record_success(request_id, start, plan, record, p, cache_hit=True,
                                              streamed=True, ttft_ms=ttft_ms)
            for b in self._final_chunks(request_id, created, plan, p, meta):
                yield b
        finally:
            metrics.IN_FLIGHT.dec()
