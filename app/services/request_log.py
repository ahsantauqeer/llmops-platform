"""Persist request metadata and compute summary stats for the dashboard."""
import logging
import math
from datetime import datetime, timedelta, timezone

from sqlalchemy import select

from app.core.logging import log_event
from app.db.database import Database
from app.db.models import RequestRecord

logger = logging.getLogger(__name__)


class RequestLog:
    def __init__(self, db: Database):
        self.db = db
        self.write_failures = 0

    async def record(self, **fields) -> bool:
        """Never raises: inference continues even if persistence is down."""
        try:
            async with self.db.sessionmaker() as session:
                session.add(RequestRecord(**fields))
                await session.commit()
            return True
        except Exception as exc:
            self.write_failures += 1
            log_event(logger, "failed to persist request record", logging.ERROR,
                      request_id=fields.get("id"), error=type(exc).__name__)
            return False

    async def get(self, request_id: str) -> RequestRecord | None:
        async with self.db.sessionmaker() as session:
            return await session.get(RequestRecord, request_id)

    async def recent(self, limit: int = 50) -> list[RequestRecord]:
        async with self.db.sessionmaker() as session:
            stmt = select(RequestRecord).order_by(RequestRecord.created_at.desc()).limit(limit)
            return list((await session.scalars(stmt)).all())

    async def stats(self, window_minutes: int = 60) -> dict:
        since = datetime.now(timezone.utc) - timedelta(minutes=window_minutes)
        async with self.db.sessionmaker() as session:
            rows = (await session.scalars(
                select(RequestRecord).where(RequestRecord.created_at >= since)
            )).all()

        def pct(values: list[float], p: float) -> float | None:
            if not values:
                return None
            s = sorted(values)
            idx = max(0, math.ceil(p / 100 * len(s)) - 1)  # nearest-rank percentile
            return round(s[idx], 1)

        total = len(rows)
        errors = sum(1 for r in rows if r.status == "error")  # client disconnects ("cancelled") excluded
        cache_hits = sum(1 for r in rows if r.cache_hit)
        per_model: dict[str, dict] = {}
        for r in rows:
            key = r.model_id or "(unrouted)"
            d = per_model.setdefault(key, {"model_id": key, "provider": r.provider_id, "requests": 0,
                                           "errors": 0, "streamed": 0, "lat": [], "ttft": [],
                                           "prompt_tokens": 0, "completion_tokens": 0})
            d["requests"] += 1
            if r.streamed:
                d["streamed"] += 1
            if r.status == "error":
                d["errors"] += 1
            elif r.status == "success" and not r.cache_hit:
                d["lat"].append(r.latency_ms)
                if r.streamed and r.ttft_ms is not None:
                    d["ttft"].append(r.ttft_ms)
            d["prompt_tokens"] += r.prompt_tokens or 0
            d["completion_tokens"] += r.completion_tokens or 0
        models = []
        for d in per_model.values():
            lat = d.pop("lat")
            ttft = d.pop("ttft")
            d.update(p50_ms=pct(lat, 50), p95_ms=pct(lat, 95), p99_ms=pct(lat, 99),
                     ttft_p50_ms=pct(ttft, 50), ttft_p95_ms=pct(ttft, 95),
                     error_rate=round(d["errors"] / d["requests"], 3))
            models.append(d)
        errors_by_code: dict[str, int] = {}
        for r in rows:
            if r.error_code:
                errors_by_code[r.error_code] = errors_by_code.get(r.error_code, 0) + 1
        return {
            "window_minutes": window_minutes,
            "total_requests": total,
            "error_rate": round(errors / total, 3) if total else 0.0,
            "cache_hit_ratio": round(cache_hits / total, 3) if total else 0.0,
            "fallbacks": sum(1 for r in rows if r.fallback_used),
            "streamed_requests": sum(1 for r in rows if r.streamed),
            "client_disconnects": sum(1 for r in rows if r.status == "cancelled"),
            "models": sorted(models, key=lambda d: -d["requests"]),
            "errors_by_code": errors_by_code,
        }
