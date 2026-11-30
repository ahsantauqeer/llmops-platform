"""FastAPI application factory. Run with: uvicorn app.main:app"""
import logging
import re
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse

from app.api import admin, health, v1
from app.container import Container
from app.core.config import Settings, get_settings
from app.core.errors import PlatformError, error_body, platform_error_handler, validation_error_handler
from app.core.logging import log_event, setup_logging

logger = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"
_RID_OK = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def create_app(settings: Settings | None = None, http_client: httpx.AsyncClient | None = None,
               run_health_loop: bool = True) -> FastAPI:
    settings = settings or get_settings()
    setup_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        container = Container(settings, http_client)
        await container.start(run_health_loop=run_health_loop)
        app.state.container = container
        yield
        await container.stop()

    app = FastAPI(
        title="LLMOps Platform",
        version="0.1.0",
        description="Gateway for routing, observing and operating multiple LLM backends.",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        incoming = request.headers.get("x-request-id", "")
        request.state.request_id = incoming if _RID_OK.match(incoming) else uuid.uuid4().hex
        length = request.headers.get("content-length")
        if length and length.isdigit() and int(length) > settings.max_body_bytes:
            return JSONResponse(status_code=413, content=error_body(
                "payload_too_large", f"Body exceeds {settings.max_body_bytes} bytes", request.state.request_id))
        try:
            response = await call_next(request)
        except Exception:
            log_event(logger, "unhandled error", logging.ERROR, request_id=request.state.request_id,
                      path=request.url.path)
            logger.exception("unhandled error")
            response = JSONResponse(status_code=500, content=error_body(
                "internal_error", "Internal server error", request.state.request_id))
        response.headers["X-Request-ID"] = request.state.request_id
        return response

    app.add_exception_handler(PlatformError, platform_error_handler)
    app.add_exception_handler(RequestValidationError, validation_error_handler)

    app.include_router(health.router)
    app.include_router(v1.router)
    app.include_router(admin.router)

    @app.get("/dashboard", include_in_schema=False)
    async def dashboard():
        return FileResponse(STATIC / "dashboard.html")

    @app.get("/", include_in_schema=False)
    async def root():
        return {"name": "LLMOps Platform", "docs": "/docs", "dashboard": "/dashboard", "health": "/health"}

    return app


app = create_app()
