"""Platform error types and the JSON error envelope returned to clients."""
from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse


class PlatformError(Exception):
    """An error with a stable machine-readable code and an HTTP status."""

    def __init__(self, code: str, message: str, status_code: int = 400, details: dict | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.details = details or {}


def error_body(code: str, message: str, request_id: str | None, details: dict | None = None) -> dict:
    body = {"error": {"code": code, "message": message, "request_id": request_id}}
    if details:
        body["error"]["details"] = details
    return body


async def platform_error_handler(request: Request, exc: PlatformError) -> JSONResponse:
    rid = getattr(request.state, "request_id", None)
    headers = {}
    if exc.status_code == 429 and "retry_after_s" in exc.details:
        headers["Retry-After"] = str(exc.details["retry_after_s"])
    return JSONResponse(
        status_code=exc.status_code,
        content=error_body(exc.code, exc.message, rid, exc.details),
        headers=headers,
    )


async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    rid = getattr(request.state, "request_id", None)
    issues = [
        {"loc": ".".join(str(p) for p in e.get("loc", [])), "msg": e.get("msg")}
        for e in exc.errors()
    ]
    return JSONResponse(
        status_code=422,
        content=error_body("invalid_request", "Request validation failed", rid, {"issues": issues}),
    )
