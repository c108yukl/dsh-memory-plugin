"""Request-scoped embedding diagnostics for previews. Never stores queries or keys."""
from contextlib import contextmanager
from contextvars import ContextVar
import math
import urllib.error

_trace: ContextVar[dict | None] = ContextVar("embedding_trace", default=None)


@contextmanager
def capture():
    outcome = {}
    token = _trace.set(outcome)
    try:
        yield outcome
    finally:
        _trace.reset(token)


def record(mode: str, **details) -> None:
    outcome = _trace.get()
    if outcome is not None and not outcome:
        outcome.update(mode=mode, **details)


def record_error(error: Exception) -> None:
    if isinstance(error, urllib.error.HTTPError):
        status = error.code
        reason = {401: "authentication", 403: "permission", 429: "rate_limit"}.get(
            status, "service_error")
        record("hash", reason=reason, status=status)
    elif isinstance(getattr(error, "reason", error), TimeoutError):
        record("hash", reason="timeout")
    elif isinstance(error, ValueError):
        record("hash", reason="invalid_response")
    else:
        record("hash", reason="connection")


def response_vector(payload) -> list[float] | None:
    data = payload.get("data") if isinstance(payload, dict) else None
    item = data[0] if isinstance(data, list) and data else None
    vector = item.get("embedding") if isinstance(item, dict) else None
    if not isinstance(vector, list) or not vector:
        return None
    try:
        valid = all(type(value) in (int, float) and math.isfinite(value) for value in vector)
    except OverflowError:
        return None
    return vector if valid else None
