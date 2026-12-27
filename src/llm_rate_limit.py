"""Pace model requests that use the project's shared OpenAI-compatible gateway."""

from __future__ import annotations

import asyncio
import math
import os
import re
import time
from collections.abc import Awaitable, Callable
from concurrent.futures import Future
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from threading import Lock
from typing import Any, TypeVar
from urllib.parse import urlsplit

_T = TypeVar("_T")


class GatewayRateLimitError(RuntimeError):
    status_code = 429

    def __init__(self, retry_after: float) -> None:
        self.retry_after = retry_after
        self.retry_at = time.monotonic() + retry_after
        super().__init__(f"Shared model gateway is rate limited. Retry after {math.ceil(retry_after)}s.")


@dataclass
class _Gateway:
    pending: Future[None] | None = None
    last_started: float = -math.inf
    cooldown_until: float = 0.0


_gateways: dict[tuple[str, str, int], _Gateway] = {}
_state_lock = Lock()


def _origin(value: Any) -> tuple[str, str, int] | None:
    if not value:
        return None
    try:
        url = urlsplit(str(value))
        if url.scheme not in {"http", "https"} or not url.hostname:
            return None
        default_port = 443 if url.scheme == "https" else 80
        return url.scheme, url.hostname, url.port if url.port is not None else default_port
    except ValueError:
        return None


def is_shared_gateway(base_url: Any) -> bool:
    configured = _origin(os.getenv("URL"))
    return configured is not None and _origin(base_url) == configured


def _gateway_for(model: Any) -> _Gateway | None:
    base_url = getattr(model, "openai_api_base", None)
    if not is_shared_gateway(base_url):
        return None
    key = _origin(base_url)
    assert key is not None
    with _state_lock:
        return _gateways.setdefault(key, _Gateway())


def _seconds(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) and number >= 0 else None


def _retry_after(error: Exception) -> float:
    headers = getattr(getattr(error, "response", None), "headers", {}) or {}
    raw = headers.get("retry-after")
    seconds = _seconds(raw)
    if seconds is not None:
        return seconds
    if raw:
        try:
            return max(0.0, parsedate_to_datetime(raw).timestamp() - time.time())
        except (TypeError, ValueError, OverflowError, OSError):
            pass
    milliseconds = _seconds(headers.get("retry-after-ms"))
    if milliseconds is not None:
        return milliseconds / 1000
    default = _seconds(os.getenv("SHARED_GATEWAY_COOLDOWN_SECONDS"))
    return default if default is not None else 30.0


def is_model_rate_limit(error: Exception) -> bool:
    status = getattr(error, "status_code", None)
    if status is None:
        status = getattr(getattr(error, "response", None), "status_code", None)
    if status == 429:
        return True
    if status not in {502, 503}:
        return False
    body = getattr(error, "body", None)
    if not isinstance(body, dict):
        return False
    details = body.get("error", body)
    if not isinstance(details, dict):
        return False
    return details.get("code") in ("rate_limit_exceeded", "rate_limit_error", "rate_limited") or bool(
        re.search(r"\b429\s+(?:too many requests|rate limit)", str(details.get("message") or ""), re.IGNORECASE)
    )


def rate_limit_wait_seconds(error: Exception) -> float:
    if isinstance(error, GatewayRateLimitError):
        return max(0.0, error.retry_at - time.monotonic())
    return _retry_after(error)


def _cooldown_error(gate: _Gateway) -> GatewayRateLimitError | None:
    remaining = gate.cooldown_until - time.monotonic()
    return GatewayRateLimitError(remaining) if remaining > 0 else None


def gateway_cooldown(model: Any) -> GatewayRateLimitError | None:
    gate = _gateway_for(model)
    with _state_lock:
        return _cooldown_error(gate) if gate else None


async def pace_model_request(model: Any, request: Callable[[], Awaitable[_T]]) -> _T:
    gate = _gateway_for(model)
    if gate is None:
        return await request()

    while True:
        with _state_lock:
            if error := _cooldown_error(gate):
                raise error
            pending = gate.pending
            if pending is None:
                request_done: Future[None] = Future()
                gate.pending = request_done
                break
        # Cancelling a queued task must not cancel the active request or
        # prevent other workers from getting its completion notification.
        await asyncio.shield(asyncio.wrap_future(pending))

    try:
        interval = _seconds(os.getenv("SHARED_GATEWAY_MIN_INTERVAL_SECONDS"))
        next_start = gate.last_started + (interval if interval is not None else 2.0)
        if (wait := next_start - time.monotonic()) > 0:
            await asyncio.sleep(wait)
        gate.last_started = time.monotonic()
        try:
            return await request()
        except Exception as error:
            if not is_model_rate_limit(error):
                raise
            retry_after = _retry_after(error)
            with _state_lock:
                gate.cooldown_until = time.monotonic() + retry_after
            raise GatewayRateLimitError(retry_after) from error
    finally:
        with _state_lock:
            gate.pending = None
        request_done.set_result(None)
