"""Shared exponential-backoff retry helper with jitter, Retry-After, and 4xx fast-fail."""

from __future__ import annotations

import email.utils
import random
import time
from datetime import datetime, timezone
from typing import Any, Callable, Optional, Tuple, Type, TypeVar

T = TypeVar("T")

PERMANENT_HTTP_STATUS_CODES = frozenset({400, 401, 403, 404})
DEFAULT_NON_RETRYABLE_EXCEPTIONS: Tuple[Type[BaseException], ...] = (
    PermissionError,
    ImportError,
    ValueError,
    TypeError,
)


def _extract_status_code(exc: BaseException) -> Optional[int]:
    """Extract an HTTP status code from common client/SDK exceptions."""
    for attr in ("status_code", "status", "code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int) and not isinstance(val, bool):
            return val
    response = getattr(exc, "response", None)
    if response is not None:
        for attr in ("status_code", "status"):
            val = getattr(response, attr, None)
            if isinstance(val, int) and not isinstance(val, bool):
                return val
    return None


def _extract_retry_after(exc: BaseException) -> Optional[float]:
    """Parse a Retry-After delay (seconds or HTTP-date) from an exception if present."""
    raw: Any = getattr(exc, "retry_after", None)
    if raw is None:
        response = getattr(exc, "response", None)
        headers = getattr(response, "headers", None) if response is not None else None
        if isinstance(headers, dict):
            for k, v in headers.items():
                if str(k).lower() == "retry-after":
                    raw = v
                    break
        elif headers is not None and hasattr(headers, "get"):
            raw = headers.get("Retry-After") or headers.get("retry-after")

    if raw is None:
        return None
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return max(0.0, float(raw))
    if isinstance(raw, str):
        text = raw.strip()
        try:
            return max(0.0, float(text))
        except ValueError:
            pass
        try:
            dt = email.utils.parsedate_to_datetime(text)
            if dt is not None:
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                delta = (dt - datetime.now(timezone.utc)).total_seconds()
                return max(0.0, delta)
        except (TypeError, ValueError):
            pass
    return None


def call_with_retry(
    fn: Callable[[], T],
    *,
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 60.0,
    jitter: bool = True,
    retry_if_result: Optional[Callable[[T], bool]] = None,
    non_retryable_exceptions: Tuple[
        Type[BaseException], ...
    ] = DEFAULT_NON_RETRYABLE_EXCEPTIONS,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> T:
    """Invoke ``fn`` with exponential backoff, jitter, ``Retry-After``, and fast-fail.

    Immediately re-raises permanent programming/security errors (``PermissionError``,
    ``ImportError``, ``ValueError``, ``TypeError``) and permanent HTTP 4xx errors
    (400, 401, 403, 404) without retrying.
    """
    if max_retries < 0:
        raise ValueError(f"max_retries must be >= 0, got {max_retries!r}.")
    if base_delay < 0:
        raise ValueError(f"base_delay must be >= 0, got {base_delay!r}.")
    if max_delay < 0:
        raise ValueError(f"max_delay must be >= 0, got {max_delay!r}.")

    total_attempts = 1 + max_retries
    last_result: Any = None

    for attempt in range(total_attempts):
        try:
            result = fn()
        except BaseException as exc:
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            if isinstance(exc, non_retryable_exceptions):
                raise
            status_code = _extract_status_code(exc)
            if status_code in PERMANENT_HTTP_STATUS_CODES:
                raise
            if attempt >= total_attempts - 1:
                raise

            retry_after = _extract_retry_after(exc)
            if retry_after is not None:
                delay = min(retry_after, max_delay)
            else:
                delay = min(base_delay * (2**attempt), max_delay)
                if jitter and delay > 0.0:
                    delay = delay * random.uniform(0.5, 1.0)
            if delay > 0.0:
                sleep_fn(delay)
            continue

        last_result = result
        if retry_if_result is None or not retry_if_result(result):
            return result
        if attempt >= total_attempts - 1:
            return result

        delay = min(base_delay * (2**attempt), max_delay)
        if jitter and delay > 0.0:
            delay = delay * random.uniform(0.5, 1.0)
        if delay > 0.0:
            sleep_fn(delay)

    return last_result


__all__ = [
    "PERMANENT_HTTP_STATUS_CODES",
    "DEFAULT_NON_RETRYABLE_EXCEPTIONS",
    "call_with_retry",
]
