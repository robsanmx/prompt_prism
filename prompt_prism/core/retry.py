"""Shared exponential-backoff retry helper with jitter, Retry-After, rate-limit coordination, and 4xx fast-fail."""

from __future__ import annotations

import email.utils
import math
import random
import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable, Optional, Tuple, Type, TypeVar

T = TypeVar("T")

PERMANENT_HTTP_STATUS_CODES: frozenset[int] = frozenset({400, 401, 403, 404, 422})
RATE_LIMIT_HTTP_STATUS_CODES: frozenset[int] = frozenset({429, 503})
DEFAULT_NON_RETRYABLE_EXCEPTIONS: Tuple[Type[BaseException], ...] = (
    PermissionError,
    ImportError,
    ValueError,
    TypeError,
)


class RateLimitCoordinator:
    """Thread-safe shared rate-limit backoff coordinator with optional RPM pacing.

    Maintains a monotonic ``_cooldown_until`` timestamp protected by a lock so
    when any worker hits HTTP ``429``/``503`` or a ``Retry-After`` header, all
    sibling threads back off cleanly without causing thundering herds.
    """

    def __init__(
        self,
        requests_per_minute: Optional[float] = None,
        max_cooldown: float = 120.0,
        *,
        monotonic_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if requests_per_minute is not None:
            if (
                isinstance(requests_per_minute, bool)
                or not isinstance(requests_per_minute, (int, float))
                or not math.isfinite(float(requests_per_minute))
                or float(requests_per_minute) <= 0.0
            ):
                raise ValueError(
                    f"requests_per_minute must be a finite number > 0, got {requests_per_minute!r}."
                )
        if (
            isinstance(max_cooldown, bool)
            or not isinstance(max_cooldown, (int, float))
            or not math.isfinite(float(max_cooldown))
            or float(max_cooldown) < 0.0
        ):
            raise ValueError(
                f"max_cooldown must be a finite number >= 0, got {max_cooldown!r}."
            )

        self.requests_per_minute: Optional[float] = (
            float(requests_per_minute) if requests_per_minute is not None else None
        )
        self.max_cooldown: float = float(max_cooldown)
        self._interval: Optional[float] = (
            60.0 / self.requests_per_minute
            if self.requests_per_minute is not None
            else None
        )
        self._monotonic_fn: Callable[[], float] = monotonic_fn
        self._sleep_fn: Callable[[float], None] = sleep_fn
        self._lock = threading.Lock()
        self._cooldown_until: float = 0.0
        self._next_slot: float = 0.0

    def cooldown_remaining(self) -> float:
        """Return remaining global cooldown seconds (>= 0.0)."""
        with self._lock:
            return max(0.0, self._cooldown_until - self._monotonic_fn())

    def record_backoff(self, delay_s: float) -> float:
        """Extend the shared monotonic cooldown by ``delay_s`` (clamped to ``max_cooldown``).

        Returns the clamped delay in seconds applied to the coordinator.
        """
        if (
            isinstance(delay_s, bool)
            or not isinstance(delay_s, (int, float))
            or not math.isfinite(float(delay_s))
            or float(delay_s) <= 0.0
        ):
            return 0.0

        clamped = min(float(delay_s), self.max_cooldown)
        if clamped <= 0.0:
            return 0.0

        with self._lock:
            now = self._monotonic_fn()
            target = now + clamped
            if target > self._cooldown_until:
                self._cooldown_until = target
            if self._interval is not None and self._cooldown_until > self._next_slot:
                self._next_slot = self._cooldown_until
        return clamped

    def acquire(self, *, sleep_fn: Optional[Callable[[float], None]] = None) -> float:
        """Wait for any active global cooldown and optional RPM token-bucket slot.

        Never holds the internal lock while sleeping so sibling threads can
        concurrently record backoffs or inspect coordinator state.

        Returns:
            Total sleep duration in seconds requested during this call.
        """
        sleeper = sleep_fn if sleep_fn is not None else self._sleep_fn
        total_slept = 0.0

        while True:
            with self._lock:
                now = self._monotonic_fn()
                cooldown_wait = self._cooldown_until - now
                if cooldown_wait > 0.0:
                    seen_cooldown = self._cooldown_until
                    wait = cooldown_wait
                    is_cooldown = True
                else:
                    seen_cooldown = 0.0
                    is_cooldown = False
                    if self._interval is not None:
                        slot = max(now, self._next_slot)
                        wait = slot - now
                        self._next_slot = slot + self._interval
                    else:
                        wait = 0.0

            if wait <= 0.0:
                return total_slept

            sleeper(wait)
            total_slept += wait

            if not is_cooldown:
                # Reserved token-bucket slot; re-check only if a real clock advanced
                # and a newer cooldown arrived during sleep.
                with self._lock:
                    now_after = self._monotonic_fn()
                    if (
                        self._cooldown_until <= now_after
                        or now_after - now < wait * 0.5
                    ):
                        return total_slept
                continue

            with self._lock:
                now_after = self._monotonic_fn()
                # If a mock sleeper does not advance the monotonic clock, do not spin.
                if now_after - now < wait * 0.5 and now_after < seen_cooldown:
                    if self._interval is not None:
                        slot = max(seen_cooldown, self._next_slot)
                        self._next_slot = slot + self._interval
                    return total_slept
                if self._cooldown_until <= now_after and self._interval is None:
                    return total_slept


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


def _extract_response_status_code(resp: Any) -> Optional[int]:
    """Extract an HTTP status code from ``resp.metadata`` if present."""
    meta = getattr(resp, "metadata", None)
    if isinstance(meta, dict):
        status_code = meta.get("status_code")
        if isinstance(status_code, int) and not isinstance(status_code, bool):
            return status_code
    return None


def _parse_retry_after_value(raw: Any) -> Optional[float]:
    """Parse a raw Retry-After value (numeric seconds or HTTP-date string) into seconds."""
    if raw is None:
        return None
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        val = float(raw)
        return max(0.0, val) if math.isfinite(val) else None
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        try:
            val = float(text)
            return max(0.0, val) if math.isfinite(val) else None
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

    return _parse_retry_after_value(raw)


def is_retryable_response(resp: Any) -> bool:
    """Return True when an LLMResponse indicates a retryable transient failure."""
    if not getattr(resp, "error", None):
        return False
    meta = getattr(resp, "metadata", None)
    if isinstance(meta, dict):
        if meta.get("retryable") is False:
            return False
        status_code = meta.get("status_code")
        if (
            isinstance(status_code, int)
            and not isinstance(status_code, bool)
            and status_code in PERMANENT_HTTP_STATUS_CODES
        ):
            return False
    return True


def extract_response_retry_after(resp: Any) -> Optional[float]:
    """Extract a ``Retry-After`` delay in seconds from ``resp.metadata`` if present."""
    meta = getattr(resp, "metadata", None)
    if isinstance(meta, dict):
        return _parse_retry_after_value(meta.get("retry_after"))
    return None


def _compute_backoff_delay(
    attempt: int,
    *,
    retry_after: Optional[float],
    base_delay: float,
    max_delay: float,
    jitter: bool,
) -> float:
    if retry_after is not None:
        return min(retry_after, max_delay)
    delay = min(base_delay * (2**attempt), max_delay)
    if jitter and delay > 0.0:
        delay = delay * random.uniform(0.5, 1.0)
    return delay


def call_with_retry(
    fn: Callable[[], T],
    *,
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 60.0,
    jitter: bool = True,
    retry_if_result: Optional[Callable[[Any], bool]] = None,
    non_retryable_exceptions: Tuple[
        Type[BaseException], ...
    ] = DEFAULT_NON_RETRYABLE_EXCEPTIONS,
    sleep_fn: Callable[[float], None] = time.sleep,
    rate_limiter: Optional[RateLimitCoordinator] = None,
) -> T:
    """Invoke ``fn`` with exponential backoff, jitter, ``Retry-After``, rate-limit coordination, and fast-fail.

    Immediately re-raises permanent programming/security errors (``PermissionError``,
    ``ImportError``, ``ValueError``, ``TypeError``) and permanent HTTP 4xx errors
    (400, 401, 403, 404, 422) without retrying.
    """
    if max_retries < 0:
        raise ValueError(f"max_retries must be >= 0, got {max_retries!r}.")
    if base_delay < 0:
        raise ValueError(f"base_delay must be >= 0, got {base_delay!r}.")
    if max_delay < 0:
        raise ValueError(f"max_delay must be >= 0, got {max_delay!r}.")

    total_attempts = 1 + max_retries

    for attempt in range(total_attempts):
        if rate_limiter is not None:
            rate_limiter.acquire(sleep_fn=sleep_fn)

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

            retry_after = _extract_retry_after(exc)
            delay = _compute_backoff_delay(
                attempt,
                retry_after=retry_after,
                base_delay=base_delay,
                max_delay=max_delay,
                jitter=jitter,
            )
            is_rate_limit = (status_code in RATE_LIMIT_HTTP_STATUS_CODES) or (
                retry_after is not None
            )
            if rate_limiter is not None and is_rate_limit and delay > 0.0:
                applied = rate_limiter.record_backoff(delay)
            else:
                applied = 0.0

            if attempt >= total_attempts - 1:
                raise

            if rate_limiter is not None and is_rate_limit:
                extra_sleep = delay - applied
                if extra_sleep > 0.0:
                    sleep_fn(extra_sleep)
            elif delay > 0.0:
                sleep_fn(delay)
            continue

        if retry_if_result is None or not retry_if_result(result):
            return result

        resp_status = _extract_response_status_code(result)
        retry_after = extract_response_retry_after(result)
        delay = _compute_backoff_delay(
            attempt,
            retry_after=retry_after,
            base_delay=base_delay,
            max_delay=max_delay,
            jitter=jitter,
        )
        is_rate_limit = (resp_status in RATE_LIMIT_HTTP_STATUS_CODES) or (
            retry_after is not None
        )
        if rate_limiter is not None and is_rate_limit and delay > 0.0:
            applied = rate_limiter.record_backoff(delay)
        else:
            applied = 0.0

        if attempt >= total_attempts - 1:
            return result

        if rate_limiter is not None and is_rate_limit:
            extra_sleep = delay - applied
            if extra_sleep > 0.0:
                sleep_fn(extra_sleep)
        elif delay > 0.0:
            sleep_fn(delay)

    raise AssertionError("unreachable")  # pragma: no cover


__all__ = [
    "PERMANENT_HTTP_STATUS_CODES",
    "RATE_LIMIT_HTTP_STATUS_CODES",
    "DEFAULT_NON_RETRYABLE_EXCEPTIONS",
    "RateLimitCoordinator",
    "call_with_retry",
    "extract_response_retry_after",
    "is_retryable_response",
]
