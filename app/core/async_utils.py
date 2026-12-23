"""Helpers for bridging synchronous code and asyncio."""

from __future__ import annotations

import asyncio
import concurrent.futures
import threading
from collections.abc import Coroutine
from typing import Any, TypeVar

T = TypeVar("T")

_loop_lock = threading.RLock()
_loop: asyncio.AbstractEventLoop | None = None

# Nested calls (sync code invoked from inside a running loop) are executed on a
# single long-lived helper thread so they reuse one loop instead of creating and
# closing a fresh loop per call.
_nested_lock = threading.Lock()
_nested_pool: concurrent.futures.ThreadPoolExecutor | None = None
_nested_tls = threading.local()


def _persistent_loop() -> asyncio.AbstractEventLoop:
    """Return a process-wide event loop that is never closed.

    A single long-lived loop matters for async clients (httpx) that bind their
    connection pool to the loop they were created on: creating and closing a
    fresh loop for every call would break the second call with
    ``RuntimeError: Event loop is closed``.
    """
    global _loop
    with _loop_lock:
        if _loop is None or _loop.is_closed():
            _loop = asyncio.new_event_loop()
        return _loop


def _nested_executor() -> concurrent.futures.ThreadPoolExecutor:
    global _nested_pool
    with _nested_lock:
        if _nested_pool is None:
            _nested_pool = concurrent.futures.ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="run-sync"
            )
        return _nested_pool


def _nested_loop() -> asyncio.AbstractEventLoop:
    loop = getattr(_nested_tls, "loop", None)
    if loop is None or loop.is_closed():
        loop = asyncio.new_event_loop()
        _nested_tls.loop = loop
    return loop


def run_sync(coro: Coroutine[Any, Any, T]) -> T:
    """Run ``coro`` to completion from sync code.

    Works both when no event loop is running (plain scripts, worker threads)
    and when one already is (nested calls), in which case the coroutine is
    executed on a dedicated thread with its own loop.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        # No loop in this thread: reuse the shared loop (serialised by a lock
        # so concurrent sync callers cannot interleave run_until_complete).
        with _loop_lock:
            return _persistent_loop().run_until_complete(coro)

    return _nested_executor().submit(_nested_loop().run_until_complete, coro).result()
