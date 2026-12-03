# Copyright 2026 OmniKV Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""OmniKV Python SDK.

Thin, typed surface over the OmniKV distributed KV cache:

- :class:`Store` — batch-first client (put/get/remove/exists, GIL
  released during blocking calls so inference threads overlap).
- :class:`Status` — domain status codes (partial success is explicit).
- Async wrappers (:meth:`Store.aput_batch`, ...) — ``asyncio`` bridges
  running the blocking calls on an executor; the underlying transfer
  engine is eventfd-asynchronous (F3), so this adds no busy waiting.

Semantics (docs/correctness.md): objects are immutable (re-put is
``ALREADY_EXISTS``); a fresh get grants a read lease, so removing a
just-read object returns False (LEASED); evicted or fenced objects
behave as misses.

Zero-copy inputs: keys and values may be ``str`` or any contiguous
bytes-like object (``bytes``, ``bytearray``, ``memoryview``,
``array.array``, ...). They are pinned for the duration of the call
and passed to the transfer engine without a per-call copy. Mutating a
``bytearray`` argument from another thread while a call is in flight
is a data race, as with any zero-copy API.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import enum
from typing import Iterable, Optional, Sequence

from . import _omnikv

__version__ = "0.1.0"
__all__ = ["Store", "Status", "OmniKVError"]


class Status(enum.IntEnum):
    """Domain status codes (docs/protocol.md §6). ``OK`` is 0."""

    OK = _omnikv.OK
    ALREADY_EXISTS = _omnikv.ALREADY_EXISTS
    NOT_FOUND = _omnikv.NOT_FOUND
    LEASED = _omnikv.LEASED
    NO_CAPACITY = _omnikv.NO_CAPACITY
    DRAINING = _omnikv.DRAINING
    PEER_UNREACHABLE = _omnikv.PEER_UNREACHABLE
    TRANSFER_TIMEOUT = _omnikv.TRANSFER_TIMEOUT
    UNAVAILABLE = _omnikv.UNAVAILABLE


OmniKVError = _omnikv.OmniKVError
"""Raised on engine-level failures; carries ``code`` (a :class:`Status`)."""

# Shared executor for the async wrappers: a handful of workers is enough
# because each blocking call drives batched, GIL-released transfers.
_executor: Optional[concurrent.futures.ThreadPoolExecutor] = None


def _get_executor() -> concurrent.futures.ThreadPoolExecutor:
    global _executor
    if _executor is None:
        _executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=8, thread_name_prefix="omnikv"
        )
    return _executor


class Store(_omnikv.Store):
    """Batch-first client for an OmniKV deployment.

    Args:
        master: master bRPC address, e.g. ``"127.0.0.1:51051"``.
        transfer_deadline_ms: data-plane deadline (0 = default, 5000).
        replica_failover_rounds: get failover rounds (0 = default, 3).
    """

    def __init__(
        self,
        master: str,
        transfer_deadline_ms: int = 0,
        replica_failover_rounds: int = 0,
    ) -> None:
        # Forward positionally: keyword metadata on the nanobind
        # constructor is documented but positional forwarding keeps
        # the call shape robust across binding versions.
        super().__init__(master, transfer_deadline_ms, replica_failover_rounds)

    def put(self, key: bytes | str, value) -> Status:
        """Stores one object; returns its typed status.

        ``value`` may be ``str`` or any contiguous bytes-like object
        (pinned and passed without a copy).
        """
        return Status(self.put_batch([(key, value)])[0])

    def get(self, key: bytes | str) -> Optional[bytes]:
        """Fetches one object; ``None`` on miss."""
        return self.get_batch([key])[0]

    def remove(self, key: bytes | str) -> bool:
        """Removes one object; False if missing or lease-protected."""
        return self.remove_batch([key])[0]

    def exists(self, key: bytes | str) -> bool:
        """Checks existence (renews the read lease)."""
        return self.exists_batch([key])[0]

    def put_batch_typed(
        self, items: Sequence[tuple[bytes | str, bytes | str]]
    ) -> list[Status]:
        """Stores a batch; returns per-object :class:`Status`."""
        return [Status(code) for code in self.put_batch(list(items))]

    # ------------------------------------------------------------------
    # asyncio wrappers: run the GIL-released blocking calls on a shared
    # executor; the engine completes transfers via eventfd (no polling).
    # ------------------------------------------------------------------

    async def aput_batch(
        self, items: Sequence[tuple[bytes | str, bytes | str]]
    ) -> list[Status]:
        loop = asyncio.get_running_loop()
        codes = await loop.run_in_executor(
            _get_executor(), self.put_batch, list(items)
        )
        return [Status(code) for code in codes]

    async def aget_batch(
        self, keys: Iterable[bytes | str]
    ) -> list[Optional[bytes]]:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            _get_executor(), self.get_batch, list(keys)
        )

    async def aremove_batch(
        self, keys: Iterable[bytes | str]
    ) -> list[bool]:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            _get_executor(), self.remove_batch, list(keys)
        )

    async def aexists_batch(
        self, keys: Iterable[bytes | str]
    ) -> list[bool]:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            _get_executor(), self.exists_batch, list(keys)
        )
