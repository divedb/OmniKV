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

"""End-to-end Python SDK tests against real master + worker processes.

Run (from the repository root after a build with OMNIKV_WITH_PYTHON=ON):

    PYTHONPATH=build/python python3 -m unittest discover -s tests/python -v

The suite starts `omnikv_master` and `omnikv_worker` subprocesses from
the build tree, waits for registration via the master's /metrics
endpoint, and exercises the full SDK surface (F11 acceptance).
"""

import os
import signal
import socket
import subprocess
import sys
import time
import unittest
import urllib.request

BUILD_DIR = os.environ.get(
    "OMNIKV_BUILD_DIR",
    os.path.join(os.path.dirname(__file__), "..", "..", "build"),
)
sys.path.insert(0, os.path.join(os.path.abspath(BUILD_DIR), "python"))

import omnikv  # noqa: E402  (path set above)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class Cluster:
    """master + worker subprocesses with readiness polling."""

    def __init__(self, segment_mib: int = 64):
        self.master_port = _free_port()
        self.metrics_port = _free_port()
        self.worker_port = _free_port()
        self.processes: list[subprocess.Popen] = []
        self.master = subprocess.Popen(
            [
                os.path.join(BUILD_DIR, "src", "omnikv_master"),
                f"--port={self.master_port}",
                f"--metrics_port={self.metrics_port}",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self.processes.append(self.master)
        self._wait_metrics()
        self.worker = subprocess.Popen(
            [
                os.path.join(BUILD_DIR, "src", "omnikv_worker"),
                f"--master=127.0.0.1:{self.master_port}",
                "--worker_name=py-test-worker",
                f"--segment_size_mib={segment_mib}",
                f"--data_port={self.worker_port}",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self.processes.append(self.worker)
        self._wait_workers(1)

    def _wait_metrics(self, timeout: float = 15.0) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                urllib.request.urlopen(
                    f"http://127.0.0.1:{self.metrics_port}/metrics", timeout=1
                ).read()
                return
            except Exception:
                time.sleep(0.1)
        raise TimeoutError("master metrics endpoint did not come up")

    def _wait_workers(self, count: int, timeout: float = 15.0) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                body = urllib.request.urlopen(
                    f"http://127.0.0.1:{self.metrics_port}/metrics", timeout=1
                ).read().decode()
                for line in body.splitlines():
                    if line.startswith("omnikv_worker_count"):
                        if int(float(line.split()[1])) >= count:
                            return
            except Exception:
                pass
            time.sleep(0.1)
        raise TimeoutError("worker did not register")

    def stop(self) -> None:
        for process in self.processes:
            if process.poll() is None:
                process.send_signal(signal.SIGTERM)
        for process in self.processes:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


class StoreSDKTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cluster = Cluster()
        cls.store = omnikv.Store(master=f"127.0.0.1:{cls.cluster.master_port}")

    @classmethod
    def tearDownClass(cls):
        cls.cluster.stop()

    def test_put_get_round_trip(self):
        codes = self.store.put_batch([(b"py-key-1", b"hello from python")])
        self.assertEqual(codes, [omnikv.Status.OK])
        values = self.store.get_batch([b"py-key-1"])
        self.assertEqual(values, [b"hello from python"])

    def test_str_keys_and_values(self):
        self.store.put_batch([("py-str-key", "value-as-str")])
        self.assertEqual(
            self.store.get_batch(["py-str-key"]), [b"value-as-str"]
        )

    def test_miss_returns_none(self):
        self.assertEqual(self.store.get_batch([b"missing"]), [None])

    def test_exists_and_remove(self):
        self.store.put_batch([(b"py-rm", b"x")])
        self.assertEqual(self.store.exists_batch([b"py-rm"]), [True])
        self.assertEqual(self.store.exists_batch([b"nope"]), [False])
        # exists() renews the read lease (G5), so removing the object
        # we just checked fails. Removal of a never-read object works.
        self.assertEqual(self.store.remove_batch([b"py-rm"]), [False])
        self.store.put_batch([(b"py-cold", b"x")])
        self.assertEqual(self.store.remove_batch([b"py-cold"]), [True])
        self.assertEqual(self.store.get_batch([b"py-rm"]), [b"x"])

    def test_lease_semantics(self):
        # G5: a fresh get grants a read lease; removal of a just-read
        # object fails (returns False) instead of dropping data.
        self.store.put_batch([(b"py-leased", b"v")])
        self.assertEqual(self.store.get_batch([b"py-leased"]), [b"v"])
        self.assertEqual(self.store.remove_batch([b"py-leased"]), [False])
        # The object is still readable.
        self.assertEqual(self.store.get_batch([b"py-leased"]), [b"v"])

    def test_duplicate_put_is_typed(self):
        self.store.put_batch([(b"py-dup", b"first")])
        codes = self.store.put_batch([(b"py-dup", b"second")])
        self.assertEqual(codes, [omnikv.Status.ALREADY_EXISTS])
        # Unchanged (immutable objects).
        self.assertEqual(self.store.get_batch([b"py-dup"]), [b"first"])

    def test_batch_of_64(self):
        items = [
            (f"py-batch-{i}".encode(), bytes([65 + i % 26]) * 4096)
            for i in range(64)
        ]
        codes = self.store.put_batch(items)
        self.assertEqual(codes, [omnikv.Status.OK] * 64)
        values = self.store.get_batch([k for k, _ in items])
        self.assertEqual(values, [v for _, v in items])

    def test_bytes_like_values_zero_copy(self):
        # Near-term F11 item: bytes, bytearray, and memoryview values
        # are pinned via the buffer protocol and passed without a
        # per-call copy; str is viewed through its cached UTF-8 form.
        items = [
            (b"py-zc-bytes", b"value-from-bytes"),
            (b"py-zc-bytearray", bytearray(b"value-from-bytearray")),
            (b"py-zc-memoryview", memoryview(b"value-from-memoryview")),
            (b"py-zc-mv-ro", memoryview(b"value-from-ro-mv")),
        ]
        codes = self.store.put_batch(items)
        self.assertEqual(codes, [omnikv.Status.OK] * len(items))
        expected = [value for _, value in items]  # bytearray/mv compare equal
        self.assertEqual(
            self.store.get_batch([key for key, _ in items]), expected
        )

    def test_zero_copy_keys(self):
        # Keys take the same pinned-view path as values.
        keys = [bytearray(b"py-zc-key-1"), memoryview(b"py-zc-key-2")]
        codes = self.store.put_batch([(k, b"v") for k in keys])
        self.assertEqual(codes, [omnikv.Status.OK] * len(keys))
        self.assertEqual(
            self.store.get_batch(keys), [b"v", b"v"]
        )
        self.assertEqual(self.store.exists_batch(keys), [True, True])

    def test_mixed_type_batch(self):
        # One batch may freely mix str/bytes/bytearray/memoryview.
        items = [
            ("py-mixed-str", "str-value"),
            (b"py-mixed-bytes", b"bytes-value"),
            (bytearray(b"py-mixed-bytearray"), bytearray(b"ba-value")),
            (memoryview(b"py-mixed-memoryview"), memoryview(b"mv-value")),
        ]
        codes = self.store.put_batch(items)
        self.assertEqual(codes, [omnikv.Status.OK] * len(items))
        values = self.store.get_batch([key for key, _ in items])
        self.assertEqual(
            values,
            [b"str-value", b"bytes-value", b"ba-value", b"mv-value"],
        )

    def test_array_value(self):
        # array.array exports the buffer protocol too.
        import array

        payload = array.array("B", bytes(range(256)) * 4)
        self.store.put_batch([(b"py-array-key", payload)])
        self.assertEqual(self.store.get_batch([b"py-array-key"]), [bytes(payload)])

    def test_noncontiguous_memoryview_rejected(self):
        # Only contiguous buffers can be viewed in place; a strided
        # view fails with a clear, actionable TypeError.
        strided = memoryview(bytes(64))[::2]
        with self.assertRaises(TypeError):
            self.store.put_batch([(b"py-strided", strided)])
        with self.assertRaises(TypeError):
            self.store.get_batch([strided])

    def test_rejects_non_string_types(self):
        with self.assertRaises(TypeError):
            self.store.put_batch([(b"py-bad", 123)])
        with self.assertRaises(TypeError):
            self.store.get_batch([None])

    def test_multi_slice_large_object(self):
        # 5 MiB: two slices through the whole stack.
        payload = bytes((i * 131 + 17) & 0xFF for i in range(5 << 20))
        self.store.put_batch([(b"py-large", payload)])
        self.assertEqual(self.store.get_batch([b"py-large"]), [payload])

    def test_async_wrappers(self):
        import asyncio

        async def scenario():
            codes = await self.store.aput_batch([(b"py-async", b"av")])
            values = await self.store.aget_batch([b"py-async"])
            return codes, values

        codes, values = asyncio.run(scenario())
        self.assertEqual(codes, [omnikv.Status.OK])
        self.assertEqual(values, [b"av"])

    def test_error_on_unreachable_master(self):
        # bRPC channels connect lazily: opening succeeds, and the typed
        # engine-level failure surfaces on the first operation.
        unreachable = omnikv.Store(master="127.0.0.1:1")
        with self.assertRaises(omnikv.OmniKVError):
            unreachable.put_batch([(b"k", b"v")])


if __name__ == "__main__":
    unittest.main()
