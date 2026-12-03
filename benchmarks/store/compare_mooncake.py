#!/usr/bin/env python3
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

"""OmniKV vs Mooncake v0.3.1 head-to-head benchmark (same host).

Each system runs in its own interpreter process (both ship statically
linked bRPC builds whose gflags would clash in a single process; the
split also matches how each is deployed). The parent starts isolated
control planes, runs per-system worker scripts, and merges the JSON
results:

  - small objects: 64 x 4 KiB put + get rounds. Mooncake v0.3.1 has no
    batch API, so its loop issues 64 individual calls per direction;
    OmniKV issues one batched call — the architectural difference.
  - large object: 24 MiB put + get.

Fairness notes (docs/research/mooncake-analysis.md §11):
  - Mooncake v0.3.1 @ edff54c8, forced-Release build, TCP loopback,
    1 GiB segment + 1 GiB staging buffer (owner's demo configuration).
  - The owner's running deployment on :50051/:8090 is NOT touched:
    fresh instances run on ephemeral ports.
  - OmniKV's binding passes Python buffers through the buffer
    protocol without a per-call copy (near-term F11 fix; before it,
    legs decoded bytes to std::string per call). The C++ store bench
    measures the same pinned-view path (benchmarks/env +
    docs/requirements.md §8.1).

Usage (from the repo root):
    python3 benchmarks/store/compare_mooncake.py [--rounds N]
"""

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD_DIR = os.environ.get(
    "OMNIKV_BUILD_DIR", os.path.join(HERE, "..", "..", "build")
)
MOONCAKE_ROOT = os.environ.get("MOONCAKE_ROOT", "/home/gc/Mooncake")
MOONCAKE_PY = os.path.join(MOONCAKE_ROOT, ".venv", "bin", "python")

OMNIKV_LEG = r"""
import json, os, sys, time
sys.path.insert(0, os.environ["OMNIKV_PYTHONPATH"])
import omnikv

master = os.environ["OMNIKV_MASTER"]
rounds = int(os.environ["ROUNDS"])
store = omnikv.Store(master=master)

def pct(values, p):
    ordered = sorted(values)
    return ordered[int(p / 100.0 * (len(ordered) - 1))]

out = {}

# Small objects: 64 x 4 KiB per round, one batch per direction.
keys = [f"omnikv-small-{i}".encode() for i in range(64)]
value = b"x" * 4096
puts, gets = [], []
for r in range(rounds):
    round_keys = [k + b"-%d" % r for k in keys]
    t0 = time.perf_counter()
    codes = store.put_batch([(k, value) for k in round_keys])
    t1 = time.perf_counter()
    assert all(c == 0 for c in codes), codes[:4]
    values = store.get_batch(round_keys)
    t2 = time.perf_counter()
    assert all(v == value for v in values)
    puts.append((t1 - t0) * 1000)
    gets.append((t2 - t1) * 1000)
mb = 64 * 4096 / 1024 / 1024
out["small"] = {
    "put_ms_p50": pct(puts, 50), "get_ms_p50": pct(gets, 50),
    "put_mbps": mb / (pct(puts, 50) / 1000.0),
    "get_mbps": mb / (pct(gets, 50) / 1000.0),
}

# Large object: 24 MiB.
value = b"L" * (24 << 20)
puts, gets = [], []
for r in range(5):
    key = f"omnikv-large-{r}".encode()
    t0 = time.perf_counter()
    assert store.put_batch([(key, value)]) == [0]
    t1 = time.perf_counter()
    assert store.get_batch([key]) == [value]
    t2 = time.perf_counter()
    puts.append(t1 - t0)
    gets.append(t2 - t1)
out["large"] = {
    "put_mbps": 24 / (sum(puts) / len(puts)),
    "get_mbps": 24 / (sum(gets) / len(gets)),
}
print(json.dumps(out))
"""

MOONCAKE_LEG = r"""
import json, os, time

rounds = int(os.environ["ROUNDS"])
from mooncake.store import MooncakeDistributedStore

store = MooncakeDistributedStore()
rc = store.setup(
    "127.0.0.1",
    os.environ["MOONCAKE_METADATA"],
    1024 * 1024 * 1024,
    1024 * 1024 * 1024,
    "tcp",
    "",
    os.environ["MOONCAKE_MASTER"],
)
assert rc == 0, f"setup rc={rc}"

def pct(values, p):
    ordered = sorted(values)
    return ordered[int(p / 100.0 * (len(ordered) - 1))]

out = {}

# Small objects: 64 x 4 KiB per round; v0.3.1 has no batch API.
keys = [f"mooncake-small-{i}".encode() for i in range(64)]
value = b"x" * 4096
puts, gets = [], []
for r in range(rounds):
    round_keys = [k + b"-%d" % r for k in keys]
    t0 = time.perf_counter()
    for k in round_keys:
        assert store.put(k, value) == 0
    t1 = time.perf_counter()
    for k in round_keys:
        assert store.get(k) == value
    t2 = time.perf_counter()
    puts.append((t1 - t0) * 1000)
    gets.append((t2 - t1) * 1000)
mb = 64 * 4096 / 1024 / 1024
out["small"] = {
    "put_ms_p50": pct(puts, 50), "get_ms_p50": pct(gets, 50),
    "put_mbps": mb / (pct(puts, 50) / 1000.0),
    "get_mbps": mb / (pct(gets, 50) / 1000.0),
}

# Large object: 24 MiB.
value = b"L" * (24 << 20)
puts, gets = [], []
for r in range(5):
    key = f"mooncake-large-{r}".encode()
    t0 = time.perf_counter()
    assert store.put(key, value) == 0
    t1 = time.perf_counter()
    assert store.get(key) == value
    t2 = time.perf_counter()
    puts.append(t1 - t0)
    gets.append(t2 - t1)
out["large"] = {
    "put_mbps": 24 / (sum(puts) / len(puts)),
    "get_mbps": 24 / (sum(gets) / len(gets)),
}
print(json.dumps(out))
"""


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def wait_http(url: str, timeout: float = 20.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            urllib.request.urlopen(url, timeout=1).read()
            return
        except urllib.error.HTTPError:
            return  # server is answering (e.g. 404 for a missing key)
        except Exception:
            time.sleep(0.1)
    raise TimeoutError(f"endpoint not ready: {url}")


def start_omnikv():
    master_port, metrics_port, worker_port = (
        free_port(),
        free_port(),
        free_port(),
    )
    processes = [
        subprocess.Popen(
            [
                os.path.join(BUILD_DIR, "src", "omnikv_master"),
                f"--port={master_port}",
                f"--metrics_port={metrics_port}",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    ]
    wait_http(f"http://127.0.0.1:{metrics_port}/metrics")
    processes.append(
        subprocess.Popen(
            [
                os.path.join(BUILD_DIR, "src", "omnikv_worker"),
                f"--master=127.0.0.1:{master_port}",
                "--worker_name=bench-worker",
                "--segment_size_mib=1024",
                f"--data_port={worker_port}",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    )
    deadline = time.time() + 20
    while time.time() < deadline:
        body = urllib.request.urlopen(
            f"http://127.0.0.1:{metrics_port}/metrics", timeout=1
        ).read().decode()
        if "omnikv_worker_count 1" in body:
            break
        time.sleep(0.1)
    env = dict(os.environ)
    env["OMNIKV_PYTHONPATH"] = os.path.join(BUILD_DIR, "python")
    env["OMNIKV_MASTER"] = f"127.0.0.1:{master_port}"
    env["ROUNDS"] = str(ROUNDS)
    return processes, env


def start_mooncake():
    master_port, metadata_port = free_port(), free_port()
    processes = [
        subprocess.Popen(
            [
                MOONCAKE_PY,
                "-m",
                "mooncake.http_metadata_server",
                "--host",
                "127.0.0.1",
                "--port",
                str(metadata_port),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    ]
    wait_http(f"http://127.0.0.1:{metadata_port}/metadata?key=x")
    processes.append(
        subprocess.Popen(
            [
                os.path.join(
                    MOONCAKE_ROOT,
                    "build",
                    "mooncake-store",
                    "src",
                    "mooncake_master",
                ),
                f"--port={master_port}",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    )
    time.sleep(1.0)  # v0.3.1 master has no health endpoint
    env = dict(os.environ)
    env["MOONCAKE_METADATA"] = f"http://127.0.0.1:{metadata_port}/metadata"
    env["MOONCAKE_MASTER"] = f"127.0.0.1:{master_port}"
    env["ROUNDS"] = str(ROUNDS)
    return processes, env


def run_leg(python: str, code: str, env: dict) -> dict:
    result = subprocess.run(
        [python, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    if result.returncode != 0:
        sys.stderr.write(result.stderr[-2000:])
        raise RuntimeError(f"leg failed (rc={result.returncode})")
    return json.loads(result.stdout.strip().splitlines()[-1])


def stop(processes):
    for p in processes:
        if p.poll() is None:
            p.terminate()
    for p in processes:
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=30)
    args = parser.parse_args()
    global ROUNDS
    ROUNDS = args.rounds

    print("=== OmniKV vs Mooncake v0.3.1 (same host, TCP loopback) ===")
    print(f"rounds={ROUNDS}; 64x4KiB batches; 24MiB objects\n")

    processes, env = start_omnikv()
    try:
        omnikv_results = run_leg(sys.executable, OMNIKV_LEG, env)
    finally:
        stop(processes)

    processes, env = start_mooncake()
    try:
        mooncake_results = run_leg(MOONCAKE_PY, MOONCAKE_LEG, env)
    finally:
        stop(processes)

    print("small objects (64 x 4 KiB per round, one batch vs 64 calls):")
    for name, r in (("omnikv ", omnikv_results), ("mooncake", mooncake_results)):
        s = r["small"]
        print(
            f"  {name}  put p50 {s['put_ms_p50']:8.2f} ms "
            f"({s['put_mbps']:7.1f} MB/s)   get p50 {s['get_ms_p50']:8.2f} ms "
            f"({s['get_mbps']:7.1f} MB/s)"
        )
    print("large object (24 MiB):")
    for name, r in (("omnikv ", omnikv_results), ("mooncake", mooncake_results)):
        l = r["large"]
        print(
            f"  {name}  put {l['put_mbps']:7.1f} MB/s   "
            f"get {l['get_mbps']:7.1f} MB/s"
        )
    sp = omnikv_results["small"]
    mp = mooncake_results["small"]
    print(f"\nbatch put speedup: {mp['put_ms_p50'] / sp['put_ms_p50']:.1f}x "
          f"get speedup: {mp['get_ms_p50'] / sp['get_ms_p50']:.1f}x")


if __name__ == "__main__":
    main()
