# OmniKV Environment Characterization

**Date:** 2026-12-03
**Host:** `gc@100.71.215.27` (`DESKTOP-ROID8BR`) — primary development and
benchmark environment for OmniKV.
**Purpose:** hardware/software inventory and measured performance ceilings to
(1) ground architectural decisions in evidence, (2) distinguish software
overhead from hardware limits, (3) record reproducibility context.

All measurements were taken on the live machine while a Mooncake + vLLM
deployment was running (see §11). Numbers are therefore *lower bounds* on
available capability, not idealized maxima.

---

## 1. Platform overview

| Property | Value |
|---|---|
| OS | Ubuntu 24.04.4 LTS (Noble Numbat) |
| Kernel | `6.18.58.1-microsoft-standard-WSL2` |
| Virtualization | WSL2 (full VM under Hyper-V; Microsoft hypervisor) |
| Host name | DESKTOP-ROID8BR |
| Access | SSH over Tailscale (`100.71.215.27/32`, `tailscale0`) |
| Uptime at inspection | 2 days; 9 logged-in users — **shared machine** |

**WSL2 implications (verified):**

- No `lspci` (no PCI pass-through view); no `/dev/hugepages` mount usable for
  huge-page allocations in the normal path (hugetlbfs is mounted by WSL but
  `HugePages_Total: 0`).
- Single NUMA node regardless of host topology; no `numactl` utility
  installed. NUMA-aware code cannot be validated on this host.
- NICs are paravirtual (Hyper-V); `ethtool` reports 10 Gb/s nominal.
- RDMA is **unavailable** (no devices, no `ibv_devinfo`, no perftest tools,
  `libibverbs` is only linked as a library).
- GPU works through the WSL CUDA user-mode driver (§7).
- The kernel is very recent (6.18): `io_uring`, `madvise`, `SO_REUSEPORT`,
  `TCP_ZEROCOPY_RECEIVE` etc. are available in principle; WSL2-specific
  quirks must be validated empirically.

## 2. CPU

| Property | Value |
|---|---|
| Model | Intel Core i9-14900K (Raptor Lake Refresh) |
| Architecture | x86_64, 16 physical cores / 32 logical (2 SMT/core) |
| Address bits | 46 physical, 48 virtual |
| L1d / L1i | 768 KiB / 512 KiB total (48 KiB / 32 KiB per core) |
| L2 | 32 MiB total (2 MiB per core) |
| L3 | 36 MiB (1 instance) |
| Flags of note | AVX2, AVX-VNNI, VAES, GFNI, ERMS, CLWB, SHA-NI, `rep_movsb` fast string ops |
| Hypervisor | Microsoft (full virtualization) |
| Frequency scaling | not exposed in WSL2 (`scaling_governor` N/A); managed by Windows host |

Notes: BogoMIPS 6374 suggests ~3.2 GHz base reference; boost behavior is
host-controlled and not observable from inside WSL2. Performance runs should
expect run-to-run variance from host scheduling; report medians and note
co-tenancy.

## 3. Memory

| Property | Value |
|---|---|
| Total (VM) | 32 GiB (`MemTotal` 32,732,324 kB) |
| At inspection | 19 GiB used / ~11–12 GiB available (vLLM instances resident) |
| Swap | 8 GiB on `/dev/sdc` (265 MiB used) |
| THP | `madvise` (default) |
| Huge pages | 2 MiB size configured, 0 allocated |
| `vm.max_map_count` | 1,048,576 |
- `AnonHugePages: 0 kB` at inspection; workloads relying on THP must
  `madvise(MADV_HUGEPAGE)` explicitly.
- With vLLM (2 instances) running, benchmark working sets must stay ≤ ~4 GiB
  to avoid swap pressure.

## 4. Network

| Interface | State | Address | Notes |
|---|---|---|---|
| `lo` | up | 127.0.0.1/8 | primary demo data path (loopback) |
| `loopback0` | up | — | Hyper-V internal |
| `eth3` | up | 192.168.0.102/24 | LAN (10 Gb/s nominal) |
| `tailscale0` | up | 100.71.215.27/32 | SSH access path |
| `eth0/1/2` | down | — | disconnected virtual NICs |

No `iperf3`, `wrk`, `fio`, `sysbench` installed — environment benchmarks are
custom-written and checked into the OmniKV repository
(`benchmarks/env/`). No RDMA devices (§6). All Mooncake demo traffic runs on
TCP loopback, which is the relevant baseline transport for this host.

## 5. Storage

| Device | Size | Role |
|---|---|---|
| `/dev/sdd` | 1 TB (ext4) | root fs, `/` — 437 GB used, 519 GB free |
| `/dev/sdc` | 8 GB | swap |
| `/dev/sdb` | 97 MB | kernel headers |

The root device is a virtual NVMe-backed disk (Windows host storage under
it). No direct NVMe device exposure; `nvme` CLI unavailable; SPDK is not
usable on this host. Storage tiering (NVMe-oF, SPDK) cannot be validated
locally — design must treat it as an optional, compile-time-selectable
backend validated elsewhere.

## 6. RDMA / accelerators

- `ibv_devinfo`: not available; no RDMA devices; no perftest tools.
- GPU Direct RDMA: not applicable on WSL2.
- **Conclusion:** OmniKV's portable baseline (TCP + shared memory) is the only
  locally validatable data plane. RDMA paths must be design-complete and
  CI-compilable but can only be benchmarked on future hardware.

## 7. GPU

| Property | Value |
|---|---|
| Device | NVIDIA GeForce RTX 4080 SUPER (16 GB GDDR6X) |
| Driver (WSL UMD) | 610.57.01 / KMD 610.88, CUDA UMD 13.3 |
| Memory at inspection | 11,556 MiB / 16,376 MiB used (2 vLLM instances) |
| Compute processes | 2× python3.12 (vLLM prefill/decode workers) |

CUDA 13.3 runtime libraries visible via `/usr/lib/wsl/lib` and
`/usr/local/cuda`; `nvidia-smi` only at `/usr/lib/wsl/lib/nvidia-smi`.
Pinned deployment: vLLM 0.8.5 (V0 engine), torch 2.6.0+cu124,
transformers 4.51.3 — see Mooncake analysis doc for the full stack
description.

## 8. Development toolchain

| Tool | Version / path |
|---|---|
| gcc / g++ | 13.3.0 (Ubuntu 13.3.0-6ubuntu2~24.04.1) |
| clang / clang++ | 18.1.3 |
| cmake | 3.28.3 |
| ninja | 1.11.1 |
| make | GNU make |
| gdb | 15.1 |
| python3 | 3.12.3 |
| java | OpenJDK 21.0.13 |
| go / rustc | available via snap (not used by OmniKV) |
| perf | **MISSING** (no linux-tools in WSL2) — profiling via gdb, timed instrumentation, and custom counters |
| pkg-config | MISSING (CMake `find_*` used instead) |
| git | system git |
| Internet | direct HTTPS to github.com works (submodules cloneable) |
| sudo | password available; **not** passwordless — avoid root in build/test paths |

Notable system libraries present: glog, gflags (dev), libibverbs (library
only), libcurl, jsoncpp, boost (lockfree used by Mooncake). bRPC is **not**
installed anywhere on the host — OmniKV must vendor it
(`third_party/brpc`).

## 9. Resource limits (user session)

| Limit | Value |
|---|---|
| open files | 1024 (soft) — low for many-connection tests; raise in benchmarks via `ulimit -n` |
| max locked memory | ~4 GB |
| stack | 8 MiB |
| max user processes | 127,822 |

## 10. Measured performance ceilings

Benchmarks: `benchmarks/env/bench_mem.c`, `benchmarks/env/bench_tcp.c`
(gcc -O2, single process). Run on 2026-12-03 with co-tenant vLLM idle.

### 10.1 Memory (bench_mem, fixed with DSE barriers)

Single-thread memcpy bandwidth (best of 20/5 reps):

| Size | GB/s |
|---|---|
| 4 KiB | 132.2 (cache) |
| 64 KiB | 83.9 (L2) |
| 1 MiB | 55.8 (L3) |
| 4 MiB | 32.3 |
| 64 MiB | 22.0 (DRAM) |
| 256 MiB | 20.5 (DRAM) |

Single-thread streaming (512 MiB working set): **read 26.9 GB/s** (every
cache line touched once), **write 5.2 GB/s** (write-allocate limited;
non-temporal stores not used).

Multi-thread scaling (64 MiB per thread):

| Threads | memcpy GB/s | read GB/s | write GB/s |
|---|---|---|---|
| 1 | 20.1 | 27.0 | 5.2 |
| 2 | 26.3 | 44.5 | 9.3 |
| 4 | 39.0 | 72.2 | 13.1 |
| 8 | 56.1 | 62.3 | 33.8 |
| 16 | 52.9 | 101.6 | 45.5 |
| 32 | 75.7 | 159.0 | 53.7 |

Aggregate read bandwidth ~159 GB/s at 32 threads (sub-linear: co-tenant
load + WSL2 hypervisor overhead; single-socket host DRAM ceiling is likely
~200+ GB/s idle). Copy latency (single thread):

| Size | p50 (ns) | p99 (ns) |
|---|---|---|
| 64 B | 15 | 16 |
| 512 B | 16 | 17 |
| 4 KiB | 28 | 29 |
| 16 KiB | 79 | 83 |
| 64 KiB | 828 | 952 |
| 1 MiB | 31,297 | 49,309 |

### 10.2 TCP loopback (bench_tcp)

| Metric | Value |
|---|---|
| 1-stream throughput (256 MiB) | **2.54 GB/s** |
| 4-stream throughput (4×64 MiB, parallel server threads) | **5.10 GB/s** |
| 4 KiB ping-pong RTT | min 48.4 µs / **p50 91.2 µs** / p90 122.1 µs / p99 197.4 µs / max 766.9 µs |

Interpretation: loopback TCP on WSL2 is not memory-speed — a single stream
caps at ~2.5 GB/s and streams scale to ~5 GB/s. The ~91 µs p50 round trip
dominates small-object operations: a 2-RPC-per-object protocol (Mooncake's
PutStart/PutEnd) costs ≥ 180 µs of pure RTT per object before any work;
batching amortizes it (64-object batch → ~3 µs/object). These numbers are
the direct quantitative basis for OmniKV's batch-first control plane
(requirements N1) and connection pooling.

### 10.3 Storage (root ext4 on virtual disk)

2 GiB sequential write (fdatasync): **3.9 GB/s**; sequential read:
**16.1 GB/s**. Both are page-cache-through numbers on the WSL2 virtual
disk — they measure kernel copy paths, not device endurance. True device
ceilings (direct I/O) require `fio` (not installed) and are deferred;
storage-tier design targets (F24) will be benchmarked on appropriate
hardware.

### 10.4 Interpretation for design

- Single-thread DRAM copy ceiling ≈ **20 GB/s**; a KV object of 1 MiB costs
  ≥ 50 µs of pure memcpy per copy — minimizing copies matters at
  multi-GB/s ingest rates, and two copies of a 24 MiB KV tensor (~1.2 ms)
  are already visible in vLLM traces (Mooncake `put` p50 0.6–2.2 ms,
  up to 21 ms for 24 MiB).
- 4 KiB copy latency ~28 ns is negligible vs. the loopback TCP RTT
  (~91 µs p50), so **RTT amortization (batching) and connection reuse
  dominate** small-object performance; this is the strongest measured
  argument for OmniKV's batch-first protocol and pooled connections.
- Relevant comparison ceilings for OmniKV vs. Mooncake on this host: DRAM
  copy (~20 GB/s single-thread), loopback TCP (2.5–5.1 GB/s), RPC RTT
  (~91 µs) — since all transfers are memory-to-memory over TCP.

## 11. Co-tenancy and benchmarking discipline

The machine hosts a long-running Mooncake/vLLM evaluation deployment
(master :50051, metadata :8090, vLLM :8100/:8201, proxy :8000) belonging to
the same project. Rules for all OmniKV measurements:

1. Never kill or reconfigure co-tenant processes without explicit user
   approval; benchmark around them and disclose load.
2. Prefer medians + p99 over means; record concurrent load
   (`/proc/loadavg`, vLLM activity) with every result.
3. Re-run any headline number at least 3× and report variance.
4. Port usage: avoid 8000, 8090, 8100, 8200, 8201, 50051, 9003, 22, and
   the coro_rpc random range collateral (15000–17000 collisions are known
   from Mooncake's port scheme — see mooncake-analysis.md).

## 11a. OmniKV Phase-1 store benchmark (same host, 2026-12-03)

The full control + data plane stack (bRPC master, worker data plane,
Store SDK) measured by `benchmarks/store/store_bench.cc`:

| Scenario | p50 | Throughput |
|---|---|---|
| batch put 64×4 KiB | 1.5 ms | 167 MB/s (23 µs/object) |
| batch get 64×4 KiB | 1.2 ms | 205 MB/s (19 µs/object) |
| single put 4 KiB | 0.47 ms | 8.3 MB/s |
| 24 MiB object put | — | 1.6–2.1 GB/s |
| 24 MiB object get | — | 1.6–2.0 GB/s |

Interpretation: the batch amortization works exactly as designed — the
91 µs loopback RTT is paid 3× per *batch* (2 RPCs + transfer round), not
per object. Large-object throughput reaches 63–86% of the measured
single-stream loopback TCP ceiling (2.54 GB/s; §10.2), which is the
correct comparison for a single-endpoint pool. Benchmark stderr must be
discarded (glog console rendering skews wall-clock measurements; found
during bring-up and documented here for reproducibility).

## 12. Reproducibility

- Environment scripts: `benchmarks/env/` (checked into the repo).
- Raw outputs: `benchmarks/env/results/<date>/` (small text artifacts,
  committed alongside the environment snapshot for evidence).
- Every benchmark prints its own parameters; host context recorded via
  `scripts/env_snapshot.sh` (uname, lscpu, meminfo, load, running
  mooncake/vllm processes).
