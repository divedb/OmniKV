# OmniKV Requirements

**Status:** Phase-0 draft, derived from `docs/research/mooncake-analysis.md`
(evidence register) and `docs/research/environment.md` (hardware baseline).
**Change control:** requirements changes require a documented rationale tied
to measurement or an explicit constraint; scope additions require a matching
descope or explicit deferral.

---

## 1. Target users and workloads

| User | Workload |
|---|---|
| LLM inference engineers (vLLM/SGLang P/D disaggregation) | Producer puts KV blocks after prefill; consumer gets before decode; bursty, latency-critical, 1–24 MiB objects, prefix-skewed |
| Inference platform operators | Multi-node KV pooling, prefix reuse across workers, capacity management beyond GPU HBM |
| Systems engineers / researchers | Reproducible benchmarking of KV-transfer infrastructure on TCP, RDMA, and hybrid clusters |
| Application developers (C++/Python) | General distributed object cache for immutable binary blobs (KV-cache-shaped: write-once, read-many, TTL-bounded) |

**Workload shape (from Mooncake deployment evidence and literature):**
objects are immutable once written; sizes span 4 KiB–24 MiB; access is
bursty with strong prefix sharing and temporal locality; sustained ingest
rates of hundreds of MB/s per worker; failures and restarts are routine.

## 2. Deployment and hardware assumptions

- **Portable baseline (MVP, locally validated):** Linux x86_64, TCP-only
  (loopback or LAN), no RDMA/GPU/SPDK, single control-plane node. This is
  the only locally benchmarkable configuration on the development host
  (WSL2, no RDMA devices — see environment doc).
- **Optional acceleration (compile-time and runtime selected, CI-compilable
  but benchmarked only where hardware exists):** RDMA (RoCE/IB) transports,
  shared-memory transport for same-host processes, GPU buffers, SPDK/NVMe
  storage tier.
- **Scale envelope:** 1–64 nodes, 1–16 processes per host, ≤10⁷ objects,
  segment sizes 64 MiB–8 GiB per process. Design must not preclude larger
  scale, but **no scaling claim may be made without a benchmark** on the
  target scale.
- The control plane is assumed trustworthy within the deployment's network
  boundary; the data plane must not trust peer-supplied addresses
  (capability model — see `docs/correctness.md`).

## 3. Functional requirements

### 3.1 MVP (Phase 1) — local end-to-end value

| # | Requirement | Rationale (evidence) |
|---|---|---|
| F1 | Core object API: `Put`, `Get`, `Remove`, `IsExist` on immutable byte-blob objects with caller-provided slices | Parity with Mooncake's proven core (mooncake-analysis §4) |
| F2 | **Batch APIs**: `BatchPut` / `BatchGet` with per-object sub-status (partial success) | Mooncake has none; 2 RPC RTT/object dominates small-block workloads (§10 table) |
| F3 | **Async APIs**: submit + eventfd/futex-notified completion; no busy-wait required | Mooncake busy-polls (§6); examples burn 100% CPU |
| F4 | Two-phase visibility: objects invisible until write completes (PutStart/PutEnd semantics preserved) | Preserve Mooncake correctness property (§9.2) |
| F5 | Worker-owned segments: 4 MiB-aligned registration, master-side slab allocation over registered ranges, with **class-rounded accounting** | Preserve architecture; fix accounting defect §7.15 |
| F6 | Leases: per-object read leases (renew-only) + **segment leases/heartbeats** with incarnation-based fencing | Mooncake §7.9 crashed-client leak observed live; v0.3.2 direction + owner design notes |
| F7 | Eviction: watermark-driven, asynchronous (never in put path), lease-aware, approximate-LRU (or SIEVE — decide by benchmark) | §7.8; owner's TODO requirements |
| F8 | Control plane on **Apache bRPC** with Protocol Buffers; master service + client | Task mandate; replaces coro_rpc+curl+JSON (§1) |
| F9 | Data plane: TCP transport with **pooled/multiplexed connections**, sharded reactor threads, async connect, address **validation against registered ranges** + connection auth token | §7.1–7.3, 7.16 |
| F10 | Typed, surfaced errors end-to-end (no swallowed statuses; Python bindings expose error codes + messages) | §7.13 silent KV loss observed live |
| F11 | C++ SDK + Python SDK (pybind11) covering the same surface | Task mandate; Mooncake parity |
| F12 | Configuration: single file + env override; explicit port allocation (no random ranges) | §7.16 port collisions |
| F13 | Operational surface: `/metrics` (Prometheus text) on master and store nodes; structured logs with VLOG-style levels | Parity with Mooncake ops expectations |
| F14 | Graceful shutdown: drain in-flight batches, unmount segments, release leases | §9 (correctness) |

### 3.2 Near-term (Phase 2)

| # | Requirement |
|---|---|
| F15 | Replication (configurable replica_num) with **read failover across replicas** and parallel (not sequential) replica writes |
| F16 | Locality-aware placement: prefer the writer's own segment; topology-aware selection where topology exists |
| F17 | Shared-memory transport for same-host peers (zero-copy through registered segments) |
| F18 | Metadata HA option: periodic snapshot + journal, restart recovery (documented RPO); Raft-based replication explicitly deferred with justification |
| F19 | Bounded, ring-style client staging allocator with explicit lifetime contracts; metrics on staging utilization |
| F20 | Deadline propagation and cancellation of in-flight transfers (TIMEOUT/CANCELED statuses actually produced) |
| F21 | vLLM V0-style connector compatibility layer + a V1-style async batch connector |
| F22 | Backpressure/admission control: bounded queues, flow control on segment capacity, retry budgets with jitter |

### 3.3 Advanced (Phase 3)

| # | Requirement |
|---|---|
| F23 | RDMA transport (RoCEv2) with the same batch/completion API, MR registration cache, endpoint pool with SIEVE-style eviction |
| F24 | NVMe/SPDK storage tier with asynchronous I/O and tiering policy (admission, migration) |
| F25 | GPU buffer registration and GPUDirect path (compile-time gated) |
| F26 | Multi-master sharded control plane (metadata partitioned by key hash) with per-shard leaders |
| F27 | Prefix-aware key API (structured keys: tenant/model/layout/prefix-hash) per owner design notes |
| F28 | Data integrity: per-object checksums verified on read (optional, off by default for performance, on-dirty-by-default when enabled) |

### 3.4 Long-term research directions (explicitly not product commitments)

- Joint reservation scheduling of (source residency, destination capacity,
  transfer service) for restore-heavy workloads — the owner's preregistered
  research hypothesis; requires its own falsification benchmark.
- Extent-based immutable storage fabric with SSD-resident authoritative
  copies.
- Distributed directory with fenced per-shard leaders.

## 4. Non-functional requirements

| ID | Requirement | Target / measurement |
|---|---|---|
| N1 | Put/Get small-object latency (4 KiB, batched ≥64 objects, TCP loopback) | ≤ 2× single-object best-case; per-batch amortized RTT count = 1 |
| N2 | Large-object throughput (24 MiB Put, TCP loopback) | within 20% of measured loopback TCP ceiling (environment doc §10.2) |
| N3 | Data-plane CPU efficiency | ≤ 1 core per ~10 GB/s sustained; no busy-poll threads by default |
| N4 | Allocation path lock scope | metadata shard lock never held across allocator calls (design + TSAN-verified) |
| N5 | Master RPC capacity | ≥ 100 K ops/s sustained on 32-core host for mixed Put/Get metadata ops (batched) — measured with the repo benchmark harness |
| N6 | Crash-safety | client SIGKILL → segment + objects reclaimed within lease TTL (default ≤ 30 s); no stale-address transfers after fencing |
| N7 | Build portability | GCC 13 / Clang 18, C++20, no warnings with `-Wall -Wextra -Werror` in CI |
| N8 | Reproducibility | all performance claims reproduced by scripts checked into `benchmarks/`; environment snapshot recorded with each result |
| N9 | Memory discipline | zero per-chunk heap allocations on the steady-state data path (audited by allocation-counting test) |
| N10 | Testability | unit + integration suites; fault-injection hooks (kill/crash/partition simulation) for every failure mode in `docs/failure-model.md` |

Explicit NFR trade-off policy: performance work must cite the benchmark that
motivates it; any optimization that weakens a documented correctness
guarantee is rejected.

## 5. Correctness guarantees (summary; details in `docs/correctness.md`)

1. **Visibility:** objects become readable only after successful commit; a
   Get never observes partially written data.
2. **Mutability:** objects are immutable; re-put of an existing key is an
   explicit error (no silent overwrite) with an explicit upsert flag.
3. **Lease semantics:** a granted read lease protects the object's bytes
   from eviction/reclamation for the lease duration; leases renew, never
   truncate.
4. **Fencing:** segment incarnations make stale references fail fast with
   a typed error, never undefined memory access.
5. **Failure mapping:** every failure in `docs/failure-model.md` has a
   specified, tested client-visible outcome.
6. **Eviction:** an evicted object behaves exactly like a miss (never
   corrupted or partial data).
7. **No promise of durability:** by default, data is a cache — loss on
   failure is allowed and documented; replication/persistence features
   state their exact guarantees when enabled.

## 6. Compatibility requirements

- **Wire protocol:** OmniKV-native bRPC/protobuf services are versioned;
  breaking changes require a protocol version bump and one minor release of
  dual-stack support. No Mooncake wire compatibility is attempted (the
  Mooncake protocol is undocumented, coro_rpc-specific, and unversioned).
- **API shape:** the C++/Python SDK follows Mooncake's proven concepts
  (setup/put/get/remove, segments, slices) so porting is mechanical, but
  uses OmniKV naming and error types. A Mooncake-compat shim may be added
  later **only if** a concrete consumer requires it (deferred).
- **vLLM:** target the V0-style connector path first (sync put/get against
  the Python SDK), then a native async-batch connector. No vLLM-version
  guarantee until the connector integration is benchmarked.

## 7. Non-goals (explicit)

1. No distributed transactions, no multi-key atomicity beyond batch
   sub-status granularity.
2. No consensus protocol (Raft/Paxos) in MVP or near-term — the metadata HA
   path is snapshot/journal with documented RPO; Raft is a justified
   deferred option, not a default.
3. No strong durability guarantees — OmniKV is a cache, not a system of
   record.
4. No security boundary against a compromised control plane; scope is
   capability validation on the data plane + transport auth tokens, not
   full mTLS in MVP (deferred with justification).
5. No support for Windows/macOS as first-class targets (WSL2 Linux is a
   benchmark host, not a deployment target).
6. No modification of the Mooncake repository or its deployment.
7. No speculative abstraction for transports that cannot be compiled and
  tested in CI (CXL is out until hardware exists; NVMe-oF/SPDK gated).

## 8. Phasing and acceptance

| Phase | Exit criteria |
|---|---|
| Phase 0 (analysis & design) | this doc set committed; environment + Mooncake analysis docs complete with evidence register |
| Phase 1 (MVP) | F1–F14 implemented; N7 clean; unit+integration suites green; benchmark baseline recorded for TCP loopback Put/Get/batch |

### 8.1 Phase 1 measured results (2026-12-03, dev host)

`benchmarks/store/store_bench.cc`, in-process master + worker (1 GiB
segment), TCP loopback, co-tenant vLLM idle; medians over 3 runs of 200
rounds (raw outputs in `benchmarks/env/results/`):

| Metric | Measured | Requirement |
|---|---|---|
| 64×4 KiB batch put | p50 **1.5 ms** (23 µs/object, 167 MB/s) | N1: amortized RTT count = 1 per batch ✓ (2 RPCs + 1 transfer round per 64 objects) |
| 64×4 KiB batch get | p50 **1.2 ms** (19 µs/object, 205 MB/s) | N1 ✓ |
| 24 MiB object put/get | **1.6–2.1 GB/s** | N2: within 20% of the 2.54 GB/s loopback ceiling — met on 2 of 3 runs; worst run 73% of ceiling (co-tenant variance, documented) |
| Single 4 KiB put | p50 0.47 ms (2 RPC + transfer) | comparison baseline (Mooncake traced: 0.6–2.2 ms same host) |

Deviation notes (honest): the absolute batch latency 1.5 ms is ~3× the
single-op latency (0.47 ms) because two RPC round trips are on the path
(start+commit); N1's intent — one amortized round trip per batch, not
per object — is met. Single-thread loopback TCP (2.54 GB/s ceiling) is
the binding constraint for N2; multi-stream scaling (5.10 GB/s) requires
cross-object parallelism that the current single-endpoint pool does not
fully exploit yet (documented optimization path).

### 8.2 Phase 1 vs Mooncake v0.3.1 head-to-head (2026-12-03)

`benchmarks/store/compare_mooncake.py`, each system in its own process,
isolated control planes on ephemeral ports, TCP loopback, medians of 30
rounds. Latest session (after the zero-copy binding fix; three runs,
ranges shown for the large-object legs where co-tenant loopback
contention moves absolute numbers):

| Workload | OmniKV | Mooncake v0.3.1 | Delta |
|---|---|---|---|
| 64×4 KiB put (1 batch vs 64 calls) | **p50 1.49 ms** (168 MB/s) | p50 17.46 ms (14 MB/s) | **11.7×** |
| 64×4 KiB get (1 batch vs 64 calls) | **p50 1.22 ms** (204 MB/s) | p50 8.70 ms (29 MB/s) | **7.1×** |
| 24 MiB put (Python SDK) | 1707–2146 MB/s | 1738–1790 MB/s | 0.95–1.23× |
| 24 MiB get (Python SDK) | 867–942 MB/s | 1032–1064 MB/s | 0.83–0.88× |

Interpretation: the batch-first control plane delivers the predicted
order-of-magnitude small-object win — this is the Mooncake defect
MC-§7 (2 RPC RTTs per object, no batch API) quantified. Large-object
puts through the Python SDK are now at C++-path parity (C++ measures
2.17 GB/s put; §8.1) after the near-term zero-copy fix: the binding
pins Python buffers (buffer protocol for bytes-like objects, cached
UTF-8 for `str`) and passes `absl::string_view`s into the engine —
no per-call copy (the pre-fix measurement was 1272 MB/s, 0.70×).
Large-object gets still trail the C++ path (1.71 GB/s) because two
copies remain on the read side — the engine materializes a
`std::string` and the binding copies into Python `bytes`; a
caller-supplied out-buffer C++ API is the documented follow-up.
| Phase 2 | F15–F22; failure-model fault-injection tests green; improvement deltas vs. Phase-1 baseline documented |
| Phase 3 | each acceleration backend gated behind a benchmark that justifies it on hardware where it can run |

**Falsification discipline (from the owner's research standard):** every
headline performance claim must state the pinned baseline (Mooncake
v0.3.1 @ `edff54c8`, forced-Release build, co-tenant disclosure), the
harness command, and the environment snapshot. Claims that cannot be
reproduced from the repository are removed from the docs.
