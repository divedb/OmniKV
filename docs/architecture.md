# OmniKV Architecture

**Status:** Phase-0 design, v1. Derived from `docs/requirements.md` (F-numbers
referenced throughout) and the Mooncake evidence register
(`docs/research/mooncake-analysis.md`, defect numbers referenced as
`MC-§7.n`).

---

## 1. Design principles

1. **Control plane and data plane are separate frameworks** — bRPC
   (protobuf) for control, a purpose-built transfer engine for data. Data
   never flows through the RPC layer (MC-§7 RPC-coupled costs).
2. **Capabilities, not raw addresses** — the wire carries
   `{segment_id, incarnation, offset, length}` handles; the segment owner
   resolves handles to local addresses after validation (MC-§7.1:
   arbitrary-address primitive).
3. **Bounded, explicit lifetimes** — every buffer, batch, lease, and queue
   has a documented owner and a reclamation path (MC-§7.5, 7.9: leaks).
4. **Async-first** — every operation has a completion mechanism; blocking
   convenience wrappers are built on top (MC-§6: busy-poll).
5. **Batched by construction** — the control-plane protocol is batch-first;
   single-object ops are batch-of-one (MC-§10: 2 RTT/object).
6. **Portability floor** — TCP loopback is a first-class deployment; RDMA /
  shared-memory / SPDK are additive transports, compile-time gated,
  benchmark-gated (environment doc: no RDMA on dev host).
7. **Falsifiable performance** — every module has a benchmark hook; claims
   cite harness + environment snapshot.

## 2. System overview

```
        ┌──────────────────────── Application ────────────────────────┐
        │  C++ SDK (omnikv::Store)         Python SDK (pybind11)      │
        │  sync + async + batch APIs       same surface, GIL-released │
        └───────┬──────────────────────────────┬──────────────────────┘
                │ control (bRPC+protobuf)      │ data (transfer engine)
                ▼                              ▼
     ┌─────────────────────┐        ┌────────────────────────────┐
     │   OmniKV Master     │        │  Transfer Engine (client)  │
     │  (bRPC server)      │        │  batch mgr, completions,   │
     │  - worker registry  │        │  conn pools, staging ring  │
     │  - metadata shards  │        └──────────┬─────────────────┘
     │  - allocator        │                   │ capability-checked
     │  - leases/eviction  │                   │ framed protocol
     └─────────┬───────────┘                   ▼
               │                ┌────────────────────────────┐
               │                │ Worker data-plane endpoint  │
               │ ◄─ heartbeat ─ │ (per-process TCP server,   │
               │                │  N reactor threads)        │
               │                │ resolves handles→VA        │
               └────────────────┴────────────────────────────┘
        Worker processes own memory segments (4 MiB-aligned, registered).
```

Components (repository modules):

| Module | Path | Responsibility |
|---|---|---|
| `omnikv-core` | `src/core` | Error/status types, configuration, logging, utilities |
| `omnikv-proto` | `src/proto` | Protobuf service + message definitions (single source of truth for the wire) |
| `omnikv-meta` | `src/meta` | Master: worker registry, metadata shards, allocator, leases, eviction, metrics |
| `omnikv-transfer` | `src/transfer` | Data plane: batch engine, completion, TCP transport (connection pool + reactors), staging ring; RDMA/SHM gated |
| `omnikv-store` | `src/store` | Client orchestration: batch put/get, replica failover, retry/deadline policy |
| `omnikv-worker` | `src/worker` | Store-node executable: owns segments, hosts data-plane endpoint, heartbeats |
| `omnikv-python` | `src/python` | pybind11 bindings mirroring the C++ SDK |

## 3. Control plane (bRPC)

### 3.1 Service model

A single protobuf service `omnikv.master.v1.MasterService` (see
`docs/protocol.md` for the full definition):

- **Session:** `RegisterWorker` (mount segments, receive worker
  identity+incarnation), `Heartbeat` (renews worker lease; piggybacks
  segment list), `UnregisterWorker`.
- **Object metadata (batch-first):** `BatchPutStart` / `BatchPutCommit` /
  `BatchPutAbort` / `BatchLookup` (replica lists) / `BatchRemove` /
  `BatchExists`. Each request carries N objects; responses carry
  per-object sub-status — partial success is explicit (F2, F10).
- **Admin:** `GetStats`, `Drain` (graceful shutdown support, F14).

### 3.2 Concurrency

bRPC server with bthreads (M:N over worker pthreads,
`--bthread_concurrency ≈ cores`). Handler bodies are short and
non-blocking: metadata operations take one shard lock; allocation runs
**outside** the shard lock (F9/N4, MC-§7 allocation-under-lock) — the
sequence is: validate under shard lock → allocate (per-segment allocator
lock) → commit under shard lock (optimistic re-check).

### 3.3 Worker lifecycle and fencing (F6)

- `RegisterWorker` assigns `{worker_id (slot), incarnation}`; incarnation
  monotonically increases per slot. A worker restart re-registers and gets
  a new incarnation; the master invalidates the previous segment set,
  atomically reclaiming segment records and objects on them.
- Workers heartbeat every `worker_lease_ttl / 3` (default 10 s / 30 s).
  Expired workers' segments are fenced: `BatchPutStart` placement skips
  them; lookups of objects on fenced segments return `FENCED` typed
  errors, not stale addresses (MC-§7.9).
- Every descriptor returned to clients embeds the segment incarnation.

### 3.4 Metadata storage

In-memory sharded hash: `kNumShards` (default 1024) shards, each
`absl::flat_hash_map` + `std::mutex`. Shard choice: `absl::Hash<Key>`.
Metadata HA (F18, near-term): periodic snapshot + write-ahead journal with
documented RPO; Raft deferred (requirements non-goal #2). All state
transitions are journaled in a format versioned with the protocol.

### 3.5 Leases and eviction (F6, F7)

- **Per-object read leases:** granted/renewed by `BatchLookup` /
  `BatchExists` hits; `renew-only` (`deadline = max(deadline, now+ttl)`);
  stored as a single timestamp per object (no per-object locks). Lease
  expiry is the recency clock.
- **Eviction:** a dedicated background thread reacts to capacity
  watermarks (high/low per segment, hysteresis), selects victims among
  lease-expired objects by approximate-LRU, and removes them
  asynchronously; **never on the put critical path**. Failed allocation
  triggers immediate eviction of one batch and returns a typed
  `RETRY_AFTER_EVICTION` status (documented, bounded retry, F22).
- Master-side slab accounting uses class-rounded sizes (N5/MC-§7.15).

### 3.6 Master allocation over worker segments

The master owns allocation *metadata* for each registered segment:
`{segment_id, incarnation, base, size, size_classes[]}`. The MVP allocator
is a segregated size-class free-list (classes: 64 B … 4 MiB, power-of-1.25
growth capped at 24 entries, exact `allocated_bytes` accounting per class).
Classes are returned by freeing on the master; the worker is notified via
the next heartbeat piggyback (best-effort; not required for correctness
since the master is authoritative for placement).

## 4. Data plane (transfer engine)

### 4.1 API (mirrors `docs/protocol.md` §4)

```cpp
// Batch lifecycle: submit N transfers, get one completion notification.
struct TransferRequest { Op op; Slice source; Handle target; };
BatchHandle BeginBatch(size_t max_tasks);            // slot + generation
Status   Submit(BatchHandle, absl::Span<const TransferRequest>);
Status   Poll(BatchHandle, TaskStatus* out);          // non-blocking
Fd       CompletionFd(BatchHandle);                   // eventfd (F3)
Status   Cancel(BatchHandle);                         // best-effort (F20)
Status   Close(BatchHandle);                          // idempotent
```

`BatchHandle` is `{slot, generation}` into a slot map — never a raw
pointer (MC-§7.5). `Handle` = capability
`{segment_id, incarnation, offset, length}`.

### 4.2 TCP transport (MVP)

- **Framed protocol, connection pooling, multiplexing:** each connection
  to a peer carries independent request streams (`stream_id`); a
  connection pool keyed by `(peer, segment)` with idle eviction;
  pre-connect on segment open (F9, MC-§7.2).
- **Reactor threads:** N (default `min(8, cores)`) epoll loops; listeners
  use `SO_REUSEPORT` so each reactor accepts its own connections; a
  connection is pinned to one reactor for its lifetime — no cross-reactor
  synchronization (MC-§7.3).
- **Zero-copy write path:** a transfer is converted to iovec chains over
  the user's source memory; chunking uses fixed-size operation objects
  from per-reactor freelists — no per-chunk heap allocation (N9,
  MC-§7 per-chunk handler allocs).
- **Server-side validation:** before any I/O, the endpoint resolves
  `{segment_id, incarnation}` in its local registration table, checks
  `offset+length ≤ size` and incarnation match; mismatch → typed
  `FENCED`/`OUT_OF_RANGE` error, no memory touched (MC-§7.1).
  Connections authenticate with a per-worker token issued at
  registration.
- **Completion:** each batch completion signals an eventfd; the client
  completion thread (or the app) drains it. A pure polling mode is
  available for latency-critical spin loops (opt-in, documented CPU cost).
- **Deadlines:** every request carries a deadline; reactors arm timers;
  timeouts produce `TIMEOUT` status and cancel the stream (F20,
  MC-§7.4 — Mooncake never produces TIMEOUT).

### 4.3 Shared-memory transport (near-term, F17)

Same-host peers: registered segments are mapped via
`memfd`/`shm_open` with offset addressing; "transfer" becomes a
capability-validated memcpy executed by the writer, plus an async
completion. Selection: automatic when master reports same-host segments.

### 4.4 RDMA transport (advanced, F23)

Same batch/completion API; MR registration cache; endpoint pool with
SIEVE eviction; per-NIC worker threads with adaptive polling. Compiled
only when `OMNIKV_WITH_RDMA=ON`; never required by tests on hosts without
devices (CI compiles, dedicated hardware benchmarks).

### 4.5 Storage tier (advanced, F24)

SPDK/NVMe backend implementing the same handle model with async I/O
submission queues; admission and migration policies per `docs/memory-management.md`.

## 5. Client SDK (store layer)

- `Store::PutBatch(span<PutRequest>)` → orchestrates: `BatchPutStart` (1
  RPC) → parallel transfers per replica (F15) → `BatchPutCommit` (1 RPC).
  Per-object and per-replica sub-status; retry policy with bounded budget
  and jitter (F22); deadline propagation end-to-end.
- `Store::GetBatch(span<GetRequest>)` → `BatchLookup` (1 RPC) → transfers
  with **replica failover** (ordered candidate list per object, MC-§7.12).
- Async variants submit and return completion handles; sync variants wrap
  them.
- **Staging ring** (Python convenience path): fixed-size window allocator
  with epoch recycling; never fails permanently under sustained load —
  oldest unreferenced buffers are reclaimed with the owning object's
  completion (F19, MC-§7.7 design).

## 6. Process and deployment topology

| Process | Contains | Default ports |
|---|---|---|
| `omnikv-master` | bRPC service, metrics endpoint | 51051 (bRPC), 51053 (http metrics) |
| `omnikv-worker` (or in-process SDK) | data-plane endpoint + segments | one explicit port per process (range reserved, no random scans — MC-§7.16) |
| application | SDK in-process (master client + transfer client) | ephemeral, explicit |

Workers may be standalone processes (serving dedicated memory) or embedded
in inference engines (vLLM connector model). One deployment = one master
(mvp); multi-master sharding is F26.

## 7. Technology decisions and rationale

| Decision | Choice | Rationale | Alternative rejected |
|---|---|---|---|
| Control-plane RPC | Apache bRPC + protobuf | task mandate; proven M:N threading, connection pooling, builtin bdistributed debug pages; efficient binary protocol | coro_rpc (Mooncake; unpinned upstream, reflection-only schema), gRPC (heavier stacks, codegen friction), raw HTTP/JSON (10× framing overhead, no types) |
| Serialization | protobuf | versioned, self-describing schemas, wide tooling | struct_pack (undocumented cross-version stability), JSON |
| Hash maps | `absl::flat_hash_map` | flat memory, no node allocs per key, stable ABI policy | `std::unordered_map` (node churn) |
| Error handling | `absl::Status`/`StatusOr` + domain error codes (F10) | zero-cost success path, rich failure payloads | exceptions (unpredictable on hot paths), int enums (detail loss — MC-§7.13) |
| Common infra | Abseil only; **no Folly, no Boost** (dependency-bloat policy) | one consistent base library; bRPC already constrains its own deps | Folly (overlap with absl; brpc incompatibilities) |
| Logging | `absl::Log` (Abseil) | already in the dependency closure; mature; avoids glog 0.6's C++20 `<chrono>` incompatibility with GCC ≥ 13 (verified during bring-up — see `cmake/deps/CMakeLists.txt`) | glog (system 0.6 unusable with C++20 on this toolchain), spdlog (new dep) |
| Build | CMake ≥3.24, presets, submodules pinned | reproducibility (N8) | FetchContent (network-dependent builds), bazel (team familiarity) |
| Testing | GoogleTest + GoogleMock | standard, brpc/absl compatible | Catch2 (fewer mock facilities) |

## 8. Dependencies (pinned, `third_party/`)

| Library | Version pin | Used for | License |
|---|---|---|---|
| Apache bRPC | release tag (e.g. 1.15) | control plane | Apache-2.0 |
| Protocol Buffers | 28.x | schemas, codegen | BSD-3 |
| Abseil | LTS pin | containers, time, status | Apache-2.0 |
| GoogleTest | 1.15.x | tests | BSD-3 |
| Google Benchmark | 1.9.x | µbenchmarks | Apache-2.0 |
| (optional) pybind11 | 2.13.x | Python bindings | BSD-style |

All optional accelerations (`rdma-core`, SPDK, CUDA) are system-provided,
compile-time gated, never vendored.

## 9. Metrics, tracing, and operability (F13)

- Master + worker expose Prometheus text `/metrics` (bRPC builtin http
  endpoints; counters/histograms for every RPC, allocation, lease,
  eviction, transfer batch).
- Structured VLOG-gated request logging off by default; per-request
  tracing via a `trace_id` header propagated through master → transfer
  (opt-in).
- Explicit degradation signals: staging utilization, fencing events,
  eviction pressure, retry exhaustion — the "silent degradation" class
  from the Mooncake deployment record must be observable (MC-§8).

## 10. Repository layout

```
OmniKV/
  CMakeLists.txt  cmake/          build system
  include/omnikv/                 public headers (core, transfer, store, meta)
  src/{core,proto,meta,transfer,store,worker,python}/
  third_party/{brpc,protobuf,abseil,googletest,benchmark,pybind11}
  tests/{unit,integration}/
  benchmarks/{env,store,transfer,mooncake-baseline}/
  scripts/                        dev/CI/deploy helpers
  docs/                           this documentation set
```

## 11. Phase mapping

| Phase | Modules built | Exit evidence |
|---|---|---|
| 1 (MVP) | core, proto, meta (single master), transfer (TCP), store, worker, python, unit+integration tests, baseline benchmarks | F1–F14, N1–N3, N5–N10 |
| 2 | replication/failover, locality, SHM transport, HA snapshot/journal, ring staging, deadlines, connector, backpressure | F15–F22, failure-model tests |
| 3 | RDMA, storage tier, GPU, sharded masters, prefix keys, checksums | hardware-gated benchmarks |
