# Mooncake Analysis — Reference Implementation Deep Dive

**Date:** 2026-12-03
**Analyzed version:** `kvcache-ai/Mooncake` @ `edff54c8` (`v0.2.0-189-gedff54c8-dirty`,
upstream v0.3.1 line), source tree at `/home/gc/Mooncake` on the development
host, with the owner's local modifications (backported v0.3.2 lease/eviction
tests, untracked research notes) treated as read-only context.
**Method:** static source analysis of every non-generated file under
`mooncake-store/`, `mooncake-transfer-engine/`, `mooncake-integration/`,
`mooncake-wheel/`, build scripts and CI, cross-checked against runtime
observation of the live deployment (`ldd`, listening ports, process tree) and
the owner's traced vLLM benchmark record (`mooncake-vllm-demo/summary.md`).
Claims are marked **[V]** (verified in source/runtime) or **[H]**
(hypothesis). Line numbers refer to the analyzed commit.

---

## 1. Executive summary

Mooncake v0.3.1 is a compact (~15 KLOC core), pragmatic system whose core
ideas are sound and worth preserving: a **transfer-engine data plane**
separate from the metadata-driven control plane, **worker-owned memory
segments** allocated by a central master, and a two-phase Put
(`PutStart`/`PutEnd`) that hides in-flight objects from readers.

Its verified weaknesses cluster in five areas, each with direct evidence:

1. **RPC efficiency & scalability** — coro_rpc over TCP with ~4 handler
   threads; every object costs 2 synchronous round trips (PutStart + PutEnd);
   no batch or async APIs exist; metadata is JSON over HTTP (libcurl) with a
   single thread-unsafe shared CURL handle; the TCP data plane opens a **new
   connection per transfer slice** with blocking DNS+connect on the caller
   thread and runs over **one reactor thread** total.
2. **Memory lifecycle** — the client staging buffer is never recycled
   (cumulative exhaustion observed live: 41,885/45,523 puts failing after
   ~1.2 GB of traffic); `BatchID` is a raw heap pointer; per-op allocations
   abound (asio handler per 64 KiB chunk, per-slice descriptor strings).
3. **Eviction & reclamation** — v0.3.1 has no production eviction (an
   experimental compile-time `USE_LRU_MASTER` LRU has a data race and a
   same-shard re-lock deadlock hazard); crashed clients leak segments
   forever (no heartbeat/lease on segments); master restart loses all
   metadata (no persistence).
4. **Failure semantics** — no data-plane timeouts or cancellation; Get never
   fails over to replica ≥ 2 despite paying replica_num× write cost; errors
   are flat int enums with swallowed `OBJECT_ALREADY_EXISTS`.
5. **Security** — the TCP data-plane server performs reads/writes at
   **peer-supplied raw virtual addresses with no validation or
   authentication** (arbitrary read/write primitive); the master has no
   authn; `RemoveAll` is exposed to any reachable host.

These are precisely the areas OmniKV targets, with bRPC replacing the
control-plane RPC, a pooled/multiplexed data plane, lease-fenced lifecycles,
and explicit correctness contracts.

---

## 2. System inventory **[V]**

| Component | Location | Role |
|---|---|---|
| `TransferEngine` | `mooncake-transfer-engine/include/transfer_engine.h:50` | Data-plane facade: init, segment/memory registration, batch submit/poll |
| `MultiTransport` | `src/multi_transport.cpp` | Batch lifecycle, per-request transport routing |
| `TcpTransport` / `RdmaTransport` | `src/transport/tcp_transport/…`, `…/rdma_transport/…` | Data-plane transports (asio / verbs) |
| `TransferMetadata` + plugins | `src/transfer_metadata.cpp`, `src/transfer_metadata_plugin.cpp` | Segment & RPC-endpoint registry: HTTP (curl+jsoncpp), etcd (Go c-shared or legacy C++), redis; raw-TCP JSON handshake daemon |
| `Client` | `mooncake-store/src/client.cpp` | Store client: Put/Get/Remove + segment mount |
| `MasterClient` | `src/master_client.cpp` | coro_rpc wrapper (synchronous `syncAwait`) |
| `mooncake_master` | `src/master.cpp` | coro_rpc server :50051 + coro_http metrics :9003 (4 handler threads default) |
| `MasterService` | `src/master_service.cpp` | 1024-shard metadata, allocation, GC thread |
| `BufferAllocator` (master) | `src/allocator.cpp:24` | Slab allocator whose "memory" is the **client's** address range; headers on master heap |
| `SimpleAllocator` (client) | `src/allocator.cpp:107` | Client staging buffer (cachelib slabs) |
| cachelib vendoring | `mooncake-store/include/cachelib_memory_allocator/` | Meta cachelib slab layer extract (4 MiB slabs, 1.25× classes, 64 B min) |
| Python SDK | `mooncake-integration/` + `mooncake-wheel/mooncake/` | pybind11 modules `store`, `engine`, `mooncake_vllm_adaptor`; 5 pure-Python modules |
| vLLM connector | in **vLLM** (not this repo) | `MooncakeStoreConnector` V0 → `mooncake.store` |

Build: CMake, C++20 (`common.cmake:2`), force-Release `-O3 -g` **without
`NDEBUG`** (asserts live in release, `common.cmake:12-18`); pybind11 v2.13.6
submodule; **yalantinglibs (coro_rpc/struct_pack/struct_json/coro_http) is
the RPC backbone**; `mooncake-store/proto/master.proto` is vestigial (never
compiled). No bRPC, gRPC, or protobuf anywhere in the built binaries
(verified via `ldd` on `mooncake_master`: only libcurl, libibverbs,
libjsoncpp, glog, gflags).

---

## 3. Architecture (verified)

```
                vLLM prefill (kv_producer)          vLLM decode (kv_consumer)
                        │ put(k,v)  get(k)                  │ get(k)
                        ▼                                   ▼
              mooncake.store (pybind)  ── MasterClient (coro_rpc, syncAwait)
                        │                                   │
     ┌──────────────────┼───────────────────────────────────┼─────────────┐
     │   TransferEngine │  (data plane: asio TCP / verbs)   │             │
     │   TransferMetadata: segment+rpc_meta registry        │             │
     │        http:// metadata server :8090 (python dict)   │             │
     └──────────────────┬───────────────────────────────────┬─────────────┘
                        │  TCP :rpc_port+1 (fresh conn per slice)
                        ▼
   peer worker segment (4 MiB-aligned, registered remote-accessible)
                        ▲
                        │ coro_rpc :50051 (PutStart/PutEnd/GetReplicaList/...)
              mooncake_master ── coro_http :9003 /metrics
              MasterService: 1024 shard mutex + unordered_map
              BufferAllocatorManager: segment → slab allocator over client VA
```

Key structural facts **[V]**:

- **Control plane** = coro_rpc (20-byte header + `struct_pack` binary) on
  :50051; 9 handlers; ≤4 handler threads (`master.cpp:15,26`).
- **Transfer-engine metadata** (segment/rpc-endpoint registry) is a separate
  store from object metadata: HTTP+JSON via one shared CURL handle
  (`transfer_metadata_plugin.cpp:139-273`), etcd (Go c-shared), or redis.
- **Data plane** is transport-independent of the RPC framework; TCP uses
  standalone asio (callback style, no coroutines despite the include).
- Segment descriptor contains **raw virtual addresses, lkey/rkey** — trust
  model: any client that can reach the data port can read/write any
  registered address (§7.5).

---

## 4. Critical path traces

### 4.1 Put (remote, 1 slice, 1 replica, TCP) **[V]**

1. Python `put` (GIL released) → `allocateSlices`: chunk value into ≤4 MiB
   slices, allocate from client `SimpleAllocator`, **memcpy #1**
   (Python → staging) `store_py.cpp:221-235`.
2. `Client::Put` → `MasterClient::PutStart` **RPC #1** (coro_rpc,
   `client.cpp:245`).
3. Master `PutStart` (`master_service.cpp:208-308`):
   - locks key's shard `std::mutex` **for the whole allocation**
     (`:250`) — 1 of 1024 shards;
   - for each replica × slice: shared-lock allocator map, then
     `RandomAllocationStrategy::Allocate` scans **all** segments
     (`allocation_strategy.h:49-61`), calls `BufferAllocator::allocate` →
     cachelib `AllocationClass::allocate` (per-class mutex) — slow path can
     take a new 4 MiB slab under the pool mutex;
   - inserts metadata in `PROCESSING` state, returns descriptors with
     **per-slice `std::string segment_name` copies**
     (`master_service.cpp:301-305`).
4. Client transfers: local memcpy fast path iff the master happened to pick
   the caller's own segment (`client.cpp:267-272`); else `TransferData`:
   `allocateBatchID` (`new BatchDesc`), `submitTransfer` →
   `TcpTransport::submitTransferTask` runs **on the caller thread**:
   segment-desc lookup (cached), rpc-meta lookup (cached), **blocking
   `getaddrinfo` + `connect` per slice** (`tcp_transport.cpp:404-407`), new
   `Session` (fresh TCP connection), header+body posted to the single IO
   thread.
5. IO thread (the **one** `TcpTransport::worker`, `tcp_transport.cpp:244`):
   streams body in 64 KiB chunks directly from user memory (zero-copy),
   one heap-allocated asio handler per chunk; peer's IO thread writes
   directly into the peer-supplied address.
6. Completion: **none signaled** — client busy-polls `getTransferStatus`
   (3 rounds, 10 ms apart, 60 s timeout, `client.cpp:447-490`);
   `BatchDesc` **leaks on timeout/failure paths** (`:457-459,487-489`).
7. **RPC #2** `PutEnd` → master flips replicas to COMPLETE. Failure →
   `PutRevoke` RPC erases metadata.

**Cost per Put:** 2 RPC RTTs + 1 memcpy + 1 network transfer + per-slice
connection setup (DNS+connect) + 1 thread handoff; master-side: shard mutex
held across allocation; client-side: BatchDesc + Slice + Session + handler
allocations.

### 4.2 Get **[V]**

1. `Client::Get` → **RPC** `GetReplicaList` (1 RTT) — returns descriptors
   only if all replicas COMPLETE.
2. Client picks **replica[0] only** (`client.cpp:194-228`), **no failover**
   to other replicas; local fast path or `TransferRead` (fresh connection
   per slice, same polling loop).
3. Python `get`: allocates destination slices, transfers, then either
   single-slice zero-copy-ish result or **extra memcpy** for multi-slice
   (`store_py.cpp:442-448`).
4. If `--enable_gc`: master `MarkForGC(key, 1000)` — **object is deleted
   ~1 s after first read** (`master_service.cpp:200-203`): reads have
   TTL semantics (a trap for cache-style re-reads).

### 4.3 Batch operations

**Do not exist.** No `BatchPut/BatchGet/PutBatchAsync` anywhere (grep).
The only batching is multiple `TransferRequest`s inside one transfer batch
(one `BatchID`, one submit, one poll) and `put_parts` (multi-part single
object). Every KV block costs the full Put/Get protocol.

### 4.4 Object deletion & eviction **[V]**

- `Remove`/`RemoveAll` erase metadata; the master returns slab slots;
  **workers are never notified** — bytes remain until overwritten.
- Eviction: experimental `USE_LRU_MASTER` (compile-flag, OFF by default):
  `PutEnd` evicts **one** key when global used-ratio ≥ 0.8
  (`master_service.cpp:323-330`) — while still holding the same key's shard
  accessor → **same-shard deadlock hazard**; the LRU structure itself is
  **not thread-safe** (`eviction_strategy.h:39-40`), touched under different
  shard mutexes → data race.
- v0.3.2 (upstream) replaces this with per-object leases + reactive
  `BatchEvict` — the owner of this machine is mid-implementation of that
  backport (see `TODO.md`).

### 4.5 Failure recovery **[V]**

- Client crash: Python installs signal/atexit handlers to unmount segments
  (`store_py.h:20-51`); **SIGKILL or partition leaves the segment and all
  its objects registered forever** — subsequent puts can be placed on the
  dead endpoint (`rc=-800 TRANSFER_FAIL`, observed live).
- Master restart: **all object metadata lost** (no persistence); data
  remains in worker segments but is unreachable by key.
- No replication failover on read; replica writes are sequential
  client-driven fan-out (`client.cpp:258-286`).

---

## 5. Memory management **[V]**

- Worker segments: 4 MiB-aligned `aligned_alloc`, mounted to master and
  registered remote-accessible with the transfer engine (`client.cpp:322`).
- Master allocates within segments via vendored cachelib slab machinery:
  4 MiB slabs, 64 B min, ~1.25 ratio classes up to 4 MiB-16
  (`types.h:315-317`); **slab headers live on the master heap**
  (`allocator.cpp:34-48`) — the master's `BufferAllocator` is metadata over
  another process's memory.
- Client staging buffer (`local_buffer_size`): `SimpleAllocator` over a
  local-only region. **Slices are returned to the allocator only when the
  RAII `SliceGuard` runs** — in the V0 vLLM path the exhaustion observed
  live shows returns do not keep pace / occur at all under sustained load
  (41,885 failed puts after ~1.2 GB cumulative; the owner raised the buffer
  256 MiB→1 GiB to postpone it) — a fixed staging buffer without recycling
  semantics saturates under sustained traffic.
- Transfer engine: `BatchID` = **raw heap pointer** cast to uint64
  (`multi_transport.cpp:38`); no registry, no validation, no generation.
  Slices come from a thread-local free list (the only recycling structure
  in the codebase).

## 6. Concurrency model **[V]**

| Thread | Count | Role |
|---|---|---|
| coro_rpc handler threads | ≤4 (`master.cpp:15`) | all master RPCs |
| coro_http I/O threads | 4 (`rpc_service.h:67`) | metrics :9003 |
| master GC thread | 0-1 (only if `--enable_gc`) | delayed removals |
| master metrics reporter | 1 | 10 s summaries |
| transfer-engine TCP IO | **1** (`tcp_transport.cpp:244`) | accept + all sessions, both directions |
| RDMA workers (N/A here) | 2-8 per NIC + monitor | post/poll |
| app threads | N | submission does blocking DNS+connect |

Contention ranking **[V]**: (1) shard mutex held across allocation in
`PutStart`; (2) 4 RPC threads; (3) single TCP IO thread; (4) cachelib pool
slow-path mutex; (5) `RemoveAll`/`UnmountSegment` scan-and-lock all 1024
shards.

Completion signaling: **busy-poll only**; counters are `volatile` +
`__sync_fetch_and_add` (x86-TSO-safe **[H]**).

## 7. Verified defects (numbered evidence register)

1. **TCP data-plane arbitrary read/write** — server acts on peer-supplied
   absolute addresses, no validation/authn (`tcp_transport.cpp:109,166`);
   24-byte non-packed header leaks 7 uninitialized bytes
   (`tcp_transport.cpp:35-39`).
2. **Connection-per-slice** with blocking DNS+connect on the caller thread
   (`tcp_transport.cpp:383-426`); N-slice batch = N sequential connects.
3. **Single data-plane IO thread** (`tcp_transport.cpp:244,370-381`).
4. **No data-plane timeouts/cancellation** — `TIMEOUT`/`CANCELED` enum
   values never produced; stuck peer wedges batches (`freeBatchID` →
   `BatchBusy` forever).
5. **BatchID = raw pointer** (`multi_transport.cpp:38`) — misuse →
   UAF/double-free; partial-submit-failure leaves phantom COMPLETED tasks
   (`multi_transport.cpp:76` before `84`).
6. **Thread-unsafe shared CURL handle** in the HTTP metadata plugin
   (`transfer_metadata_plugin.cpp:139-273`) — concurrent first-touch
   metadata lookups race.
7. **Client staging buffer exhaustion** (cumulative; observed live, §4.4 of
   the deployment record).
8. **No eviction in production config**; experimental LRU is racy +
   deadlock-prone (§4.4).
9. **Crashed-client segment leak** (no heartbeat/lease on segments);
   observed live as `rc=-800` after `pkill`.
10. **Master is a single in-memory point of failure** — no persistence, no
    HA; restart orphans all objects.
11. **Read-as-TTL semantics** when GC enabled (`master_service.cpp:200-203`).
12. **Get has no replica failover**; replication cost paid anyway when
    configured.
13. **Error swallowing** — `OBJECT_ALREADY_EXISTS` treated as OK
    (`client.cpp:249-252`); pybind erases error detail; vLLM wrapper
    ignores put rc entirely (silent KV loss, observed live).
14. **`BatchDesc` leak** on transfer timeout/failure paths
    (`client.cpp:457-459,487-489`).
15. **Metrics accounting** uses requested (not class-rounded) sizes
    (`allocator.cpp:83`) → used-ratio understates fragmentation; GC-thread
    removals leak `key_count` metric; `RemoveAll` double-decrement bug
    (`master_service.cpp:390-393`).
16. **Port scheme hazards** — random RPC port ∈ [15000,17000], data port =
    rpc_port+1: cross-process collisions (`tcp_transport.cpp:240`,
    `transfer_metadata_plugin.cpp:881`).
17. Build hygiene: dead `proto/master.proto`, dead
    `mooncake-store/src/vllm/`, stale include paths, `file(GLOB)` sources,
    force-Release ignoring user CMAKE_BUILD_TYPE, asserts live in release,
    unpinned yalantinglibs master clone, world-writable installed files.

## 8. Empirical evidence from the live deployment

From the owner's traced 30-minute stability run (8 concurrent agents,
Qwen2.5-0.5B, TCP loopback; `mooncake-vllm-demo/summary.md`):

- End-user quality held (22,760/22,760 requests, TTFT p50 54.5 ms) **while
  the KV-transfer path collapsed to zero contribution** — the silent
  degradation pattern: 3,638 puts OK vs 41,885 failed (staging-buffer
  exhaustion), get hit rate 0.3%, master filled to 1.24/2.15 GiB with no
  eviction.
- Per-op costs (traced at the pybind boundary): `put` p50 0.6–2.2 ms (24 MiB
  → ~21 ms ≈ 2× memcpy at ~20 GB/s + transfer); `get` HIT first ~14 ms,
  then 0.2–0.4 ms; `setup` 15–30 ms.
- Multi-turn key divergence (producer/consumer hash different token ranges
  under prefix caching) → decode Mooncake hit rate 15–38% for multi-turn.
- Cross-process KV reuse works for fresh consumers with full-prompt hashing
  (verified experiment).

## 9. What OmniKV should preserve

1. Transfer engine as a separate data plane, decoupled from the control-plane
   RPC framework.
2. Two-phase Put with invisible in-flight objects (PROCESSING → COMPLETE).
3. Worker-owned segments + master-side allocation over client VA (the
   "allocation metadata lives centrally, bytes live on workers" split).
4. Metadata-driven discovery with descriptor caching (metacache read-lock
   hit is O(1) with no network round trip).
5. Topology-aware NIC selection and NUMA-aware buffer splitting concepts
   (for the RDMA path, where hardware exists).
6. The pragmatic slab allocator over registered segments (4 MiB slabs) —
   with accounting fixed.
7. Zero-copy streaming into registered memory on both ends of the data plane.

## 10. What OmniKV must fix (maps to requirements)

| Mooncake defect (§7) | OmniKV response |
|---|---|
| 2 RTT/object, no batch/async APIs | bRPC batched control plane: `BatchPut/BatchGet`, pipelining, async completions |
| coro_rpc + curl/JSON metadata inefficiency | bRPC + protobuf for control plane; binary metadata protocol with TTL/watch |
| Connection-per-slice, blocking connect | Pooled, multiplexed data-plane connections; async connect; pre-connect on segment open |
| Single IO thread | Sharded reactors (SO_REUSEPORT / per-core event loops) |
| Busy-poll completion | Eventfd/futex completion notification + polling mode as an option |
| Raw-pointer BatchID | Slot-map handle with generation counter |
| Staging-buffer exhaustion | Ring/evicting staging allocator with explicit lifetime contracts |
| No eviction | Lease-based recency + async watermark eviction (v0.3.2 direction, designed-in) |
| Crashed-client segment leak | Segment leases/heartbeats with incarnation fencing (owner/slot/generation handles, not raw VA) |
| Single master, no persistence | Documented HA plan: metadata snapshot/journal + Raft option deferred with explicit justification |
| Arbitrary-address data plane | Capability-checked addressing (owner-validated ranges + auth token) |
| Read-as-TTL, error swallowing | Explicit correctness contract: leases protect readers; typed, surfaced errors |

## 11. Version caveats

- All §7 findings are pinned to **v0.3.1** (`edff54c8`). Upstream 2026
  evolved: per-key locks, read leases, OffsetAllocator, SSD tiers, HA
  experiments, Store-RS. OmniKV comparisons must state the baseline
  revision explicitly; the development host runs v0.3.1, which is the
  benchmarkable baseline here.
- The owner's `TODO.md` is a v0.3.2 lease/eviction backport in progress
  (red tests copied in) — treat as user work-in-progress; do not modify.
- The live deployment runs unoptimized-flags-equivalent builds
  (`CMAKE_BUILD_TYPE` forced Release `-O3 -g` with live asserts) — record
  this when benchmarking against it.

## 12. Source references (primary)

- `mooncake-store/src/master_service.cpp`, `include/master_service.h` —
  metadata, allocation, GC, LRU ifdef
- `mooncake-store/src/client.cpp`, `include/client.h` — Put/Get paths
- `mooncake-store/include/rpc_service.h`, `src/master.cpp`,
  `src/master_client.cpp` — coro_rpc service/client
- `mooncake-store/src/allocator.cpp`, `include/allocator.h`,
  `include/allocation_strategy.h`, `include/types.h` — allocation & types
- `mooncake-store/include/eviction_strategy.h` — experimental LRU
- `mooncake-transfer-engine/src/transfer_engine.cpp`,
  `include/transfer_engine.h` — engine facade
- `mooncake-transfer-engine/src/multi_transport.cpp` — batch lifecycle
- `mooncake-transfer-engine/src/transport/tcp_transport/tcp_transport.cpp`
  — TCP data plane
- `mooncake-transfer-engine/src/transfer_metadata.cpp`,
  `src/transfer_metadata_plugin.cpp` — metadata registry & plugins
- `mooncake-integration/store/store_py.cpp` — pybind store SDK
- `mooncake-integration/vllm/vllm_adaptor.cpp` — V0 adaptor
- `mooncake-common/common.cmake`, `dependencies.sh`, root `CMakeLists.txt` —
  build
- Deployment evidence: `mooncake-vllm-demo/summary.md` (owner's record)
