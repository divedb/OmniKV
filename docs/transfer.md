# OmniKV Transfer Engine: Architecture Research and Redesign

**Status:** design proposal. Nothing described in §3–§10 is implemented.
**Date:** 2026-12-03; citations re-verified 2026-12-04
**Scope:** the data-plane transfer layer (`src/transfer/`, `include/omnikv/transfer/`)
and its direct callers (`src/store/store.cc`, `src/worker/worker_main.cc`).
**Change control:** this document is the only artifact of the study. No source, test,
build, or dependency file was modified.

---

## How to read this document

Every factual claim carries one of these labels. Labels apply to the sentence or table
row they are attached to.

| Label | Meaning |
|---|---|
| **[V]** | Verified in source code by reading it. OmniKV claims were read by the author, in full. External claims come from read-only source studies of pinned upstream commits. Every external citation in the body that carries a ✓ was then re-read by the author at the cited lines and matched; that is every `file:line` citation in §2 (Appendix A). A statement about external code without a line citation comes from a study and was not individually re-read. |
| **[P]** | Reported by a paper. Quoted as the paper states it and checked against the paper text (§2.1); not reproduced. |
| **[M]** | Measured by the project and recorded in the repository (`docs/research/environment.md` §10, `docs/requirements.md` §8). Not re-measured for this document. |
| **[A]** | Assumption that must be validated before it is relied on. |
| **[I]** | Inference or design judgment of this document. |

**No number in this document was measured for this document.** The targets in §9 are
goals, not results.

Revisions studied (all read-only):

| Short name | Project | Revision |
|---|---|---|
| OmniKV | this repository | working tree, `main` at `47cc967` |
| MC-031 | Mooncake (the baseline of `docs/research/mooncake-analysis.md`) | `edff54c8` (v0.3.1) |
| MC-UP | Mooncake upstream, including TENT | `d392d19` (2026-12-03) |
| UCX | openucx/ucx | `a00c9bc` |
| OFI | ofiwg/libfabric | `9765f46` (API 2.8) |
| NIXL | ai-dynamo/nixl | `e310f20` |
| eRPC | erpc-io/eRPC | `de83dab` |
| mTCP | mtcp-stack/mtcp | `0463aad` |
| SPDK | spdk/spdk | `5e718ba` |
| DPDK | dpdk/dpdk | `ddb3b0c` (27.03-rc0) |
| TENT | arXiv 2604.00368v2, *TENT: A Declarative Slice Spraying Engine for Performant and Resilient Data Movement in Disaggregated LLM Serving* | paper read in full; code is the `mooncake-transfer-engine/tent/` subtree of MC-UP |
| Homa | ACM DOI 10.1145/3230543.3230564 (extended arXiv v2, 1803.09615), *Homa: A Receiver-Driven Low-Latency Transport Protocol Using Network Priorities* | paper |
| HPCC | ACM DOI 10.1145/3341302.3342085, SIGCOMM '19, *HPCC: High Precision Congestion Control* | paper (see note) |
| Shenango | NSDI '19, *Shenango: Achieving High CPU Efficiency for Latency-sensitive Datacenter Workloads* | paper |
| Caladan | OSDI '20, *Caladan: Mitigating Interference at Microsecond Timescales* | paper |

Paths in citations are relative to the repository root; `TE/` abbreviates
`mooncake-transfer-engine/`.

> **Note on the HPCC reference.** The link given for HPCC
> (`usenix.org/conference/nsdi20/presentation/li-yuliang`) returns 404 and has no PDF
> at the usual USENIX path. HPCC was published at SIGCOMM 2019. This document uses the
> author-hosted copy of that paper (`rmiao.github.io/assets/pdf/hpcc-li.pdf`), which the
> author read in full.

## Executive summary

**What exists (§1).** The transfer engine is a TCP-only, blocking component of about
2,400 lines. Its happy path is sound and capability-checked. Reading the code found 21
problems: 7 in correctness and safety (P1–P7), 6 in semantics (P8–P13), 6 in data-path
performance (P14–P19), and 2 in operability (P20–P21), plus one defect in the adjacent
`Store` code (S1). None was confirmed by running anything. The most serious, in order:

- a data race on the client connection map (P1);
- connection lifetimes not tied to their users, with use-after-free windows on the timeout
  path (P2);
- a batch timeout that closes connections shared with other batches and kills their
  streams (P3);
- a wait that cannot end once a stream is opened on a finalized connection (P4);
- a write result that cannot distinguish "applied, not acknowledged" from "nothing
  written" (P5).

Separately from defects, the engine has no notion of locality. A transfer between two
segments of the same process costs a loopback round trip, and that is the only form the
repository's benchmarks have measured (P11).

**What the research found (§2).**

- **TENT's code is not its paper.** Late binding by capability, unified segments, slicing
  with absolute offsets, multi-work-request posting, and a rail circuit breaker are real.
  Smart scheduling is off by default, the cost model has no latency term, the paper's
  degraded state is absent, transports are compile-time, and failover re-executes a whole
  request, on `FAILED` only, and refuses to replay an uncertain TCP write.
- **Upstream Mooncake** has added what v0.3.1 and OmniKV both lack: persistent lanes,
  bounded queues, acknowledged framing, stream deadlines, rail pause, and two-phase
  endpoint teardown.
- **UCX and libfabric** bind a transport when an endpoint is created and score candidates
  analytically, registration cost included. Both leave timeouts, retries, and failover to
  the application. **NIXL** binds a request to one backend and leaves selection to the
  caller.
- **eRPC, SPDK, and DPDK** supply the data-path techniques: per-thread ownership of
  queues and channels, MPSC rings woken by eventfd, rings of reusable control frames,
  retry queues for out-of-memory completions.
- **Homa, HPCC, Shenango, and Caladan** each contribute one idea, used in a small form or
  left out with a reason (§2.8).

**Recommendation (§4–§8): a topology-aware engine, reduced.** Of the three options in §8,
Option 3 fits. Option 1 has no place for a local path. Option 2 rebuilds a fraction of
UCX for capabilities OmniKV does not need.

- *Backends execute slices; the core owns operations.* A backend implements about ten
  methods that move bytes over one lane and report what happened. The core classifies,
  chooses, splits, tracks, retries, switches backends, and defines completion (§4).
- *Path selection is three steps and needs no telemetry:* classify the target as local,
  same host, or remote; drop backends that lack the capability; order by a fixed table and
  spread over lanes by a closed-form estimate that includes setup cost (§5).
- *One asynchronous API*, `Submit`, `Poll`, `Wait`, `CompletionFd`, `Cancel`, `Release`,
  with the blocking `ExecuteBatch` kept as a wrapper (§4.3, §6).
- *One failure model for every backend:* a typed status with an `uncertain` flag, a
  deadline per operation, and fallback at slice granularity, which is safe because
  objects are immutable and a write never outlives the object's lease (§7).
- *RDMA as granted one-sided operations:* the owner validates the handle and grants
  address and key; a delivery barrier turns local completions into "applied" (§4.7,
  §7.9).
- *Testable without hardware:* a fake RDMA backend and a fault-injecting decorator
  (§4.8.1).

**Where the gains are expected [I].** Two places, both to be confirmed by §9 before they
are claimed: same-process and same-host transfers, where a 91 µs round trip should be a
28 ns copy [M], and the TCP data path, which today makes three copies per received byte
and one `epoll_ctl` per frame.

**Roadmap (§10).** Phase 0 builds the harness and records a baseline. Phase A rebuilds
the core on TCP and removes P1–P4. Phase B adds the local and shared-memory paths.
Phase C adds RDMA, developed against the fake backend. Phase D is a set of extensions,
each started only if its benchmark justifies it. Every phase ends with a working system
and is gated by the benchmarks of §9.

**What this document does not claim.**

- No number was measured for it. The data plane has never been measured on its own, so
  B0 comes before everything else.
- The RDMA design is unvalidated. The development host has no RDMA device. Its
  assumptions are listed in Appendix B and must be confirmed on hardware before Phase C
  exits.
- P1–P21 are findings from reading code. The Phase 0 harness is what turns them into
  reproduced failures.
- Every external `file:line` citation in §2 was re-read by the author at the cited
  lines (Appendix A). Qualitative statements about external code that give no line
  citation come from the source studies and were not.

**What can start without the redesign:** the Phase 0 harness; a minimal fix for P1–P4,
which does not depend on the new architecture; and S1, a `Store` change.

---

## 1. Existing architecture and identified problems

### 1.1 What exists

The transfer layer is about 2,400 lines (1,619 in `.cc` files, 799 in headers).

| File | Lines | Responsibility |
|---|---|---|
| `include/omnikv/transfer/transfer_engine.h` | 124 | Public client API: `TransferEngine`, `Request`, `Result`, `Options` |
| `src/transfer/transfer_engine.cc` | 419 | `TransferEngine::Impl`: batch execution, connection pools, timeouts |
| `include/omnikv/transfer/data_plane.h` | 102 | Worker-side `DataPlaneServer` API |
| `src/transfer/data_plane.cc` | 314 | Request handling (WRITE/READ), validation, `memcpy` |
| `src/transfer/net.h` | 288 | Internal `Connection` and `Reactor` |
| `src/transfer/net.cc` | 583 | Epoll loop, framing, stream multiplexing, handshake |
| `include/omnikv/transfer/wire.h` | 186 | Wire types |
| `src/transfer/wire.cc` | 221 | Encode/decode |
| `include/omnikv/transfer/segment_table.h` | 99 | `SegmentTable` capability registry |
| `src/transfer/segment_table.cc` | 82 | Validation |

Call sites [V]:

- `src/store/store.cc:133-147` (put path) and `:282-287` (get path) are the only
  production callers of `TransferEngine::ExecuteBatch`.
- `src/worker/worker_main.cc:93-98` starts `DataPlaneServer`; `:137-138` registers the
  segment; `:155` unregisters it when a heartbeat fails.
- `src/python/omnikv_python.cc` reaches the engine only through `Store`.

The engine has exactly one transport (kernel TCP over non-blocking sockets and epoll),
one execution model (one caller thread blocked per batch), and no notion of a local or
shared-memory path. **There is no transport abstraction to extend.** `Connection` is
bound to the TCP wire format (`net.h:19-24`) and the server handlers call `memcpy`
directly (`data_plane.cc:215`). `src/CMakeLists.txt` has no option for RDMA, shared
memory, or a storage tier, although `docs/architecture.md` §4.3–4.5 refers to
`OMNIKV_WITH_RDMA` [V].

### 1.2 Core interfaces and data structures

Public request API [V] (`include/omnikv/transfer/transfer_engine.h:57-111`):

```cpp
struct Options  { int reactor_count = 4; int connections_per_endpoint = 4;
                  uint32_t default_deadline_ms = 5000; };
struct Request  { bool is_write; wire::Handle handle; void* buffer; size_t length;
                  std::string endpoint; std::string auth_token; };   // two string copies
struct Result   { wire::Status status = wire::Status::kFailed; uint64_t bytes = 0; };
absl::Status ExecuteBatch(absl::Span<const Request>, absl::Span<Result>,
                          uint32_t deadline_ms = 0);                  // blocks
```

Wire types [V] (`include/omnikv/transfer/wire.h:56-99`):

```cpp
struct Handle      { uint32_t segment_id; uint64_t incarnation;
                     uint64_t offset;    uint64_t length; };          // 28 bytes
struct FrameHeader { uint16_t magic; uint8_t version; FrameType type;
                     uint32_t stream_id, flags, deadline_ms, length; }; // 20 bytes
enum class Status  { kCompleted, kFailed, kTimeout, kCanceled, kFenced,
                     kOutOfRange, kAuthFailed, kMalformed, kOverloaded, kPeerUnreachable };
```

Internal connection layer [V] (`src/transfer/net.h:61-284`):

```cpp
class Connection {                       // one non-blocking TCP socket
  uint32_t OpenStream(StreamHooks{on_frame, on_terminal});   // :98-104
  void Enqueue(std::vector<char> header, const char* payload, size_t len); // :111-122
  void Close(wire::Status reason);       // :124-134
  void OnReadable();  void OnWritable(); // reactor thread only
  void FinalizeOnReactor();              // fires remaining terminals, then dispose_()
};
class Reactor    { absl::Status Start(int listener_fd, AcceptHandler); void Stop(); };
```

Capability registry [V] (`include/omnikv/transfer/segment_table.h:41-95`):
`Register`, `Unregister`, and `ValidateAndResolve(handle, &base, &length)`, which
checks that the segment exists, that the incarnation matches, and that
`offset + length <= size` before returning a local address.

### 1.3 Data flow as implemented

Write (put) path [V]:

```
Store::PutBatch                TransferEngine::Impl            client reactor         server reactor            DataPlaneServer
  | BatchPutStart RPC               |                              |                      |                          |
  | one Request per replica x slice |                              |                      |                          |
  | ExecuteBatch ------------------>| AcquireConnection  :166      |                      |                          |
  |   (thread blocks)               |   [pools_mu_] may Connect    |                      |                          |
  |                                 | OpenStream         :180      |                      |                          |
  |                                 | SubmitWrite        :211      |                      |                          |
  |                                 |   per <=1 MiB chunk:         |                      |                          |
  |                                 |   Enqueue (epoll_ctl) :344   |                      |                          |
  | poll(eventfd) :218-229          |                              | EPOLLOUT             |                          |
  |                                 |                              | FlushLocked :338      |                          |
  |                                 |                              | writev :371 -------->| read 64 KiB :231          |
  |                                 |                              |                      | recv_buf_.insert :233     |
  |                                 |                              |                      | HandleWrite :193          |
  |                                 |                              |                      |  ValidateAndResolve :205  |
  |                                 |                              |                      |  memcpy :215              |
  |                                 |                              |                      |  ACK if LAST :216         |
  |                                 |                              | read ACK             | writev                   |
  |                                 |                              | on_terminal :197      |                          |
  | results :243-248                |                              |                      |                          |
  | BatchPutCommit RPC              |                              |                      |                          |
```

Read (get) path [V]: the client sends one `READ_REQ` per slice (`transfer_engine.cc:361-366`);
the server validates, then queues every `READ_DATA` chunk header plus a zero-copy pointer
into segment memory and an EOF frame (`data_plane.cc:223-260`); each `READ_DATA` frame is
copied by the client's `on_frame` hook into the caller's buffer at a running offset
(`transfer_engine.cc:181-195`).

Three properties of these flows matter for the rest of this document [V]:

1. A stream is strictly ordered. `READ_DATA` frames carry no offset
   (`wire.cc:211-219`); the client appends sequentially.
2. A write is confirmed only by the `WRITE_ACK` on the last chunk
   (`data_plane.cc:216-219`). An acknowledgment therefore means "applied to segment memory".
3. Every chunk is self-contained: it repeats the handle and is validated independently
   (`data_plane.cc:193-220`). Replaying a chunk writes identical bytes.

### 1.4 Memory management and lifetimes [V]

| Object | Owner | Lifetime | Reclamation |
|---|---|---|---|
| Caller buffer | caller | pinned across `ExecuteBatch` | caller, after return |
| `BatchState` | `shared_ptr` held by the batch and by every stream hook | batch | last hook completion |
| `Connection` | `Impl::all_connections_` (client) or `Impl::connections_` (server) | until finalized on a reactor | erased from the map inside the dispose callback, which destroys it |
| Send item payload | caller (client) or segment (server) | until written | popped from `send_queue_` |
| `recv_buf_` | connection | connection | heap vector, grows and is compacted |

The engine's lifetime contract is "the engine returns only after every request reached a
terminal state, so reactors hold no references afterwards" (`transfer_engine.h:38-42`).
It holds for caller buffers on the success path. It does not hold for `Connection`
objects (P1, P2) or for segment memory referenced by queued server sends (P6).

### 1.5 Concurrency and asynchronous execution [V]

- Client: `reactor_count` reactor threads (default 4), created in the `Impl` constructor
  (`transfer_engine.cc:123-131`). Server: one reactor per `SO_REUSEPORT` listener
  (`data_plane.cc:49-88`).
- A connection is pinned to one reactor; all socket I/O for it runs there
  (`net.h:26-35`). Submitters touch a connection only through `mu_`.
- Client-side global state: `pools_mu_` guarding `pools_` (`transfer_engine.cc:372-373`).
  `all_connections_` (`:374`) has no lock of its own.
- Each reactor calls `epoll_wait` with a 10 ms timeout (`net.cc:45`), so all reactors
  wake 100 times per second even when idle.
- Completion: the last terminal hook writes the batch eventfd (`transfer_engine.cc:105-110`);
  the submitting thread `poll()`s it (`:218-229`). After a timeout it sleeps in 1 ms steps
  until the remaining counter reaches zero (`:238-240`).
- The only asynchronous surface offered to callers is thread-level: the Python SDK runs
  the blocking call on an 8-thread executor (`python/omnikv/__init__.py:71-79`).
  Concurrency of in-flight batches is therefore bounded by blocked threads.

### 1.6 Design documents versus implementation

Several documents under `docs/` describe behavior that the code does not have. This
matters because the redesign should not be evaluated against a paper architecture.

| Documented | Where | Implemented? [V] |
|---|---|---|
| Async batches: `BeginBatch`/`Submit`/`Poll`/`CompletionFd`/`Cancel`/`Close`, `BatchHandle{slot, generation}` | `architecture.md` §4.1 | No. Only blocking `ExecuteBatch`; the eventfd is internal; no cancel; the batch is a `shared_ptr`. |
| Server produces real `TIMEOUT`; reactors keep a timer wheel | `protocol.md` §4.3, `concurrency.md` §4 | No. The frame deadline is ignored; there are no timers in `src/transfer`. |
| `CANCEL` aborts in-flight streams | `protocol.md` §4.2, F20 | No. `EncodeCancel` exists (`wire.cc:191`) and is never called; the server ignores the frame (`data_plane.cc:183-186`). |
| In-flight window of 16 MiB; exceeding it blocks submit | `protocol.md` §4.5 | No. A 256 MiB backlog bound is enforced by closing the connection (`net.cc:41`, `:116-118`). |
| Typed `OVERLOADED` with `retry_after_ms`; bounded per-reactor queues | `protocol.md` §4.5, F14 | Partially. `OVERLOADED` appears only as a connection-close reason; the server's reply queue is unbounded. |
| Owner cross-checks handles against its allocation mirror | `protocol.md` §4.4 rule 4, G9 | No. `SegmentTable` checks segment, incarnation, and bounds only (`segment_table.cc:44-62`). |
| Zero heap allocations on the steady-state data path | `memory-management.md` §5, N9 | No (P17). |
| Lock-free MPSC queues from submitters to reactors | `concurrency.md` §2 | No. Mutex plus `epoll_ctl` wake. |
| Round-robin over ready streams, one frame quantum per turn | `concurrency.md` §7 | No explicit budget (P16). |
| Pure polling mode | `architecture.md` §4.2 | No. |
| Pool keyed by `(peer, segment)` with idle eviction and pre-connect | `architecture.md` §4.2 | No. Keyed by endpoint string; no eviction; no pre-connect. |
| Shared-memory, RDMA, and storage-tier transports | `architecture.md` §4.3–4.5 | No code and no build option. |
| Transfer metrics on `/metrics` | `architecture.md` §9, F13 | No. Only `ConnectionCount()`. |
| Fault-injection tests per failure mode | `failure-model.md`, N10 | None at the transfer level. |

### 1.7 Problems

Line references are to the files in §1.1. "By code reading" means the conclusion follows
from reading the code; nothing was executed to confirm it.

#### Correctness and safety

**P1. Data race on the client connection map.** `Connect` inserts into
`all_connections_` on the submitting thread while holding `pools_mu_`
(`transfer_engine.cc:307`); the dispose callback erases from the same
`std::unordered_map` on a reactor thread without that lock (`:309`). Concurrent insert
and erase on a `std::unordered_map` is undefined behavior. The header promises that
`ExecuteBatch` may be called concurrently (`transfer_engine.h:50-51`). By code reading.

**P2. `Connection` lifetime is not tied to its users.** Batches and the pool hold raw
`Connection*`. Three hazards, by code reading:
- (a) Timeout path. `involved` collects every connection used by the batch at submission
  (`:157-174`) and is never pruned. At the deadline the loop calls `Close` on each
  (`:235-237`). A connection that failed earlier has already been destroyed by its
  dispose callback (`:308-309`), so this dereferences freed memory.
- (b) Check-then-use. `AcquireConnection` returns a pooled pointer after `IsClosed()`
  returns false (`:272-274`); the reactor may finalize and destroy it before the caller
  reaches `OpenStream` (`:180`) or `Enqueue` (`:344`).
- (c) The client dispose lambda erases the owning `unique_ptr`, which destroys the
  `Connection` whose member lambda is still running, and then goes on to lock `pools_mu_`
  through its captured `this` (`:308-320`).

**P3. A batch timeout kills unrelated streams.** On deadline, every connection in
`involved` is closed with `kTimeout` (`:231-237`). Connections are shared across batches
(`transfer_engine.h:51-52`), so streams of other batches multiplexed on the same
connection terminate with `kTimeout` although their own deadlines have not expired.
Connections that already finished all of this batch's work are closed too.

**P4. The deadline is not an upper bound.** `OpenStream` inserts into `streams_`
(`net.cc:98-104`). If the connection was already finalized, its `streams_` map was
swapped away (`net.cc:418-422`) and nothing will ever fire the terminal hook. The
`remaining` counter then never reaches zero, and the post-timeout loop (`:238-240`)
sleeps forever. This requires the P2(b) window; combined with P2(b) the more likely
outcome is (a), but the hang is the failure mode if the object is still alive.

**P5. Write outcomes are ambiguous.** `Result.bytes` is only advanced by the read hook
(`:185-190`). A write whose connection dies after the server applied every chunk but
before `WRITE_ACK` arrives reports `kFailed` or `kPeerUnreachable` with `bytes == 0`
(`:197-207`), indistinguishable from "nothing was written". The caller cannot decide
whether a retry or a fallback is safe.

**P6. Zero-copy server sends pin nothing.** `HandleRead` queues pointers into segment
memory (`data_plane.cc:237-258`) with the comment that the table pins the memory. It does
not: `SegmentTable` is a plain registry. A slow or stalled client keeps the references
for as long as the connection lives, and the bytes are re-read from the segment when
written. If the master recycles the slot in the meantime, the client can receive a
mixture of old and new contents. Protocol §4.4 rule 4 would reject the stale handle; it
is not implemented.

**P7. No liveness detection on the server.** `Connection` sets `TCP_NODELAY` and nothing
else (`net.cc:61-67`). There is no `SO_KEEPALIVE`, no idle timeout, and no stream
timeout. A peer that disappears without a `FIN` or `RST` leaves a connection, its
buffers, and any queued segment references in place until the process exits.

#### Semantics and missing features

**P8. Blocking-only API.** One thread is parked per batch (`:218-229`). There is no way to
submit, poll, wait with a caller-owned event loop, or cancel. `kCanceled` is mapped
(`:400`) but never produced.

**P9. Deadlines are batch-wide and client-side only.** The frame `deadline_ms` field is
sent (`:345`) and ignored by the server; `wire.h:158` documents it as informational.

**P10. No backpressure, only disconnection.** The client bound of 256 MiB per connection
(`net.cc:41`, `:116-118`) is enforced by failing the connection, which fails every stream
on it. The server's reply path increments `send_backlog_` but never checks it
(`net.cc:294-300`).

**P11. No locality.** A transfer between two segments in the same process still costs a
TCP loopback round trip. The repository's own benchmark and integration test run master,
worker, and store in one process (`benchmarks/store/store_bench.cc:68-121`,
`tests/integration/end_to_end_test.cc:43-107`), so every measured "transfer" today is of
this form.

**P12. Load-blind placement.** Connections are chosen round-robin per request
(`transfer_engine.cc:272-273`) regardless of queued bytes; reactors by creation order
(`:321`).

**P13. Addressing limits.** Numeric IPv4 only (`inet_pton`, `:293-296`); the endpoint
string is re-parsed and hashed on every request (`:258-263`).

#### Data-path performance

**P14. Three user-space copies per received payload byte.** Bytes go from the kernel to
a 64 KiB stack buffer, to the heap `recv_buf_` (`net.cc:229-233`, reallocated as it
grows), and finally to the destination by `memcpy` (`data_plane.cc:215`,
`transfer_engine.cc:187-188`).

**P15. A syscall per frame to manage epoll interest.** Every `Enqueue` calls
`epoll_ctl(EPOLL_CTL_MOD)` from the submitting thread while holding `mu_`
(`net.cc:111-121`, `:399-407`); the server does the same per request frame (`net.cc:300`)
and both sides do it again when a queue drains (`net.cc:395`).

**P16. Inline copies under the connection lock, without a budget.** The server copies
each write chunk inside `HandleWrite`, called from `DispatchFrameLocked` under `mu_`
(`net.cc:294`, `data_plane.cc:215`). `OnReadable` reads until `EAGAIN`
(`net.cc:230-244`). One reactor serves many connections, so a burst of large writes
delays every small request on that reactor.

**P17. Heap traffic on the data path.** Per batch: `make_shared<BatchState>`, an
`eventfd()` and a `close()` (`:156`, `:74`, `:79`). Per request: two `std::function`
closures capturing a `shared_ptr` and an index (`:181-208`). Per chunk: a heap
`std::vector<char>` header (`wire.cc:169`) and a deque node. Per stream: a map node
(`net.cc:102`). This is why N9 is unmet.

**P18. Idle wakeups.** `kEpollTimeoutMs = 10` (`net.cc:45`) although each reactor owns a
wake eventfd (`net.cc:437-443`).

**P19. No capability negotiation.** The handshake returns `max_frame_size`, which the
client parses into a local and discards (`net.cc:180-190`); the client always uses the
compiled-in 1 MiB (`transfer_engine.cc:44`).

#### Operability

**P20. No measurement or fault coverage.** There is no data-plane benchmark (only
`benchmarks/store/store_bench.cc` through the full stack), no counters, and no test for
a timeout, a mid-transfer connection death, overload, or a slow peer
(`tests/integration/data_plane_test.cc:89-243`).

**P21. One engine per `Store`.** Each `Store` constructs its own `TransferEngine`
(`store.cc:57-65`), so reactor threads and connection pools multiply with the number of
store instances in a process.

#### Adjacent finding outside the transfer module

**S1.** `Store::PutBatch` updates results after commit only when the commit RPC succeeds
(`store.cc:176-191`). If that RPC fails, the affected objects keep their default `kOk`
and the call reports success for objects that may never become visible. This is a
`Store` defect, not a transfer defect, but it is the kind of completion bug that §7.9
exists to prevent at the engine boundary.

### 1.8 Measured context [M]

These numbers come from the repository and are the only performance figures this
document will use as a baseline. Host: i9-14900K (32 hardware threads), 32 GiB, WSL2,
single NUMA node, no RDMA device (`docs/research/environment.md` §1–§6).

| Measurement | Value | Source |
|---|---|---|
| Loopback TCP, 1 stream, 256 MiB | 2.54 GB/s | environment.md §10.2 |
| Loopback TCP, 4 streams | 5.10 GB/s | §10.2 |
| 4 KiB ping-pong RTT on loopback | p50 91.2 µs, p99 197.4 µs | §10.2 |
| `memcpy`, 4 KiB | 28 ns p50 | §10.1 |
| `memcpy`, 64 MiB, one thread | 22.0 GB/s | §10.1 |
| Store put, 64 × 4 KiB, one batch | p50 1.5 ms | requirements.md §8.1 |
| Store get, 64 × 4 KiB, one batch | p50 1.2 ms | §8.1 |
| Store put, single 4 KiB | p50 0.47 ms | §8.1 |
| Store put/get, 24 MiB object | 1.6–2.1 GB/s | §8.1 |

The data plane alone has never been measured. Where a claim below needs a data-plane
number, it is marked as unknown and appears in the benchmark plan (§9).

Two comparisons are already possible. A 4 KiB copy costs about 28 ns and a loopback
round trip about 91 µs, a ratio of roughly 3,000 [M, I]. A single loopback stream reaches
about 2.5 GB/s and one thread about 20 GB/s of `memcpy` at 64 MiB, a ratio of about 8 [M, I].
Both say that same-host traffic should not cross a socket. The 24 MiB store result
(1.6–2.1 GB/s) is below even the single-stream ceiling; the cause is not known, and
isolating it is the first benchmark (§9, B0).

### 1.9 What must be kept

The current design has properties that the redesign depends on and must not lose [V]:

1. **Capabilities, not addresses.** The wire carries `{segment_id, incarnation, offset,
   length}`; the owner resolves it after validation (`segment_table.cc:44-62`).
2. **Token-authenticated handshake** before any frame (`net.cc:163-219`).
3. **Typed statuses**, surfaced per request, never swallowed (`transfer_engine.cc:394-417`).
4. **Deterministic terminal hooks**: every stream terminates exactly once, including on
   connection teardown (`net.cc:409-428`, `net.h:33-35`).
5. **Self-contained chunks** with absolute offsets, which make replay idempotent
   (`transfer_engine.cc:325-358`).
6. **Zero-copy sends** through `writev` over caller or segment memory (`net.cc:338-397`).
7. **Share-nothing reactors** with `SO_REUSEPORT` listeners (`data_plane.cc:54-88`).
8. **An acknowledgment means applied**: `WRITE_ACK` is emitted only after the last chunk
   is copied into the segment (`data_plane.cc:213-219`).

---

## 2. Research findings

### 2.1 Method

- Source: each project was cloned at a pinned revision into a scratch directory and read
  with a file-and-line evidence standard. Nothing was built or executed.
- Delegation and verification: nine parallel read-only studies produced the citations.
  The author then re-read the citations: first about ten line ranges per project, then,
  in a second pass, every remaining external `file:line` citation in §2. A ✓ after a
  citation means the author re-read it. That is now all of them. Appendix A lists the
  files and the errors the second pass found.
- Papers: TENT and HPCC were read in full by the author. Homa, Shenango, and Caladan
  were read in full by a delegated reader. Every claim that §2.2 and §2.8 take from these
  five papers was then checked against the paper text by a second reader who was given
  only the claim. Section numbers are the papers' own. Homa is cited from the extended
  arXiv v2, whose section numbering matches the SIGCOMM version.
- Every subsection separates what the code does from what papers or design documents say.

### 2.2 TENT

**The paper [P].** TENT argues that existing engines bind to transports too early,
stripe without regard to state, and push failure handling to the application. It
proposes a declarative interface, a unified segment representation (topology, devices,
buffers), transport plugins behind a slice-execution interface, path resolution at
submission time, and three execution phases: dynamic orchestration, telemetry-driven
slice spraying (slices of at least 64 KB with absolute destination offsets, a cost model
t̂_d = β0,d + β1,d·(A_d + L)/B_d per destination rail, with peak-picked, EWMA-smoothed
bandwidth), and dual-layer resilience (rail states HEALTHY/DEGRADED/PAUSED, idempotent
retries, backend substitution).

Reported results [P]:

- Testbed: two nodes, each with 8 H800 GPUs and 8 200 Gbps RoCE NICs (paper §5).
- Host-to-host writes: 33.7% higher throughput than Mooncake TE (paper §5.2.1). The
  introduction rounds this to 33% and credits it against all three baselines (Mooncake
  TE, NIXL, UCCL-P2P), which paper §5.2.1 does not say.
- P99 latency: the introduction says TENT "reduces P99 latency to 27.6% of the baseline";
  paper §5.2.1 says it "reduces P99 latency by 27.6%". The paper contradicts itself, by a
  wide margin (a 72% reduction against a 28% one). This document relies on neither
  reading.
- GPU-to-GPU writes across nodes: 2.1× the throughput of Mooncake TE, with P99 latency
  at 46.7% of it (paper §5.2.1).
- A forced NIC failure during 64 MB transfers causes a throughput dip of under 50 ms,
  and the restored NIC rejoins within 26 ms (paper §5.4).
- Synchronous submit overhead of 1.5 µs, for a 64 KB transfer (paper §5.2.1).

**The code [V].** TENT is in the upstream Mooncake repository at
`mooncake-transfer-engine/tent/`. It is real and large (about 75 KLOC excluding a
vendored JSON header, 20 transport directories). What it does differs from the paper in
several places.

| Paper claim | What the code does | Evidence (MC-UP, under `TE/tent/`) |
|---|---|---|
| Declarative intents; opaque batch handle | The API is the classic Mooncake shape: `allocateBatch`, `submitTransfer(Request[])`, poll `getTransferStatus`. A request is `{opcode, source pointer, target_id, target_offset, length, priority, policy_name, transport_hint, deadline_ns, intent_type, producer_event}`. The batch handle is the `Batch*` cast to `uint64_t`. | `include/tent/common/types.h:156-189` ✓, `src/runtime/transfer_engine_impl.cpp:1444-1450` ✓ |
| Segment = topology, devices, buffers; descriptors opaque to the core | Mostly. The core `BufferDesc` nevertheless holds `rkey`, `lkey`, `shm_path`, and the NVLink handle. | `include/tent/runtime/segment.h:65-91` ✓ |
| Late binding at submission through a rule engine | Yes: the first policy (in JSON order) whose predicates match; candidates are the policy's transport list or the buffer's registration order; each must pass a six-boolean capability matrix (`dram_to_dram`, `dram_to_gpu`, `gpu_to_dram`, `gpu_to_gpu`, `dram_to_file`, `gpu_to_file`); the request takes the n-th survivor; failover increments n. The default order is hard-coded: MNNVL, NVLINK, XPU, MLU, RDMA, UB, FABRIC, …, SHM, TCP, HP_TCP. | `src/runtime/transport_selector.cpp:557-637` ✓, `src/runtime/transfer_engine_impl.cpp:1094-1116` ✓, `include/tent/runtime/transport.h:36-47` ✓ |
| Telemetry-driven selection | Not at the transport level. Load enters only rail selection inside RDMA, and only when `enable_smart_scheduling` is on. It defaults to false: "Keep smart scheduling opt-in while platform-specific scheduling issues are investigated (false = simple round-robin)." | `src/transport/rdma/workers.cpp:108-116` ✓ |
| t̂_d = β0,d + β1,d·(A_d + L)/B_d | `score = ((inflight + slice_bytes) / ewma_bw) × numa_tier_weights[rank] + jitter`. No additive term. | `src/transport/rdma/quota.cpp:240-256` ✓ |
| Peak-picking plus EWMA bandwidth | EWMA only: `new = α·old + (1 − α)·observed`, where α is the weight of the old value and defaults to 0.01, so about 99% of the weight goes to the latest sample. | `quota.cpp:428-446` ✓, `workers.cpp:145-150` ✓ |
| Small-flow versus large-flow modes (θ, γ) | Not found. Splitting is by slice count; rails are allocated for all slices at once only at half the slice cap or above. | `src/transport/rdma/rdma_transport.cpp:610-618` ✓ |
| Slices of at least 64 KB, absolute offsets | Yes. Base block 65536; at most 64 slices per request (32 for CUDA sources or WRITEs); a tail under 25% is merged into the previous slice; one SGE per slice. | `include/tent/transport/rdma/slice.h:66-92` ✓, `rdma_transport.cpp:584-590` ✓ |
| Lock-free MPSC from the application to workers | Per RDMA lane, yes: a bounded sequence-per-cell CAS queue of 8192 entries, three per lane by priority; `push` spins when full. At the engine level, submission takes a per-batch recursive mutex; the runtime admission queue is off by default. | `include/tent/common/concurrent/bounded_mpsc_queue.h:20-60` ✓, `include/tent/transport/rdma/workers.h:55-62` ✓ |
| Multi-WR post send | Yes. Up to 256 slices per tick are grouped by (local NIC, remote segment, remote NIC) and posted as one linked WR chain with one `ibv_post_send`; every N-th WR and the tail are signalled. | `src/transport/rdma/endpoint.cpp:844-888` ✓ |
| Hierarchical atomic completion counter | Slice to task only. Task to batch is computed by iterating the tasks on every poll. | `include/tent/transport/rdma/slice.h:110-114` ✓, `:219-242` ✓; `src/runtime/transfer_engine_impl.cpp:4253-4301` ✓ |
| HEALTHY / DEGRADED (0.5 weight) / PAUSED; background prober; congestion errors need twice the threshold | A circuit breaker with states Closed, Open, Expired-Open, Half-Open: 3 errors in 10 s, cooldown 30 s doubling to 300 s, probe interval 1 s. Probes are real slices. No degraded weight, no congestion-specific threshold. | `include/tent/transport/rdma/rail_monitor.h:30-48` ✓, `:144-172` ✓ |
| Queue depths shared through shared memory | The shared header holds a three-slot priority rotation index and a mutex. Queue depth is per-process atomics. The feature is off by default. | `include/tent/transport/rdma/shared_quota.h:38-56` ✓ |
| Runtime-loadable transport plugins | Compile-time. Each transport is a static library included behind `#ifdef USE_*` and instantiated behind a config flag into an enum-indexed array. The only `dlopen` loads device-memory plugins and has no production caller. | `src/runtime/transport_loader.cpp:84-100` ✓ |
| Autonomous path synthesis through staging | A hand-written table per (local memory type, remote memory type) and a `ProxyManager` labelled "Beta version -- use with own risk": 4 MiB chunks, PRE→CROSS→POST stages, a 64-buffer pool. | `src/runtime/transfer_engine_impl.cpp:2558-2640` ✓; `include/tent/runtime/proxy_manager.h:27` ✓, `:54-55` ✓ |
| Idempotent slice retries and two-pass rotation | Retries rotate (source NIC, destination NIC) pairs, up to 8 attempts (`max_retry_count`); no retry backoff was found in the RDMA worker. Idempotency is implicit in absolute-offset operations; there is no deduplication token on the wire. | `src/transport/rdma/workers.cpp:1213-1227` ✓, `:1988-2029` ✓; `include/tent/transport/rdma/params.h:194` ✓ |
| Transport-level backend substitution | Yes, on `FAILED` only: the request is resubmitted whole on the next candidate, budget 3. `TIMEOUT` and `CANCELED` never fail over. A TCP write whose outcome is uncertain sets `suppress_failover`. | `transfer_engine_impl.cpp:3950-3994` ✓, `:3888-3899` ✓, `include/tent/common/config_lifecycle.h:128-129` ✓ |
| Completion | Not poll-only. `getTransferStatus` polls, `progressBatch` is a non-blocking step that always allows failover, and `waitTransfer` blocks with a timeout, after which it cancels the batch's queued and still-pending tasks. Polls have side effects: a poll may resubmit a failed task for failover (`enable_auto_failover_on_poll`, default true). | `include/tent/transfer_engine.h:400-425` ✓; `src/runtime/transfer_engine_impl.cpp:4189-4191` ✓, `:4438-4492` ✓; `include/tent/common/config_lifecycle.h:129` ✓ |
| 1.5 µs synchronous submit overhead | Not verifiable from source. The in-tree submit benchmark runs TCP with a 64-byte payload. | `tests/request_submit_bench.cpp:52` ✓, `:69` ✓ |

Other facts about TENT relevant to this design [V]:

- The TCP transports are two-sided; the target CPU copies. Plain `tcp` sends each task
  as one RPC without slicing, with the payload inside the RPC (a write is an attachment
  bounded by a 32-bit length, a read is capped at 1 GiB,
  `include/tent/runtime/control_plane.h:127-134` ✓); it runs tasks on a pool of 16
  threads and retries three times with backoff from 100 ms to 2 s
  (`include/tent/transport/tcp/tcp_transport.h:37-40` ✓). A write whose outcome is
  unknown is marked not replayable (`src/transport/tcp/tcp_transport.cpp:326-327` ✓).
  `hp_tcp` is a dedicated binary protocol with 16 workers, 4 connections per peer, an
  admission cap of 4096 tasks or 4 GiB, 2 s connect and 30 s progress timeouts, and
  1 MiB chunks (`include/tent/runtime/hp_tcp_transport_config.h:20-26` ✓,
  `include/tent/transport/hp_tcp/hp_tcp_client.h:33` ✓).
- The shared-memory transport maps the peer's named POSIX shared object with `mmap`
  (`src/transport/shm/shm_transport.cpp:268` ✓, `:387` ✓) and performs one synchronous
  `memcpy` per request on the submitting thread. There are no rings or threads. It is
  disabled by default because "the current path is not NUMA-aware"
  (`src/runtime/transport_loader.cpp:92` ✓).
- Storage is a `file://path` pseudo-segment, always local. The io_uring transport opens
  files with `O_DIRECT` (`src/transport/io_uring/io_uring_transport.cpp:38` ✓) and
  creates a ring per batch (`:238` ✓); it posts one SQE per request and reaps
  completions lazily from `getTransferStatus`.
- No authentication was found in the RPC or metadata paths.
- The design documents under `docs/source/design/tent/` disagree with the code in
  places: `failover.md` says submit-stage failures are not retried; the code retries them.

**What this means for OmniKV [I].**

- Adopt: the small capability matrix used as a filter before any scoring; slices with
  absolute offsets so that retries and spraying are idempotent; batching slices into
  one post; failover as "advance one candidate, with a small budget"; refusing to replay
  a write whose state is unknown.
- Adapt: TENT selects a transport per request through a JSON rule engine and resolves
  the policy again for every request. OmniKV has three locality classes and at most two
  candidate transports per class; a fixed rule table is enough (§5).
- Do not copy: telemetry-driven spraying (off by default upstream, and its EWMA gives
  99% weight to the last sample), the QoS governor and cross-process slot rotation, the
  staging proxy, and the engine-level mutex on submission.
- TENT's rule for uncertain TCP writes exists because its requests are not known to be
  idempotent. OmniKV objects are immutable, which lets the engine replay them safely
  (§7.5). That is a real advantage of the narrower domain.

### 2.3 Mooncake Transfer Engine (classic)

OmniKV's existing analysis is pinned to v0.3.1. Upstream has changed most of the
defects that analysis recorded, and several changes are the ones this document proposes.

**v0.3.1 [V] (MC-031, under `mooncake-transfer-engine/`)**

- The `Transport` interface is `allocateBatchID`, `submitTransfer`, `getTransferStatus`,
  `freeBatchID`, and memory registration (`include/transport/transport.h:204-268` ✓).
  `BatchID` is the `BatchDesc` pointer (`src/multi_transport.cpp:36-39` ✓).
- The NIC is chosen at random per slice among the preferred HCAs, and the peer NIC is
  chosen again, independently (`src/topology.cpp:265-286` ✓). Requests are cut into
  fixed 64 KiB slices; `retry_cnt` is 9; at most 256 endpoints per context
  (`include/config.h:28-46` ✓).
- The endpoint store is SIEVE: lookup sets a visited bit; eviction clears visited bits
  and removes the first unvisited entry (`src/transport/rdma_transport/endpoint_store.cpp:116-129` ✓,
  `:178-204` ✓).
- TCP sends a header with a raw 64-bit address and applies it directly
  (`src/transport/tcp_transport/tcp_transport.cpp:35-39` ✓, `:109` ✓), one connection per
  request, with a blocking connect on the submitting thread.
- Remote keys travel in segment metadata per (buffer, NIC), not in the QP handshake.

**Upstream classic engine [V] (MC-UP, excluding `tent/`)**

| Area | v0.3.1 | Upstream | Evidence (under `TE/`) |
|---|---|---|---|
| TCP submit | Blocking connect per request | Persistent lanes per peer: default 4, maximum 16, one request in flight per lane; bounded queues (65535 queued and 65535 pending admissions per peer, 1000 ms admission deadline, optional byte cap) | `src/transport/tcp_transport/tcp_transport.cpp:334-381` ✓ |
| TCP framing | No acknowledgment | Version 2 adds status frames; a WRITE completes only on the server's acknowledgment | `src/transport/tcp_transport/tcp_transport_session_impl.h:143-156` ✓, `:346-356` ✓ |
| TCP validation | None | Registered-range check on the server; still unauthenticated | `src/transport/tcp_transport/tcp_transport.cpp:306-318` ✓ |
| TCP deadlines | None | 30 s status-frame deadline and a 30 s sliding progress deadline, both ending in FAILED | `tcp_transport_session_impl.h:484-509` ✓ |
| Rail health | NIC disabled after a count of failures | Pause after 5 errors in 5 s for 30 s; context breaker after 32 local failures; hand-off to another local NIC | `include/transport/rdma_transport/worker_pool.h:266-286` ✓ |
| Endpoint teardown | Immediate | Two-phase: QPs moved to ERR, the endpoint reclaimed after outstanding WRs drain | `src/transport/rdma_transport/endpoint_store.cpp:255-283` ✓ |
| Workers | One CQ and two workers per NIC | One CQ per worker; each peer path hashed to an owning thread; handshakes on a side executor | `src/transport/rdma_transport/rdma_context.cpp:289-294` ✓ (one CQ per worker) |
| Local NIC choice | Random per slice | Once per request; optional affinity maps | `src/transport/rdma_transport/rdma_transport.cpp:1987-2028` ✓ |
| Timeouts | None | `MC_SLICE_TIMEOUT`, default −1 (off); checked only while polling; relabels WAITING as TIMEOUT and cancels nothing | `src/multi_transport.cpp:829-860` ✓; default `include/config.h:119` ✓ |
| Completion events | None | Opt-in per-batch eventfd | `src/multi_transport.cpp:330-426` ✓ |
| Shared memory | None | Installed unconditionally; maps the peer's named shared object and copies synchronously at submit. Two engines count as same-host when the host part of their segment names is equal | `src/transport/shm_transport/shm_transport.cpp:920-953` ✓; `include/multi_transport_locality.h:68-76` ✓ |
| Two-sided RDMA | None | `rdma_twosided` subclasses the RDMA transport, keeps the one-sided data path, and adds a per-peer control channel (one RC QP for typed notify frames). Segments that advertise `rdma` route to it when plain `rdma` is not installed. | `src/multi_transport.cpp:1408-1421` ✓ |
| Cancel | None | No cancel API, and a wait timeout does not cancel. `CANCELED` is only tested for; the NVMe-oF transport can produce it from a library result | `include/transfer_engine.h:265-267` ✓; `src/multi_transport.cpp:492-495` ✓; `src/transport/nvmeof_transport/nvmeof_transport.cpp:57-58` ✓ |
| Path selection cost model | None | None; `priority` is copied into the request and no classic transport reads it | `src/transfer_engine.cpp:1025` ✓, `:1060` ✓, `:1505` ✓ |

**What this means for OmniKV [I].** Upstream Mooncake, under production pressure and
without a cost model, adopted: pooled lanes with bounded admission, acknowledged writes,
server-side range validation, stream deadlines, bounded health state per rail, and
two-phase teardown of resources that may still hold in-flight work. All of these are in
§6 and §7. Their shared-memory path is the simplest possible one (map, `memcpy`), which
is the right first version for OmniKV too (§4.6).

### 2.4 UCX

**Structure [V].** Two layers. UCT gives each transport an operations table
(`src/uct/api/tl.h:295-375` ✓). UCP provides endpoints, lanes, protocols, wire-up, memory,
and wakeup. Applications see opaque handles and field-masked parameter structures.
Every non-blocking call returns `NULL` (done), an error, or a request; the callback runs
only when the call did not complete immediately (`src/ucp/api/ucp.h:3410-3455` ✓).

**Path selection is filter-then-score, at endpoint creation [V].**

- `ucp_ep_create` to a worker address runs `ucp_wireup_init_lanes` synchronously
  (`src/ucp/core/ucp_ep.c:899-937` ✓). The result is cached per worker by a config key
  (`src/ucp/core/ucp_worker.c:2533-2590` ✓). Until lanes connect, a proxy endpoint queues
  operations (`src/ucp/wireup/wireup_ep.h:42-63` ✓). A later mismatch that cannot be
  reconfigured is fatal: "endpoint reconfiguration not supported yet"
  (`src/ucp/wireup/wireup.c:2979-2997` ✓).
- An endpoint is a fixed set of lanes (transport × remote address), each with a type
  (AM, AM_BW, RMA, RMA_BW, RKEY_PTR, AMO, TAG, CM, KEEPALIVE, DEVICE)
  (`src/ucp/proto/lane_type.h:17-29` ✓).
- Scoring is analytical. Candidates are filtered on capability flags and reachability,
  then scored per lane type:
  - RMA: `1e-3 / (latency + overhead + 4096 / bandwidth)` (`src/ucp/wireup/select.c:1139-1154` ✓)
  - AM: `1e-3 / (latency + overheads)` (`:1425-1437` ✓)
  - RMA bandwidth: `1 / (256 KB / bandwidth + latency + overhead + reg_cost(256 KB))`
    (`:1560-1585` ✓)
  - Score decides; transport priority only breaks ties
    (`src/ucp/core/ucp_context.h:709-714` ✓).
- Rails: `MAX_RNDV_RAILS` `2,assigned:auto`, `MAX_RMA_RAILS` `1,assigned:auto`,
  `MIN_RNDV_CHUNK_SIZE` 16k, `MIN_RMA_CHUNK_SIZE` 8k, `MULTI_LANE_MAX_RATIO` 4 (lanes
  slower than the fastest by more than this ratio are dropped)
  (`src/ucp/core/ucp_context.c:251-300` ✓).

**Registration cost is an explicit input [V].** Each memory domain reports `reg_cost`
as a linear function of buffer size (`src/uct/api/uct.h:1589-1591` ✓). It enters the
RMA-bandwidth score and the protocol performance models; with the registration cache on,
a fixed lookup overhead replaces it (`src/ucp/core/ucp_mm.c:1905-1911` ✓, `:1937-1938` ✓).
The legacy zero-copy threshold is
`iovcnt·c / (1/bcopy_bw − 1/bandwidth − iovcnt·m)` (`ucp_ep.c:5362-5378` ✓): the size at
which copying into a registered buffer costs more than registering.

**Protocol choice per message is also analytical [V].** With `UCX_PROTO_ENABLE=y` (the
default) each candidate protocol gets a performance model; the lower envelope over
message-size ranges is cached by an 8-byte key (op, attributes, datatype, memory type,
sysdev, scatter/gather count) (`src/ucp/proto/proto_select.h:80-105` ✓,
`src/ucp/proto/proto_select.c:405-491` ✓). No code measures live throughput or queue
depth for selection.

**What does not exist [V].**

- Per-message re-scoring from live state. Fragments go round-robin over pre-selected
  rails; a rail that returns `UCS_ERR_NO_RESOURCE` parks the request on that rail's
  pending queue (`src/ucp/proto/proto_multi.inl:135-161` ✓, `:192-235` ✓).
- Application-visible timeouts. Transport timeouts exist (`RC_TIMEOUT` 1.0 s,
  `RC_RNR_TIMEOUT` 1 ms); keepalive surfaces `UCS_ERR_ENDPOINT_TIMEOUT`.
- Error reporting by default. Modes are `NONE` (default: no notification), `PEER`
  (the endpoint fails and in-flight requests complete with an error), and `FAILOVER`
  (opt-in, requires `UCX_PROTO_ENABLE=y`; rebuilds failed lanes on keepalive rounds)
  (`src/ucp/api/ucp_def.h:121-144` ✓, `src/ucp/core/ucp_ep.inl:310-317` ✓).
- The TCP transport implements active messages and a software-emulated `put_zcopy` only:
  the header carries the remote address, the receiver `memcpy`s into the peer's buffer
  and acknowledges (`src/uct/tcp/tcp_ep.c:1414-1433` ✓). There is no get and no
  registration. Interface overhead is fixed at 50 µs (`src/uct/tcp/tcp_iface.c:408` ✓).
  The shared-memory `put_short` is a `memcpy` to `rkey + remote_addr`
  (`src/uct/sm/base/sm_ep.c:20-25` ✓).

**What this means for OmniKV [I].**

- Adopt: registration cost as a first-class term; filter-then-score with closed-form
  scores; per-transport minimum chunk and maximum slow-lane ratio; caching the selected
  path per peer configuration.
- Note: UCX's choice is made once per endpoint. That is the right granularity for a
  generic framework with dozens of transports and opaque topologies, and the wrong one
  for OmniKV, whose cheapest path (same process, same host) depends on the target
  segment and the size of each operation.
- Do not copy: the default error mode gives a store no way to learn that a peer died.

### 2.5 libfabric

**Structure [V].** Objects are fabric, domain, endpoint, address vector, completion
queue, event queue, counter, memory region. An endpoint carries operation vectors for
CM, message, RMA, tagged, and atomic operations (`include/rdma/fi_endpoint.h:154-164` ✓).

**Capability negotiation [V].**

- Core `fi_getinfo` calls every provider's `getinfo` and chains the results
  (`src/fabric.c:1429-1537` ✓). Hint matching happens in each provider through
  `ofi_check_info`: endpoint type, then user capabilities must be a subset of the
  provider's, then the provider's required modes must be a subset of the user's
  (`prov/util/src/util_attr.c:1153-1231` ✓).
- The returned `fi_info` echoes the hints (`ofi_alter_info`, `util_attr.c:1396-1423` ✓).
  To read true limits, call `fi_getinfo` with `NULL` hints.

**Completion semantics are an explicit choice [V].** `FI_TRANSMIT_COMPLETE` and
`FI_DELIVERY_COMPLETE` are distinct flags (`include/rdma/fabric.h:153-161` ✓). The TCP
provider treats both as requiring an acknowledgment from the peer (`prov/tcp/src/xnet.h:642-649` ✓);
without either, a send completes when the data has been handed to the socket.

**Progress model [V].** Every `fi_cq_readfrom` drives provider progress before draining
(`prov/util/src/util_cq.c:263-273` ✓). `fi_cq_sread` loops read, wait, read
(`:352-380` ✓). `FI_GETWAIT` returns an epoll file descriptor, and `fi_trywait` tells the
caller whether it is safe to block. The TCP provider starts no progress thread by
default.

**Memory registration [V].**

- A shared registration cache exists: a red-black tree, an LRU list, a dead-region list,
  and memory monitors (uffd, mem-hooks, CUDA, ROCm, and others) that invalidate entries
  when the application unmaps memory (`include/ofi_mr.h:420-448` ✓). Removal is lazy: an
  entry whose use count reaches zero moves to the LRU list and stays registered
  (`prov/util/src/util_mr_cache.c:252-271` ✓; default limit 1024 entries, `:48-54` ✓). It
  is used by the verbs, EFA, CXI, and LPP providers. TCP, sockets, and UCX providers do
  not use it.
- TCP implements RMA natively and validates the target: key lookup, access check, and
  an overflow-safe bounds check (`prov/util/src/util_mr_map.c:113-169` ✓).

**Flow control and failure [V].**

- Queue full is `-FI_EAGAIN` under `FI_RM_ENABLED`; the TCP provider handles a slow
  receiver by arming `POLLOUT` and keeping the entry current.
- The completion queue and event queue never drop entries; overflow goes to allocated
  lists. `fi_cntr_wait` polls in 50 ms steps as a workaround for lost wakeups.
- No retry, reconnect, or failover exists in the core, util, TCP, or rxm providers.
  Endpoint disable fails every queued operation with `FI_ECANCELED`
  (`prov/tcp/src/xnet_ep.c:497-542` ✓).
- Wait sets and poll sets are deprecated.

**What this means for OmniKV [I].**

- Adopt: naming the completion semantics of every write path (§7.9); validating RMA
  targets in software, which is what OmniKV's owner-side handle check already does.
- Defer: a registration cache with memory monitors is a subsystem of its own. OmniKV
  starts with explicit registration and measures whether lazy registration is worth it
  (§6.5).
- Do not copy: capability structs with dozens of bits. OmniKV needs a handful of facts
  per transport.

### 2.6 NIXL

**Structure [V].** An agent loads backends, registers memory with them, and transfers
between descriptor lists. Public headers are `src/api/cpp/nixl.h`, `nixl_types.h`,
`nixl_params.h`, `nixl_descriptors.h`, and `backend/backend_engine.h` (all present ✓).

**Descriptors and memory types [V].** `nixlBasicDesc {addr, len, devId}`; memory types
are `DRAM_SEG, VRAM_SEG, BLK_SEG, OBJ_SEG, FILE_SEG` (`src/api/cpp/nixl_types.h:41` ✓).
A descriptor list has one memory type, so one side of a request cannot mix DRAM and
VRAM.

**A request is bound to exactly one backend [V].** The handle holds one engine pointer
(`src/core/transfer_request.h:100` ✓). The core has no staging path: the only `memcpy`
under `src/core` and `src/infra` is descriptor deserialization.

**Selection is first match [V].** The core takes the first backend present in both
prepared lists. The code's own comment: "Currently we loop through and find first local
match. Can use a preference list or more exhaustive search."
(`src/core/nixl_agent.cpp:1211-1212` ✓). There is no cost model and no topology
awareness in the core. An `estimateXferCost` call exists but is a query that the core
never uses for selection.

**Capabilities are a bitmask [V]:** `REMOTE`, `LOCAL`, `NOTIF`, `TRACE_CONTEXT`,
`XFER_CANCEL` (`src/api/cpp/backend/backend_engine.h:159-182` ✓). No in-tree backend
implements `XFER_CANCEL`.

**Plugins load at run time [V]:** `dlopen` of `libplugin_<NAME>.so`, a `nixl_plugin_init`
entry point, and an API-version check (`src/core/nixl_plugin_manager.cpp:336-361` ✓,
`:95-123` ✓).

**UCX backend [V].**

- Endpoints are created when remote metadata is loaded, to peer worker 0 only; every
  local worker connects to it (`src/plugins/ucx/ucx_backend.cpp:158-160` ✓, `:211-234` ✓).
- Rails are delegated to UCX with `MAX_RMA_RAILS` set to 2
  (`src/plugins/ucx/ucx_utils.cpp:596-599` ✓).
- The endpoint error handler sets an atomic `FAILED`; there is no reconnect. Recovery is
  to invalidate and reload the remote metadata.
- One `ucp_ep_flush_nbx` follows the data operations of a request.

**Completion is one status per request [V].** There is no per-descriptor status, no
bytes-progress query, and no timeout. `nixl_status_t` has 13 values
(`nixl_types.h:53-68` ✓). Release of an in-flight handle is refused.

**Storage [V].** POSIX is a `LOCAL` backend: FILE to DRAM requires
`remote_agent == local_agent`, with Linux AIO (default), io_uring, or POSIX AIO engines;
short completions are resubmitted. Moving a file on one node to DRAM on another is not
expressible in-tree. GPU storage is cuFile batch mode.

**What this means for OmniKV [I].**

- Adopt: a short capability bitmask; descriptor lists as the unit of description; the
  discipline that releasing an in-flight handle is refused.
- Note: NIXL is the clearest example of "wrap several backends behind one interface".
  It leaves selection, composition, timeouts, and cancel to the caller or to the
  backends. That is reasonable for a library that serves many masters, and it is the
  outcome the task statement asks OmniKV to avoid.

### 2.7 Implementation techniques: eRPC, mTCP, SPDK, DPDK

These systems solve different problems (RPC, a user-space TCP stack, user-space storage,
kernel-bypass packet I/O). They are sources of techniques, not architectures.

**eRPC [V]** (HEAD `de83dab`)

| Technique | Evidence | Applicability [I] |
|---|---|---|
| Transport binding is static: `Transport` has no virtual functions; `Rpc<TTr>` is compiled per transport, so batching limits and frame sizes are compile-time constants | `src/transport.h` (0 `virtual`) ✓, `src/rpc.h:1109` ✓ | Partly. OmniKV needs run-time choice between two or three backends. Keep per-transport constants in the capability struct and keep them out of the per-slice path. |
| One event loop per thread in a fixed order: receive, credit-stall queue, timing wheel, flush transmit batch, background queues, loss scan | `src/rpc_impl/rpc_ev_loop.cc:6-36` ✓ | Adopt the discipline "flush once per iteration, at the latest". §6.9 |
| Transmit batch is a fixed per-thread array flushed when full (`kPostlist`, 16 or 32) or at the end of the iteration; control packets rotate over preallocated buffers | `src/rpc.h:744` ✓, `:771` ✓, `:634` ✓, `:1034` ✓; `kPostlist` is 16 (`src/transport_impl/infiniband/ib_transport.h:28`) and 32 (`src/transport_impl/dpdk/dpdk_transport.h:194`) | Adopt for acknowledgments and small frames: a small rotating buffer, no allocation. §6.6 |
| Session credits: 32 packets per session, request window 8, explicit credit returns, a stall queue rescanned each iteration | `src/sm_types.h:11`, `:17` ✓ | Adapt. Credits per multiplexed stream are the missing flow control inside one TCP connection. §6.8 |
| The pacer is bypassed when the session is uncongested and its wheel is empty | `src/rpc.h:619-629` ✓ | The pattern "pay for control only under load" applies to the planner: small operations take the cheapest branch. §5.5 |
| Inter-thread queue is a mutex-guarded `std::queue` | `src/util/mt_queue.h:13-49` ✓ | Not applicable: OmniKV should use a bounded MPSC ring per reactor (TENT and SPDK do). |
| Loss recovery is go-back-N after a 5 ms stall; peer-failure detection and reset handlers exist but are unreachable (`if (false) { … }`) | `src/rpc_impl/rpc_pkt_loss.cc:25-52` ✓ | A warning. Code paths for failure that no test drives will not work. §9.4 |

**mTCP [V]** (HEAD `0463aad`)

- At this revision each core runs two threads, the application thread and a stack
  thread, with unlocked hand-off queues (`mtcp/src/core.c:1335-1346` ✓,
  `mtcp/src/include/mtcp.h:67` ✓). `mtcp_epoll_wait` only sleeps on a condition variable
  and drives no stack work (`mtcp/src/eventpoll.c:363-566` ✓).
- Receive is copy-based end to end: mbuf, then ring buffer, then user
  (`mtcp/src/tcp_in.c:632-655` ✓, `mtcp/src/api.c:1135-1136` ✓).
- Every socket lives on one core; the NIC's RSS hash is reimplemented in software to
  check that a connection belongs to the calling core (`mtcp/src/rss.c:97-114` ✓).

Applicability [I]: mainly a negative example. A socket data plane should not split the
application from the stack by a queue; the reactor that owns the socket should do the
work (§6.1). Burst processing (up to 64 mbufs per call) and per-core pools are the same
ideas as DPDK's below.

**SPDK [V]** (HEAD `5e718ba`)

| Technique | Evidence | Applicability [I] |
|---|---|---|
| One pinned reactor per core; `spdk_thread` is a container polled in a fixed order (critical message, a batch of 8 messages, active pollers, expired timers) | `lib/thread/thread.c:1120-1182`, `:34` ✓ | Adopt for the reactor loop: submissions first, then I/O, then timers, once per iteration. §6.1 |
| Per-thread ownership is a contract: a queue pair is used from one thread; the completion callback asserts it runs on the submitting thread | `include/spdk/nvme.h:1966-1967` ✓, `lib/bdev/bdev.c:8073-8076` | Same rule as OmniKV's "lane state is touched only by its reactor". §6.1 |
| Cross-thread hand-off is an MPSC ring; the eventfd is written only in interrupt mode | `lib/thread/thread.c:1391-1461` ✓ | Adopt: wake a reactor only when it is parked. §6.1 |
| Backpressure is modelled, not dropped: a NOMEM I/O goes to a retry queue and is retried after max(outstanding/2, outstanding − 8) completions | `lib/bdev/bdev.c:48` ✓, `:1000-1015` ✓ | Adopt the shape for the lane window: hold work in a bounded queue and resume when capacity returns. §6.8 |
| Geometry is data: a block-device module advertises maximum transfer size, segment count, and boundary; the generic layer splits once | `lib/bdev/bdev.c:3094-3149` ✓ | Adopt for storage segments (§4.6): the backend publishes its alignment and split limits; the core splits. |
| The io_uring block device prepares SQEs at submit and does one `io_uring_submit` plus a `peek_cqe` loop per poller pass; ring depth 512; no registered buffers | `module/bdev/uring/bdev_uring.c:304-318` ✓, `:93`, `:831-843` | The simplest correct asynchronous file I/O loop; a good first storage backend. §4.6 |
| NVMe defaults: I/O queue size 256, 512 requests | `lib/nvme/nvme_internal.h:203` ✓, `:206` ✓ | Queue depth reference points for the storage tier. |
| Unregistration requires that in-flight DMA has finished | `include/spdk/env.h:1533-1544` ✓ | Same contract as OmniKV's buffer release rule. §6.4 |

**DPDK [V]** (HEAD `ddb3b0c`)

| Technique | Evidence | Applicability [I] |
|---|---|---|
| Per-lcore ownership; worker threads launched onto specific cores; service cores for auxiliary work | `lib/eal/include/rte_launch.h:33-67` ✓, `lib/eal/common/rte_service.c:509-531` ✓ | Per-core ownership only. OmniKV uses kernel sockets and does not need EAL. |
| Per-lcore mempool cache; a put that overflows flushes the bottom half | `lib/mempool/rte_mempool.h:1436-1460` ✓ | Adopt as a pattern for per-reactor object caches. §6.6 |
| Ring: move head, copy elements, then release tail | `lib/ring/rte_ring_elem_pvt.h:297-314` ✓ (the tail release) | Standard; use a bounded MPSC ring with the same ordering. |
| Burst API: `nb_pkts` divisible by 8; a return equal to `nb_pkts` means more may remain | `lib/ethdev/rte_ethdev.h:6124-6129` ✓, `:6157-6158` ✓, `:6176` ✓ | The "equal return means more" convention is worth copying for reactor read budgets. |
| `dmadev` must not be invoked in parallel on one device, even on different virtual channels; `rte_dma_copy` returns an index or `-ENOSPC` | `lib/dmadev/rte_dmadev.h:139-145` ✓ | The shape of a DMA copy engine interface, if one is ever added (§4.6): one owner thread, non-blocking submit, completions reaped by the owner. |
| Poll-mode Ethernet, mbufs, eventdev | — | Not applicable without kernel bypass. |

### 2.8 Ideas from Homa, HPCC, Shenango, and Caladan

These are papers about transport and scheduling in kernel-bypass networks. None of them
applies to OmniKV as a whole. Each contributes one idea. References written "paper §"
are to the papers; a plain § is to this document.

**Homa [P]** (SIGCOMM 2018; extended arXiv v2 read). The receiver grants capacity per
packet and assigns per-packet priorities, so that shorter messages jump ahead of longer
ones (paper §3.2–§3.4). The sender serves the message with the fewest remaining bytes
first (paper §3.2). Each message sends an unscheduled first round trip's worth of bytes
before any grant is needed (paper §3.2). Homa uses the priority queues that switches
already provide, typically eight per port (paper §2.2); its evaluation finds four levels
almost as good as eight and two noticeably worse (paper §5.1). The paper reports that
Homa itself, which approximates shortest-first, gives the very largest messages
99th-percentile slowdowns of 100× or more at 80% load, measured against an unloaded
network (paper §5.1). Public code: `PlatformLab/Homa` (a userspace C++ library, "no
longer under active development") and `PlatformLab/HomaModule` (a Linux kernel module),
as stated on their repository pages.

Applicability [I]: switch priorities are unavailable to a kernel-TCP data plane. Two
ideas carry over. Serve small operations ahead of large ones when the size is known at
submission, as it is for immutable objects. Grant capacity for large transfers instead of
letting the sender choose its rate, which is what the lane window does for TCP and what a
grant from the owner does for RDMA (§4.6). The starvation result says a share must be
reserved for the oldest work (§6.8).

**HPCC [P]** (SIGCOMM 2019; read in full by the author). A congestion-control scheme for
RoCEv2 that uses in-network telemetry: each switch adds a timestamp, queue length,
transmitted-byte count, and link capacity to the packet, and the receiver copies these
into the acknowledgment (paper §3.1). The sender bounds in-flight bytes with a window
rather than by rate alone, so that delayed feedback cannot cause overshoot (paper §3.2).
It reacts on every acknowledgment against a reference window updated once per round trip
(paper §3.2), which avoids the overreaction of per-packet reaction and the slowness of
per-round reaction (paper §5.4). It has three parameters, η, `maxStage`, and `W_AI`, with
the target utilization η at 95% (paper §3.3). The paper reports that long flows are 1.24×
slower at 50% load than with DCQCN, TIMELY, and DCTCP, a trade it makes deliberately for
short flows (paper §5.3). Its evaluation combines a testbed (paper §5.2) with large-scale
simulation (paper §5.3). The public repository,
`alibaba-edu/High-Precision-Congestion-Control`, describes itself as the simulator.

Applicability [I]: the telemetry is not available on OmniKV's fabrics, so the control law
does not apply. Three ideas do. Bound in-flight bytes, not rate. Do not let the estimator
chase the latest sample; compare each event against a per-round reference. Accept a small
throughput loss on bulk transfers for a large latency gain on small ones (§5.4, §6.8).

**Shenango [P]** (NSDI 2019). One busy-spinning core per machine runs the IOKernel,
which reallocates cores every 5 µs (paper §1). A runtime is congested when any of its
items is still queued after two consecutive runs of the detection algorithm (Algorithm 1,
paper §4.1.1). Core reallocations complete in 5.9 µs and need under two microseconds of
IOKernel time (paper §3.1). The paper reports that a batch application performs up to 6%
fewer operations per second with a 5 µs interval than with 25, 50, or 100 µs intervals,
while those longer intervals raise tail latency by at least 150 µs (paper §7.3). Public
code: `shenango/shenango`, whose README opens with "This repository is no longer
maintained" and points to Caladan.

Applicability [I]: the signal is the idea. Dwell time (how long the oldest item has
waited) is a better overload signal than queue length, because it already accounts for
service rate. §6.8 uses the age of the oldest queued slice. A dedicated scheduler core is
not justified for at most eight reactors.

**Caladan [P]** (OSDI 2020). It separates scheduling from packet processing: its
scheduler core is responsible only for CPU scheduling, where Shenango's also processed
packets (paper §5.1). KSCHED, a Linux kernel module, runs on every core Caladan manages
(paper §4.1, paper §5.3). The motivating measurement is that Shenango's throughput falls
by 75% when it shares a machine with a streaming DRAM antagonist, because its scheduler
core becomes overloaded with packet processing (paper §7.1). Its congestion signal, per
core, is the sum of the delays of the oldest entry in each of its queues (green-thread run
queue, network ingress queue, storage completion queue, timer heap), and a task takes the
maximum over its cores (paper §5.2.1). Each task is provisioned with a number of
guaranteed cores, and a best-effort task can never preempt a latency-critical one (paper
§5.1, paper §5.2.1). Public code: `shenango/caladan`. Ksched is a loadable kernel module,
and the README lists stock kernels, although the paper's prototype used a kernel modified
to speed up multicast IPIs (paper §7).

Applicability [I]: keep copies and other bulk work off any thread that decides what runs
next. Use the age of the oldest entry as the load signal. Two classes with "bulk never
preempts small" is the right amount of QoS for OmniKV (§6.8).

### 2.9 Cross-system comparison

All rows are [V] for code and concern the revisions in the table at the top.

| Dimension | TENT (code) | Mooncake classic (upstream) | UCX | libfabric | NIXL | OmniKV today |
|---|---|---|---|---|---|---|
| Unit handed to a transport | Request; slicing is internal to RDMA | Request; per-request status | Operation; the protocol layer fragments | Operation (read, write, send) | Request, one backend | Frame; TCP only |
| When the path is chosen | At submission, per request: rule list, then capability filter | Per request, by the segment's protocol | At endpoint creation; cached per worker | At `fi_getinfo` and endpoint creation | By the caller; default is first match | Never: one transport, round-robin connections |
| Live load in selection | Rail level only; off by default | Rail pause only | No | No | No | No |
| Cost model | (in-flight + L) / bandwidth × NUMA weight; opt-in | None | Analytic: latency, bandwidth, registration cost | None | None | None |
| Registration cost modeled | No | No | Yes | No (a cache instead) | No | Not applicable |
| Memory registration | Explicit; keys per transport in the buffer descriptor | Explicit; one MR per NIC; optional sub-range reuse upstream | `ucp_mem_map` plus a registration cache invalidated by memory events | `fi_mr_regattr` plus a shared cache in some providers | `registerMem` with every matching backend | Segments only; no client-side registration |
| How completion reaches the caller | Poll, blocking `waitTransfer`, best-effort cancel; a poll may resubmit for failover | Poll; opt-in eventfd | Callback or poll | Completion queue; blocking read; epoll descriptor | Poll | Blocking batch; internal eventfd |
| Meaning of a WRITE completion | RDMA: local; TCP: acknowledged. Uncertain writes are not replayed | TCP: acknowledged. RDMA: local | Local; remote visibility needs a flush | `FI_TRANSMIT_COMPLETE` versus `FI_DELIVERY_COMPLETE` | Local | Applied (owner acknowledgment) |
| Timeouts | 10 s software timeout on RDMA slices, enforced by worker threads; `waitTransfer` takes a timeout | Off by default; TCP has 30 s deadlines | None per request | None | None | Batch deadline; closes connections |
| Cancel | Best effort; staging refused | None | Not studied | Receive only | Interface only | None |
| Failover to another transport | Yes; on FAILED only; budget 3; whole request | Rail pause; NIC hand-off; routing to a two-sided variant | Opt-in mode that rebuilds lanes | None | None | None |
| Health state | Rail breaker: 3 errors in 10 s, 30 s cooldown, doubling to 300 s | Rail pause: 5 errors in 5 s, 30 s; breaker at 32 | Keepalive in PEER and FAILOVER modes | None | A failed flag per endpoint | None |
| Backpressure | Bounded ring per lane; the submitter spins when full | Bounded queues and an admission deadline per peer | Pending queue on `NO_RESOURCE` | `-FI_EAGAIN` | Pool exhaustion is an error | Connection closed at 256 MiB |
| Composition across transports | Staging table; "Beta" | None | Protocols compose lanes; no staging across transports | Utility providers over message providers | None | None |
| Authentication | None found | None | None | None | None | Per-worker token handshake |

### 2.10 What OmniKV takes from each system

| Source | Taken | Lands in |
|---|---|---|
| TENT | Capability matrix as a filter; absolute-offset slices; batched posting; failover by candidate index with a budget; rail circuit breaker | §4.4, §4.5, §7.6, §7.8 |
| Mooncake classic (upstream) | Lanes with bounded admission; acknowledged writes; two-phase teardown; deadlines on TCP streams; map-and-copy shared memory | §6.5, §6.8, §7.2, §4.6 |
| UCX | Registration cost as an input; closed-form scores; minimum chunk and slow-lane ratio per transport; path cached per peer | §5.4, §5.5 |
| libfabric | Named completion semantics; software validation of one-sided targets | §7.9, §4.7 |
| NIXL | Capability bitmask; descriptor lists; refusing to release in-flight handles | §4.4, §4.3, §6.4 |
| eRPC | Flush once per loop iteration; rotating control-frame buffers; per-stream credits | §6.9, §6.6, §6.8 |
| SPDK | Reactor loop order; MPSC ring with wake-on-park; modelled backpressure; backend-published geometry | §6.1, §6.8, §4.6 |
| DPDK | Per-reactor object caches; bounded MPSC ring | §6.6 |
| Homa | Small before large when size is known; granted capacity for large transfers; starvation guard | §6.8, §4.6 |
| HPCC | Bound in-flight bytes; estimator with a per-round reference; trade bulk throughput for small-operation latency | §6.8, §5.4 |
| Shenango, Caladan | Dwell time as the overload signal; keep bulk work off scheduling decisions | §6.8 |

---

## 3. Requirements and design goals

### 3.1 Where the requirements come from

- `docs/requirements.md`: F9 (TCP transport, pooled and multiplexed connections,
  reactors, validation, token), F16 (locality-aware placement), F17 (shared memory for
  same-host peers), F20 (deadlines and cancellation actually produced), F22 (bounded
  queues, flow control), F23 (RDMA with the same batch API), F24 (NVMe/SPDK tier),
  F25 (GPU buffers, gated), N1–N3 (latency, throughput within 20% of the loopback
  ceiling, no busy-poll threads), N9 (zero heap allocations on the data path), N10
  (fault-injection hooks), and non-goal 7 (no abstraction for transports that cannot be
  compiled and tested in CI).
- The deployment facts in `docs/research/environment.md`: the development host is WSL2
  with one NUMA node, no RDMA device, and no SPDK. TCP and shared memory are the only
  paths that can be validated locally.
- The scenario list in the task statement and the problems in §1.7.

### 3.2 Scenario matrix

| Scenario | Where it occurs in OmniKV | Today | Target path | Phase |
|---|---|---|---|---|
| Intra-process | The SDK embedded in the worker process (`architecture.md` §6), and every current benchmark and integration test (§1.7, P11) | TCP loopback | `local` backend: validated `memcpy` | B |
| Intra-node, two processes | vLLM worker and `omnikv_worker` on one host, the documented deployment | TCP loopback | `shm` backend: map the owner's segment, initiator-executed `memcpy` | B |
| Cross-node, TCP | The portable baseline | Implemented | `tcp` backend, refactored; wire protocol v1 retained | A |
| Cross-node, RDMA | Future hardware | None | `rdma` backend with owner-granted one-sided operations; falls back to `tcp` | C |
| GPU memory | The vLLM connector copies device to host into pinned staging itself (`python/omnikv/vllm/worker.py:263-336`) | The engine sees pinned host memory only | `kCuda` local buffers: device copy for intra-process; staged through a pinned pool for network backends | D, gated |
| SSD/NVMe | Storage tier, F24 | None | `kFile` buffers and an `io_uring` backend, local first; remote access through the owner's responder | D, gated |
| DMA copy engines | F25; Intel DSA, CUDA copy engines | None | An optional `Copier` behind the `local` backend | D, gated |

### 3.3 Goals, in priority order

1. **Correctness.** No undefined behavior in the engine. Every operation reaches a
   terminal state by its deadline. The meaning of every terminal status is unambiguous.
2. **Asynchronous by default.** Submit returns without blocking; completion is pollable,
   waitable, and event-loop friendly. Blocking is a convenience wrapper.
3. **A data path with no allocation and few syscalls.** Per operation: one ring push,
   no heap, no lock on the uncontended path.
4. **Locality.** Same process and same host never cross a socket for the data.
5. **One failure model across backends**, with fallback that preserves the original
   operation's semantics.
6. **A backend interface small enough that shared memory is a few hundred lines.**
7. **Measurable.** Counters per transport and lane; a data-plane benchmark; fault
   injection without hardware.

### 3.4 Non-goals

- Run-time loadable transports. OmniKV ships a small number of backends behind build
  options.
- A policy rule engine, tenant QoS, or priority-slot rotation.
- Multi-hop path synthesis through relay nodes.
- A registration cache with memory monitors, until a benchmark shows it is needed.
- A dependency on SPDK or DPDK. The storage and DMA backends use `io_uring` and, if
  present, a copy-engine library, behind their own build options.
- Wire compatibility with Mooncake, UCX, or libfabric.

---

## 4. Recommended architecture

### 4.1 Overview

```
 ┌──────────────────────────────── Engine API ────────────────────────────────┐
 │ Submit · Poll · Wait · CompletionFd · Cancel · Release · ExecuteBatch      │
 │ RegisterMemory · PublishSegment · AddPeer                                   │
 └───────────────┬──────────────────────────────────────────┬─────────────────┘
                 │ caller thread                             │ cold path
 ┌───────────────▼─────────────── Core (transport-agnostic) ▼─────────────────┐
 │ Registry    MemoryDomain → Buffer; Segment (capability namespace);        │
 │             Peer + cached SegmentInfo (access descriptors per backend)    │
 │ Planner     classify → filter by capabilities → choose backend → lanes    │
 │ Op engine   op and slice state machines, retries, fallback, delivery      │
 │ Completion  per-batch remaining counter, eventfd, per-op results          │
 └───────────────┬───────────────────────────────────────────────────────────┘
                 │ one bounded MPSC ring per reactor; wake only if parked
 ┌───────────────▼──────────────── Execution ─────────────────────────────────┐
 │ Reactor 0 .. N-1   each owns: its lanes, a timer wheel, object caches      │
 │ Lane = one executor resource: a TCP connection, an RDMA QP, a copy context │
 └───────────────┬──────────────────────┬──────────────────┬─────────────────┘
                 │                      │                  │
 ┌───────────────▼──────┐ ┌─────────────▼────────┐ ┌───────▼───────┐ ┌────────┴──────┐
 │ local                │ │ shm                  │ │ tcp           │ │ rdma          │
 │ validated memcpy     │ │ mapped segment +     │ │ initiator +   │ │ granted       │
 │ (cudaMemcpy, DSA)    │ │ memcpy               │ │ responder     │ │ one-sided     │
 └──────────────────────┘ └──────────────────────┘ └───────────────┘ └───────────────┘
        later: io_uring (file segments)                 fault-injecting decorator wraps any backend
```

The split that matters: **backends execute slices; the core owns operations.** A backend
knows how to move bytes with absolute offsets over one lane and how to report what
happened. The core decides which backend and lane, splits operations, tracks progress,
retries, switches backends, and defines completion. TENT and NIXL hand a whole request
to one backend and let it slice internally or not at all; their failover re-executes the
whole request (§2.2, §2.6). OmniKV needs slice-level state for resumable fallback
(§7.6) and for spraying (§5.5), so that state lives in the core.

### 4.2 Concepts

The task statement asks for six distinctions. They map onto the design as follows.

| Concept | Type | What it is | What it is not |
|---|---|---|---|
| **Memory domain and buffer** | `MemoryDomain`, `Buffer` | The memory this process lets the engine touch, with per-backend local handles | Not a segment. A buffer becomes a segment only when published. |
| **Segment** | `Segment` | A published buffer in the capability namespace: `{segment_id, incarnation}` plus opaque access descriptors for each backend | Not addressable by pointer from a peer. Only the owner resolves handles in software; one-sided backends resolve them through access descriptors. |
| **Endpoint** | `Peer` | A remote engine instance: address, token, stable identity, host, and a versioned blob of per-backend connection descriptors | Not a connection. Connections are lanes owned by reactors. |
| **Transfer operation** | `Op`, `Batch` | One read or write between a local range and a remote handle; a batch is a set of ops with one completion | Not a frame and not a backend request. An op is split into slices; a backend sees slices. |
| **Transport backend** | `Transport`, `Lane`, `Slice` | A way to move a slice over a lane; a lane is one executor resource owned by one reactor | Not a protocol stack. The TCP backend has two roles, initiator and responder. |
| **Transfer capabilities** | `TransportCaps` | What a backend can do: directions, memory kinds, who executes, whether it needs registration, what a write completion means, slice limits | Not negotiated per connection beyond a version check; capabilities are static per backend, and liveness is tracked per peer. |
| **Execution and completion** | `Reactor`, `BatchHandle`, `OpResult` | Who runs what, and what a terminal status guarantees | Completion of a write is defined as "applied remotely" (§7.9), whatever the backend. |
| **Resource management** | windows, pools, slot map, timer wheel | Bounded capacity everywhere, with a typed status when it runs out | No unbounded queue, no implicit growth. |

### 4.3 Core interfaces

Pseudocode. Names are proposals; types are abbreviated.

```cpp
namespace omnikv::transfer {

// ---- Memory ------------------------------------------------------------------
enum class MemoryKind : uint8_t { kHost = 0, kHostPinned, kFile, kCuda };   // last two: phase D

struct Buffer {                        // one contiguous registration, owned by its MemoryDomain
    void*     base;
    uint64_t  length;
    MemoryKind kind;
    int       numa_node;               // -1 if unknown
    uint32_t  flags;                   // kMayStage: the engine may copy through bounce buffers
    std::atomic<uint32_t> pins;        // in-flight ops that reference this buffer
    void*     tctx[kMaxTransports];    // backend-private local handle, or null
};

class MemoryDomain {
  absl::StatusOr<Buffer*> Register(void* base, uint64_t length, MemoryKind, RegisterOptions);
  absl::Status            Deregister(Buffer*);          // kBusy while pins != 0
  Buffer*                 Find(const void* addr, uint64_t length) const;   // covering buffer, or null
};

// ---- Segments: the capability namespace, owner side ----------------------------
struct Segment {                        // a published Buffer
  uint32_t    segment_id;
    uint64_t    incarnation;
  Buffer*     buffer;
  std::string access[kMaxTransports];   // opaque descriptor a peer needs to reach this segment
};
// SegmentTable (existing, segment_table.h) remains the validator. It gains
// lookup by segment_id and returns a pointer to the live Segment.

// ---- Peers ----------------------------------------------------------------------
struct PeerInfo {                       // comes from the control plane (today: EndpointProto)
  std::string address;                  // "host:port"
  std::string auth_token;
  std::string instance_id;              // worker name; stable across restarts
  std::string host_id;                  // for same-host detection; empty if unknown
  std::string access;                   // versioned TLV blob of per-backend descriptors
};

// ---- Operations -------------------------------------------------------------------
enum class OpCode : uint8_t { kRead, kWrite };     // relative to the initiator

struct RemoteRef {                      // exactly one is set
  PeerId   peer;       Handle handle;   // remote capability        (kRemote, kHost)
  Segment* segment;    uint64_t offset; // local published segment  (kLocal)
};

struct OpDesc {
  OpCode    op;
  void*     local;                      // caller memory, pinned until the op is terminal
  Buffer*   local_buffer;               // optional; null means "unregistered"
  uint64_t  length;
  RemoteRef remote;
  uint8_t   priority;                   // 0 = latency class, 1 = bulk class
  uint8_t   hint;                        // kAny, or a TransportId to pin (tests, diagnostics)
};

struct OpResult {
  Status    status;                     // §7.1
  uint64_t  bytes_done;
  uint8_t   attempts;
  uint8_t   last_transport;
  bool      uncertain;                  // a WRITE may have been applied remotely
};

struct SubmitOptions { absl::Time deadline; uint32_t max_attempts = 3; };

struct BatchHandle { uint32_t slot; uint32_t generation; };   // a slot-map handle, never a pointer

class Engine {
 public:
  static absl::StatusOr<std::unique_ptr<Engine>> Create(const EngineOptions&);

  // Memory and segments (owner side).
  absl::StatusOr<Segment*> PublishSegment(Buffer*, PublishOptions);
  absl::Status             UnpublishSegment(Segment*);      // later access fails kFenced

  // Peers. Idempotent; feeds the planner and the lane pools.
  absl::Status AddPeer(const PeerInfo&, PeerId* out);
  absl::Status RemovePeer(PeerId);

  // Transfers.
  absl::StatusOr<BatchHandle> Submit(absl::Span<const OpDesc> ops,
                                     absl::Span<const SubmitOptions> opts);
  BatchProgress  Poll(BatchHandle, absl::Span<OpResult> out);   // never blocks, no side effects
  absl::Status   Wait(BatchHandle, absl::Duration timeout);     // optional spin, then eventfd
  int            CompletionFd(BatchHandle);                     // for the caller's event loop
  void           Cancel(BatchHandle, absl::Span<const uint32_t> ops = {});
  absl::Status   Release(BatchHandle);                         // after terminal; unpins buffers

  // Compatibility wrapper over Submit, Wait, Release. Keeps today's call sites working.
  absl::Status ExecuteBatch(absl::Span<const Request>, absl::Span<Result>, uint32_t deadline_ms);
};

}  // namespace omnikv::transfer
```

Contract, stated once because everything else depends on it [I]:

1. `Submit` never blocks on I/O. It may allocate a batch slot, plan, and push to rings.
   It returns `kOverloaded` for an op that cannot be admitted, before starting it.
2. From `Submit` until the op is terminal **and observed** (`Poll` reports it, or `Wait`
   returns), the engine may read or write `local`. After that it never touches it.
3. Terminal states are monotonic. An op reported `kCompleted` stays `kCompleted`.
4. For `kWrite`, `kCompleted` means the bytes are applied in the destination (§7.9).
5. `Release` on a non-terminal batch returns `kBusy` and changes nothing.

**Decision D4: asynchronous API with slot-map handles; the blocking call kept as a
wrapper.**
- *Motivation:* P8 and P21. Threads are the only concurrency unit today, and each batch
  costs a parked thread and an eventfd.
- *Alternatives:* (a) keep `ExecuteBatch` and add callbacks; (b) a future-like per-op
  handle; (c) the design above.
- *Trade-offs:* callbacks run on reactor threads and constrain what they may do. Per-op
  futures allocate and need lifetime rules. A batch with a pollable result array is the
  cheapest: one counter and one eventfd per batch, none per op.
- *Implementation implications:* `BatchState` becomes a slot in a fixed-size table with
  a generation counter; `Store::PutBatch` and `GetBatch` keep their shape through the
  wrapper; the Python SDK gains a true `submit`/`poll` pair later without changing the
  engine.

### 4.4 Backend interface

```cpp
using TransportId = uint8_t;                        // index into the engine's table, at most 8

enum class Delivery : uint8_t { kApplied, kNeedsBarrier };   // meaning of a backend-local WRITE completion

struct TransportCaps {
  bool     read, write;                 // directions
  bool     owner_executed;              // tcp: the peer's software executes and validates
  bool     needs_local_registration;    // rdma: the local buffer needs a backend handle
  uint32_t local_kinds, remote_kinds;   // bitmasks over MemoryKind
  Delivery write_delivery;
  uint32_t max_slice;                   // tcp 1 MiB (frame limit), rdma 1 MiB, local and shm: whole op
  uint32_t min_split;                   // never spray below this; default 256 KiB
  uint32_t align;                       // slice alignment: rdma 64 KiB, file 4 KiB, others 1
  uint32_t base_latency_ns;             // warm, one-way; a starting value for the planner
};

struct Slice {                          // one contiguous chunk with absolute offsets
  Op*       op;
  uint64_t  offset, length;             // position within the op
  void*     local;                      // local + offset
  uint32_t  lane_slot;                  // backend-private word
  std::atomic<uint8_t> state;           // kQueued, kPosted, kDone, kUncertain, kFailed
  Slice*    next;                       // lane queue linkage
};

class Transport {                       // one object per backend
 public:
  virtual absl::Status        Init(Engine*, TransportConfig) = 0;
  virtual const TransportCaps& Caps() const = 0;

  // Cold path. Any thread. Called by the engine, never from a reactor loop.
  virtual absl::Status        OnRegister(Buffer*) = 0;         // sets buffer->tctx[id]
  virtual void                OnDeregister(Buffer*) = 0;
  virtual std::string         DescribeSegment(const Segment&) = 0;          // opaque descriptor
  virtual absl::Status        AdvertisePeer(Peer&, absl::string_view access) = 0;
  virtual absl::Status        BindRemote(Peer&, const Handle&, RemoteSlice* out) = 0;

  // Lane lifecycle. The engine assigns the reactor.
  virtual absl::StatusOr<Lane*> OpenLane(Peer&, Reactor*) = 0;   // may connect asynchronously
  virtual void                CloseLane(Lane*) = 0;             // fails every posted slice first

  // Execution. Reactor thread of the lane only.
  virtual void                Post(Lane*, Slice* head) = 0;     // append to the lane queue
  virtual int                 Progress(Lane*, int budget) = 0;  // sockets, CQs; reports through
};                                                             // engine::SliceDone(slice, status, bytes)
```

`RemoteSlice` is what `BindRemote` produces: for `tcp`, the handle subrange itself; for
`shm`, a mapped pointer plus length; for `rdma`, remote address, key, and length. The core
never looks inside it.

**Decision D1: the core splits operations into slices and owns their state; backends
execute slices over one lane.**
- *Motivation:* resumable fallback needs to know which byte ranges are done (§7.6);
  spraying needs slices small enough to spread (§5.5); `bytes_done` needs slice accounting.
- *Alternatives:* (a) request-level interface as in TENT and NIXL, with slicing inside
  each backend; (b) frame-level interface as today.
- *Trade-offs:* (a) makes every backend re-implement slicing and makes failover
  all-or-nothing. (b) exposes protocol details in the core. The slice is the smallest
  unit that all three backends can share.
- *Implementation implications:* slice objects come from a per-batch arena sized at
  `max_slices` (§6.6); TCP frames are slices by construction (the existing 1 MiB chunk);
  `local` and `shm` use one slice per operation.

**Decision D2: transports are registered at compile time behind build options.**
- *Motivation:* TENT, the system with the most transports, is compile-time too (§2.2).
  A store has two or three backends. Run-time loading adds ABI and packaging surface for
  no benefit here.
- *Alternatives:* `dlopen` plugins as in NIXL (§2.6).
- *Trade-offs:* a deployment must pick backends at build time. That is already the
  project's policy for accelerations (`requirements.md` §2).
- *Implementation implications:* `OMNIKV_WITH_RDMA`, `OMNIKV_WITH_IOURING`, and
  `OMNIKV_WITH_CUDA` options; a `fault` decorator backend compiled only in tests
  (§4.8).

**Capabilities.** Six booleans plus limits (TENT's matrix, §2.2) and one bitmask per
side (NIXL's, §2.6) are both enough. OmniKV uses one struct with the facts the planner
needs and nothing a provider framework would want.

### 4.5 Data structures

| Structure | Lives in | Guarded by | Notes |
|---|---|---|---|
| `Buffer`, `Segment` | `MemoryDomain` | domain mutex for register and publish; immutable afterwards except `pins` | |
| `SegmentTable` | engine | `absl::Mutex`, reader-heavy (existing) | gains `Find(segment_id) → Segment*` |
| `Peer` | engine | refcount; immutable fields after `AddPeer` | holds per-backend connection state and the cached `SegmentInfo` |
| `SegmentInfo` | `Peer` | per-peer mutex on insert; immutable after | `{segment_id, incarnation, size, kind, access[]}`; keyed by `(segment_id, incarnation)` |
| `Lane` | reactor | its reactor only | `inflight_bytes` and `oldest_queued_ns` are atomics so the planner can read them from any thread |
| `BatchState` | slot table | slot generation; per-op atomics | fixed capacity (default 4096); overflow is `kOverloaded` at `Submit` |
| `Op`, `Slice` | batch arena | owning reactor, except the atomic `state` and `bytes_done` | no heap allocation |
| Timer wheel | reactor | its reactor only | millisecond resolution, 4096 slots, three levels not needed for deadlines under 65 s |
| MPSC ring | reactor | lock-free, bounded (4096 entries) | producer: any thread; consumer: the reactor |

### 4.6 How each scenario executes

**Intra-process (`local` backend).**

```
Submit:   remote.segment is a live local Segment
Plan:     class kLocal → transport local; validate incarnation and bounds here (initiator side)
          one slice; align 1
Execute:  on the caller thread if length ≤ inline_local_threshold (default 64 KiB):
            memcpy, op terminal before Submit returns
          else on a reactor
Complete: kWrite is applied by definition: the copy is done
```

Cost: no syscall, no network. 4 KiB costs on the order of the copy itself (28 ns [M])
plus engine overhead (to be measured, B4). This removes a 91 µs round trip from every
same-process transfer in the test and benchmark topologies, and from deployments that
embed the SDK in the worker.

**Intra-node, two processes (`shm` backend).**

```
Owner:        PublishSegment → memfd_create, ftruncate(segment size), mmap
              access descriptor = {shm name, incarnation, size}
Control plane: carries the descriptor (EndpointProto.access / a new per-segment field)
Initiator:    AddPeer / SegmentInfo → mmap(MAP_SHARED) the peer's segment; cache by
              (peer, segment_id, incarnation)
Op:           class kHost → transport shm; validate handle against SegmentInfo
Execute:      memcpy(mapped_base + offset, local, length) on a reactor
Complete:     kWrite is applied: coherent shared memory
```

Concurrency is safe because the master's allocator never assigns overlapping ranges
and the initiator only touches the range named by its handle. When the owner
unpublishes (or restarts with a new incarnation), the initiator's cached `SegmentInfo`
no longer matches the handle's incarnation and the op fails `kFenced` locally; the
mapping is dropped on peer removal or incarnation change. This is Mooncake's upstream
design (§2.3), with validation added on the initiator.

**Cross-node, TCP (`tcp` backend).** The existing protocol and responder, behind the new
interface. The initiator side turns slices into `WRITE_REQ` or `READ_REQ` frames and
completes them from `WRITE_ACK`, `READ_DATA`, and `READ_EOF`. The responder is unchanged
in principle (validate, then copy into or out of the segment) and gains deadlines,
admission limits, and zero-copy receive (§6.9). `owner_executed` is true and `write_delivery`
is `kApplied`.

**Cross-node, RDMA (`rdma` backend): granted one-sided operations.**

```
Initiator                                        Owner (responder)
  |--- REQ {handle, op, length, op_id} ------------>| validate: segment, incarnation, bounds
  |<-- GRANT {addr, key, length} -------------------| (or FENCED / OUT_OF_RANGE)
  |=== RDMA WRITE or READ, slices in WR chains ====>| NIC places bytes at absolute offsets
  |--- SEND {DONE, op_id} ------------------------->| ordered after the WRITEs on the QP
  |<-- local completion of the SEND                 | release the grant
  op terminal: kCompleted (applied)                  |
```

The grant step is what keeps the capability model intact on a one-sided transport. The
owner still validates every handle in software, the grant doubles as flow control (the
initiator may touch only what was granted), and the trailing `SEND` gives delivery
confirmation. The grant exchange costs one round trip per operation (microseconds on
RDMA [A]), negligible against a 4 MiB slice. Control messages first ride the TCP lane
between the same peers (milestone C1) and move to an RDMA message queue pair later
(milestone C2), so that the first RDMA milestone needs no second protocol.

**GPU memory (phase D, gated).** `MemoryKind::kCuda` buffers are served by the `local`
backend through a device copy (`cudaMemcpyAsync` on a reactor-owned stream, completion
polled with an event, as Mooncake's NVLink transport does, §2.3) and by network backends
through a staging plan: a reactor-owned pinned pool, device-to-host copy of a chunk,
then the chunk goes out while the next chunk is copied. TENT calls this path synthesis
and implements it with a proxy (§2.2); OmniKV needs only this one, two-stage form.

**Storage (phase D, gated).** A `kFile` buffer names `{fd, offset, length}`. The
`io_uring` backend moves data between a host buffer and a file buffer locally: it prepares
SQEs when slices are posted and submits and reaps once per reactor iteration (the SPDK
pattern, §2.7). The backend publishes `align = 4 KiB`, so the core splits file-bound
operations on block boundaries and the master's allocator for a storage segment must
hand out block-aligned slices. A file buffer on a remote peer is reached by sending the
owner an ordinary request; the owner's responder executes it with its own `io_uring`
backend. `SPDK` can replace `io_uring` later behind the same interface if a benchmark
justifies the dependency.

### 4.7 Capability addressing and what each transport can promise

**Decision D3: keep capability addressing; put validation where the software runs.**
- *Motivation:* the project's security floor is "no byte is touched unless the handle
  resolves" (`protocol.md` §4.4). One-sided transports have no software on the owner in
  the data path, so the rule cannot hold there in its original form.
- *Alternatives:* (a) allow raw addresses for RDMA, as Mooncake, NIXL, UCX, and
  libfabric do; (b) two-sided RDMA only, where the owner copies; (c) granted one-sided
  operations.
- *Trade-offs:* (a) gives up fencing: a stale handle written one second late corrupts
  whichever object now owns the slot. (b) keeps validation but costs the owner a copy per
  write and loses RDMA's main advantage on the write path. (c) keeps validation, flow
  control, and delivery confirmation, and pays one control round trip per operation.
- *Implementation implications:* the responder needs a grant table (bounded; entries
  expire with the operation deadline); the handshake must carry the RDMA descriptors
  (§4.8).

What each backend guarantees:

| Backend | Who validates the handle | What enforces the range | Fencing on restart |
|---|---|---|---|
| `tcp` | owner, in software, before any copy (existing) | the owner's code | incarnation check; `kFenced` |
| `local` | initiator, against its own `SegmentTable` | the initiator's code | incarnation check |
| `shm` | initiator, against cached `SegmentInfo` | nothing beyond the mapping: a peer with the mapping can write the whole segment | a new incarnation is refused locally; the mapping is dropped |
| `rdma` | owner, before granting | nothing beyond the memory region: a peer with the key can access the region | a new registration invalidates the old key [A] |

This is an explicit, documented weakening for `shm` and `rdma`: an authenticated cluster
member that holds a segment's descriptor can reach the whole segment, not only the
handles it was given. It matches the threat model, which trusts authenticated members
(`requirements.md` §2, §7 non-goal 4), and the rule "no byte is touched unless the handle
resolves" continues to hold for every handle the engine itself acts on. The alternative
with stronger isolation is per-object memory registration, whose cost UCX models
explicitly (§2.4) and which is not worth paying for a cache.

### 4.8 Wire and handshake changes

Protocol version 2. Additive; a v1 peer is refused with `UNSUPPORTED_VERSION` as today.

| Change | Why |
|---|---|
| Handshake request and response gain a TLV list: `{transport_id, opaque bytes}` | carries RDMA and shared-memory descriptors once per connection instead of per replica |
| `max_frame_size` in the response is honored; the client uses `min(local, remote)` | P19 |
| `deadline_ms_remaining` is enforced by the responder: a stream past its deadline is dropped and answered with `TIMEOUT` | P9, F20 |
| `CANCEL` is sent by the engine and honored by the responder (drop stream, free queued sends) | P8 |
| New status use: `OVERLOADED` as a stream reply when the responder's stream table is full | P10 |
| A `PING`/`PONG` frame pair on idle connections | P7 |

No frame layout changes are needed for the data frames. `READ_DATA` stays ordered within
a stream; spraying happens across lanes, and each lane's stream is ordered by TCP.

### 4.8.1 Testing without hardware

The development host has no RDMA device. Two mechanisms make the RDMA and failure paths
testable anyway [I]:

- A **`fake_rdma` backend** with the same control flow as `rdma` (grant exchange, slice
  posting, delivery barrier, lane teardown) whose data plane is a `memcpy`. It runs in
  CI and exercises every state in §7.
- A **fault decorator** that wraps any backend and injects, at configurable points,
  slice failures, lost completions, delayed posts, and lane death. TENT ships the same
  idea (`include/tent/transport/fault_proxy/fault_proxy_transport.h:50-53` ✓, reached
  only through a test hook, `include/tent/runtime/transfer_engine_impl.h:386-391` ✓).

---

## 5. Transfer path selection

### 5.1 Inputs

| Input | Where it comes from | Freshness |
|---|---|---|
| Operation length, direction, priority, hint | `OpDesc` | per operation |
| Target class: local, same host, remote | a local `Segment` pointer, or `Peer.host_id` compared with this process's `host_id` (computed once per peer) | static per peer |
| Local memory kind; is the range registered | `Buffer` lookup | per buffer |
| Backend capability for the pair | `TransportCaps`: direction, `local_kinds`, `remote_kinds`, `needs_local_registration` | static |
| Backend state for this peer | lane pool: open, connecting, paused by the breaker (§6.5) | live |
| Lane load | `Lane::inflight_bytes`, `Lane::oldest_queued_ns` (atomics) | live |
| Lane quality | `bw_hat` per lane: a configured default, refined by measurement | seconds |
| Setup cost | per backend, for a lane that is not open yet | static, optionally measured |
| Topology | optional table lane → NUMA node, PCIe root | static |

### 5.2 Procedure

```
Plan(op):                                        // caller thread; no allocation, no syscall, no lock
  1. CLASSIFY  target ∈ { kLocal, kHost, kRemote }
  2. FILTER    C = [ t in ORDER[target] if Usable(t, op) ]
       Usable(t):  t supports the direction
                and kind(local)  ∈ t.local_kinds
                and kind(remote) ∈ t.remote_kinds
                and breaker(peer, t) is not paused
                and (not t.needs_local_registration or buffer is registered or staging is allowed)
  3. CHOOSE    the first backend in C whose estimate (5.3) is not worse than the next
               candidate's by more than the cold-start factor; a hint pins a backend
  4. SLICE     n = ceil(L / t.max_slice), rounded to t.align; n = 1 if L < t.min_split
  5. LANES     small (n == 1): lane = argmin over open lanes of est(lane, L)
               large:          for each slice, the lane that minimizes est(lane, slice)
                               after the slices already assigned (greedy spread)
  6. BIND      tcp, shm: cached lookup of the remote descriptor
               rdma: a grant request, issued by the reactor (§4.6)

  est(lane, l) = setup(lane) + base_latency + (inflight + queued + l) / bw_hat
                 inflight and queued are read from the lane's atomics;
                 setup(lane) is 0 for an open lane and the backend's setup cost otherwise.
```

`ORDER` is the static rule table:

| Class | Preference order | Reason |
|---|---|---|
| `kLocal` | `local` | a copy is the whole transfer |
| `kHost` | `shm`, `tcp` | shared memory: 20 GB/s and no round trip, against 2.5 GB/s and 91 µs [M] |
| `kRemote` | `rdma`, `tcp` | RDMA when it is up and the memory is registered; TCP is always available |

`ORDER` is configuration. A deployment without RDMA, such as the development host, has
`ORDER[kRemote] = [tcp]` and the planner reduces to a lane choice.

### 5.3 Cold start and steady state

The planner does not treat "RDMA" or "TCP" as a fixed winner. It compares estimates, and
the estimate of a lane that does not exist yet includes what it costs to create.

**Decision D5: a static class table, plus a closed-form estimate for lanes that
includes setup cost; measurement is optional and only refines bandwidth.**
- *Motivation:* the cheapest path depends on the target (which segment) and on the
  operation (its size), so the choice cannot be made once per endpoint as UCX and
  libfabric do (§2.4, §2.5). But a learned model is not justified either: TENT's
  telemetry-driven selection is disabled by default in its own tree (§2.2).
- *Alternatives:* pure static rules; a learned cost model; the hybrid above.
- *Trade-offs:* static rules cannot say "RDMA is cold right now". A learned model brings
  tuning and misprediction under bursts. The hybrid is deterministic for the class and
  load-aware within a class.
- *Implementation implications:* each backend supplies `base_latency_ns`, `setup_cost_ns`,
  and a default bandwidth in its `TransportConfig`; `bw_hat` starts there.

### 5.4 RDMA is not always faster than TCP

The following is analysis, to be confirmed by B6 and B7. Assumptions are marked.

**Warm path, registered memory.** A small RDMA operation completes in a few
microseconds [A]; a small TCP operation costs a kernel round trip, about 91 µs on
loopback [M] and assumed 50–100 µs on a LAN [A]. A 100 Gb/s NIC offers 12.5 GB/s against
2.54 GB/s for one loopback stream [M], and several rails multiply that [A]. RDMA also
removes the two kernel copies per byte. For a long-lived relationship with registered
memory, RDMA wins at every size.

**Cold path.** Opening a TCP lane is one connect and one handshake, on the order of
100–300 µs on a LAN [A]. Opening an RDMA lane means creating a queue pair, exchanging
connection state, and registering memory, from a few milliseconds upward [A]. With an
assumed 5 ms difference and 80 µs saved per small operation, RDMA repays its setup only
after about 60 operations, or about 60 MB of transfer time at 12.5 GB/s [I]. A process
that touches a peer fewer times than that is better served by TCP. The planner expresses
this without a rule: the estimate of the not-yet-open RDMA lane includes its setup, so
early operations go to the open TCP lane while the RDMA lane warms in the background.

**Unregistered memory.** A one-sided operation needs a registered local buffer or a copy
through a registered bounce buffer. A copy at 20 GB/s [M] costs about 50 ns per KiB:
about 200 µs for 4 MiB, against about 320 µs of wire time for 4 MiB at 100 Gb/s [I]. The
copy is negligible for small operations and material for large ones. Rule: use RDMA on
unregistered memory only at or above `rdma_unregistered_min_bytes` (default 1 MiB) and
only when a bounce buffer is free; otherwise use TCP. The alternative, registering the
caller's buffer on demand, is a Phase C experiment gated on B6, because registration
cost is the term UCX models most carefully (§2.4).

**Same host.** Shared memory has no cold-start caveat worth modeling: setting up the
mapping comes with the peer. It beats loopback TCP by about 8× on bandwidth and removes
the round trip [M].

**Same process.** A copy. Nothing else competes.

Expected order of magnitude per path, to be measured:

| Path | 4 KiB operation | Large transfer | CPU per byte | Caveat |
|---|---|---|---|---|
| `local` | well under a microsecond [A] | `memcpy` rate [M] | one copy | none |
| `shm` | a few microseconds [A] | `memcpy` rate [M] | one copy | whole-segment trust (§4.7) |
| `tcp` | about 100 µs [M on loopback] | 2.5 GB/s per stream [M on loopback] | two kernel copies | always available |
| `rdma` | about 5 µs [A] | line rate times rails [A] | posting and polling | registration, setup, hardware |

### 5.5 What selection costs

The selection runs on the caller's thread for every operation, so it has a budget.

- No allocation, no syscall, no lock. It reads a few atomics per lane.
- Small operation: classify (cached per peer), take the first usable backend, choose
  among at most eight open lanes. Target: under 200 ns [A], measured by B8.
- Large operation: at most 64 slices times at most 8 lanes, about 500 divisions, on the
  order of a microsecond [A]. Against at least 100 µs of wire time for a 256 KiB
  operation that is under 2%.
- When exactly one lane is open and none is connecting, scoring is skipped: the
  eRPC lesson of paying for control only under load (§2.7).

### 5.6 Static heuristics or a cost model

| Option | For | Against | Verdict |
|---|---|---|---|
| Static rules only (TENT's policy list, UCX's priority) | deterministic; easy to test; no misprediction | cannot express a cold RDMA lane or a backed-up lane | not enough alone |
| A learned cost model (the TENT paper) | adapts to the fabric | disabled by default in TENT's own tree; the EWMA puts 99% weight on the last sample; needs tuning; wrong under bursts | not for OmniKV |
| Static class table plus a closed-form lane estimate with configured defaults and optional measurement | deterministic class; load-aware lanes; nothing to train | defaults must be sane; measurement must not destabilize | **recommended** |

Measurement policy, when enabled:

1. Only operations of at least 256 KiB update `bw_hat`.
2. One sample per operation: bytes divided by completion time minus first post time.
   Because the sample includes queueing, it reads low under load.
3. `bw_hat = max(ewma(sample), largest of the last 16 samples)`, capped at the configured
   link rate. The window maximum stands in for TENT's peak-picking, without a probe. The
   EWMA is the per-round reference that keeps one sample from moving the estimate, the
   HPCC lesson (§2.8).
4. `bw_hat` influences lane choice and spreading only. It never changes which class or
   backend serves an operation, so a wrong estimate costs bandwidth, never correctness.

### 5.7 Topology and NUMA

- An optional static table maps a lane to a NUMA node and a PCIe root. When present, the
  estimate of a lane on another node than the local buffer is multiplied by a weight
  (default 5, between TENT's tier weights of 1.0, 5.0, and 10.0,
  `include/tent/transport/rdma/quota.h:294-297` ✓, which config can override,
  `src/transport/rdma/workers.cpp:125-131` ✓).
- Reactors may be pinned to CPUs by configuration; lanes are assigned to reactors by the
  table, or by peer hash.
- The development host has one NUMA node. This path is a no-op there and stays unvalidated
  until B11 runs on real hardware.

### 5.8 Knobs

| Knob | Default | Meaning |
|---|---|---|
| `order_local`, `order_host`, `order_remote` | `[local]`, `[shm, tcp]`, `[rdma, tcp]` | preference per class |
| `lanes_per_peer` | 4 | maximum open lanes per peer and backend |
| `express_lanes` | 1 | lanes per peer reserved for small operations |
| `small_op_bytes` | 64 KiB | below this an operation is "small" |
| `min_split` | 256 KiB | never spread an operation smaller than this |
| `max_slices_per_op` | 64 | upper bound on slices per operation |
| `rdma_unregistered_min_bytes` | 1 MiB | RDMA through a bounce buffer only above this |
| `bw_default_{tcp,rdma,shm}` | 2.5 GB/s, 12.5 GB/s, 20 GB/s | starting values for `bw_hat` |
| `setup_cost_ns_{tcp,rdma,shm}` | 200 µs, 5 ms, 0 | cold-lane penalty [A] |
| `telemetry` | on | whether `bw_hat` is refined by measurement |
| `prewarm` | on | open a lane of each preferred backend at `AddPeer` |

### 5.9 What is not decided at run time

- Backend preference per class. Static configuration.
- Slice sizes. Static per backend, adjusted only by the operation length.
- Spreading one operation across two backends at first submission. An operation uses one
  backend; a second one enters only through fallback (§7.6). This keeps completion
  semantics simple: one delivery rule per operation attempt.

---

## 6. Execution and resource management

### 6.1 Threads, queues, and the reactor loop

```
caller thread                             reactor (one of N)
-----------                               ------------------------------------------
validate ops, take a batch slot
plan (§5.2): backend, lanes, slices
ring_push(batch)  ───────────────────────► 1. drain the ring: attach slices to their lanes
if (parked.exchange(false))                  2. each ready lane, round-robin, byte budget:
  write(wake_fd)                    ◄────────     Progress(lane): read, write, poll; SliceDone
                                             3. timers: deadlines, idle, keepalive, backoff
                                             4. parked = true; epoll_wait(next timer or -1)
```

Rules:

- **One reactor owns a lane completely.** Its queues, its socket state, and its hardware
  queue are touched by that thread only. This is SPDK's per-thread contract (§2.7) and
  what the current design already does for sockets (`net.h:26-35`), extended to all
  backend state.
- **Callers never touch a lane.** They read two atomics per lane (`inflight_bytes`,
  `oldest_queued_ns`) and push one message per batch per reactor.
- **Wake only when parked.** The reactor publishes that it is about to sleep; a producer
  writes the wake eventfd only if it was. SPDK does the same in interrupt mode (§2.7).
- **No periodic tick.** `epoll_wait` blocks until an event or the next timer. The 10 ms
  tick of the current reactors (P18) is gone.
- **Planning is not scheduling.** Planning runs on caller threads and never on a reactor,
  and a reactor never does anything but execute and time. This is Caladan's separation
  (§2.8) in the form that fits a few threads.

**Decision D6: bounded MPSC ring per reactor, wake-on-park, reactor-owned lanes.**
- *Motivation:* P15 (a syscall per frame), P1–P2 (state shared across threads), P18.
- *Alternatives:* mutex plus `epoll_ctl` (today); a global queue; per-lane queues touched
  by callers.
- *Trade-offs:* a ring that is full must fail the submission with `kOverloaded`; that is
  the intended behavior, not a limitation.
- *Implementation implications:* the ring is a fixed array of 4096 entries; one push per
  batch per reactor, not per slice.

### 6.2 Completion

Three counters, in a hierarchy: slices remaining per operation, operations remaining per
batch, one eventfd per batch.

- `Poll` copies each op's status and `bytes_done` under acquire loads. It has no side
  effects (unlike TENT's polls, §2.2).
- `Wait` optionally spins for `spin_before_wait_us` (default 0, honoring "no busy-poll
  threads by default", N3), then blocks on the eventfd.
- `CompletionFd` lets the caller's event loop wait for many batches at once.
- An op's terminal status is written once, release order, after its last slice is
  accounted for.

### 6.3 State machines

```
Operation
  Queued ──► Posted ──► Confirming ──► Done(kCompleted)
    │          │  │          │
    │          │  │          └─ WRITE on a kNeedsBarrier backend: wait for the lane barrier
    │          │  └─ lane failed: its slices become Uncertain or Failed ─┐
    │          └──────────────────────────────────────────────────────┤
    │                                                               ▼
    │                                                       Replan (§7.6): next candidate,
    │                                                       same deadline, budget − 1
    └─ cancel, or deadline passed ──► Done(kCanceled | kTimeout)

Slice
  Queued ──► Posted ──► Done
    │          │
    │          └─ lane torn down ──► Uncertain     may have been applied or copied
    └─ never left the queue ──► Failed             definitely not executed
```

A slice in `Done`, `Failed`, or `Uncertain` is never posted again on its old lane. Only
the core may move an `Uncertain` or `Failed` slice back to `Queued`, during a replan.

### 6.4 Buffer ownership and lifetimes

| Resource | Pinned by | Released when |
|---|---|---|
| The caller's `local` range | the operation | the op is terminal and the caller has observed it (`Poll` or `Wait`); `Release` unpins |
| A registered `Buffer` | `pins`, one per operation | the op is terminal |
| Segment bytes referenced by zero-copy sends (responder) | the lane's send queue | all sends are written, or the stream deadline drops the stream |
| A bounce buffer | the slice | the send or copy completes |
| A `BatchState` slot | the batch handle | `Release` |

The invariant behind §4.3 item 2: an operation becomes terminal only after every one of
its slices has left its lane. A backend reports a slice done; the core decrements the
lane's reference; the last one closes the operation. `Deregister` of a buffer with pins
fails `kBusy`. The same rule appears in libfabric's registration cache, NIXL's refusal to
release an in-flight handle, and SPDK's unregister contract (§2.5, §2.6, §2.7).

### 6.5 Connection and registration caching

**Lane pool, per peer and backend.**

- Lanes open on demand; the first operation to a peer opens one. More open when every
  open lane has more than half its window in flight. At most `lanes_per_peer`.
- `prewarm` opens a lane of each preferred backend when `AddPeer` is called, so the cold
  cost is paid before the first operation.
- Idle lanes close after `lane_idle_ms` (default 60 s).
- Teardown is two-phase: the lane is marked failed, its posted slices are failed
  synchronously, and the resources are freed only after the hardware has drained them.
  Upstream Mooncake added exactly this for RDMA endpoints (§2.3).
- Connecting is asynchronous and never blocks a submitter. Operations that choose a
  connecting lane wait in its pending queue.

**Circuit breaker, per peer and backend.** Consecutive lane failures within a window
(default 3 in 5 s) pause the pair for a cooldown that doubles from 1 s to 30 s. A paused
pair is skipped by the filter in §5.2; the first operation after the cooldown is a trial
that reopens the lane. This is TENT's rail breaker (§2.2) with one state per pair instead
of per rail.

**Memory registration.** Explicit, through `MemoryDomain::Register`. Lazy registration
and a cache are deferred until B6 shows that registering on demand matters. If added, the
cache is an interval map per backend with reference counts, invalidated only by
`Deregister`; OmniKV's buffers are explicit, so the memory monitors libfabric needs
(§2.5) are not required.

### 6.6 Buffer pooling and the zero-allocation path

| Object | Source | Steady state |
|---|---|---|
| `BatchState` | slot table: a fixed array with generation counters | no heap |
| `Op`, `Slice` | a per-batch arena from a size-class freelist | no heap |
| Frame headers | a 64-byte scratch per connection and a rotating set of 16 small frames for ACK, EOF, PING (eRPC's control-frame ring, §2.7) | no heap |
| iovec arrays | the reactor's stack | no heap |
| Backend bookkeeping | per-reactor caches, refilled in bulk (DPDK's mempool cache, §2.7) | no heap |

Enforced by an allocation-counting test (N9) and by a counter in the benchmark (B5).

### 6.7 NUMA-aware execution

Optional and off by default. Reactors may be pinned to CPUs; bounce pools are allocated
on the reactor's node; lanes follow the topology table of §5.7. The development host
cannot validate any of it, so the code path must be a no-op there.

### 6.8 Concurrent transfers, backpressure, and fairness

Every queue has a bound and a typed outcome.

| Bound | Default | When exceeded |
|---|---|---|
| Batch slots | 4096 | `Submit` fails `kOverloaded` for the batch |
| Reactor submission ring | 4096 entries | same |
| Bytes waiting per lane (`lane_pending_bytes`) | 32 MiB | the op is not admitted on that lane |
| Bytes in flight per lane (`lane_window_bytes`) | 8 MiB | slices wait in the lane's pending queue and are posted as completions free window |
| Streams per responder connection | 256 | reply `OVERLOADED` |
| Zero-copy segment bytes referenced per responder stream (`send_window_bytes`) | 4 MiB | later chunks are queued only as earlier ones are written |
| Stream lifetime at the responder (`send_deadline`) | 30 s | the stream is dropped and its references released |

Admission at `Submit` tries the lanes of the chosen backend, then the next backend, and
fails the operation with `kOverloaded` only if none can admit it. No connection is ever
closed for backpressure. Compare P3 and P10.

The lane window bounds in-flight bytes rather than rate, which is HPCC's argument for
tolerating delayed feedback (§2.8). It also bounds the queueing delay a new operation can
meet on a lane: 8 MiB at 2.5 GB/s is about 3 ms [I].

**Small operations versus bulk.** A TCP connection is byte-ordered, so a small operation
that lands behind megabytes of bulk on the same connection waits for all of it. The
planner's estimate already steers small operations toward the least loaded lane. Two
rules finish the job:

1. `express_lanes` lanes per peer accept only small operations (at most
   `small_op_bytes`, or `priority == 0`).
2. A bulk operation may borrow an express lane only if that lane has been idle for at
   least 1 ms, so reserving a lane does not strand bandwidth when no small operations
   are running.

Homa's result that shortest-first can slow the largest messages by two orders of
magnitude (§2.8) is why the reservation is by lane and not by preempting queued work:
bulk slices, once posted, are never delayed. Caladan's rule that best-effort work never
preempts latency-critical work is the same principle (§2.8).

**Overload signal.** Each lane records when its oldest queued slice arrived. That age,
not the queue length, is exported as the lane's load and is what the estimate in §5.2
turns into waiting time. This is the dwell-time signal of Shenango and Caladan (§2.8).

**Decision D8: bounded capacity with typed `kOverloaded`; never disconnection.**
- *Motivation:* P3, P6, P10; `protocol.md` §4.5 and F22 as documented but unimplemented.
- *Alternatives:* closing the connection (today); unbounded queues; blocking the
  submitter.
- *Trade-offs:* a caller must handle `kOverloaded` per operation. The Store already has
  per-object statuses and a retry budget (`failure-model.md` §3).
- *Implementation implications:* the per-lane window and pending cap live in the lane;
  the responder needs a stream table with a cap and a deadline per stream.

### 6.9 The TCP data path, changed

| Today | New | Problem |
|---|---|---|
| Payload: kernel → 64 KiB stack buffer → heap `recv_buf_` → `memcpy` to destination | Header into a 64-byte scratch; body read directly into the destination range (responder: into the segment; initiator: into the caller's buffer) | P14 |
| `epoll_ctl` on every frame, from the submitting thread under `mu_` | `epoll_ctl` only when a lane's queue goes from empty to non-empty or back | P15 |
| One `Enqueue` per chunk, each with a heap header | One `writev` per flush over up to 32 slices, headers from scratch buffers; flushed at the end of the reactor iteration at the latest | P15, P17 |
| `read` until `EAGAIN` on one connection | A per-lane read budget per iteration (512 KiB), then the next lane | P16 |
| `epoll_wait` with a 10 ms timeout | `epoll_wait` until an event or the next timer | P18 |
| Responder state behind a mutex shared with the client class | Responder lane state is reactor-private; no lock on the data path | P16 |
| WRITE `memcpy` inline under the connection mutex | WRITE `memcpy` inline, reactor-private, after a zero-copy receive into the segment | P14, P16 |

What stays: 1 MiB frames, self-contained chunks with absolute offsets, the last-chunk
`WRITE_ACK`, `TCP_NODELAY`, and the token handshake.

**Decision D9: zero-copy receive and epoll interest by transition.**
- *Motivation:* on loopback the engine competes with a 2.5 GB/s ceiling and a 91 µs round
  trip [M]; every copy and syscall per operation is overhead on top of both.
- *Alternatives:* keep the staging buffer and `memcpy` (simpler parser: one contiguous
  buffer for all frames).
- *Trade-offs:* the parser must handle a header split across reads and must know the
  destination before the body arrives. The current protocol already puts the fixed-size
  header and handle ahead of every body, so both hold. Frames that carry no destination
  (handshake, status) still go through scratch.
- *Implementation implications:* none for the wire format. The receiving code changes
  from "accumulate, parse, copy" to "read header, parse, read body into destination".

**Decision D7: per-operation deadlines, cancel, and stream-level failure isolation.**
- *Motivation:* P3, P4, P8, P9. A deadline that closes a shared connection is not a
  deadline; it is an outage.
- *Alternatives:* keep the batch deadline (today); per-connection timeouts only.
- *Trade-offs:* a per-reactor timer wheel and a `CANCEL` frame. Both are standard parts.
- *Implementation implications:* a stream that times out is dropped on the initiator,
  the responder is told, and other streams on the connection continue.

---

## 7. Reliability and failure handling

### 7.1 Status model

`wire::Status::kFailed` today covers two different situations (a connection that was
never established and an I/O error after bytes moved) and both map to one domain code
(`transfer_engine.cc:413-414`). The new model separates them and adds the facts a caller
needs to decide what to do next.

| Status | Meaning | Engine retries | Store action (`failure-model.md` §3) |
|---|---|---|---|
| `kCompleted` | All bytes done. For a WRITE, applied in the destination (§7.9). | — | commit |
| `kTimeout` | The deadline passed first. `bytes_done` may be below the length. | No budget left | read: next replica; write: abort |
| `kCanceled` | Canceled by the caller | No | surface |
| `kPeerUnreachable` | No lane could be established, or the peer reset the connection while nothing of this attempt was in flight | Yes, within budget | retry or fail over |
| `kTransportError` | An I/O error after bytes were in flight | Yes, within budget; otherwise surfaced | fail over or abort |
| `kFenced` | The owner refused: segment unknown or incarnation stale | No | re-lookup once |
| `kOutOfRange` | The owner refused: the range exceeds the segment | No | surface |
| `kAuthFailed` | The handshake was refused | No | surface |
| `kMalformed` | Protocol violation | No | surface |
| `kOverloaded` | Not admitted, locally or by the responder | Yes, after backoff | back off, retry |
| `kNotSupported` | No backend serves this pair of memory kinds | No | surface |
| `kInternal` | Engine defect | No | surface |

`OpResult.uncertain` is true when a WRITE failed after at least one of its slices was
posted on a lane that then failed without confirming it: the destination may hold part or
all of the bytes. The flag never changes the status; it tells the caller that a retry is
a replay, not a first attempt.

### 7.2 Timeouts

| Timer | Where | Default | On expiry |
|---|---|---|---|
| Operation deadline | initiator | 5 s (today's default) | op → `kTimeout`; `CANCEL` sent on its lanes |
| Connect deadline | initiator | 1 s [A] | lane failed; op replans or fails `kPeerUnreachable` |
| Stream deadline | responder | the frame's `deadline_ms_remaining`, plus 1 s | stream dropped, references released, reply `TIMEOUT` |
| Send deadline | responder | 30 s (upstream Mooncake's value, §2.3) | stream dropped |
| Keepalive | both sides | idle 30 s → `PING`; no `PONG` within 10 s → close | connection closed; its streams fail `kPeerUnreachable` |
| Retry backoff | initiator | 0, 1 ms, 4 ms, 16 ms | schedule a replan |
| Breaker cooldown | initiator | 1 s, doubling to 30 s | half-open trial |
| Lane idle | initiator | 60 s | close the lane |

The operation deadline is absolute and on the monotonic clock. It is never extended by a
retry or a fallback. For a WRITE it is additionally bounded by the put lease (§7.5).

### 7.3 Retries

| Outcome of an attempt | Retry on another lane | Retry on another backend |
|---|---|---|
| `kPeerUnreachable` (connect failed, reset before any byte in flight) | yes | yes |
| `kTransportError` (bytes were in flight) | yes | yes |
| `kOverloaded` | after backoff | after backoff |
| `kTimeout` | no | no |
| `kFenced`, `kOutOfRange`, `kAuthFailed`, `kMalformed`, `kCanceled` | no | no |

Budget: `max_attempts` (default 3, TENT's value, §2.2), counted per operation across
lanes and backends, and always subordinate to the deadline.

### 7.4 Partial completion

- `bytes_done` counts fully completed slices and is monotonic.
- A READ resumes: completed slices are kept, the rest is re-executed, on any backend that
  can reach the replica. Replicas of an immutable object are identical, so the remainder
  may also come from another replica.
- A WRITE re-executes only the slices that are not confirmed.
- The Store's failover re-reads whole objects today (`store.cc:240-303`). With
  `bytes_done` it can finish the remainder instead. That is a Store change, listed for
  the owner in §10, not part of the engine.

### 7.5 Idempotency and duplicate requests

The engine relies on one invariant of the store: **object bytes are immutable for the
lifetime of an allocation, and a handle names a fixed range until the master aborts,
evicts, or fences that allocation.** Under that invariant:

- Replaying a WRITE slice writes identical bytes.
- Replaying a READ slice writes identical bytes into the same local range.
- A duplicate that is still in flight when its replay starts (the old lane completing
  late after a fallback) changes nothing in the data.

Duplicates arise from fallback, from a client retrying after a lost acknowledgment, and
from a replayed request. All are benign for the data. TENT cannot make this assumption
and suppresses failover for an uncertain TCP write (§2.2); OmniKV can, because its domain
is narrower.

One hazard remains: **slot recycling.** If the master aborts a put and reallocates the
slot while a WRITE from the abandoned attempt is still in flight, the late bytes corrupt
the new object. Four rules bound it:

1. The engine never submits or resubmits a WRITE slice at or after the operation's
   deadline.
2. The Store sets the deadline of every WRITE of a put below the put-lease expiry, with
   a margin larger than any backend's own timeout. The master cannot recycle the slot
   while an attempt may still be running.
3. Lane teardown stops the old lane from delivering late: a TCP connection is closed, and
   an RDMA queue pair is moved to the error state, which flushes its work requests [A].
4. Owner-executed transports validate incarnation and bounds on every chunk.

An optional fifth rule, not planned: add the allocation's generation to the handle so the
responder can reject a late write to a recycled slot. `correctness.md` G7 anticipates
it ("allocation slots carry generations").

### 7.6 Fallback that preserves the operation's semantics

A fallback is a replan: slices that are not done are posted again, on another lane or
another backend, under these rules.

| Rule | Statement | Why |
|---|---|---|
| R1 | When a lane fails, every slice posted on it becomes `Uncertain` or `Failed`, and the lane reports no further completions for them. | The old lane must never complete a slice twice or after it was moved. |
| R2 | Only slices that are not `Done` are re-executed. | Completed work is kept; `bytes_done` is monotonic. |
| R3 | A replan keeps the direction, the byte ranges, and the deadline. It never extends the deadline. | The caller's deadline is the contract; §7.5 rule 1 depends on it. |
| R4 | The candidate order is: another lane of the same backend, then the next backend in the class's preference order (§5.2). | Least change first. |
| R5 | An operation completes `kCompleted` only when every slice is confirmed under §7.9, by the backend that executed it. | A fallback cannot lower the completion bar. |
| R6 | The attempt budget is at most `max_attempts`; beyond it the last error is returned with `uncertain` set if any slice was ever `Uncertain`. | Bounded work; honest reporting. |
| R7 | A canceled operation is not replanned. | — |
| R8 | An operation whose peer is paused by the breaker skips that backend if another is available; otherwise it fails fast with `kPeerUnreachable`. | Do not hammer a dead node (§7.8). |
| R9 | A WRITE past its deadline is never posted, even if an earlier attempt failed without moving a byte. | §7.5 rule 1. |

Worked examples:

- *WRITE, RDMA, lane dies mid-operation.* A 4 MiB write is four slices. Two slices have
  completed locally over RC, which means the responder's NIC acknowledged them, so they
  are applied [A]. The lane fails. The two posted slices become `Uncertain`. Replan
  chooses TCP; the responder validates and copies those two slices and acknowledges
  them. All four are applied under §7.9; the op is `kCompleted`. If the TCP attempt also
  fails, the op ends `kTransportError` with `bytes_done = 2 MiB` and `uncertain = true`.
- *READ, TCP, connection resets after 14 MiB.* Fourteen slices are `Done`; the posted
  one is `Uncertain` (part of its range may be written, which is harmless). Replan
  re-reads the remaining ten on another lane or on RDMA. `bytes_done` reaches 24 MiB;
  `kCompleted`.
- *Small WRITE to a dead worker.* Connect fails before anything is posted. The breaker
  pauses the pair; the op fails `kPeerUnreachable` with `uncertain = false`. The Store
  aborts the put for that replica or fails the object.

**Decision D10: fallback at slice granularity, made safe by immutability and by the lease
bound, with `uncertain` reported rather than hidden.**
- *Motivation:* P5 (ambiguous write outcomes) and the requirement that a fallback must
  preserve the original operation's semantics.
- *Alternatives:* re-execute the whole operation on the other backend (TENT, §2.2);
  refuse to fall back after any byte moved (TENT's TCP rule); fall back only between
  replicas at the Store (today).
- *Trade-offs:* slice bookkeeping in the core; the lease-bound rule constrains the Store.
  In exchange, a fallback after a partial transfer wastes no work and never reports
  success without confirmation.
- *Implementation implications:* the lease bound is a Store obligation (§10); the
  engine's obligation is R1–R9.

### 7.7 Resource exhaustion

| Resource | Bound | Outcome when exhausted |
|---|---|---|
| Batch slots | 4096 | `Submit` → `kOverloaded` |
| Submission ring | 4096 entries per reactor | `kOverloaded` |
| Lane window, pending bytes | §6.8 | op waits, or `kOverloaded` if no lane can admit it |
| Responder streams | 256 per connection | reply `OVERLOADED` |
| Lanes | `lanes_per_peer` | ops wait on the open lanes |
| File descriptors | bounded by lanes, listeners, and eventfds; reactors × (1 + lanes) | `kOverloaded`; a metric |
| Bounce buffers | fixed pool | ops that need staging wait or fall back to TCP |
| Handshake table | bounded; half-open connections expire after the connect deadline | connection refused |

No path converts exhaustion into a closed connection or an unbounded wait.

### 7.8 Connection and node failure

1. A lane failure fails its slices and counts toward the pair's breaker.
2. Three failures within 5 s pause the (peer, backend) pair. Operations skip it if
   another backend can serve them and fail fast with `kPeerUnreachable` otherwise.
3. Keepalive finds half-open connections within about 40 s (§7.2) and closes them.
4. A node failure is confirmed by the master through lease expiry (30 s), which fences
   the segments. Later handles fail at lookup. The engine's part is to fail fast and to
   stop sending to the dead node.
5. A restarted peer comes back with a new incarnation and new access descriptors. The
   Store's next lookup returns them; `AddPeer` replaces the cached descriptors, and old
   lanes are closed. A handle whose incarnation does not match the cached segment
   information is refused locally with `kFenced` before any byte moves.

Malformed frames close the connection but do not count toward the breaker: the peer is
alive, and the fault is in software (F15).

### 7.9 Remote completion and data consistency

**Decision D11: completion semantics are named, and `kCompleted` for a WRITE means
applied.**
- *Motivation:* libfabric distinguishes transmit from delivery completion (§2.5); UCX
  requires a flush for remote visibility; TENT's RDMA path completes locally and its TCP
  path waits for an acknowledgment (§2.2). The Store's two-phase commit (G3) needs one
  meaning.

| Backend | WRITE is applied when | READ is complete when |
|---|---|---|
| `local` | the `memcpy` returns | the `memcpy` returns |
| `shm` | the `memcpy` returns (coherent shared memory) | the `memcpy` returns |
| `tcp` | the responder's `WRITE_ACK` arrives, sent after the last chunk is copied into the segment | the last `READ_DATA` byte is in the caller's buffer |
| `rdma` | the delivery barrier completes: one small `SEND` posted after the operation's last `WRITE` on the lane; RC ordering places the `WRITE`s before the responder processes the `SEND`, and the `SEND`'s local completion means the responder acknowledged it [A] | each `READ` work completion is polled |

The RDMA barrier is shared by every WRITE of a batch on a lane: one extra message per
batch per lane, no extra round trip on the critical path. Its correctness rests on RC
ordering and must be validated against the InfiniBand specification and on hardware
before Phase C exits.

Invariants that the Store relies on:

- A READ that reports `kCompleted` has the full range in the local buffer.
- A WRITE that reports `kCompleted` is applied in the destination.
- G3 (no partial reads) holds because the Store commits only after every replica WRITE
  is `kCompleted` (`store.cc:154-175` does this today).
- G4 (read-your-writes) additionally needs the commit RPC's outcome to be reported. S1
  (§1.7) shows that it is not today.

### 7.10 Failure matrix

Rows are from `docs/failure-model.md`. The last column names the benchmark of §9 that
exercises the row.

| Row | Engine behavior | Test |
|---|---|---|
| F2 worker crashes mid-batch | Lanes fail; ops end `kPeerUnreachable` or `kTransportError` with `uncertain` where applicable | B9-1 |
| F6 partition, client to worker | The op deadline fires; `CANCEL`; the connection is closed only if keepalive fails | B9-2 |
| F7 slow worker | Deadline; replan on another lane; the Store fails over | B9-3 |
| F8 connection dies mid-stream | `Uncertain` slices; replan; `bytes_done` reported | B9-4 |
| F9 duplicate request | Benign by immutability; bounded by the lease rule | B9-5 |
| F10 out-of-order completion | Ops are independent | existing tests |
| F14 queue saturation | Typed `kOverloaded`; no disconnection | B5 |
| F15 corrupted frame | `kMalformed`; connection dropped; breaker not incremented | B9-6 |
| F19 graceful shutdown | Stop admitting; in-flight ops complete or end `kCanceled` after a grace period | B9-7 |
| New: lane or rail failure | Lane failed; replan; breaker; optional backend substitution | B9-8 |

---

## 8. Architecture comparison and recommendation

### 8.1 The three options

**Option 1: improve the existing engine in place.** Fix P1–P4 (ownership of connections,
stream-level timeouts), add zero-copy receive, remove the per-frame `epoll_ctl`, add
counters and a benchmark. Keep `ExecuteBatch`, one transport, `Connection` as is.

**Option 2: a unified backend architecture in the style of UCX and libfabric.** A generic
model of endpoints, memory domains, capabilities, and providers. Rich capability
negotiation, address exchange, registration modes, a registration cache, multiple
completion mechanisms, provider selection by scoring.

**Option 3: a topology-aware, adaptive engine in the style of TENT and NIXL, reduced.**
A thin backend interface (NIXL), selection at submission with a capability filter and a
late-bound path (TENT), slice-level execution with spraying, health state per lane, and
fallback across backends (TENT). Reduced: a static class table instead of a rule engine,
a closed-form estimate instead of telemetry-driven spraying, compile-time backends, no
QoS governor, no staging proxy. This is §4–§7.

### 8.2 Comparison

Judgments are [I], based on §1 and §2.

| Criterion | Option 1 | Option 2 | Option 3 |
|---|---|---|---|
| Performance on TCP | Good after the data-path fixes; the data path is the same in all three | Same, after indirection | Same as Option 1 |
| Performance across localities | Poor: every new path is a special case in `Store` or in `Connection` | Good | Good: locality is the first decision |
| Path selection | None | Static scores at endpoint creation | Per operation: class, then lanes, with setup cost |
| CPU overhead per operation | Lowest (no abstraction) | Highest: generic requests, capability checks, several layers | Low: one indirect call per slice batch |
| Complexity | Low | Very high. UCX and libfabric are each hundreds of thousands of lines; OmniKV would re-create a fraction of that and own all of it | Medium: about 6–8 KLOC estimated [A], of which the TCP backend is today's code |
| Time to first benefit | Days | Months before anything works end to end | One phase (§10, Phase A) |
| Extensibility | Poor. Shared memory, RDMA, and storage each need changes in three places | Excellent in principle, but each backend must satisfy a large contract | Good: a backend implements about ten methods; shared memory should be a few hundred lines |
| Failure handling | Per transport | Left to providers; no cross-provider fallback | Uniform, in the core, testable without hardware |
| Maintainability | Decays as transports are added | Heavy: capability matrices, modes, versions | Moderate; one state machine to maintain |
| Fit with project constraints (N9, N10, non-goal 7, no RDMA on the development host) | Meets N10 and non-goal 7 only after fault tests are written; blocks F17, F23, F24 | Risks non-goal 7 (abstraction for what cannot be tested) and N9 | Meets them: backends are compiled only when their hardware or library exists; the failure model is tested with a fake RDMA backend |

### 8.3 Recommendation

**Adopt Option 3.** Reasons, in order of weight:

1. **The project's next requirements are paths, not protocols.** F17 (same-host shared
   memory) and F16 (locality) are Phase 2 items, and the measured host makes the case on
   its own: a same-process transfer costs 91 µs over a socket and 28 ns as a copy [M].
   Option 1 has no place to put a local path. Option 2 can express it but at a cost out
   of proportion.
2. **One failure model is worth more than transport generality.** Every production system
   studied here converged on bounded queues, health state per resource, and two-phase
   teardown (§2.2, §2.3). None of them offers a uniform fallback across transports that
   also preserves semantics; TENT re-executes whole requests and refuses uncertain TCP
   writes. OmniKV's immutable objects allow something better (§7.5, §7.6), and that logic
   belongs in the core, where all backends share it.
3. **It can be built incrementally with a working system at every step.** Phase A is
   Option 1's content, placed behind the new interface. Nothing later requires a flag
   day.

Why not Option 2: the task statement asks for a lightweight engine rather than a wrapper
around protocols, and UCX and libfabric are the best possible wrappers; reproducing even a
tenth of either is more engineering than OmniKV's whole data plane, for capabilities
(symmetric multi-provider negotiation, tag matching, atomics, collective offload) that
OmniKV does not need.

Why not Option 1: it reaches a local optimum at TCP only and makes every later transport
a second implementation of the engine.

### 8.4 What is deliberately not taken from TENT and NIXL

| Not taken | From | Why |
|---|---|---|
| JSON policy rule engine, per-request policy resolution | TENT | Three locality classes and at most two candidates each |
| Telemetry-driven spraying with a learned bandwidth | TENT (paper) | Off by default upstream; the EWMA tracks the last sample |
| Cross-process priority-slot rotation, bandwidth governor | TENT | No multi-tenant QoS requirement in `requirements.md` |
| Staging proxy for segment pairs without a direct path | TENT | One staging form (device to pinned host) is enough, and it is gated |
| Runtime-loaded plugins | TENT (paper), NIXL | Compile-time backends match the project's policy |
| Request-level backend binding with selection left to the caller | NIXL | The engine should own selection |
| First-match backend selection | NIXL | Their own comment calls it insufficient |

### 8.5 Risks of the recommendation

| Risk | Mitigation |
|---|---|
| The core state machine (§6.3, §7.6) is subtle | Model-based tests over the fault decorator; TSAN and ASAN in CI; the fake RDMA backend in CI |
| Slice bookkeeping costs CPU on small operations | Small operations are one slice; B1 compares against the current engine |
| RDMA delivery-barrier assumption is wrong | Validate on hardware before Phase C exits; the grant acknowledgment is the fallback design |
| The lease-bound rule (§7.5) is violated by a Store change | One helper that computes the WRITE deadline from the lease; a test asserts the margin |
| Shared memory exposes whole segments to peers (§4.7) | Documented; same trust level as RDMA; tokens are still required to obtain descriptors |

---

## 9. Benchmark and validation plan

### 9.1 Principles

- Nothing is claimed until it is measured. Every target below is relative to a measured
  ceiling (§1.8) or to the previous phase.
- The data plane is measured without the control plane, through a dedicated harness. The
  existing store benchmark (`benchmarks/store/store_bench.cc`) stays as the end-to-end
  regression.
- Medians and p99 over at least three runs, with the environment snapshot
  (`scripts/env_snapshot.sh`) and co-tenant load recorded, as `environment.md` §11
  requires.
- Anything that needs RDMA, a second NUMA node, SPDK, or GPUDirect runs only where that
  hardware exists. CI compiles every backend and runs the fake ones.

### 9.2 Harness (Phase 0 deliverables)

| Component | Purpose |
|---|---|
| `benchmarks/transfer/transfer_bench` | Client and responder in one or two processes. Size, direction, batch size, concurrency, locality class, and backend pinning through the `hint`. Reports latency percentiles, throughput, CPU time from `getrusage`, allocations, resident memory, and (optionally, via `strace -c`) syscalls per operation. |
| Fault decorator and harness controls | Inject slice failures, lost completions, delayed posts, lane death, slow responders; kill a connection mid-transfer (`ss -K`); add latency and loss with `netem`. |
| Allocation counter | A test build that counts heap allocations between `Submit` and `Release` (N9). |
| Metrics | Counters and histograms per backend and lane on the responder's `/metrics`. |

### 9.3 Benchmarks

Goals are targets. None of them is a result.

| ID | What | Shape | Metrics | Goal | Validates |
|---|---|---|---|---|---|
| B0 | Baseline of the current data plane, before any change | 4 KiB, 64 KiB, 1 MiB, 24 MiB; batch 1, 8, 64, 512; one stream | latency p50/p99, GB/s, CPU ns per op, syscalls per op, allocations per op | Establish the numbers. Explain why 24 MiB runs at 1.6–2.1 GB/s against a 2.54 GB/s ceiling [M]. | baseline |
| B1 | Small transfers, warm | 4 KiB read and write; batch 1, 8, 64, 512 | Submit-to-terminal latency p50/p99/p999; CPU ns per op; allocations | One-op batch at or under 1.5× the raw loopback round trip (about 140 µs p50, derived from 91.2 µs [M]); zero heap allocations; no regression against B0 | §4.3, §6.1, §6.6, §6.9 |
| B2 | Large transfers | 4 MiB to 256 MiB; one and four concurrent operations to one peer | GB/s; CPU per GB/s | At or above 80% of the loopback single-stream ceiling for one stream (about 2.0 GB/s) and of the four-stream ceiling with four lanes (about 4.1 GB/s), both derived from [M] | §5.5, §6.9 |
| B3 | Mixed small and bulk | One 256 MiB operation plus 4 KiB operations at 1000 per second | p99 of the small operations | At or under 3× the B1 p50 (about 0.4 ms) | §6.8 |
| B4 | Local and shared memory | Same process; two processes over `shm`; 4 KiB and 64 MiB | latency, GB/s | Local 4 KiB at or under 2 µs; `shm` 4 KiB at or under 20 µs; large at or above 50% of the `memcpy` rate (about 10 GB/s) | §4.6; Phase B exit |
| B5 | Concurrency and backpressure | 1 to 32 threads; the lane window forced small | `kOverloaded` rate; resident memory slope; file descriptors | No connection lost; resident memory flat over one million operations; zero `kInternal` | §6.8 |
| B6 | Registered and unregistered; cold and warm (RDMA hardware) | First operation to a peer against steady state; registered against bounce | latency; the break-even count and bytes | Confirm or correct the assumptions of §5.4 and the defaults `setup_cost_ns_*` and `rdma_unregistered_min_bytes` | §5.3, §5.4 |
| B7 | TCP against RDMA by size (hardware) | 4 KiB to 64 MiB | latency, GB/s, CPU | Confirm `ORDER[kRemote]`. If not, change the defaults, not the model | §5.2 |
| B8 | Planner overhead | `Plan` on cached peers with one and eight lanes | ns per operation | At or under 200 ns for a small operation; at or under 2 µs for 64 slices over 8 lanes | §5.5 |
| B9 | Failure and fallback | The injections of §9.5 | terminal status; `bytes_done`; recovery time; checksum of the data | Every operation terminal by its deadline with the status §7.10 specifies; fallback succeeds on at least 99% of single-lane failures; no checksum mismatch in 100,000 injected faults | §7 |
| B10 | Soak | One hour of mixed load | resident memory, descriptors, threads, slots | Flat | §6.4 |
| B11 | NUMA (hardware) | Two-socket host | GB/s per lane by node | Confirm the weights of §5.7 | §6.7 |
| B12 | GPU staging (hardware) | Device-to-host-then-TCP pipeline against the connector's own staging (`python/omnikv/vllm/worker.py:264-347`) | GB/s; CPU | At least the connector's throughput with less application code | §4.6 |
| B13 | Storage tier | File segment to host through `io_uring`; 4 KiB to 4 MiB | IOPS, GB/s | At or above 80% of raw `io_uring` at the same queue depth | §4.6 |
| B14 | End-to-end regression | `omnikv_store_bench` and `compare_mooncake.py` | as today | No regression beyond run-to-run variance | everything |

### 9.4 Decision to validation

| Decision | Validated by | Pass criterion |
|---|---|---|
| D1 slices owned by the core | B2, B9-4 | Four lanes reach the four-stream target; `bytes_done` is monotonic |
| D2 compile-time backends | CI build matrix | Every option combination builds; the fake RDMA suite passes |
| D3 granted one-sided RDMA | B6, B7, B9-8 | A stale handle is refused; the barrier holds |
| D4 asynchronous API | B1, B5 | Zero allocations; bounded slots |
| D5 hybrid selection | B6, B7, B8 | Break-even measured; planner within budget |
| D6 ring and wake-on-park | B1, B10 | Few syscalls per operation; no idle wakeups |
| D7 deadlines and cancel | B9-2, B9-3, B9-7 | Terminal by the deadline; other streams unaffected |
| D8 bounded capacity | B5 | Typed `kOverloaded`; no disconnection |
| D9 zero-copy receive | B2 | Ceiling target met; CPU per GB/s below B0 |
| D10 slice-level fallback | B9-4, B9-5, B9-8 | 99% success; no corruption |
| D11 completion semantics | B9-1, B9-4, B9-9 | `uncertain` is reported; no false `kCompleted` |

### 9.5 Fault injections for B9

| Test | Injection | Expected |
|---|---|---|
| B9-1 | Responder killed mid-write | `kPeerUnreachable` or `kTransportError`; `uncertain` true only if a slice was posted |
| B9-2 | `netem` delay above the deadline on the data port | `kTimeout` at the deadline; other streams on the connection complete |
| B9-3 | Responder slowed to half rate | Deadline or completion; no wedge |
| B9-4 | Connection killed after 14 of 24 MiB of a read | Replan; `kCompleted` with 24 MiB, or a terminal error with `bytes_done = 14 MiB` |
| B9-5 | The same WRITE delivered twice | Destination checksum matches the source |
| B9-6 | Garbage bytes on the wire | `kMalformed`; the connection is dropped; the breaker is not incremented |
| B9-7 | Drain during in-flight operations | In-flight operations complete or end `kCanceled` within the grace period |
| B9-8 | One RDMA lane failed mid-operation | Slices replanned on another lane or on TCP; `kCompleted`; breaker counts |
| B9-9 | Acknowledgment lost after the responder applied a write | `uncertain` is true; never `kCompleted` without confirmation |

---

## 10. Phased implementation roadmap

Each phase leaves a working system. Each is gated by its benchmarks before the next
starts. Estimates are rough [A].

### Phase 0: baseline and harness (about one week)

- `transfer_bench` (§9.2), the fault decorator, the allocation counter, and transfer
  metrics on the responder.
- Run B0 and record it under `docs/research/`.
- No behavior change in `src/transfer/`.
- **Exit:** B0 numbers exist. The cause of the 24 MiB gap is known.

### Phase A: the core, on TCP (two to three weeks)

- `Engine` API with slot-map batches; `ExecuteBatch` becomes a wrapper (D4).
- Op and slice state machines; per-op deadlines; cancel (D7).
- Per-reactor MPSC ring, wake-on-park, reactor-owned lanes; no periodic tick (D6).
- Lane windows and pending caps; typed `kOverloaded` (D8).
- Zero-copy receive; epoll interest by transition; one `writev` per flush; per-lane read
  budget (D9).
- Timer wheel: operation deadlines, stream deadlines, keepalive, lane idle.
- Lane ownership replaces the raw `Connection*` model, which removes P1–P4.
- Wire v2 additions of §4.8 on the TCP backend.
- The Store switches to the new API through the wrapper, with no change in behavior.
- **Exit:** all existing tests green under TSAN and ASAN; B1, B2, B3, B5, and B9-1 to
  B9-7 on TCP meet their goals; B14 shows no regression.

### Phase B: locality (about two weeks)

- `local` backend; `shm` backend over `memfd`.
- `PublishSegment`, `SegmentInfo`, and the access descriptor field in the control-plane
  messages (`EndpointProto`, and one per-segment descriptor instead of per replica).
- Planner with the class table and cold-start estimates (D5); prewarm at `AddPeer`.
- **Depends on:** the master preferring the writer's own segment for placement (F16),
  without which the `local` path never triggers in production.
- **Exit:** B4 meets its goals; a same-process end-to-end test and a two-process shared
  memory test are green; B14 improves for the in-process topology.

### Phase C: RDMA (three to four weeks, hardware for the exit criteria)

- `fake_rdma` backend with the grant exchange, slice posting, barrier, and lane teardown;
  every test of §9.5 passes against it in CI.
- Verbs backend: one queue pair per lane, work-request chains, completion polling, the
  grant exchange over the TCP lane first, then over a message queue pair; the delivery
  barrier (D3, D11).
- Breaker and fallback from RDMA to TCP (D10); handshake TLVs; `OMNIKV_WITH_RDMA`.
- **Exit:** on hardware, B6, B7, and B9-8 meet their goals and the barrier is validated
  against the specification; in CI, the fake RDMA suite is green.

### Phase D: gated extensions

Each item starts only if its benchmark justifies it.

- GPU staging: `kCuda` buffers, the device copy in `local`, the pinned bounce pool
  (B12).
- Storage: `kFile` buffers and the `io_uring` backend (B13); block-aligned slices for
  storage segments, which is a master allocator change.
- NUMA pinning and topology weights (B11).
- SPDK or a DMA copy engine behind the storage and local backends, if `io_uring` and
  `memcpy` fall short.

### Adjacent Store items (outside the engine, for the owner)

| Item | Where | Why |
|---|---|---|
| Report a failed commit RPC as a failure | `src/store/store.cc:176-191` | S1 |
| Derive every WRITE deadline from the put lease with a margin | `Store::PutBatch` | §7.5 rule 2 |
| Resume a partially read object from `bytes_done` | `Store::GetBatch` | §7.4 |
| Caller-provided output buffers for `get` | Store API, Python binding | Already the documented next step in `docs/vllm-integration.md` §6; the engine already delivers into caller memory |

### Dependencies and risks by phase

| Phase | Depends on | Main risk | Response |
|---|---|---|---|
| 0 | nothing | Co-tenant load on the development host | Medians over three runs, disclosed |
| A | 0 | The state machine is subtle | Model-based fault tests, sanitizers, the wrapper keeps old callers working |
| B | A; master placement (F16) | Shared memory trust model (§4.7) | Documented; descriptors only with the token |
| C | B | No local hardware | Fake backend in CI; hardware-gated exit criteria |
| D | C | Scope growth | Benchmark gates; each item can be skipped |

---

## Appendix A. What was re-read, and what the second pass corrected

**OmniKV.** Every file listed in §1.1 was read in full by the author. Citations to
OmniKV's own files carry no tick.

**External code.** The studies in §2 were made against the pinned revisions listed under
"How to read this document". A first pass re-read about ten cited line ranges per
project. A second pass re-read every remaining external `file:line` citation in §2, so
that all of them now carry a ✓. A tick means that the author opened the cited lines at
that revision and found that they say what the text says they say.

A statement about external code that gives no line citation comes from a study and was
not individually re-read. Such statements are qualitative, mostly of the form "not
found" or "unauthenticated". An absence is harder to cite than a presence, so treat them
as strong indications rather than proofs.

Files re-read, by project:

- **TENT** (MC-UP, under `TE/tent/`): `include/tent/transfer_engine.h`;
  `include/tent/common/` (`types.h`, `config_lifecycle.h`,
  `concurrent/bounded_mpsc_queue.h`); `include/tent/runtime/` (`transport.h`,
  `segment.h`, `proxy_manager.h`, `transfer_engine_impl.h`, `hp_tcp_transport_config.h`,
  `control_plane.h`); `include/tent/transport/rdma/` (`slice.h`, `workers.h`,
  `params.h`, `quota.h`, `rail_monitor.h`, `shared_quota.h`);
  `include/tent/transport/tcp/tcp_transport.h`;
  `include/tent/transport/hp_tcp/hp_tcp_client.h`;
  `include/tent/transport/fault_proxy/fault_proxy_transport.h`;
  `src/runtime/` (`transfer_engine_impl.cpp`, `transport_selector.cpp`,
  `transport_loader.cpp`); `src/transport/rdma/` (`workers.cpp`, `quota.cpp`,
  `rdma_transport.cpp`, `endpoint.cpp`); `src/transport/tcp/tcp_transport.cpp`;
  `src/transport/shm/shm_transport.cpp`;
  `src/transport/io_uring/io_uring_transport.cpp`; `tests/request_submit_bench.cpp`.
- **Mooncake classic, upstream** (MC-UP, under `TE/`): `include/config.h`;
  `include/transfer_engine.h`; `include/multi_transport_locality.h`;
  `include/transport/rdma_transport/worker_pool.h`; `src/multi_transport.cpp`;
  `src/transfer_engine.cpp`; `src/transport/rdma_transport/` (`endpoint_store.cpp`,
  `rdma_context.cpp`, `rdma_transport.cpp`); `src/transport/tcp_transport/`
  (`tcp_transport.cpp`, `tcp_transport_session_impl.h`);
  `src/transport/shm_transport/shm_transport.cpp`;
  `src/transport/nvmeof_transport/nvmeof_transport.cpp`.
- **Mooncake v0.3.1** (MC-031): `include/config.h`; `include/transport/transport.h`;
  `src/multi_transport.cpp`; `src/topology.cpp`;
  `src/transport/rdma_transport/endpoint_store.cpp`;
  `src/transport/tcp_transport/tcp_transport.cpp`.
- **UCX:** `src/ucp/api/` (`ucp.h`, `ucp_def.h`); `src/ucp/core/` (`ucp_context.c`,
  `ucp_context.h`, `ucp_ep.c`, `ucp_ep.inl`, `ucp_worker.c`, `ucp_mm.c`);
  `src/ucp/proto/` (`lane_type.h`, `proto_select.c`, `proto_select.h`,
  `proto_multi.inl`); `src/ucp/wireup/` (`select.c`, `wireup.c`, `wireup_ep.h`);
  `src/uct/api/` (`tl.h`, `uct.h`); `src/uct/tcp/` (`tcp_ep.c`, `tcp_iface.c`);
  `src/uct/sm/base/sm_ep.c`.
- **libfabric:** `src/fabric.c`; `include/rdma/` (`fabric.h`, `fi_endpoint.h`);
  `include/ofi_mr.h`; `prov/util/src/` (`util_attr.c`, `util_cq.c`, `util_mr_cache.c`,
  `util_mr_map.c`); `prov/tcp/src/` (`xnet.h`, `xnet_ep.c`).
- **NIXL:** `src/core/` (`nixl_agent.cpp`, `nixl_plugin_manager.cpp`,
  `transfer_request.h`); `src/api/cpp/` (`nixl_types.h`,
  `backend/backend_engine.h`; the other public headers were checked to exist);
  `src/plugins/ucx/` (`ucx_backend.cpp`, `ucx_utils.cpp`).
- **eRPC:** `src/transport.h`; `src/sm_types.h`; `src/rpc.h`;
  `src/rpc_impl/` (`rpc_ev_loop.cc`, `rpc_pkt_loss.cc`); `src/util/mt_queue.h`;
  `src/transport_impl/infiniband/ib_transport.h`;
  `src/transport_impl/dpdk/dpdk_transport.h`.
- **mTCP:** `mtcp/src/` (`core.c`, `api.c`, `eventpoll.c`, `rss.c`, `tcp_in.c`,
  `include/mtcp.h`).
- **SPDK:** `lib/thread/thread.c`; `lib/bdev/bdev.c`; `lib/nvme/nvme_internal.h`;
  `include/spdk/` (`env.h`, `nvme.h`); `module/bdev/uring/bdev_uring.c`.
- **DPDK:** `lib/mempool/rte_mempool.h`; `lib/dmadev/rte_dmadev.h`;
  `lib/eal/include/rte_launch.h`; `lib/eal/common/rte_service.c`;
  `lib/ring/rte_ring_elem_pvt.h`; `lib/ethdev/rte_ethdev.h`.

**Papers.** TENT and HPCC were read in full by the author. Homa, Shenango, and Caladan
were read in full by a delegated reader. Every claim that §2.2 and §2.8 take from these
five papers was then checked against the paper text by a second reader who was given
only the claim.

**Errors the second pass found.** All are corrected in the text.

| Where | What the first draft said | What the source says |
|---|---|---|
| §2.2, TENT completion | Poll only | `getTransferStatus`, `progressBatch`, a blocking `waitTransfer` that cancels on timeout, and a best-effort `cancelTransfer` |
| §2.2, TENT plain TCP | Rides on coro_rpc | That name appears nowhere in TENT's runtime. The transport sends the payload inside its own RPC |
| §2.2, TENT paper, P99 latency | One figure, taken from the introduction | The introduction and the evaluation section give different figures (§2.2) |
| §5.7, TENT NUMA weights | Defaults cited at the config override | The defaults are in `quota.h`. `workers.cpp` only overrides them |
| §2.3, classic cancel | "Never produced", cited past the end of the file | There is no cancel API. Only the NVMe-oF transport can produce `CANCELED` |
| §2.3, classic `priority` | Cited at `getNicLoadStats` | The field is copied into requests and never read |
| §2.8, Homa queues | "Eight strict-priority queues (§6)" | Eight is what switches typically provide (paper §2.2) and what Homa was configured with (paper §5.1) |
| §2.8, HPCC | "Link rate". Evaluation by simulation alone | Link capacity. A testbed plus simulation |
| §2.8, Shenango, Algorithm 1 | Cited at paper §3.1 | It is in paper §4.1.1 |
| §2.8, Caladan | "A scheduler core that touches no packets". "The I/O kernel loses 75% of its throughput". "Needs a kernel module and a patched kernel" | The scheduler core is only responsible for CPU scheduling. Shenango's throughput falls by 75% under a streaming DRAM antagonist. Ksched is a loadable kernel module, and the repository README lists stock kernels |

## Appendix B. Assumptions and open questions

| # | Assumption or question | Where it matters | How to close it |
|---|---|---|---|
| A1 | Why the 24 MiB store transfer runs at 1.6–2.1 GB/s against a 2.54 GB/s ceiling | §1.8, B0 | B0, data plane only |
| A2 | RDMA small-operation latency of a few microseconds and setup of a few milliseconds | §5.4 defaults | B6 on hardware |
| A3 | TCP lane setup of 100–300 µs on a LAN | §5.4 defaults | B6 |
| A4 | An RC `WRITE` whose work completion was polled is placed in remote memory | §7.6 example, §7.9 | Validate against the InfiniBand specification; B9-8 |
| A5 | A `SEND` after `WRITE`s on the same RC queue pair is processed after them, and its local completion implies the responder processed it | §7.9 barrier | Same as A4; the grant acknowledgment is the fallback design |
| A6 | Moving a queue pair to the error state stops late delivery | §7.5 rule 3 | B9-5 with delayed completion injection on hardware |
| A7 | The planner's 200 ns budget is achievable with ≤ 8 lanes | §5.5 | B8 |
| A8 | Size of the core: 6–8 KLOC | §8.2 | Phase A |
| A9 | Loopback TCP numbers from `environment.md` transfer to a LAN within a factor of two | §5.4 | B6 on two hosts |
| A10 | The libstdc++ small-buffer optimization makes the current per-request closures heap-allocate | §1.7 P17 | Allocation counter in Phase 0 |
| Q1 | Should `ORDER[kRemote]` ever be `[tcp, rdma]`? | §5.2 | B7 by size and by peer lifetime |
| Q2 | Is per-allocation generation in the handle needed, or does the lease bound suffice? | §7.5 | B9-5 and a review of the master's abort path |
| Q3 | Should the Python SDK expose `submit`/`poll` directly? | §4.3 | After Phase A, with the connector's load path as the customer |
| Q4 | Can the vLLM connector's device-to-host staging move into the engine with a net gain? | §4.6 | B12 |
| Q5 | Do Homa's numbers in §2.8 hold in the SIGCOMM version of the paper? | §2.8 | Section numbering is identical in the extended arXiv v2 and in the SIGCOMM version; v2 only restores material cut from §5.1 and §5.2. arXiv v1 is numbered differently, so the citation pins v2 |
| Q6 | Which TENT P99 figure is right, "to 27.6%" or "by 27.6%"? | §2.2 | Neither is relied on. Settle it with the authors or by measurement |
| Q7 | The TENT paper reports a 1.5 µs synchronous submit overhead for TCP with a 64 KB payload; can OmniKV's submit path be compared with it? | §6.5, B8 | B8 measures `Plan` and `Submit`; the TENT benchmark (`tests/request_submit_bench.cpp`) would have to run on the same host |

## Appendix C. Glossary

| Term | Meaning in this document |
|---|---|
| operation, op | One read or write between a local range and a remote handle |
| batch | A set of operations submitted together with one completion |
| slice | A contiguous part of an operation with an absolute offset; the unit a backend executes |
| lane | One executor resource (a TCP connection, an RDMA queue pair, a copy context) owned by one reactor |
| reactor | A thread that owns lanes and executes them |
| backend, transport | A `Transport` implementation: `local`, `shm`, `tcp`, `rdma`, later `io_uring` |
| responder | The peer-side software of an owner-executed backend; today's `DataPlaneServer` |
| initiator | The side that submits the operation |
| grant | The owner's validated permission for a one-sided operation: address, key, length |
| barrier | The trailing message that turns local RDMA completions into "applied" |
| breaker | Per-peer, per-backend circuit breaker (§6.5) |
| express lane | A lane reserved for small operations (§6.8) |
| class | Locality of the target: `kLocal`, `kHost`, `kRemote` |

