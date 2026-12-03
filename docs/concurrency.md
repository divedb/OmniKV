# OmniKV Concurrency and Execution Model

**Status:** Phase-0 design, v1. Normative for thread ownership, lock
discipline, and completion semantics.

---

## 1. Thread inventory (MVP, TCP deployment)

| # | Thread | Owner module | Affinity | Blocking allowed |
|---|---|---|---|---|
| T1 | bRPC worker pthreads (M:N bthread carriers), default = cores | master | none (OS) | brief shard-lock waits only |
| T2 | Master eviction/journal thread | meta | none | sleeps on watermark condvar |
| T3 | Master snapshot thread (near-term F18) | meta | none | periodic |
| T4 | Transfer reactors ×N (default `min(8,cores)`) | transfer (client & worker) | optional pinning (config) | never — epoll-driven |
| T5 | Client completion dispatcher ×1 (per process) | transfer | none | eventfd wait |
| T6 | Application threads | SDK users | user | optional (sync wrappers) |
| T7 | Python: pybind calls release GIL; executor for callbacks | python | none | user callbacks run off-GIL |

Rules: no thread is created implicitly by library calls; every thread is
owned by exactly one module and joinable/idempotent-stop at shutdown (§6).

## 2. Lock discipline

1. **No lock is held across a callback, RPC, or I/O wait.**
2. **Metadata shards:** `std::mutex` per shard; handlers take it twice
   (validate, then commit) with allocation performed between — never under
   the shard lock (N4; fixes Mooncake `PutStart` holding the shard across
   cachelib allocation).
3. **Allocator:** per-segment, per-size-class mutexes; class-rounded stats
   maintained under the class lock.
4. **Transfer reactors are share-nothing:** every connection, batch slot,
   and buffer state is reactor-private; cross-reactor handoffs happen via
   lock-free MPSC queues (submitter → owning reactor).
5. **Slot maps** (batches, segments, streams): array of slots +
   `std::atomic<uint64_t>` generation counters; readers use
   acquire/release on generation; no locks on the poll path.
6. **Lease timestamps:** single `std::atomic<int64_t>` per object with
   `max()` CAS renewals — no per-object mutex (v0.3.2 Mooncake direction,
   evidence register).
7. Lock ordering (master): shard lock → allocator class lock → journal
   queue push. Never reversed; deadlock-freedom reviewed by test
   (`tests/unit/deadlock_detection_test` using TSAN).

## 3. Synchronization primitives inventory

| Primitive | Where | Why |
|---|---|---|
| `std::mutex` | metadata shards, size classes | short critical sections; contention is per-shard |
| `std::shared_mutex` | worker registry (rare writes) | read-mostly |
| `absl::Mutex` w/ `Condition` | eviction watermarks | condvar semantics |
| MPSC queue (intrusive, bounded) | submit→reactor, reactor→completion | bounded, explicit backpressure |
| eventfd | batch completion, SHM completions | futex-cheap wakeup, F3 |
| `std::atomic` slot generation | batch/stream/segment handles | lock-free validation of handle liveness |

## 4. Completion and cancellation semantics

- **Asynchronous completion invariant:** a batch's status array is written
  only by its owning reactor (release-store); read by any thread
  (acquire-load). Terminal state is monotonic — once `COMPLETED`/`FAILED`/
  `TIMEOUT`/`CANCELED`, never rewritten.
- **Cancellation** (`Cancel(batch)` or per-request deadline): marks intent
  lock-free; reactors observe on next event loop iteration and abort
  streams; already-terminated streams are unaffected (idempotent).
- **Timeouts:** reactors maintain a per-connection timer wheel
  (hierarchical, O(1) amortized) armed from the frame deadline; expiry
  produces `TIMEOUT` and stream teardown.
- **No busy-wait anywhere by default.** Polling mode (`Poll()`) is a
  user-invoked non-blocking status check; dedicated spin loops are opt-in
  and documented (contrast Mooncake examples, evidence register §6).

## 5. Interaction with bRPC bthreads

- Master handlers run as bthreads: they may take shard mutexes (brief);
  they must not perform blocking syscalls on the hot path (journal pushes
  are SPSC queue writes; snapshots happen on T3).
- Client-side bRPC channels run on their own pthreads — independent of the
  transfer reactors. There is no shared lock between control and data
  plane modules (module boundary, architecture §2).

## 6. Shutdown discipline

Ordered, idempotent shutdown per process:
1. Stop accepting new submissions (SDK gate).
2. Cancel in-flight batches; reactors drain to terminal states (bounded by
   deadline timers).
3. Reactors exit event loops; connections closed with `CANCEL` frames
   (best-effort, 1 s bound).
4. Worker: `UnregisterWorker` → master fences segments after drain ack.
5. Master: journal closed; snapshots finalized; bRPC server stopped.
6. All threads joined; destructors run; TSAN-clean teardown is a CI
   requirement.

## 7. Starvation and fairness

- Bounded queues + typed `OVERLOADED` (protocol §4.5) — no unbounded task
  queues (task principle 9).
- Reactor stream scheduling is round-robin over ready streams — a single
  large transfer cannot starve small ones beyond one `max_frame_size`
  quantum per turn.
- Eviction work is a background thread with its own budget — never
  scheduled on request threads.
