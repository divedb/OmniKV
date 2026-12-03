# OmniKV Memory Management Design

**Status:** Phase-0 design, v1. Normative for ownership, lifetimes, and
allocation policy. Fixes the Mooncake defects MC-§7.5 (raw-pointer
handles), MC-§7.7 (staging exhaustion), MC-§7.15 (accounting).

---

## 1. Ownership model

Every buffer has exactly one owner at any time:

| Buffer | Owner | Lifetime | Reclamation |
|---|---|---|---|
| Worker segment (4 MiB-aligned) | worker process | registration → unregistration/fencing | freed by worker; master releases allocation metadata at fence |
| Slab allocation inside segment | master (authoritative metadata), bytes in worker | PutStart → remove/eviction/fence | master frees class slot; bytes are reusable by next allocation |
| Client source slices | application | across `Submit` → batch terminal state | SDK pins (§3) — app frees only after completion |
| Client staging ring | SDK (per store instance) | process lifetime | epoch recycle (§4) |
| Transfer op/frame objects | transfer reactor | request lifetime | reactor-local freelist — zero steady-state heap allocs (N9) |
| Batch slot | client SDK | BeginBatch → Close | slot map with generation (§5) |
| Protobuf request/response | RPC layer | call-scoped | pooled arenas for batched hot paths |

Rule: async operations may capture only `absl::Span`-style views with a
documented pin (§3); raw `std::string` copies on the data path are
forbidden (audit test enforces allocation counts).

## 2. Worker segments and the master allocator

- Segment: `{base (4 MiB-aligned), size (multiple of 4 MiB), segment_id,
  incarnation}` registered via `RegisterWorker`.
- Master-side allocator per segment: segregated free lists, size classes
  64 B … 4 MiB (24 classes, ~1.25 ratio, capped); allocation returns
  `{offset, length}` **relative** to segment base. Accounting:
  `allocated_bytes`, `class_rounded_bytes`, `free_slots` per class —
  exported exactly (fixes MC-§7.15).
- Freeing: master removes the object's handles; the worker's mirror
  (notification piggybacked on heartbeat) is advisory only — the master is
  authoritative, so divergence can only cause conservative over-reporting
  of usage, never incorrect addresses.
- Defragmentation: classes never merge; slab reuse is by free list only.
  Fragmentation is monitored (per-class high-water) and reported — a
  rebalance API is deferred with justification (Mooncake never releases
  slabs either; evidence register §5).

## 3. Client source-slice pinning

`Submit(BatchHandle, span<const TransferRequest>)` pins caller memory for
the batch duration:
- The SDK records the span's extents; the reactor reads them directly
  (zero-copy) — the application must not mutate/free until the batch
  reaches a terminal state (enforced in debug builds by a canary page
  guard option).
- `PutBatch` sugar copies nothing: value bytes are referenced by span.
- Python: buffers are pinned by pybind11 buffer-protocol views with
  GIL-released transfers; view release is deferred to completion.

## 4. Client staging ring (Python + convenience path)

A fixed-size (default 64 MiB, configurable) ring with epoch semantics:

- `Stage(value) → {StagedSlice, epoch}`; slices are valid until the ring
  wraps past their epoch **or** the owning object's batch completes.
- Wrap-around reclaims the oldest epoch only when its batch is terminal;
  otherwise the Stage call blocks (bounded by ring size) or returns typed
  `STAGING_FULL` — **never a permanent failure** (fixes MC-§7.7 where a
  1 GiB buffer exhausted after ~1.2 GB of cumulative traffic).
- Utilization exported to metrics (degradation signal, architecture §9).

## 5. Batch and stream state

- `BatchHandle = {slot u32, generation u32}`; slot map is an array of
  `std::atomic<generation>` + per-slot status array. A closed slot's
  generation increments — later references fail fast with `STALE_HANDLE`.
- Transfer op objects and frame buffers come from per-reactor freelists
  sized by `max_concurrent_streams`; steady-state data path performs
  **zero** heap allocations (verified by an allocation-counting benchmark
  in CI, N9).

## 6. NUMA, alignment, and registration (accelerated transports)

- Alignment contract: segment base 4 MiB; slices 64 B; frames 8 B.
- NUMA: on multi-node hosts, reactors and their connection pools are
  pinned per topology (config `transfer.numa_aware=true`); staging rings
  allocated on the submitting thread's node. Single-node hosts (the dev
  environment) compile the same code paths with no-ops.
- RDMA MR cache (F23): interval map keyed by (base, length); registration
  reference-counted per connection; eviction on unregister. Huge pages:
  `madvise(MADV_HUGEPAGE)` for segments ≥ 1 GiB where THP=madvise
  (environment doc §3).

## 7. Memory budget per process (defaults, all bounded)

| Pool | Default bound | Overflow behavior |
|---|---|---|
| Segment memory | worker-configured | typed `NO_CAPACITY` + eviction trigger |
| Staging ring | 64 MiB | block then `STAGING_FULL` (typed) |
| Reactor freelists | `streams_max × frame_max` | backpressure window |
| Batch slots | 4096 concurrent batches | typed `TOO_MANY_BATCHES` |
| MPSC queues | 64 Ki entries | `OVERLOADED` typed |

All bounds are configuration-exposed; nothing grows unbounded
(task principle 9, MC leak register).
