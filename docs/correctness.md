# OmniKV Correctness Model

**Status:** Phase-0 design, v1. These are the guarantees the implementation
must uphold; every guarantee has a test in `tests/` (fault-injection hooks
listed in `docs/failure-model.md`). Performance work may never weaken a
guarantee listed here (requirements §4 policy).

---

## 1. Object identity and lifecycle

- An object is identified by its key (opaque bytes ≤ 1 KiB) within a
  namespace (default: the deployment's single namespace; sharded
  namespaces are F26 and add the namespace to identity).
- Lifecycle: `ALLOCATING` (PutStart) → `VISIBLE` (PutCommit) → `REMOVED`
  (remove/eviction/fencing). Aborted puts go `ALLOCATING` → removed.
- Object bytes are **immutable** once VISIBLE. Re-put of a VISIBLE key is
  `ALREADY_EXISTS` (typed error). Upsert is an explicit flag on
  `BatchPutStart` (default false).

## 2. Visibility and isolation

- **G1 (write isolation):** an object is never observable (lookup, get,
  exists) before its `BatchPutCommit` succeeds for that object.
- **G2 (atomic visibility per object):** visibility flips per object, not
  per batch — partial batch commits are visible partially, with per-object
  sub-status telling the client exactly which.
- **G3 (no partial reads):** a Get that observes a VISIBLE object reads
  either the complete committed bytes or fails with a typed error. It can
  never observe torn or mixed-replica content: handles are only handed out
  for VISIBLE objects, and replicas are write-complete before commit
  (PutCommit is client-issued only after all replica writes succeed —
  the SDK enforces this ordering; the master additionally trusts commit
  as the only visibility switch).
- **G4 (read-your-writes):** within a client session, after `PutBatch`
  returns success for key K, any subsequent `GetBatch`/`BatchLookup` for K
  observes K (or a typed removal/fencing outcome) — never `NOT_FOUND`
  caused by lost metadata.

## 3. Leases and reclamation

- **G5 (lease protection):** a granted read lease (renew-only, TTL
  bounded) guarantees the object's *storage* is not reclaimed while the
  lease is live. Removal/eviction of a leased object fails fast with
  `LEASED`. After expiry, reclamation may proceed.
- **G6 (lease monotonicity):** lease renewal never shortens a live lease
  (`deadline = max(deadline, now + ttl)`).
- **G7 (eviction = miss):** an evicted object behaves exactly as
  `NOT_FOUND` for subsequent accesses — never corrupted data, never a
  stale handle that dereferences reused memory (allocation slots carry
  generations; handles embed the object's allocation generation).
- **G8 (fencing):** any handle or operation referencing a
  pre-restart incarnation of a worker/segment returns `FENCED` — the
  system never performs I/O against stale addresses (protocol §4.4).
  A stale *positive* (pointer-like) reference must fail, never succeed
  unchecked; a stale *negative* (miss) is acceptable (owner's research
  invariant).
- **G9 (unpublished writes are unreadable):** `ALLOCATING`-state
  allocations are excluded from lookup and are validated-against by the
  data plane's live-set check (defense in depth).

## 4. Consistency model (what clients may assume)

- **Per-object linearizability** for metadata operations: each object's
  state transitions are atomic and observed in a single order by all
  clients (single master per namespace is the MVP authority; sharded
  namespaces preserve per-object linearizability; cross-object
  transactions do not exist — requirements non-goal #1).
- **Reads are from a snapshot decision:** `BatchLookup` returns a replica
  set that is consistent at decision time; concurrent eviction may
  invalidate a replica afterward — in that case the transfer yields
  `FENCED`/`REMOVED` and the SDK retries the lookup (bounded retry,
  failure-model §3) rather than returning wrong bytes.
- **Wrong bytes are correctness failures, never hits:** if a read's
  integrity check fails (when checksums enabled, F28), the read is a
  typed failure, not a silent hit.

## 5. Durability

- By default **none**: OmniKV is a cache. Loss of any object on failure,
  eviction, or restart is permitted and must be indistinguishable from a
  miss (G7).
- Metadata HA (F18) preserves *availability of the mapping*, not the
  bytes: snapshot/journal recovery restores mappings with a documented
  RPO; bytes may still be lost if their worker died — recovered mappings
  whose segments are fenced are pruned to misses at recovery.

## 6. Idempotency, retries, and duplicate handling

- `BatchPutStart` is idempotent per key while `ALLOCATING`: a duplicate
  start for the same key (e.g. after a client retry) returns the same
  allocation set (idempotency key = `{key, client_id, request_id}` held
  until commit/abort/lease-expiry of the ALLOCATING state).
- `Heartbeat`, `RegisterWorker`, `BatchPutAbort`, `Close(batch)` are
  idempotent.
- Duplicate data-plane writes to the same handle are benign: writes are
  idempotent over immutable allocations (same bytes by construction;
  differing bytes for the same idempotency key are a protocol violation
  and yield `MALFORMED` after the live-set check).
- Client retries follow bounded budgets with jitter; exhausted budgets
  surface typed errors (never infinite silent retry).

## 7. Bounds and resource safety invariants

- Every queue, pool, and cache in the system has an explicit bound
  (memory-management §7); overflow produces typed errors, never OOM or
  unbounded latency.
- Batches and leases are bounded in count; the master always answers
  within (bounded work × shard lock hold) — no handler may run
  unboundedly (concurrency §2).

## 8. What is explicitly NOT guaranteed

1. Cross-object atomicity or ordering.
2. Durability of bytes (cache semantics).
3. Security against a compromised master or authenticated member
   (requirements non-goal #4).
4. Correctness of concurrent mutation of a key's source buffer during an
  in-flight transfer (source pinning contract, memory-management §3).
5. Any ordering between objects in a batch beyond per-object
  linearizability.
