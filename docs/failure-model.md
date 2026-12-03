# OmniKV Failure Model

**Status:** Phase-0 design, v1. Every row has a fault-injection test in
`tests/integration/` (hook listed). "Client-visible outcome" is the
contract; anything not listed here is a bug.

Legend: outcome codes refer to `docs/protocol.md` §6.

---

## 1. Failure modes and contracts

| # | Failure | Detection | Client-visible outcome | Recovery | Injection hook |
|---|---|---|---|---|---|
| F1 | Client crashes (SIGKILL) | worker's master lease expires (default 30 s) | other clients: objects on its segments become `FENCED` lookups, then pruned to `NOT_FOUND`; placements avoid it | master fences segment, releases allocations | `kill -9` worker in test; advance lease clock |
| F2 | Worker crashes mid-batch (client = worker app) | same as F1; data plane streams fail on socket reset | in-flight transfers → `FAILED`/`PEER_UNREACHABLE`; puts → `BatchPutAbort` path | master reclaims ALLOCATING state after put lease expiry | kill worker during transfer |
| F3 | Master crashes | clients' bRPC calls fail | typed `UNAVAILABLE`; SDK retries with budget; data-plane transfers to live workers continue to completion; **new puts/gets fail after retry budget** | master restart + journal/snapshot recovery (F18: RPO = last snapshot + journal tail) | kill master in test |
| F4 | Master restart (with recovery) | incarnation/epoch in journal | mappings recovered; fenced segments pruned to misses (correctness G7/G8) | clients reconnect automatically (channel-level) | restart master in test |
| F5 | Network partition (client↔master) | RPC deadline | `DEADLINE_EXCEEDED` after bounded retry; put aborts (best-effort) may be undeliverable → ALLOCATING states expire via put-lease | partition heals; expired states reclaimed | `iptables`/netem drop rules |
| F6 | Network partition (client↔worker data plane) | transfer deadline (protocol §4.2) | `TIMEOUT` on affected streams; batch terminal; SDK retry/failover to next replica | retransmit via new connection from pool | netem delay/drop on data port |
| F7 | Slow worker (not dead) | deadlines + heartbeat slack | deadlines fire (`TIMEOUT`), failover to other replicas; slow worker stays in registry until lease expiry | none needed (scheduling avoids via load signals later) | netem latency injection |
| F8 | Partial transfer (connection dies mid-stream) | socket error | stream `FAILED`; batch continues other streams; retry policy resubmits failed streams only | connection pool replaces conn | kill connection via `ss -K` |
| F9 | Duplicate request (client retry after lost response) | idempotency keys | same allocation returned (PutStart), benign re-write (data plane), no double-commit effects | n/a (idempotent by design) | test harness replays RPCs |
| F10 | Out-of-order completion (multi-replica) | n/a (unordered by design) | per-stream statuses; commit only after all replica writes terminal | n/a | async test with shuffling |
| F11 | Metadata service (bRPC) unavailable at startup | connect failure | typed `UNAVAILABLE`; SDK fails fast with clear message; no partial state | client retries startup with backoff | start SDK before master |
| F12 | Worker memory exhausted | allocation returns null | `NO_CAPACITY` per object; eviction triggered (async); retry hint `RETRY_AFTER_EVICTION` | eviction frees capacity; put retries bounded | fill segment in test |
| F13 | Master metadata memory exhausted | shard map limit | `TOO_MANY_OBJECTS` typed; admission control rejects new objects | operator action (documented metric/alarm) | small-limit config in test |
| F14 | Queue saturation (data plane) | bounded queue overflow | `OVERLOADED` + `retry_after_ms` | client backs off (SDK policy) | shrink queue bound in test |
| F15 | Corrupted frame (bit flip / malicious) | magic+version+length validation, live-set check | `MALFORMED`; connection dropped; counter incremented | connection replaced | raw socket fuzz harness |
| F16 | Resource leak (batch/handle/stream) | slot generation counters; CI allocation-count tests | stale use → `STALE_HANDLE` | slots recycled by generation | long-run soak with churn |
| F17 | Eviction racing with read | lease check in eviction | read keeps `LEASED` protection (G5) or sees `NOT_FOUND` if already evicted (G7) — never torn data | n/a | concurrent evict+get test |
| F18 | Clock skew (lease timing) | leases use master monotonic clock only | no correctness impact; worst case earlier/later eviction within TTL bound | n/a | simulated clock offsets in unit test |
| F19 | Graceful shutdown of worker | `Drain` + `UnregisterWorker` | in-flight batches complete or `CANCELED` within bounded time; new ops typed `DRAINING` | n/a | `Drain` API test |
| F20 | Segment unmount (explicit) | `RegisterWorker` update | objects' lookups → `NOT_FOUND` after unmount propagation; in-flight transfers validated by live-set (G9) | n/a | unmount test |

## 2. Backpressure and admission control summary

- Bounded queues everywhere with typed overflow (F14).
- Retry budgets: per-batch default 3 attempts with exponential backoff +
  jitter; exhaustion surfaces the last typed error.
- Deadline propagation: application deadline → RPC timeout → transfer
  frame `deadline_ms_remaining` (decremented per hop).
- Eviction admission: capacity watermarks (high 90%, low 70% per segment)
  trigger background eviction; put failures get retry hints (F12).

## 3. SDK retry policy (normative)

```
on UNAVAILABLE / PEER_UNREACHABLE / OVERLOADED: retry with backoff (bounded)
on FENCED / NOT_FOUND / ALREADY_EXISTS / LEASED: surface to caller (no retry)
on TIMEOUT: failover to next replica, then retry lookup once, then surface
on auth/MALFORMED: surface immediately (connection already replaced)
```

## 4. Crash-consistency (master journal, near-term F18)

- Journal entries: worker registration/unregistration/fencing, put
  start/commit/abort, remove, eviction, lease-policy changes — each with
  the shard's monotonic sequence number.
- Recovery: load snapshot, replay journal tail, prune fenced segments.
  Idempotent replay (entries carry sequence numbers; apply-once).
- RPO statement: at most `snapshot_interval` + journal tail lost on
  unrecoverable master disk loss — documented, not zero.

## 5. Things deliberately not handled

1. Byzantine members (trust model: authenticated members are honest).
2. Multi-master split-brain (single master per namespace in MVP; sharded
   namespaces have disjoint key spaces with fenced leaders only in F26+).
3. Disk-sector-level data integrity on the worker (checksums F28 optional
   cover in-object integrity; storage tier adds its own when enabled).
