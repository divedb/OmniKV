# OmniKV Protocol Specification

**Status:** Phase-0 design, v1. This document is normative for
`src/proto/omnikv.proto` and the transfer framing in `src/transfer`.
Wire changes require a protocol version bump and one minor release of
dual-stack support (requirements §6).

---

## 1. Versioning and compatibility

- Control plane: bRPC services are named with a major version
  (`omnikv.master.v1.MasterService`). Within v1, protobuf field additions
  are the only allowed changes; removals/renumbering bump to v2 with a
  dual-serve transition.
- Data plane: every frame header carries `protocol_version` (u8); servers
  reject unsupported versions with `ERR_UNSUPPORTED_VERSION` before any
  state change.
- All integers are little-endian; all lengths are in bytes; all handles
  are capabilities (§3), never raw addresses.

## 2. Object model

- **Key:** opaque bytes, ≤ 1 KiB (client-defined structure; recommended
  layout for LLM KV in `docs/requirements.md` F27 is a client concern).
- **Value:** immutable byte sequence, 1 B … 256 MiB, written as 1..N
  slices (each ≤ 4 MiB — segment slab class limit).
- **Handle (capability):**
  ```text
  Handle { segment_id: u32, incarnation: u64, offset: u64, length: u64 }
  ```
  `segment_id` is a master-assigned slot; `incarnation` fences restarts;
  `offset` is relative to the segment base. Resolving to a virtual
  address happens **only** inside the segment owner after validation
  (architecture §4.2).

## 3. Control plane: bRPC + protobuf

Service: `omnikv.master.v1.MasterService` (bRPC, default port 51051).
Message sketch (see `src/proto/omnikv.proto` for the canonical definition):

```protobuf
message HandleProto { uint32 segment_id = 1; uint64 incarnation = 2;
                       uint64 offset = 3; uint64 length = 4; }
message ReplicaProto { repeated HandleProto slices = 1; }
enum StatusProto { OK = 0; ... }  // mirrors omnikv::ErrorCode, normative

service MasterService {
  // Session lifecycle
  rpc RegisterWorker(RegisterWorkerRequest) returns (RegisterWorkerResponse);
  rpc Heartbeat(HeartbeatRequest) returns (HeartbeatResponse);
  rpc UnregisterWorker(UnregisterWorkerRequest) returns (StatusResponse);

  // Object metadata (batch-first; single ops are batch-of-one)
  rpc BatchPutStart(BatchPutStartRequest) returns (BatchPutStartResponse);
  rpc BatchPutCommit(BatchPutCommitRequest) returns (BatchPutCommitResponse);
  rpc BatchPutAbort(BatchPutAbortRequest) returns (StatusResponse);
  rpc BatchLookup(BatchLookupRequest) returns (BatchLookupResponse);
  rpc BatchRemove(BatchRemoveRequest) returns (BatchRemoveResponse);
  rpc BatchExists(BatchExistsRequest) returns (BatchExistsResponse);

  // Admin
  rpc GetStats(GetStatsRequest) returns (GetStatsResponse);
  rpc Drain(DrainRequest) returns (StatusResponse);
}
```

Semantics (each RPC's contract; failures map to `docs/failure-model.md`):

| RPC | Contract |
|---|---|
| `RegisterWorker` | idempotent by worker identity; returns `worker_id`, `incarnation`, `auth_token`, lease TTL; mounts listed segments (4 MiB-aligned, ≤ 8 GiB each); re-registration fences prior incarnation |
| `Heartbeat` | renews worker lease; reports segment health + per-segment free stats; carries master→worker notifications (fenced objects, eviction results) |
| `BatchPutStart` | per-object: allocate replica slices (placement policy) or return typed error (`ALREADY_EXISTS`, `NO_CAPACITY`, `RETRY_AFTER_EVICTION`, `FENCED`); objects invisible to lookups until commit |
| `BatchPutCommit` | per-object: flip to visible; `OBJECT_NOT_FOUND` if aborted/expired/evicted meanwhile; `LEASED` if protected |
| `BatchPutAbort` | best-effort reclamation of the start's allocations; idempotent |
| `BatchLookup` | per-key: replica handle lists + status; **grants/renews read leases**; `FENCED`/`REPLICA_NOT_READY`/`NOT_FOUND` typed |
| `BatchRemove` | per-key: remove unless leased (`LEASED` typed, fail-fast) |
| `BatchExists` | per-key existence; renews leases |
| `Drain` | stop accepting new writes; drain in-flight (graceful shutdown, F14) |

Batch limits: ≤ 512 objects or ≤ 64 MiB total descriptors per RPC;
`ERR_BATCH_TOO_LARGE` beyond. Sub-status is always per-object — partial
success is explicit (F2).

## 4. Data plane: TCP frame protocol

### 4.1 Connection establishment

1. Client connects (pooled, `SO_REUSEPORT`-balanced reactor on server).
2. **Handshake (first frame on the connection):**
   ```text
   HandshakeRequest  { magic "OKV1", protocol_version u8, auth_token u128,
                       flags u32 (reserved) }
   HandshakeResponse { magic "OKV1", status u32, server_version u8,
                       max_stream_id u32, max_frame_size u32 }
   ```
   The token is per-worker, issued by the master at registration; workers
   rotate tokens on re-registration. Failed handshake → close (MC-§7.1:
   unauthenticated data plane).
3. Post-handshake, the connection multiplexes independent **streams**
   (`stream_id` u32, one per in-flight transfer request).

### 4.2 Request frames (client → server)

```text
FrameHeader { magic u16 = 0x4F4B ("OK"), protocol_version u8, type u8,
              stream_id u32, flags u32, deadline_ms_remaining u32,
              length u32 }        // 20 bytes, packed, no padding
```

Frame types:

| Type | Payload | Meaning |
|---|---|---|
| `WRITE_REQ` | `WriteHeader{handle, slice_index u32, total_slices u32, value_length u64}` + `length` bytes of data | write data at capability |
| `READ_REQ` | `ReadHeader{handle, value_length u64}` | read `length` bytes from capability |
| `CANCEL` | stream_id only | cancel in-flight stream (F20) |

Chunking: large payloads are split into `max_frame_size` (default 1 MiB)
data frames sharing the `stream_id`; each frame is self-contained (header
repeats handle so the server can validate independently; per-frame
validation is O(1) against the registration table).

### 4.3 Response frames (server → client)

| Type | Payload | Meaning |
|---|---|---|
| `WRITE_ACK` | `TransferStatus` | success / typed failure of the write stream |
| `READ_DATA` | data frames | chunked payload with same header format |
| `READ_EOF` | `TransferStatus` | terminal status of the read stream |
| `ERROR` | `ErrorFrame{status, detail}` | connection-level error (bad auth, bad version, malformed) |

`TransferStatus` values: `COMPLETED`, `FAILED`, `TIMEOUT`, `CANCELED`,
`FENCED`, `OUT_OF_RANGE`, `AUTH_FAILED`, `MALFORMED`. The server produces
real `TIMEOUT`s (deadline in every header) — never wedges silently
(MC-§7.4).

### 4.4 Server-side validation rules (normative)

Before any memory access for a frame's handle:
1. `segment_id` resolves in the owner's registration table; else
   `FENCED`.
2. `incarnation` equals the current record; else `FENCED` (stale
   incarnation = pre-restart reference).
3. `offset + length ≤ segment_size`; else `OUT_OF_RANGE`.
4. For writes: the handle must be in the master-allocated live set
   (owner cross-checks against its allocation mirror) — defense in depth
   against use-after-eviction.
Any violation returns the typed status; **no byte is touched**.

### 4.5 Flow control and backpressure

- Per-connection in-flight bytes bounded by a window (default 16 MiB);
  exceeding blocks the client's submit (bounded, not silent).
- Server queues are bounded per reactor; overflow → typed
  `OVERLOADED` with `retry_after_ms` hint (F22 admission control).

### 4.6 Completion notification (client side)

- Each batch owns an eventfd; stream terminal status updates the batch's
  slot-map status array; when all streams terminate, the eventfd is
  signaled (F3). Polling mode reads the status array directly.
- Client never busy-polls by default (MC-§6).

## 5. Shared-memory transport protocol (near-term)

Handshake identifies the segment `shm_id` (memfd name); "frames" are
equivalent structures written into a bounded command ring in the shared
header; the executor is the writer thread; completions delivered through a
shared eventfd. Addressing remains capability-relative — the mapped base
is resolved locally on each side.

## 6. Error code registry (domain)

```text
0                     OK
1..99                 generic (CANCELLED, DEADLINE, UNAVAILABLE, ...)
100..199              argument/validation (INVALID_KEY, BATCH_TOO_LARGE, ...)
200..299              metadata (NOT_FOUND, ALREADY_EXISTS, LEASED, FENCED, REPLICA_NOT_READY)
300..399              allocation (NO_CAPACITY, RETRY_AFTER_EVICTION, SEGMENT_FULL)
400..499              transfer (TIMEOUT, CANCELED, FENCED, OUT_OF_RANGE, AUTH_FAILED, OVERLOADED, MALFORMED, PEER_UNREACHABLE)
500..599              worker lifecycle (WORKER_EXPIRED, SEGMENT_INVALID, INCARNATION_MISMATCH)
600..699              internal (INTERNAL, NOT_IMPLEMENTED, UNSUPPORTED_VERSION)
```

Rules: every error is surfaced, never swallowed (F10); `absl::Status`
carries the numeric code + message + optional `omnikv.StatusDetail` proto
(per-object sub-status, retry hints). Codes are append-only; meanings
never change.

## 7. Authentication and threat model

- Data plane: per-worker token from the master (rotated on
  re-registration); validates the peer is a cluster member. Not a defense
  against a compromised master or member (requirements non-goal #4).
- Control plane: bRPC cluster-internal; no authn in MVP (documented);
  mTLS deferred.
- Validation rules in §4.4 are the security floor regardless of authn.
