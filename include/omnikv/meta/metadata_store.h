// Copyright 2026 OmniKV Contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef OMNIKV_META_METADATA_STORE_H_
#define OMNIKV_META_METADATA_STORE_H_

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/synchronization/mutex.h"
#include "omnikv/master/v1/master.pb.h"

namespace omnikv::meta {

// Proto value types used pervasively in metadata records.
using ::omnikv::master::v1::HandleProto;
using ::omnikv::master::v1::ReplicaProto;

/// \brief Lifecycle phase of a stored object.
enum class ObjectPhase {
  kAllocating,  ///< PutStart succeeded, commit pending: invisible (G1).
  kVisible,     ///< committed: lookupable by clients.
};

/// \brief Mutable metadata for one object, owned by exactly one shard.
/// \details
/// The lease deadline doubles as the recency clock for eviction
/// (docs/architecture.md §3.5): accesses renew it renew-only, so the
/// smallest live deadline approximates least-recently-used.
struct ObjectMetadata {
  std::vector<ReplicaProto> replicas;
  uint64_t value_length = 0;
  ObjectPhase phase = ObjectPhase::kAllocating;
  /// Master-clock deadline in ms; 0 = no live lease. Renew-only (G6):
  /// `max(current, now + ttl)` via CAS; readers hold only a shared lock
  /// while renewing, so the CAS loop is required.
  std::atomic<int64_t> lease_deadline_ms{0};

  ObjectMetadata() = default;
  ObjectMetadata(std::vector<ReplicaProto> reps, uint64_t length)
      : replicas(std::move(reps)), value_length(length) {}
};

/// \brief Result of a lookup; replica handles are copied out under the
/// shard lock so callers never hold references into the store.
struct LookupResult {
  bool found = false;
  bool visible = false;
  uint64_t value_length = 0;
  int64_t lease_deadline_ms = 0;
  std::vector<ReplicaProto> replicas;
};

/// \brief Sharded, lease-aware object metadata map.
/// \details
/// Responsibilities: keyed storage of ObjectMetadata, two-phase visibility
/// (G1/G2), renew-only read leases (G5/G6), lease-respecting removal, and
/// eviction candidate collection ordered by lease recency.
///
/// Ownership: the store owns all ObjectMetadata exclusively; Lookup
/// returns copies. The clock is supplied by the caller (the master service
/// injects its monotonic clock; tests inject deterministic time), so the
/// store itself has no hidden time dependency.
///
/// Thread-safety: shard-granular absl::Mutex; lookups/renewals take a
/// shared (reader) lock, structural changes a writer lock. Concurrency doc:
/// docs/concurrency.md §2 (rule 2: never hold a lock across allocation or
/// I/O — this class performs no allocation of segment memory and no I/O).
class MetadataStore {
 public:
  /// \brief Constructs a store with `shard_count` shards.
  /// \param[in] shard_count number of independent shards; keys map by
  ///            `absl::Hash<std::string>` modulo shard_count.
  /// \pre shard_count > 0 and a power of two (for cheap masking).
  explicit MetadataStore(size_t shard_count = 1024);

  /// \brief Inserts a new object in the kAllocating phase.
  /// \param[in] key object key (opaque bytes)
  /// \param[in,out] replicas allocated replica handles; moved into the
  ///                store on success, left untouched on failure (caller
  ///                frees them on failure paths)
  /// \param[in] value_length total object size in bytes
  /// \param[in] alloc_deadline_ms master-clock deadline after which the
  ///            unfinished put may be reclaimed by the maintenance sweep
  ///            (bounded two-phase put; failure-model F2: crashed clients'
  ///            ALLOCATING state is reclaimed instead of leaking).
  /// \retval absl::OkStatus on success
  /// \retval kAlreadyExists an object with this key exists (any phase)
  absl::Status Insert(const std::string& key,
                      std::vector<ReplicaProto>& replicas,
                      uint64_t value_length, int64_t alloc_deadline_ms);

  /// \brief Marks an allocating object visible.
  /// \param[in] key object key
  /// \retval absl::OkStatus object is now visible
  /// \retval kNotFound no object with this key
  /// \note Idempotent: marking an already-visible object succeeds.
  absl::Status MarkVisible(const std::string& key);

  /// \brief Looks up an object, optionally renewing its read lease.
  /// \param[in] key object key
  /// \param[in] now_ms master clock in ms (used for lease renewal)
  /// \param[in] renew_lease when true and the object is visible, renew
  ///            the lease to `now_ms + ttl_ms` (monotonic max)
  /// \param[in] ttl_ms lease TTL used when renewing
  /// \return LookupResult; `found=false` means kNotFound semantics.
  /// \details
  /// kAllocating objects are reported as found-but-not-visible so callers
  /// map them to `kReplicaNotReady` (G1: invisible until commit).
  LookupResult Lookup(const std::string& key, int64_t now_ms,
                      bool renew_lease, int64_t ttl_ms);

  /// \brief Existence check that also renews leases (like Lookup).
  /// \retval true object exists (visible objects count as "exists")
  LookupResult Exists(const std::string& key, int64_t now_ms,
                      bool renew_lease, int64_t ttl_ms);

  /// \brief Removes an object unless a live lease protects it.
  /// \param[in] key object key
  /// \param[in] now_ms master clock in ms
  /// \param[out] out_replicas if non-null, receives the object's replica
  ///             handles on successful removal (caller returns the slots
  ///             to their segment allocators after releasing the shard
  ///             lock).
  /// \retval absl::OkStatus removed
  /// \retval kNotFound no such object
  /// \retval kLeased a live lease protects the object (fail-fast, G5)
  /// \note A kAllocating object may be removed by this call (abort path);
  ///       leases only protect visible objects.
  absl::Status Remove(const std::string& key, int64_t now_ms,
                      std::vector<ReplicaProto>* out_replicas = nullptr);

  /// \brief Removes all objects regardless of leases (admin path).
  /// \return number of objects removed.
  /// \warning Requires operator authorization by the caller (RPC layer);
  ///       it intentionally bypasses lease protection.
  size_t RemoveAll();

  /// \brief Collects eviction candidates ordered by least recency.
  /// \param[in] now_ms master clock in ms
  /// \param[in] max_count maximum number of keys to return
  /// \return keys with expired leases, least-recent (smallest deadline)
  ///         first. kAllocating objects are never candidates (G5 corollary:
  ///       in-flight puts are immune to eviction).
  std::vector<std::pair<std::string, int64_t>> CollectEvictionCandidates(
      int64_t now_ms, size_t max_count);

  /// \brief Counts live objects across all shards.
  /// \note O(shard_count) exclusive-lock walk; for metrics only.
  size_t Size();

  /// \brief Reclaims objects whose replicas reference a fenced segment.
  /// \param[in] segment_id the fenced segment
  /// \return number of objects removed (their last valid replica pointed
  ///         at the fenced segment).
  /// \details
  /// Runs when a worker is fenced (failure-model F1): objects whose
  /// replicas are all invalid are removed; objects with remaining valid
  /// replicas keep those replicas (partial replication preserved).
  size_t ReclaimSegment(uint32_t segment_id);

  /// \brief Removes ALLOCATING objects past their alloc deadline.
  /// \param[in] now_ms master clock in ms
  /// \return keys and replica handles of the reclaimed objects; the caller
  ///         returns the handles to their segment allocators.
  /// \note Visible objects are never touched (G1: only aborted puts expire).
  std::vector<std::pair<std::string, std::vector<ReplicaProto>>>
  ExpireAllocating(int64_t now_ms);

 private:
  struct Shard {
    absl::Mutex mu;
    absl::flat_hash_map<std::string, std::unique_ptr<ObjectMetadata>> map
        ABSL_GUARDED_BY(mu);
  };

  /// \brief Returns the shard for a key.
  Shard& ShardFor(const std::string& key);

  std::vector<std::unique_ptr<Shard>> shards_;
  const size_t shard_count_;
  const uint64_t shard_mask_;
};

}  // namespace omnikv::meta

#endif  // OMNIKV_META_METADATA_STORE_H_
