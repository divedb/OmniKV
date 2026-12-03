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

#ifndef OMNIKV_META_WORKER_REGISTRY_H_
#define OMNIKV_META_WORKER_REGISTRY_H_

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "omnikv/meta/segment_allocator.h"

namespace omnikv::meta {

/// \brief Specification of a segment to register (C++ mirror of the proto
///        message; converted at the RPC boundary).
struct SegmentSpec {
  uint64_t base;   ///< worker-local virtual address
  uint64_t size;   ///< multiple of 4 MiB
  std::string name;
};

/// \brief One registered memory segment of a worker.
struct SegmentRecord {
  uint32_t segment_id;      ///< master-assigned, globally unique slot
  uint64_t incarnation;     ///< owning worker's incarnation (fencing, G8)
  uint64_t base;            ///< worker-local virtual address (owner-side)
  uint64_t size;            ///< bytes, multiple of 4 MiB
  std::string name;         ///< stable per-worker identifier
  std::unique_ptr<SegmentAllocator> allocator;
};

/// \brief Result of a successful worker registration.
struct RegistrationResult {
  uint32_t worker_id;
  uint64_t incarnation;
  std::string auth_token;
  int64_t lease_ttl_ms;
  std::vector<uint32_t> segment_ids;  ///< aligned with the request's segments
};

/// \brief A registered worker and its segments.
/// \details All fields are guarded by the owning registry shard's mutex;
/// placement snapshots hold shared_ptr copies and must treat records as
/// immutable (only `lease_deadline_ms`/`draining` mutate, under the lock).
struct WorkerRecord {
  uint32_t worker_id;
  uint64_t incarnation;
  std::string worker_name;   ///< stable identity across restarts
  std::string hostname;      ///< data-plane reachable address
  std::string auth_token;
  int64_t lease_deadline_ms = 0;
  bool draining = false;
  std::vector<std::shared_ptr<SegmentRecord>> segments;
};

/// \brief Registry of workers and their segments, with lease-based
///        fencing.
/// \details
/// Responsibilities: worker identity assignment (slot + incarnation),
/// segment registration/unregistration, worker-lease expiry sweeps, and
/// placement candidate snapshots.
///
/// Fencing model (docs/correctness.md G8, failure-model F1): a worker is
/// identified by `worker_name` (stable across restarts) and validated by
/// `{worker_id, incarnation}`. Re-registration or expiry bumps the
/// incarnation, atomically detaching the old segments; any handle or RPC
/// carrying a stale incarnation is rejected by ValidateSegment().
///
/// Ownership: SegmentRecords are shared_ptr so placement snapshots
/// (taken under a reader lock) keep allocators alive even if the owning
/// worker is fenced concurrently; the fence itself makes the segment
/// invisible for *new* allocations and fails validation at commit time.
///
/// Thread-safety: shard-granular absl::Mutex. Registration/expiry hold a
/// writer lock; heartbeats a writer lock (deadline update); snapshots and
/// validation a reader lock. No method performs I/O or holds locks across
/// allocations (docs/concurrency.md §2).
class WorkerRegistry {
 public:
  /// \brief Constructs the registry.
  /// \param[in] worker_lease_ttl_ms lease TTL granted at registration;
  ///            workers must heartbeat within TTL/3 to stay live.
  explicit WorkerRegistry(int64_t worker_lease_ttl_ms);

  /// \brief Registers (or re-registers, fencing the prior incarnation) a
  ///        worker with the given segments.
  /// \param[in] worker_name stable identity; re-registration by the same
  ///            name fences the previous incarnation
  /// \param[in] hostname data-plane address (host:port)
  /// \param[in] segments segment specifications (base, size, name); sizes
  ///            must be nonzero multiples of 4 MiB
  /// \param[in] now_ms master clock in ms
  /// \return RegistrationResult with worker identity and segment ids
  /// \retval kInvalidArgument a segment size is misaligned or a duplicate
  ///         segment name appears in the request
  /// \note Idempotent per worker_name: repeated calls fence-and-replace.
  absl::StatusOr<RegistrationResult> RegisterWorker(
      const std::string& worker_name, const std::string& hostname,
      const std::vector<SegmentSpec>& segments, int64_t now_ms);

  /// \brief Renews a worker's lease.
  /// \param[in] worker_id slot returned at registration
  /// \param[in] incarnation must match the current record
  /// \param[in] now_ms master clock in ms
  /// \retval absl::OkStatus lease renewed
  /// \retval kWorkerExpired unknown or expired worker (must re-register)
  /// \retval kFenced incarnation mismatch (stale worker identity)
  absl::Status Heartbeat(uint32_t worker_id, uint64_t incarnation,
                         int64_t now_ms);

  /// \brief Gracefully unregisters a worker.
  /// \return ids of the segments that were attached (caller reclaims
  ///         their objects), or an error status on identity mismatch.
  absl::StatusOr<std::vector<uint32_t>> UnregisterWorker(
      uint32_t worker_id, uint64_t incarnation, int64_t now_ms);

  /// \brief Marks a worker draining (no new allocations on its segments).
  /// \retval kNotFound unknown worker.
  absl::Status MarkDraining(uint32_t worker_id);

  /// \brief Expires workers whose lease deadline has passed.
  /// \param[in] now_ms master clock in ms
  /// \return ids of segments belonging to expired workers (caller
  ///         reclaims their objects and frees placement capacity).
  /// \note Called by the master maintenance loop; O(workers).
  std::vector<uint32_t> ExpireWorkers(int64_t now_ms);

  /// \brief Snapshot of placement candidates for allocation.
  /// \return live (non-draining, unexpired) segment records; the caller
  ///         holds shared ownership, so allocations may proceed without
  ///         holding any registry lock (docs/concurrency.md §2 rule 2).
  std::vector<std::shared_ptr<SegmentRecord>> PlacementCandidates();

  /// \brief Validates that a segment is live with the given incarnation.
  /// \param[in] segment_id segment to validate
  /// \param[in] incarnation expected incarnation
  /// \retval true segment is live and matches (safe to commit an
  ///         allocation referencing it)
  /// \retval false segment unknown or fenced (G8: fail, never guess)
  /// \note Used to re-validate after out-of-lock allocation.
  bool ValidateSegment(uint32_t segment_id, uint64_t incarnation) const;

  /// \brief Finds a segment record by id (for handle freeing).
  /// \return the record, or nullptr if unknown/fenced.
  std::shared_ptr<SegmentRecord> FindSegment(uint32_t segment_id) const;

  /// \brief Data-plane endpoint of the worker owning a segment.
  struct EndpointInfo {
    std::string address;     /// host:port
    std::string auth_token;  /// rotated on re-registration
  };
  /// \brief Resolves the endpoint serving a segment.
  /// \param[in] segment_id segment to resolve
  /// \return EndpointInfo of the owning worker
  /// \retval kNotFound the segment is unknown or fenced (caller maps this
  ///         to a typed FENCED outcome).
  /// \note O(registry shards) scan; worker counts are small. Cached
  ///       resolution is a documented near-term optimization.
  absl::StatusOr<EndpointInfo> EndpointForSegment(uint32_t segment_id) const;

  /// \brief Aggregate placement statistics across live segments.
  struct CapacityStats {
    uint64_t capacity_bytes = 0;
    uint64_t allocated_bytes = 0;
    size_t segment_count = 0;
    size_t worker_count = 0;
  };
  /// \brief Computes aggregate capacity statistics.
  /// \note O(segments); reader lock only. For metrics and watermarks.
  CapacityStats Capacity() const;

  /// \brief Number of registered workers (live + expired records).
  size_t WorkerCount() const;

 private:
  /// \brief Allocates the next globally unique segment id.
  uint32_t NextSegmentId() noexcept;

  struct RegistryShard {
    absl::Mutex mu;
    absl::flat_hash_map<std::string, std::shared_ptr<WorkerRecord>> by_name
        ABSL_GUARDED_BY(mu);
    absl::flat_hash_map<uint32_t, std::shared_ptr<WorkerRecord>> by_id
        ABSL_GUARDED_BY(mu);
  };

  /// \brief Returns the shard owning a worker identity.
  /// \param[in] worker_name stable worker identity
  RegistryShard& ShardFor(const std::string& worker_name) const;

  /// \brief Fences a worker: detaches segments, bumps nothing (the caller
  ///        supplies the new incarnation), returns detached segment ids.
  /// \note Caller holds the shard writer lock.
  std::vector<uint32_t> FenceLocked(WorkerRecord& worker);

  const int64_t worker_lease_ttl_ms_;
  std::vector<std::unique_ptr<RegistryShard>> shards_;
  const uint64_t shard_mask_;
  std::atomic<uint32_t> next_worker_id_{1};
  std::atomic<uint32_t> next_segment_id_{1};
};

}  // namespace omnikv::meta

#endif  // OMNIKV_META_WORKER_REGISTRY_H_
