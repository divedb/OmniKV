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

#ifndef OMNIKV_META_MASTER_SERVICE_H_
#define OMNIKV_META_MASTER_SERVICE_H_

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <thread>

#include "absl/synchronization/mutex.h"
#include "omnikv/meta/metadata_store.h"
#include "omnikv/meta/worker_registry.h"
#include "omnikv/master/v1/master.pb.h"

namespace omnikv::meta {

/// \brief Configuration knobs for the master service.
/// \details All values are documented in docs/architecture.md §3 and
/// docs/failure-model.md §2; defaults follow docs/requirements.md.
struct MasterOptions {
  /// Read-lease TTL granted on lookup/exists hits (G5/G6).
  int64_t object_lease_ttl_ms = 60000;
  /// Two-phase put budget: ALLOCATING objects older than this are
  /// reclaimed by the maintenance sweep (failure-model F2).
  int64_t put_lease_ttl_ms = 30000;
  /// Worker liveness TTL (failure-model F1); heartbeat every TTL/3.
  int64_t worker_lease_ttl_ms = 30000;
  /// Metadata shard count (power of two).
  size_t shard_count = 1024;
  /// Replicas allocated when a request does not specify replica_num.
  uint32_t default_replica_num = 1;
  /// Aggregate used-bytes ratio at which eviction starts (high) and
  /// stops (low); hysteresis avoids thrash (docs/requirements.md F7).
  double eviction_high_watermark = 0.90;
  double eviction_low_watermark = 0.70;
  /// Maximum objects evicted per maintenance wake-up.
  size_t eviction_batch = 128;
  /// Maximum objects accepted per batch RPC (protocol.md §3).
  size_t max_batch_objects = 512;
  /// Maintenance loop period.
  int64_t maintenance_interval_ms = 250;
  /// Master clock override (test seam). When set, NowMs() returns this
  /// instead of the steady clock, making lease TTLs and maintenance
  /// deterministic in unit tests. Production leaves it empty.
  std::function<int64_t()> clock;
};

/// \brief The OmniKV master: worker registry + object metadata + lease
///        lifecycle + background maintenance.
/// \details
/// This class is the transport-independent core. The bRPC adapter
/// (`src/worker/master_main.cc`) delegates generated-service calls here;
/// unit tests drive the same methods directly with deterministic clocks
/// (all time inputs are parameters; NowMs() is the only real-clock source,
/// used by the maintenance thread and RPC handlers).
///
/// Concurrency (docs/concurrency.md §2): RPC handlers may run
/// concurrently as bthreads. Allocation is performed WITHOUT holding any
/// metadata shard lock (N4): snapshot candidates -> allocate on segment
/// allocators -> validate segment liveness -> Insert (shard writer lock).
/// The maintenance thread is the only background writer besides handlers.
///
/// Correctness contracts implemented here: G1/G2 (visibility via
/// two-phase put), G5/G6 (leases via MetadataStore), G7 (eviction = miss),
/// G8 (incarnation fencing via WorkerRegistry).
class MasterService {
 public:
  /// \brief Constructs the master and starts the maintenance thread.
  explicit MasterService(const MasterOptions& options = MasterOptions());

  /// \brief Stops the maintenance thread and joins it (graceful).
  ~MasterService();

  MasterService(const MasterService&) = delete;
  MasterService& operator=(const MasterService&) = delete;

  // --- RPC-facing operations (proto types in/out) ------------------------

  /// \brief Registers/re-registers a worker (fencing the prior
  ///        incarnation) and mounts its segments.
  void RegisterWorker(const ::omnikv::master::v1::RegisterWorkerRequest& req,
                      ::omnikv::master::v1::RegisterWorkerResponse* resp);

  /// \brief Renews a worker lease.
  void Heartbeat(const ::omnikv::master::v1::HeartbeatRequest& req,
                 ::omnikv::master::v1::HeartbeatResponse* resp);

  /// \brief Gracefully unregisters a worker; reclaims its objects.
  void UnregisterWorker(
      const ::omnikv::master::v1::UnregisterWorkerRequest& req,
      ::omnikv::master::v1::StatusResponse* resp);

  /// \brief Allocates replica handles for a batch of objects; objects are
  ///        ALLOCATING (invisible) until BatchPutCommit.
  void BatchPutStart(
      const ::omnikv::master::v1::BatchPutStartRequest& req,
      ::omnikv::master::v1::BatchPutStartResponse* resp);

  /// \brief Commits a batch of puts (makes objects visible).
  void BatchPutCommit(
      const ::omnikv::master::v1::BatchPutCommitRequest& req,
      ::omnikv::master::v1::BatchPutCommitResponse* resp);

  /// \brief Best-effort abort of a batch of puts (reclaims allocations).
  void BatchPutAbort(
      const ::omnikv::master::v1::BatchPutAbortRequest& req,
      ::omnikv::master::v1::StatusResponse* resp);

  /// \brief Looks up replica lists, optionally renewing read leases.
  void BatchLookup(const ::omnikv::master::v1::BatchLookupRequest& req,
                   ::omnikv::master::v1::BatchLookupResponse* resp);

  /// \brief Removes objects unless lease-protected.
  void BatchRemove(const ::omnikv::master::v1::BatchRemoveRequest& req,
                   ::omnikv::master::v1::BatchRemoveResponse* resp);

  /// \brief Existence check (renews leases like BatchLookup).
  void BatchExists(const ::omnikv::master::v1::BatchExistsRequest& req,
                   ::omnikv::master::v1::BatchExistsResponse* resp);

  /// \brief Aggregated statistics (metrics snapshot).
  void GetStats(const ::omnikv::master::v1::GetStatsRequest& req,
                ::omnikv::master::v1::GetStatsResponse* resp);

  /// \brief Stops accepting new writes; in-flight commits still accepted
  ///        for the drain window (graceful shutdown, F14).
  void Drain(const ::omnikv::master::v1::DrainRequest& req,
             ::omnikv::master::v1::StatusResponse* resp);

  // --- Non-RPC helpers ----------------------------------------------------

  /// \brief Master monotonic clock in ms (steady_clock since construction).
  /// \note All lease decisions use this clock only (clock-skew safe: a
  ///       skewed NTP wall clock cannot invalidate leases, F18).
  int64_t NowMs() const;

  /// \brief Runs one maintenance pass synchronously (unit tests only).
  /// \details Expires workers, expires ALLOCATING objects, and evicts to
  /// the low watermark when above the high watermark.
  void RunMaintenanceOnce(int64_t now_ms);

  /// \brief Requests an eviction pass as soon as possible (called on
  ///        allocation failure; bounded to once per interval).
  void SignalEvictionNeeded() { eviction_hint_.store(true); }

 private:
  /// \brief Allocates one object's replicas across live segments.
  /// \param[in] spec validated object specification
  /// \param[out] replicas filled on success
  /// \retval absl::OkStatus allocated
  /// \retval kDraining the master is draining
  /// \retval kNoCapacity/kRetryAfterEviction no live segment had capacity
  /// \retval kInvalidArgument invalid replica count
  absl::Status AllocateReplicas(
      const ::omnikv::master::v1::PutObjectSpec& spec,
      std::vector<::omnikv::master::v1::ReplicaProto>* replicas);

  /// \brief Returns handle slots to their segment allocators.
  /// \param[in] replicas handles to free (grouped by segment internally).
  /// \note Never called under a metadata shard lock (docs/concurrency.md).
  void FreeReplicas(const std::vector<::omnikv::master::v1::ReplicaProto>& replicas);

  /// \brief Maintenance loop body running on its own thread.
  void MaintenanceLoop();

  /// \brief Evicts lease-expired objects until below the low watermark.
  /// \return number of objects evicted.
  size_t EvictToLowWatermark(int64_t now_ms);

  const MasterOptions options_;

  MetadataStore metadata_;
  WorkerRegistry registry_;

  std::thread maintenance_thread_;
  std::atomic<bool> stop_{false};
  std::atomic<bool> draining_{false};
  std::atomic<bool> eviction_hint_{false};

  // Counters (exported via GetStats; monotonically increasing).
  std::atomic<uint64_t> put_start_total_{0};
  std::atomic<uint64_t> put_start_failures_{0};
  std::atomic<uint64_t> put_commit_total_{0};
  std::atomic<uint64_t> lookup_total_{0};
  std::atomic<uint64_t> remove_total_{0};
  std::atomic<uint64_t> evictions_total_{0};
  std::atomic<uint64_t> objects_created_total_{0};

  const std::chrono::steady_clock::time_point start_time_;
};

}  // namespace omnikv::meta

#endif  // OMNIKV_META_MASTER_SERVICE_H_
