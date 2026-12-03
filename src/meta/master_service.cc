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

#include "omnikv/meta/master_service.h"

#include <chrono>

#include "absl/strings/str_cat.h"
#include "omnikv/core/status.h"

namespace omnikv::meta {
namespace pb = ::omnikv::master::v1;

namespace {

/// \brief Maximum accepted key length (protocol.md §2).
constexpr size_t kMaxKeyLength = 1024;

/// \brief Maximum accepted value length (protocol.md §2).
constexpr uint64_t kMaxValueLength = 256ULL << 20;

/// \brief Slice length ceiling = segment slab size (protocol.md §2).
constexpr uint64_t kMaxSliceLength = SegmentAllocator::kSlabSize;

/// \brief Converts a domain ErrorCode to its proto enum.
pb::StatusProto ToProtoStatus(ErrorCode code) {
  return static_cast<pb::StatusProto>(static_cast<int32_t>(code));
}

/// \brief Validates one object specification.
/// \retval absl::OkStatus the spec can be served.
absl::Status ValidateSpec(const pb::PutObjectSpec& spec) {
  if (spec.key().empty() || spec.key().size() > kMaxKeyLength) {
    return MakeStatus(ErrorCode::kInvalidKey,
                      absl::StrCat("key size ", spec.key().size()));
  }
  if (spec.value_length() == 0 || spec.value_length() > kMaxValueLength) {
    return MakeStatus(ErrorCode::kInvalidKey,
                      absl::StrCat("value length ", spec.value_length()));
  }
  if (spec.slice_lengths().empty()) {
    return MakeStatus(ErrorCode::kInvalidKey, "empty slice list");
  }
  uint64_t total = 0;
  for (uint64_t slice : spec.slice_lengths()) {
    if (slice == 0 || slice > kMaxSliceLength) {
      return MakeStatus(ErrorCode::kInvalidKey,
                        absl::StrCat("slice length ", slice));
    }
    total += slice;
  }
  if (total != spec.value_length()) {
    return MakeStatus(ErrorCode::kInvalidKey,
                      absl::StrCat("slice sum ", total, " != value ",
                                   spec.value_length()));
  }
  return absl::OkStatus();
}

}  // namespace

namespace {

/// \brief Resolves data-plane endpoints for each replica in place.
/// \param[in] registry worker registry to query
/// \param[in,out] replicas handles with endpoints filled on success
/// \retval absl::OkStatus all endpoints resolved
/// \retval kNotFound a segment was fenced concurrently (caller maps to
///         kFenced; protocol G8: fail, never guess).
absl::Status FillEndpoints(const WorkerRegistry& registry,
                           std::vector<pb::ReplicaProto>& replicas) {
  for (pb::ReplicaProto& replica : replicas) {
    if (replica.slices().empty()) {
      return MakeStatus(ErrorCode::kInternal, "replica without slices");
    }
    absl::StatusOr<WorkerRegistry::EndpointInfo> endpoint =
        registry.EndpointForSegment(replica.slices(0).segment_id());
    if (!endpoint.ok()) {
      return MakeStatus(ErrorCode::kFenced,
                        absl::StrCat("segment ",
                                     replica.slices(0).segment_id(),
                                     " fenced"));
    }
    replica.mutable_endpoint()->set_address(endpoint->address);
    replica.mutable_endpoint()->set_auth_token(endpoint->auth_token);
  }
  return absl::OkStatus();
}

}  // namespace

MasterService::MasterService(const MasterOptions& options)
    : options_(options),
      metadata_(options.shard_count),
      registry_(options.worker_lease_ttl_ms),
      start_time_(std::chrono::steady_clock::now()) {
  maintenance_thread_ = std::thread([this] { MaintenanceLoop(); });
}

MasterService::~MasterService() {
  stop_.store(true, std::memory_order_release);
  if (maintenance_thread_.joinable()) maintenance_thread_.join();
}

int64_t MasterService::NowMs() const {
  // Test seam: a deterministic clock keeps lease semantics testable
  // (docs/concurrency.md: all time decisions flow through this clock).
  if (options_.clock) return options_.clock();
  return std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::steady_clock::now() - start_time_)
      .count();
}

// ---------------------------------------------------------------------------
// Worker session lifecycle
// ---------------------------------------------------------------------------

void MasterService::RegisterWorker(const pb::RegisterWorkerRequest& req,
                                    pb::RegisterWorkerResponse* resp) {
  resp->Clear();  // defensive: responses are reusable
  std::vector<SegmentSpec> segments;
  segments.reserve(static_cast<size_t>(req.segments().size()));
  for (const pb::SegmentSpec& spec : req.segments()) {
    segments.push_back(SegmentSpec{spec.base(), spec.size(), spec.name()});
  }
  absl::StatusOr<RegistrationResult> result =
      registry_.RegisterWorker(req.worker_name(), req.hostname(), segments,
                               NowMs());
  if (!result.ok()) {
    resp->set_status(ToProtoStatus(GetErrorCode(result.status())));
    return;
  }
  resp->set_status(pb::STATUS_OK);
  resp->set_worker_id(result->worker_id);
  resp->set_incarnation(result->incarnation);
  resp->set_auth_token(result->auth_token);
  resp->set_lease_ttl_ms(static_cast<uint64_t>(result->lease_ttl_ms));
  for (uint32_t segment_id : result->segment_ids) {
    resp->add_segment_ids(segment_id);
  }
}

void MasterService::Heartbeat(const pb::HeartbeatRequest& req,
                              pb::HeartbeatResponse* resp) {
  resp->Clear();  // defensive: responses are reusable
  absl::Status status =
      registry_.Heartbeat(req.worker_id(), req.incarnation(), NowMs());
  resp->set_status(ToProtoStatus(GetErrorCode(status)));
  resp->set_lease_ttl_ms(static_cast<uint64_t>(options_.worker_lease_ttl_ms));
}

void MasterService::UnregisterWorker(const pb::UnregisterWorkerRequest& req,
                                      pb::StatusResponse* resp) {
  resp->Clear();  // defensive: responses are reusable
  absl::StatusOr<std::vector<uint32_t>> detached =
      registry_.UnregisterWorker(req.worker_id(), req.incarnation(), NowMs());
  if (!detached.ok()) {
    resp->set_status(ToProtoStatus(GetErrorCode(detached.status())));
    return;
  }
  for (uint32_t segment_id : *detached) {
    // Objects whose last replica lived on the detached segments become
    // misses (G7/G8); the segment allocators are dropped with the record.
    metadata_.ReclaimSegment(segment_id);
  }
  resp->set_status(pb::STATUS_OK);
}

// ---------------------------------------------------------------------------
// Object metadata: batch-first operations
// ---------------------------------------------------------------------------

absl::Status MasterService::AllocateReplicas(
    const pb::PutObjectSpec& spec, std::vector<pb::ReplicaProto>* replicas) {
  if (draining_.load(std::memory_order_acquire)) {
    return MakeStatus(ErrorCode::kDraining, "master is draining");
  }
  const uint32_t replica_num =
      spec.replica_num() == 0 ? options_.default_replica_num
                              : spec.replica_num();
  if (replica_num == 0 || replica_num > 8) {
    return MakeStatus(ErrorCode::kInvalidArgument,
                      absl::StrCat("replica_num ", replica_num));
  }

  // Snapshot placement candidates WITHOUT holding any metadata lock
  // (docs/concurrency.md §2 rule 2; fixes Mooncake's allocation-under-
  // shard-lock defect).
  std::vector<std::shared_ptr<SegmentRecord>> candidates =
      registry_.PlacementCandidates();
  if (candidates.empty()) {
    return MakeStatus(ErrorCode::kNoCapacity, "no live segments");
  }

  replicas->clear();
  replicas->reserve(replica_num);
  for (uint32_t r = 0; r < replica_num; ++r) {
    pb::ReplicaProto replica;
    bool allocated_all_slices = true;
    size_t next_candidate = 0;  // round-robin across candidates per replica
    for (uint64_t slice_length : spec.slice_lengths()) {
      bool slice_allocated = false;
      // Try each candidate once; a failed allocation means "next segment".
      for (size_t attempt = 0; attempt < candidates.size(); ++attempt) {
        const SegmentRecord& candidate =
            *candidates[(next_candidate + attempt) % candidates.size()];
        std::optional<uint64_t> offset =
            candidate.allocator->Allocate(static_cast<uint32_t>(slice_length));
        if (!offset.has_value()) continue;
        // Validate liveness AFTER allocation: a fence racing the snapshot
        // must not leak committed handles (G8).
        if (!registry_.ValidateSegment(candidate.segment_id,
                                       candidate.incarnation)) {
          candidate.allocator->Free(*offset,
                                    static_cast<uint32_t>(slice_length));
          continue;
        }
        pb::HandleProto handle;
        handle.set_segment_id(candidate.segment_id);
        handle.set_incarnation(candidate.incarnation);
        handle.set_offset(*offset);
        handle.set_length(slice_length);
        *replica.add_slices() = std::move(handle);
        next_candidate =
            (next_candidate + attempt + 1) % candidates.size();
        slice_allocated = true;
        break;
      }
      if (!slice_allocated) {
        allocated_all_slices = false;
        break;
      }
    }
    if (!allocated_all_slices) {
      // Roll back this replica's partial slices.
      FreeReplicas({replica});
      // Signal the maintenance thread: capacity pressure is the likely
      // cause; eviction frees room for future puts (F7/F12).
      SignalEvictionNeeded();
      return MakeStatus(ErrorCode::kNoCapacity,
                        "no segment had capacity for all slices");
    }
    replicas->push_back(std::move(replica));
  }
  return absl::OkStatus();
}

void MasterService::FreeReplicas(
    const std::vector<pb::ReplicaProto>& replicas) {
  // Group by segment so each registry lookup happens once per segment.
  absl::flat_hash_map<uint32_t, std::vector<const pb::HandleProto*>> by_segment;
  for (const pb::ReplicaProto& replica : replicas) {
    for (const pb::HandleProto& handle : replica.slices()) {
      by_segment[handle.segment_id()].push_back(&handle);
    }
  }
  for (const auto& [segment_id, handles] : by_segment) {
    std::shared_ptr<SegmentRecord> segment = registry_.FindSegment(segment_id);
    if (segment == nullptr) continue;  // fenced segment: allocator is gone
    for (const pb::HandleProto* handle : handles) {
      segment->allocator->Free(static_cast<uint64_t>(handle->offset()),
                               static_cast<uint32_t>(handle->length()));
    }
  }
}

void MasterService::BatchPutStart(const pb::BatchPutStartRequest& req,
                                  pb::BatchPutStartResponse* resp) {
  resp->Clear();  // defensive: responses are reusable
  put_start_total_.fetch_add(1, std::memory_order_relaxed);
  if (static_cast<size_t>(req.objects().size()) > options_.max_batch_objects) {
    resp->clear_results();
    // Whole-batch rejection: fill sub-statuses so clients can map codes
    // uniformly (partial success is per-object only for other errors).
    for (int i = 0; i < req.objects().size(); ++i) {
      resp->add_results()->set_status(pb::STATUS_BATCH_TOO_LARGE);
    }
    return;
  }

  const int64_t now = NowMs();
  for (const pb::PutObjectSpec& spec : req.objects()) {
    pb::ObjectPutStartResult* result = resp->add_results();
    absl::Status validation = ValidateSpec(spec);
    if (!validation.ok()) {
      result->set_status(ToProtoStatus(GetErrorCode(validation)));
      continue;
    }

    std::vector<pb::ReplicaProto> replicas;
    absl::Status allocation = AllocateReplicas(spec, &replicas);
    if (!allocation.ok()) {
      put_start_failures_.fetch_add(1, std::memory_order_relaxed);
      result->set_status(ToProtoStatus(GetErrorCode(allocation)));
      continue;
    }

    // Resolve data-plane endpoints; a concurrent fence surfaces as a
    // typed error with the allocations returned to their segments.
    if (absl::Status endpoints = FillEndpoints(registry_, replicas);
        !endpoints.ok()) {
      put_start_failures_.fetch_add(1, std::memory_order_relaxed);
      FreeReplicas(replicas);
      result->set_status(ToProtoStatus(GetErrorCode(endpoints)));
      continue;
    }
    // Build the response handles BEFORE Insert consumes the vector.
    for (const pb::ReplicaProto& replica : replicas) {
      *result->add_replicas() = replica;
    }
    absl::Status insert = metadata_.Insert(
        spec.key(), replicas, spec.value_length(),
        now + options_.put_lease_ttl_ms);
    if (!insert.ok()) {
      // kAlreadyExists: Insert leaves `replicas` untouched; return the
      // freshly allocated slots to their segments.
      put_start_failures_.fetch_add(1, std::memory_order_relaxed);
      FreeReplicas(replicas);
      result->set_status(ToProtoStatus(GetErrorCode(insert)));
      continue;
    }
    objects_created_total_.fetch_add(1, std::memory_order_relaxed);
    result->set_status(pb::STATUS_OK);
  }
}

void MasterService::BatchPutCommit(const pb::BatchPutCommitRequest& req,
                                   pb::BatchPutCommitResponse* resp) {
  resp->Clear();  // defensive: responses are reusable
  const int64_t now = NowMs();
  for (const std::string& key : req.keys()) {
    pb::ObjectResult* result = resp->add_results();
    absl::Status status = metadata_.MarkVisible(key);
    if (!status.ok()) {
      result->set_status(ToProtoStatus(GetErrorCode(status)));
      continue;
    }
    put_commit_total_.fetch_add(1, std::memory_order_relaxed);
    result->set_status(pb::STATUS_OK);
  }
  (void)now;
}

void MasterService::BatchPutAbort(const pb::BatchPutAbortRequest& req,
                                  pb::StatusResponse* resp) {
  resp->Clear();  // defensive: responses are reusable
  const int64_t now = NowMs();
  resp->set_status(pb::STATUS_OK);
  for (const std::string& key : req.keys()) {
    std::vector<pb::ReplicaProto> replicas;
    absl::Status status = metadata_.Remove(key, now, &replicas);
    if (status.ok()) FreeReplicas(replicas);
    // Individual failures (not found / leased) do not fail the batch:
    // abort is best-effort and idempotent (failure-model).
  }
}

void MasterService::BatchLookup(const pb::BatchLookupRequest& req,
                                pb::BatchLookupResponse* resp) {
  resp->Clear();  // defensive: responses are reusable
  lookup_total_.fetch_add(1, std::memory_order_relaxed);
  const int64_t now = NowMs();
  for (const std::string& key : req.keys()) {
    pb::ObjectLookupResult* result = resp->add_results();
    LookupResult lookup = metadata_.Lookup(key, now, req.renew_lease(),
                                           options_.object_lease_ttl_ms);
    if (!lookup.found) {
      result->set_status(pb::STATUS_NOT_FOUND);
      continue;
    }
    if (!lookup.visible) {
      // G1: allocating objects are invisible; callers retry or abort.
      result->set_status(pb::STATUS_REPLICA_NOT_READY);
      continue;
    }
    result->set_status(pb::STATUS_OK);
    result->set_value_length(lookup.value_length);
    result->set_lease_deadline_ms(
        static_cast<uint64_t>(lookup.lease_deadline_ms));
    // Re-resolve endpoints at lookup time so re-registration token
    // rotation is reflected immediately (docs/protocol.md §3).
    std::vector<pb::ReplicaProto> response_replicas = lookup.replicas;
    if (absl::Status endpoints = FillEndpoints(registry_, response_replicas);
        !endpoints.ok()) {
      result->set_status(ToProtoStatus(GetErrorCode(endpoints)));
      continue;
    }
    for (const pb::ReplicaProto& replica : response_replicas) {
      *result->add_replicas() = replica;
    }
  }
}

void MasterService::BatchRemove(const pb::BatchRemoveRequest& req,
                                pb::BatchRemoveResponse* resp) {
  resp->Clear();  // defensive: responses are reusable
  const int64_t now = NowMs();
  for (const std::string& key : req.keys()) {
    pb::ObjectResult* result = resp->add_results();
    std::vector<pb::ReplicaProto> replicas;
    absl::Status status = metadata_.Remove(key, now, &replicas);
    if (status.ok()) {
      remove_total_.fetch_add(1, std::memory_order_relaxed);
      FreeReplicas(replicas);
    }
    result->set_status(ToProtoStatus(GetErrorCode(status)));
  }
}

void MasterService::BatchExists(const pb::BatchExistsRequest& req,
                                pb::BatchExistsResponse* resp) {
  resp->Clear();  // defensive: responses are reusable
  lookup_total_.fetch_add(1, std::memory_order_relaxed);
  const int64_t now = NowMs();
  for (const std::string& key : req.keys()) {
    pb::ObjectResult* result = resp->add_results();
    LookupResult lookup =
        metadata_.Exists(key, now, true, options_.object_lease_ttl_ms);
    result->set_status(lookup.found && lookup.visible ? pb::STATUS_OK
                                                      : pb::STATUS_NOT_FOUND);
  }
}

void MasterService::GetStats(const pb::GetStatsRequest& req,
                             pb::GetStatsResponse* resp) {
  resp->Clear();  // defensive: responses are reusable
  (void)req;
  WorkerRegistry::CapacityStats capacity = registry_.Capacity();
  resp->set_status(pb::STATUS_OK);
  resp->set_object_count(metadata_.Size());
  resp->set_worker_count(capacity.worker_count);
  resp->set_segment_count(capacity.segment_count);
  resp->set_capacity_bytes(capacity.capacity_bytes);
  resp->set_allocated_bytes(capacity.allocated_bytes);
  resp->set_evictions_total(evictions_total_.load(std::memory_order_relaxed));
  resp->set_put_start_total(put_start_total_.load(std::memory_order_relaxed));
  resp->set_put_commit_total(
      put_commit_total_.load(std::memory_order_relaxed));
  resp->set_lookup_total(lookup_total_.load(std::memory_order_relaxed));
}

void MasterService::Drain(const pb::DrainRequest& req,
                          pb::StatusResponse* resp) {
  resp->Clear();  // defensive: responses are reusable
  (void)req;
  draining_.store(true, std::memory_order_release);
  resp->set_status(pb::STATUS_OK);
}

// ---------------------------------------------------------------------------
// Maintenance
// ---------------------------------------------------------------------------

void MasterService::MaintenanceLoop() {
  while (!stop_.load(std::memory_order_acquire)) {
    RunMaintenanceOnce(NowMs());
    // Sleep in small slices so shutdown and eviction hints are prompt.
    for (int i = 0;
         i < static_cast<int>(options_.maintenance_interval_ms / 10) &&
         !stop_.load(std::memory_order_acquire);
         ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
  }
}

void MasterService::RunMaintenanceOnce(int64_t now_ms) {
  // 1. Expire dead workers; reclaim objects on their fenced segments.
  for (uint32_t segment_id : registry_.ExpireWorkers(now_ms)) {
    metadata_.ReclaimSegment(segment_id);
  }

  // 2. Reclaim ALLOCATING objects whose put budget elapsed (F2: crashed
  //    clients between PutStart and PutCommit leak nothing).
  for (auto& [key, replicas] : metadata_.ExpireAllocating(now_ms)) {
    FreeReplicas(replicas);
    (void)key;
  }

  // 3. Evict lease-expired objects to the low watermark when usage is
  //    above the high watermark, or when an allocation failure hinted.
  const WorkerRegistry::CapacityStats capacity = registry_.Capacity();
  const double used_ratio = capacity.capacity_bytes == 0
                                ? 0.0
                                : static_cast<double>(capacity.allocated_bytes) /
                                      static_cast<double>(capacity.capacity_bytes);
  if (used_ratio >= options_.eviction_high_watermark ||
      eviction_hint_.load(std::memory_order_relaxed)) {
    eviction_hint_.store(false, std::memory_order_relaxed);
    evictions_total_.fetch_add(EvictToLowWatermark(now_ms),
                              std::memory_order_relaxed);
  }
}

size_t MasterService::EvictToLowWatermark(int64_t now_ms) {
  size_t evicted = 0;
  for (;;) {
    const WorkerRegistry::CapacityStats capacity = registry_.Capacity();
    if (capacity.capacity_bytes == 0) return evicted;
    const double used_ratio =
        static_cast<double>(capacity.allocated_bytes) /
        static_cast<double>(capacity.capacity_bytes);
    if (used_ratio <= options_.eviction_low_watermark) return evicted;

    std::vector<std::pair<std::string, int64_t>> victims =
        metadata_.CollectEvictionCandidates(now_ms, options_.eviction_batch);
    if (victims.empty()) return evicted;
    for (const auto& [key, deadline] : victims) {
      (void)deadline;
      std::vector<pb::ReplicaProto> replicas;
      if (metadata_.Remove(key, now_ms, &replicas).ok()) {
        // Remove the recency clock so a subsequent read sees a clean miss
        // (G7: evicted == not found).
        FreeReplicas(replicas);
        ++evicted;
      }
    }
  }
}

}  // namespace omnikv::meta
