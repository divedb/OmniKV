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

#include "omnikv/meta/worker_registry.h"

#include <algorithm>

#include "absl/container/flat_hash_set.h"
#include "absl/hash/hash.h"
#include "absl/random/random.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"

namespace omnikv::meta {
namespace {

/// \brief Number of registry shards (power of two).
constexpr size_t kRegistryShards = 64;

/// \brief Generates an opaque cluster-internal auth token.
/// \details 128 bits of randomness from absl's BitGen. This is an
/// *identity* token (proves the connection belongs to a registered
/// worker), not a cryptographic secret against a compromised master
/// (threat model, docs/protocol.md §7). Rotated on re-registration.
std::string NewAuthToken() {
  absl::BitGen gen;
  return absl::StrCat(absl::Hex(absl::Uniform<uint64_t>(gen)), "-",
                      absl::Hex(absl::Uniform<uint64_t>(gen)));
}

}  // namespace

WorkerRegistry::WorkerRegistry(int64_t worker_lease_ttl_ms)
    : worker_lease_ttl_ms_(worker_lease_ttl_ms),
      shard_mask_(kRegistryShards - 1) {
  shards_.resize(kRegistryShards);
  for (auto& shard : shards_) shard = std::make_unique<RegistryShard>();
}

uint32_t WorkerRegistry::NextSegmentId() noexcept {
  return next_segment_id_.fetch_add(1, std::memory_order_relaxed);
}

WorkerRegistry::RegistryShard& WorkerRegistry::ShardFor(
    const std::string& worker_name) const {
  return *shards_[absl::Hash<std::string>{}(worker_name) & shard_mask_];
}

absl::StatusOr<RegistrationResult> WorkerRegistry::RegisterWorker(
    const std::string& worker_name, const std::string& hostname,
    const std::vector<SegmentSpec>& segments, int64_t now_ms) {
  // Validate segment specs before taking any lock: misaligned sizes and
  // duplicate names are rejected up-front (fail fast, no partial state).
  absl::flat_hash_set<std::string> names;
  for (const SegmentSpec& spec : segments) {
    if (spec.size == 0 || spec.size % SegmentAllocator::kSlabSize != 0) {
      return MakeStatus(
          ErrorCode::kInvalidArgument,
          absl::StrCat("segment ", spec.name, " size ", spec.size,
                       " not a multiple of ", SegmentAllocator::kSlabSize));
    }
    if (!names.insert(spec.name).second) {
      return MakeStatus(ErrorCode::kInvalidArgument,
                        absl::StrCat("duplicate segment name ", spec.name));
    }
  }

  RegistryShard& shard = ShardFor(worker_name);
  absl::WriterMutexLock guard(shard.mu);

  // Re-registration fences the prior incarnation's segments (G8).
  auto existing = shard.by_name.find(worker_name);
  uint32_t worker_id;
  uint64_t incarnation;
  if (existing != shard.by_name.end()) {
    worker_id = existing->second->worker_id;
    incarnation = existing->second->incarnation + 1;
    shard.by_id.erase(worker_id);
    // Old shared_ptr records may still be held by placement snapshots;
    // their ValidateSegment() checks will fail against the new state.
    shard.by_name.erase(existing);
  } else {
    worker_id = next_worker_id_.fetch_add(1, std::memory_order_relaxed);
    incarnation = 1;
  }

  auto record = std::make_shared<WorkerRecord>();
  record->worker_id = worker_id;
  record->incarnation = incarnation;
  record->worker_name = worker_name;
  record->hostname = hostname;
  record->auth_token = NewAuthToken();
  record->lease_deadline_ms = now_ms + worker_lease_ttl_ms_;
  record->draining = false;
  record->segments.reserve(segments.size());

  RegistrationResult result;
  result.worker_id = worker_id;
  result.incarnation = incarnation;
  result.auth_token = record->auth_token;
  result.lease_ttl_ms = worker_lease_ttl_ms_;
  for (const SegmentSpec& spec : segments) {
    auto segment = std::make_shared<SegmentRecord>();
    segment->segment_id = NextSegmentId();
    segment->incarnation = incarnation;
    segment->base = spec.base;
    segment->size = spec.size;
    segment->name = spec.name;
    segment->allocator = std::make_unique<SegmentAllocator>(spec.size);
    record->segments.push_back(std::move(segment));
    result.segment_ids.push_back(
        record->segments.back()->segment_id);
  }

  shard.by_name.emplace(worker_name, record);
  shard.by_id.emplace(worker_id, std::move(record));
  return result;
}

absl::Status WorkerRegistry::Heartbeat(uint32_t worker_id,
                                       uint64_t incarnation, int64_t now_ms) {
  // Any shard may own this id; scan is avoided by indexing id->shard via
  // a dedicated map on the (small) id set: look up in the shard that owns
  // the worker by id hash. We keep a per-shard by_id map; ids are hashed
  // into the shard owning the *name*, so we must search... but ids were
  // stored in the name's shard, so use the by_id map of each shard only
  // when the id hash matches. Simpler: keep a global by_id map guarded by
  // its own mutex — worker count is small (<= 64 in the MVP envelope).
  // See design note in the header: shard by name, global id index.
  // (Implemented as a linear shard scan below; worker count is small.)
  for (auto& shard : shards_) {
    absl::WriterMutexLock guard(shard->mu);
    auto it = shard->by_id.find(worker_id);
    if (it == shard->by_id.end()) continue;
    WorkerRecord& record = *it->second;
    if (record.incarnation != incarnation) {
      return MakeStatus(ErrorCode::kFenced,
                        absl::StrCat("worker ", worker_id,
                                     " incarnation mismatch"));
    }
    if (record.lease_deadline_ms < now_ms) {
      return MakeStatus(ErrorCode::kWorkerExpired,
                        absl::StrCat("worker ", worker_id, " lease expired"));
    }
    record.lease_deadline_ms = now_ms + worker_lease_ttl_ms_;
    return absl::OkStatus();
  }
  return MakeStatus(ErrorCode::kWorkerExpired,
                    absl::StrCat("unknown worker ", worker_id));
}

absl::StatusOr<std::vector<uint32_t>> WorkerRegistry::UnregisterWorker(
    uint32_t worker_id, uint64_t incarnation, int64_t now_ms) {
  (void)now_ms;
  for (auto& shard : shards_) {
    absl::WriterMutexLock guard(shard->mu);
    auto it = shard->by_id.find(worker_id);
    if (it == shard->by_id.end()) continue;
    WorkerRecord& record = *it->second;
    if (record.incarnation != incarnation) {
      return MakeStatus(ErrorCode::kFenced,
                        absl::StrCat("worker ", worker_id,
                                     " incarnation mismatch"));
    }
    std::vector<uint32_t> detached = FenceLocked(record);
    shard->by_name.erase(record.worker_name);
    shard->by_id.erase(it);
    return detached;
  }
  return MakeStatus(ErrorCode::kWorkerExpired,
                    absl::StrCat("unknown worker ", worker_id));
}

absl::Status WorkerRegistry::MarkDraining(uint32_t worker_id) {
  for (auto& shard : shards_) {
    absl::WriterMutexLock guard(shard->mu);
    auto it = shard->by_id.find(worker_id);
    if (it == shard->by_id.end()) continue;
    it->second->draining = true;
    return absl::OkStatus();
  }
  return MakeStatus(ErrorCode::kNotFound,
                    absl::StrCat("unknown worker ", worker_id));
}

std::vector<uint32_t> WorkerRegistry::ExpireWorkers(int64_t now_ms) {
  std::vector<uint32_t> detached;
  for (auto& shard : shards_) {
    absl::WriterMutexLock guard(shard->mu);
    // Collect first, erase second (absl erase(iterator) returns void).
    std::vector<uint32_t> expired_ids;
    for (const auto& [id, record] : shard->by_id) {
      if (record->lease_deadline_ms < now_ms) expired_ids.push_back(id);
    }
    for (uint32_t id : expired_ids) {
      auto it = shard->by_id.find(id);
      if (it == shard->by_id.end()) continue;
      WorkerRecord& record = *it->second;
      for (uint32_t segment_id : FenceLocked(record)) {
        detached.push_back(segment_id);
      }
      shard->by_name.erase(record.worker_name);
      shard->by_id.erase(id);
    }
  }
  return detached;
}

std::vector<std::shared_ptr<SegmentRecord>>
WorkerRegistry::PlacementCandidates() {
  std::vector<std::shared_ptr<SegmentRecord>> candidates;
  for (auto& shard : shards_) {
    absl::ReaderMutexLock guard(shard->mu);
    for (const auto& [id, record] : shard->by_id) {
      if (record->draining) continue;
      candidates.insert(candidates.end(), record->segments.begin(),
                        record->segments.end());
    }
  }
  return candidates;
}

bool WorkerRegistry::ValidateSegment(uint32_t segment_id,
                                     uint64_t incarnation) const {
  for (auto& shard : shards_) {
    absl::ReaderMutexLock guard(shard->mu);
    for (const auto& [id, record] : shard->by_id) {
      for (const auto& segment : record->segments) {
        if (segment->segment_id == segment_id) {
          return segment->incarnation == incarnation && !record->draining &&
                 record->lease_deadline_ms > 0;
        }
      }
    }
  }
  return false;
}

std::shared_ptr<SegmentRecord> WorkerRegistry::FindSegment(
    uint32_t segment_id) const {
  for (auto& shard : shards_) {
    absl::ReaderMutexLock guard(shard->mu);
    for (const auto& [id, record] : shard->by_id) {
      for (const auto& segment : record->segments) {
        if (segment->segment_id == segment_id) return segment;
      }
    }
  }
  return nullptr;
}

absl::StatusOr<WorkerRegistry::EndpointInfo>
WorkerRegistry::EndpointForSegment(uint32_t segment_id) const {
  for (auto& shard : shards_) {
    absl::ReaderMutexLock guard(shard->mu);
    for (const auto& [id, record] : shard->by_id) {
      for (const auto& segment : record->segments) {
        if (segment->segment_id == segment_id) {
          EndpointInfo info;
          info.address = record->hostname;
          info.auth_token = record->auth_token;
          return info;
        }
      }
    }
  }
  return MakeStatus(ErrorCode::kNotFound,
                    absl::StrCat("no live segment ", segment_id));
}

WorkerRegistry::CapacityStats WorkerRegistry::Capacity() const {
  CapacityStats stats;
  for (auto& shard : shards_) {
    absl::ReaderMutexLock guard(shard->mu);
    stats.worker_count += shard->by_id.size();
    for (const auto& [id, record] : shard->by_id) {
      if (record->draining) continue;
      for (const auto& segment : record->segments) {
        ++stats.segment_count;
        stats.capacity_bytes += segment->size;
        stats.allocated_bytes += segment->allocator->allocated_bytes();
      }
    }
  }
  return stats;
}

size_t WorkerRegistry::WorkerCount() const {
  size_t total = 0;
  for (auto& shard : shards_) {
    absl::ReaderMutexLock guard(shard->mu);
    total += shard->by_id.size();
  }
  return total;
}

std::vector<uint32_t> WorkerRegistry::FenceLocked(WorkerRecord& worker) {
  std::vector<uint32_t> detached;
  detached.reserve(worker.segments.size());
  for (auto& segment : worker.segments) {
    detached.push_back(segment->segment_id);
    // The shared_ptr in the snapshot may outlive the record; the segment
    // stays alive but ValidateSegment() no longer finds it in any shard,
    // which is exactly the fencing semantics (G8).
  }
  worker.segments.clear();
  return detached;
}

}  // namespace omnikv::meta
