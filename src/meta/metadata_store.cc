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

#include "omnikv/meta/metadata_store.h"

#include <algorithm>
#include <atomic>
#include <cstring>

#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "omnikv/core/status.h"

namespace omnikv::meta {
namespace {

/// \brief Renews a lease deadline to max(current, now + ttl) via CAS.
/// \param[in,out] deadline the atomic deadline to renew
/// \param[in] now_ms current master time
/// \param[in] ttl_ms lease TTL
/// \return the resulting deadline.
/// \details Renew-only (G6): a racing removal observes the post-renew
/// value under the exclusive lock, so a lease granted before removal
/// always protects the object (G5).
int64_t RenewLease(std::atomic<int64_t>& deadline, int64_t now_ms,
                   int64_t ttl_ms) {
  const int64_t target = now_ms + ttl_ms;
  int64_t current = deadline.load(std::memory_order_acquire);
  while (current < target) {
    if (deadline.compare_exchange_weak(current, target,
                                       std::memory_order_acq_rel)) {
      return target;
    }
    // CAS updated `current` on failure; loop re-checks.
  }
  return current;
}

/// \brief Copies replica handles out of a metadata record.
std::vector<ReplicaProto> CopyReplicas(const ObjectMetadata& meta) {
  std::vector<ReplicaProto> out;
  out.reserve(meta.replicas.size());
  for (const ReplicaProto& r : meta.replicas) out.push_back(r);
  return out;
}

}  // namespace

MetadataStore::MetadataStore(size_t shard_count)
    : shard_count_(shard_count), shard_mask_(shard_count - 1) {
  ABSL_CHECK_GT(shard_count, 0) << "shard count must be positive";
  ABSL_CHECK_EQ(shard_count & shard_mask_, 0)
      << "shard count must be a power of two, got " << shard_count;
  shards_.resize(shard_count);
  for (auto& shard : shards_) shard = std::make_unique<Shard>();
}

MetadataStore::Shard& MetadataStore::ShardFor(const std::string& key) {
  const size_t hash = absl::Hash<std::string>{}(key);
  return *shards_[hash & shard_mask_];
}

absl::Status MetadataStore::Insert(const std::string& key,
                                   std::vector<ReplicaProto>& replicas,
                                   uint64_t value_length,
                                   int64_t alloc_deadline_ms) {
  Shard& shard = ShardFor(key);
  absl::WriterMutexLock guard(shard.mu);
  if (shard.map.contains(key)) {
    // Leave `replicas` untouched so the caller can free the allocations.
    return MakeStatus(ErrorCode::kAlreadyExists,
                      absl::StrCat("object exists: ", key));
  }
  auto meta = std::make_unique<ObjectMetadata>(std::move(replicas),
                                               value_length);
  // While allocating, the timestamp is the abort deadline; on MarkVisible
  // it becomes the lease clock (renewed by reads). One field, two
  // phase-disjoint meanings (docs/memory-management.md §2).
  meta->lease_deadline_ms.store(alloc_deadline_ms, std::memory_order_release);
  shard.map.emplace(key, std::move(meta));
  return absl::OkStatus();
}

absl::Status MetadataStore::MarkVisible(const std::string& key) {
  Shard& shard = ShardFor(key);
  absl::WriterMutexLock guard(shard.mu);
  auto it = shard.map.find(key);
  if (it == shard.map.end()) {
    return MakeStatus(ErrorCode::kNotFound, absl::StrCat("no object: ", key));
  }
  it->second->phase = ObjectPhase::kVisible;  // idempotent
  // A committed object carries no lease until a reader grants one: reset
  // the alloc-phase deadline so the timestamp again means "lease clock"
  // (docs/correctness.md G5: leases exist only to protect readers).
  it->second->lease_deadline_ms.store(0, std::memory_order_release);
  return absl::OkStatus();
}

LookupResult MetadataStore::Lookup(const std::string& key, int64_t now_ms,
                                   bool renew_lease, int64_t ttl_ms) {
  Shard& shard = ShardFor(key);
  absl::ReaderMutexLock guard(shard.mu);
  LookupResult result;
  auto it = shard.map.find(key);
  if (it == shard.map.end()) return result;
  const ObjectMetadata& meta = *it->second;
  result.found = true;
  result.visible = meta.phase == ObjectPhase::kVisible;
  result.value_length = meta.value_length;
  result.replicas = CopyReplicas(meta);
  if (renew_lease && result.visible) {
    // Shared lock + CAS: concurrent renewals and an exclusive remover
    // observing the post-CAS deadline preserve G5/G6 without writer locks.
    result.lease_deadline_ms =
        RenewLease(it->second->lease_deadline_ms, now_ms, ttl_ms);
  } else {
    result.lease_deadline_ms =
        meta.lease_deadline_ms.load(std::memory_order_acquire);
  }
  return result;
}

LookupResult MetadataStore::Exists(const std::string& key, int64_t now_ms,
                                   bool renew_lease, int64_t ttl_ms) {
  return Lookup(key, now_ms, renew_lease, ttl_ms);
}

absl::Status MetadataStore::Remove(const std::string& key, int64_t now_ms,
                                   std::vector<ReplicaProto>* out_replicas) {
  Shard& shard = ShardFor(key);
  absl::WriterMutexLock guard(shard.mu);
  auto it = shard.map.find(key);
  if (it == shard.map.end()) {
    return MakeStatus(ErrorCode::kNotFound, absl::StrCat("no object: ", key));
  }
  const ObjectMetadata& meta = *it->second;
  // Leases protect only visible objects; allocating objects are removed by
  // abort paths without lease checks (docs/correctness.md §3).
  if (meta.phase == ObjectPhase::kVisible &&
      meta.lease_deadline_ms.load(std::memory_order_acquire) > now_ms) {
    return MakeStatus(ErrorCode::kLeased,
                      absl::StrCat("object is lease-protected: ", key));
  }
  if (out_replicas != nullptr) *out_replicas = CopyReplicas(meta);
  shard.map.erase(it);
  return absl::OkStatus();
}

size_t MetadataStore::RemoveAll() {
  size_t removed = 0;
  for (auto& shard : shards_) {
    absl::WriterMutexLock guard(shard->mu);
    removed += shard->map.size();
    shard->map.clear();
  }
  return removed;
}

std::vector<std::pair<std::string, int64_t>>
MetadataStore::CollectEvictionCandidates(int64_t now_ms, size_t max_count) {
  // Gather candidates per shard (shared lock — no structural changes),
  // then select the least-recent globally. The lease deadline acts as the
  // recency clock: smallest deadline = least recently used.
  std::vector<std::pair<std::string, int64_t>> candidates;
  for (auto& shard : shards_) {
    absl::ReaderMutexLock guard(shard->mu);
    for (const auto& [key, meta] : shard->map) {
      if (meta->phase != ObjectPhase::kVisible) continue;
      const int64_t deadline =
          meta->lease_deadline_ms.load(std::memory_order_acquire);
      if (deadline < now_ms) {  // expired lease only
        candidates.emplace_back(key, deadline);
      }
    }
  }
  if (candidates.size() > max_count) {
    // Partial sort: move the max_count smallest deadlines to the front.
    std::nth_element(candidates.begin(),
                     candidates.begin() + static_cast<std::ptrdiff_t>(max_count),
                     candidates.end(),
                     [](const auto& a, const auto& b) {
                       return a.second < b.second;
                     });
    candidates.resize(max_count);
  }
  return candidates;
}

size_t MetadataStore::Size() {
  size_t total = 0;
  for (auto& shard : shards_) {
    absl::ReaderMutexLock guard(shard->mu);
    total += shard->map.size();
  }
  return total;
}

std::vector<std::pair<std::string, std::vector<ReplicaProto>>>
MetadataStore::ExpireAllocating(int64_t now_ms) {
  std::vector<std::pair<std::string, std::vector<ReplicaProto>>> expired;
  for (auto& shard : shards_) {
    absl::WriterMutexLock guard(shard->mu);
    // Collect first, erase second: absl's flat_hash_map::erase(iterator)
    // returns void, so the classic erase-advance loop cannot be used.
    std::vector<const std::string*> doomed;
    for (auto it = shard->map.begin(); it != shard->map.end(); ++it) {
      const ObjectMetadata& meta = *it->second;
      if (meta.phase == ObjectPhase::kAllocating &&
          meta.lease_deadline_ms.load(std::memory_order_acquire) < now_ms) {
        expired.emplace_back(it->first, CopyReplicas(meta));
        doomed.push_back(&it->first);
      }
    }
    for (const std::string* key : doomed) shard->map.erase(*key);
  }
  return expired;
}

size_t MetadataStore::ReclaimSegment(uint32_t segment_id) {
  size_t removed = 0;
  for (auto& shard : shards_) {
    absl::WriterMutexLock guard(shard->mu);
    // Collect first, erase second (absl erase(iterator) returns void).
    std::vector<const std::string*> doomed;
    for (auto it = shard->map.begin(); it != shard->map.end(); ++it) {
      ObjectMetadata& meta = *it->second;
      // Drop replicas that reference the fenced segment; if none remain,
      // the object is gone (its bytes are unreachable by key).
      std::vector<ReplicaProto> kept;
      kept.reserve(meta.replicas.size());
      for (const ReplicaProto& replica : meta.replicas) {
        bool on_fenced_segment = false;
        for (const HandleProto& handle : replica.slices()) {
          if (handle.segment_id() == segment_id) {
            on_fenced_segment = true;
            break;
          }
        }
        if (!on_fenced_segment) kept.push_back(replica);
      }
      if (kept.empty()) {
        doomed.push_back(&it->first);
        ++removed;
      } else {
        meta.replicas = std::move(kept);
      }
    }
    for (const std::string* key : doomed) shard->map.erase(*key);
  }
  return removed;
}

}  // namespace omnikv::meta