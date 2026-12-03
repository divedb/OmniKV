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

#include <gtest/gtest.h>

#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "omnikv/core/status.h"

namespace omnikv::meta {
namespace {

/// \brief Builds a one-slice replica for tests.
std::vector<ReplicaProto> MakeReplica(uint32_t segment_id, uint64_t offset,
                                      uint64_t length) {
  ReplicaProto replica;
  HandleProto* handle = replica.add_slices();
  handle->set_segment_id(segment_id);
  handle->set_incarnation(1);
  handle->set_offset(offset);
  handle->set_length(length);
  return {replica};
}

TEST(MetadataStoreTest, TwoPhaseVisibility) {
  MetadataStore store(16);
  std::vector<ReplicaProto> replicas = MakeReplica(1, 0, 100);
  ASSERT_TRUE(store.Insert("k", replicas, 100, /*deadline*/ 1000).ok());

  // G1: allocating objects are found but not visible.
  LookupResult before = store.Lookup("k", 0, false, 0);
  EXPECT_TRUE(before.found);
  EXPECT_FALSE(before.visible);

  ASSERT_TRUE(store.MarkVisible("k").ok());
  LookupResult after = store.Lookup("k", 0, false, 0);
  EXPECT_TRUE(after.found);
  EXPECT_TRUE(after.visible);
  EXPECT_EQ(after.value_length, 100u);
  ASSERT_EQ(after.replicas.size(), 1u);
  EXPECT_EQ(after.replicas[0].slices(0).offset(), 0u);

  // Missing key.
  LookupResult missing = store.Lookup("nope", 0, false, 0);
  EXPECT_FALSE(missing.found);
}

TEST(MetadataStoreTest, DuplicateInsertFails) {
  MetadataStore store(16);
  std::vector<ReplicaProto> replicas = MakeReplica(1, 0, 10);
  ASSERT_TRUE(store.Insert("k", replicas, 10, 1000).ok());
  // Failure leaves the input untouched (caller frees).
  std::vector<ReplicaProto> second = MakeReplica(1, 64, 10);
  absl::Status status = store.Insert("k", second, 10, 1000);
  EXPECT_TRUE(HasErrorCode(status, ErrorCode::kAlreadyExists));
  EXPECT_EQ(second.size(), 1u);
}

TEST(MetadataStoreTest, LeaseRenewIsMonotonicAndRemovable) {
  MetadataStore store(16);
  std::vector<ReplicaProto> replicas = MakeReplica(1, 0, 10);
  ASSERT_TRUE(store.Insert("k", replicas, 10, 100).ok());
  ASSERT_TRUE(store.MarkVisible("k").ok());

  // Renew at t=0 with ttl=50 -> deadline 50.
  LookupResult l1 = store.Lookup("k", 0, true, 50);
  EXPECT_EQ(l1.lease_deadline_ms, 50);

  // Renew at t=10 with ttl=50 -> still 60 (max semantics, G6).
  LookupResult l2 = store.Lookup("k", 10, true, 50);
  EXPECT_EQ(l2.lease_deadline_ms, 60);

  // A shorter TTL must not truncate (renew-only).
  LookupResult l3 = store.Lookup("k", 20, true, 5);
  EXPECT_EQ(l3.lease_deadline_ms, 60);

  // Removal while the lease is live fails (G5).
  absl::Status leased = store.Remove("k", 30);
  EXPECT_TRUE(HasErrorCode(leased, ErrorCode::kLeased));

  // After expiry, removal succeeds and returns the replicas.
  std::vector<ReplicaProto> freed;
  absl::Status removed = store.Remove("k", 61, &freed);
  ASSERT_TRUE(removed.ok());
  EXPECT_EQ(freed.size(), 1u);
  EXPECT_FALSE(store.Lookup("k", 61, false, 0).found);
}

TEST(MetadataStoreTest, RemoveAllocatingObjectBypassesLease) {
  MetadataStore store(16);
  std::vector<ReplicaProto> replicas = MakeReplica(1, 0, 10);
  ASSERT_TRUE(store.Insert("k", replicas, 10, 1000).ok());
  // Abort path: allocating objects are removable regardless of deadline.
  std::vector<ReplicaProto> freed;
  ASSERT_TRUE(store.Remove("k", 0, &freed).ok());
  EXPECT_EQ(freed.size(), 1u);
}

TEST(MetadataStoreTest, ExpireAllocatingReclaimsAbandonedPuts) {
  MetadataStore store(16);
  std::vector<ReplicaProto> r1 = MakeReplica(1, 0, 10);
  std::vector<ReplicaProto> r2 = MakeReplica(1, 64, 10);
  ASSERT_TRUE(store.Insert("abandoned", r1, 10, 100).ok());
  ASSERT_TRUE(store.Insert("fresh", r2, 10, 10'000).ok());

  auto expired = store.ExpireAllocating(101);
  ASSERT_EQ(expired.size(), 1u);
  EXPECT_EQ(expired[0].first, "abandoned");
  EXPECT_EQ(expired[0].second.size(), 1u);
  EXPECT_FALSE(store.Lookup("abandoned", 101, false, 0).found);
  EXPECT_TRUE(store.Lookup("fresh", 101, false, 0).found);
}

TEST(MetadataStoreTest, EvictionCandidatesAreRecencyOrdered) {
  MetadataStore store(16);
  // Three visible objects; renew their leases at different times so the
  // deadlines differ (renewals are the recency clock).
  for (int i = 0; i < 3; ++i) {
    std::vector<ReplicaProto> replicas = MakeReplica(1, static_cast<uint64_t>(i) * 64, 10);
    ASSERT_TRUE(store.Insert(absl::StrCat("k", i), replicas, 10,
                             /*deadline*/ 1000)
                    .ok());
    ASSERT_TRUE(store.MarkVisible(absl::StrCat("k", i)).ok());
    LookupResult renewed =
        store.Lookup(absl::StrCat("k", i), /*now*/ i * 10, true, 50);
    EXPECT_EQ(renewed.lease_deadline_ms, i * 10 + 50);
  }
  // All leases expired at t=1000; least-recent first.
  auto candidates = store.CollectEvictionCandidates(1000, 2);
  ASSERT_EQ(candidates.size(), 2u);
  EXPECT_EQ(candidates[0].first, "k0");  // smallest deadline
  EXPECT_EQ(candidates[1].first, "k1");
}

TEST(MetadataStoreTest, ReclaimSegmentDropsOnlyAffectedReplicas) {
  MetadataStore store(16);
  std::vector<ReplicaProto> two;
  ReplicaProto r1 = MakeReplica(1, 0, 10)[0];
  ReplicaProto r2 = MakeReplica(2, 0, 10)[0];
  two.push_back(r1);
  two.push_back(r2);
  std::vector<ReplicaProto> one = MakeReplica(1, 64, 10);
  ASSERT_TRUE(store.Insert("multi", two, 20, 1000).ok());
  ASSERT_TRUE(store.Insert("single", one, 10, 1000).ok());
  ASSERT_TRUE(store.MarkVisible("multi").ok());
  ASSERT_TRUE(store.MarkVisible("single").ok());

  size_t removed = store.ReclaimSegment(1);
  EXPECT_EQ(removed, 1u);  // "single" lost its only replica
  // "multi" survives with its segment-2 replica.
  LookupResult multi = store.Lookup("multi", 0, false, 0);
  EXPECT_TRUE(multi.found);
  ASSERT_EQ(multi.replicas.size(), 1u);
  EXPECT_EQ(multi.replicas[0].slices(0).segment_id(), 2u);
}

TEST(MetadataStoreTest, MarkVisibleIsIdempotentAndNotFoundFails) {
  MetadataStore store(16);
  std::vector<ReplicaProto> replicas = MakeReplica(1, 0, 10);
  ASSERT_TRUE(store.Insert("k", replicas, 10, 1000).ok());
  ASSERT_TRUE(store.MarkVisible("k").ok());
  EXPECT_TRUE(store.MarkVisible("k").ok());
  absl::Status missing = store.MarkVisible("gone");
  EXPECT_TRUE(HasErrorCode(missing, ErrorCode::kNotFound));
}

}  // namespace
}  // namespace omnikv::meta
