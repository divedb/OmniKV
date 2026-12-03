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

#include <gtest/gtest.h>

#include <functional>

#include "absl/strings/str_cat.h"
#include "omnikv/master/v1/master.pb.h"

namespace omnikv::meta {
namespace {

namespace pb = ::omnikv::master::v1;

/// \brief Test-friendly options: tiny TTLs and a deterministic clock so
/// tests control time exactly (the maintenance and RPC paths share it).
MasterOptions TestOptions(std::function<int64_t()> clock) {
  MasterOptions options;
  options.object_lease_ttl_ms = 50;
  options.put_lease_ttl_ms = 100;
  options.worker_lease_ttl_ms = 10'000'000;  // worker expiry has its own test
  options.maintenance_interval_ms = 60'000;  // background thread dormant
  options.clock = std::move(clock);
  return options;
}

class MasterServiceTest : public ::testing::Test {
 protected:
  void SetUp() override {
    service_ = std::make_unique<MasterService>(
        TestOptions([this] { return fake_now_; }));
    // Register a worker with one 4 MiB segment.
    RegisterWorker("worker-a", "10.0.0.1:19555");
  }

  /// \brief Deterministic master time advanced explicitly by tests.
  int64_t fake_now_ = 0;

  /// \brief Registers a worker with a single 4 MiB segment.
  pb::RegisterWorkerResponse RegisterWorker(const std::string& name,
                                             const std::string& host) {
    pb::RegisterWorkerRequest req;
    req.set_worker_name(name);
    req.set_hostname(host);
    pb::SegmentSpec* spec = req.add_segments();
    spec->set_base(0x10000000ULL);
    spec->set_size(4ULL << 20);
    spec->set_name(name + "-seg0");
    req.set_protocol_version(1);
    pb::RegisterWorkerResponse resp;
    service_->RegisterWorker(req, &resp);
    return resp;
  }

  /// \brief Builds a one-slice put spec.
  pb::PutObjectSpec Spec(const std::string& key, uint64_t length) {
    pb::PutObjectSpec spec;
    spec.set_key(key);
    spec.set_value_length(length);
    spec.add_slice_lengths(length);
    return spec;
  }

  std::unique_ptr<MasterService> service_;
};

TEST_F(MasterServiceTest, RegisterWorkerFencesPriorIncarnation) {
  pb::RegisterWorkerResponse first = RegisterWorker("worker-x", "h1");
  ASSERT_EQ(first.status(), pb::STATUS_OK);
  EXPECT_EQ(first.incarnation(), 1u);

  pb::RegisterWorkerResponse second = RegisterWorker("worker-x", "h2");
  ASSERT_EQ(second.status(), pb::STATUS_OK);
  EXPECT_GT(second.incarnation(), first.incarnation());
  EXPECT_NE(second.auth_token(), first.auth_token());  // token rotation
}

TEST_F(MasterServiceTest, PutStartCommitLookupLifecycle) {
  pb::BatchPutStartRequest start;
  start.set_client_id(1);
  start.set_request_id(1);
  *start.add_objects() = Spec("key1", 4096);
  pb::BatchPutStartResponse start_resp;
  service_->BatchPutStart(start, &start_resp);
  ASSERT_EQ(start_resp.results_size(), 1);
  EXPECT_EQ(start_resp.results(0).status(), pb::STATUS_OK);
  ASSERT_EQ(start_resp.results(0).replicas_size(), 1);
  const pb::HandleProto& handle =
      start_resp.results(0).replicas(0).slices(0);
  EXPECT_EQ(handle.length(), 4096u);
  EXPECT_EQ(handle.incarnation(), 1u);

  // G1: invisible until commit.
  pb::BatchLookupRequest lookup;
  lookup.add_keys("key1");
  lookup.set_renew_lease(false);  // renewals apply only to visible objects
  pb::BatchLookupResponse lookup_resp;
  service_->BatchLookup(lookup, &lookup_resp);
  ASSERT_EQ(lookup_resp.results_size(), 1);
  EXPECT_EQ(lookup_resp.results(0).status(), pb::STATUS_REPLICA_NOT_READY);

  pb::BatchPutCommitRequest commit;
  commit.set_client_id(1);
  commit.set_request_id(1);
  commit.add_keys("key1");
  pb::BatchPutCommitResponse commit_resp;
  service_->BatchPutCommit(commit, &commit_resp);
  ASSERT_EQ(commit_resp.results_size(), 1);
  EXPECT_EQ(commit_resp.results(0).status(), pb::STATUS_OK);

  service_->BatchLookup(lookup, &lookup_resp);
  ASSERT_EQ(lookup_resp.results(0).status(), pb::STATUS_OK);
  EXPECT_EQ(lookup_resp.results(0).value_length(), 4096u);
  EXPECT_EQ(lookup_resp.results(0).lease_deadline_ms(), 0u);  // no lease yet

  // Capacity is accounted and released by remove.
  pb::GetStatsRequest stats_req;
  pb::GetStatsResponse stats;
  service_->GetStats(stats_req, &stats);
  EXPECT_EQ(stats.object_count(), 1u);
  EXPECT_GT(stats.allocated_bytes(), 0u);

  pb::BatchRemoveRequest remove;
  remove.add_keys("key1");
  pb::BatchRemoveResponse remove_resp;
  service_->BatchRemove(remove, &remove_resp);
  EXPECT_EQ(remove_resp.results(0).status(), pb::STATUS_OK);

  service_->GetStats(stats_req, &stats);
  EXPECT_EQ(stats.object_count(), 0u);
  EXPECT_EQ(stats.allocated_bytes(), 0u);
}

TEST_F(MasterServiceTest, DuplicatePutReturnsAlreadyExists) {
  pb::BatchPutStartRequest start;
  start.set_client_id(1);
  start.set_request_id(1);
  *start.add_objects() = Spec("dup", 64);
  pb::BatchPutStartResponse resp;
  service_->BatchPutStart(start, &resp);
  EXPECT_EQ(resp.results(0).status(), pb::STATUS_OK);

  // The duplicate must fail AND return the slots (allocated stays at 64).
  service_->BatchPutStart(start, &resp);
  EXPECT_EQ(resp.results(0).status(), pb::STATUS_ALREADY_EXISTS);
  pb::GetStatsRequest stats_req;
  pb::GetStatsResponse stats;
  service_->GetStats(stats_req, &stats);
  EXPECT_EQ(stats.allocated_bytes(), 64u);
}

TEST_F(MasterServiceTest, BatchValidationAndPartialSuccess) {
  pb::BatchPutStartRequest start;
  start.set_client_id(1);
  start.set_request_id(1);
  *start.add_objects() = Spec("good", 128);
  pb::PutObjectSpec* bad = start.add_objects();
  bad->set_key("bad");
  bad->set_value_length(10);
  bad->add_slice_lengths(5);  // sum mismatch
  pb::BatchPutStartResponse resp;
  service_->BatchPutStart(start, &resp);
  ASSERT_EQ(resp.results_size(), 2);
  EXPECT_EQ(resp.results(0).status(), pb::STATUS_OK);
  EXPECT_EQ(resp.results(1).status(), pb::STATUS_INVALID_KEY);
}

TEST_F(MasterServiceTest, BatchTooLargeRejectsWholeBatch) {
  MasterOptions options = TestOptions([] { return 0; });
  options.max_batch_objects = 2;
  MasterService small(options);
  pb::BatchPutStartRequest start;
  start.set_client_id(1);
  start.set_request_id(1);
  *start.add_objects() = Spec("a", 64);
  *start.add_objects() = Spec("b", 64);
  *start.add_objects() = Spec("c", 64);
  pb::BatchPutStartResponse resp;
  small.BatchPutStart(start, &resp);
  ASSERT_EQ(resp.results_size(), 3);
  for (const auto& result : resp.results()) {
    EXPECT_EQ(result.status(), pb::STATUS_BATCH_TOO_LARGE);
  }
}

TEST_F(MasterServiceTest, CapacityExhaustionTriggersEvictionAndRetry) {
  // One 4 MiB segment, one 4 KiB class: 1024 objects fill it exactly.
  // Batches respect the 512-object protocol limit: two rounds of 512.
  pb::BatchPutStartResponse resp;
  pb::BatchPutCommitResponse commit_resp;
  for (int round = 0; round < 2; ++round) {
    pb::BatchPutStartRequest start;
    start.set_client_id(1);
    start.set_request_id(1);
    for (int i = round * 512; i < (round + 1) * 512; ++i) {
      *start.add_objects() = Spec(absl::StrCat("k", i), 4096);
    }
    service_->BatchPutStart(start, &resp);
    for (const auto& result : resp.results()) {
      EXPECT_EQ(result.status(), pb::STATUS_OK);
    }
    pb::BatchPutCommitRequest commit;
    commit.set_client_id(1);
    commit.set_request_id(1);
    for (int i = round * 512; i < (round + 1) * 512; ++i) {
      commit.add_keys(absl::StrCat("k", i));
    }
    service_->BatchPutCommit(commit, &commit_resp);
    for (const auto& result : commit_resp.results()) {
      EXPECT_EQ(result.status(), pb::STATUS_OK);
    }
  }

  // Segment full: the next put must fail with a typed capacity error.
  pb::BatchPutStartRequest overflow;
  overflow.set_client_id(1);
  overflow.set_request_id(2);
  *overflow.add_objects() = Spec("overflow", 4096);
  pb::BatchPutStartResponse overflow_resp;
  service_->BatchPutStart(overflow, &overflow_resp);
  EXPECT_EQ(overflow_resp.results(0).status(), pb::STATUS_NO_CAPACITY);

  // No leases were ever granted; after the lease clock passes the objects'
  // commit-time deadlines, a maintenance pass evicts to the low watermark.
  service_->RunMaintenanceOnce(200'000);

  service_->BatchPutStart(overflow, &overflow_resp);
  EXPECT_EQ(overflow_resp.results(0).status(), pb::STATUS_OK);

  pb::GetStatsRequest stats_req;
  pb::GetStatsResponse stats;
  service_->GetStats(stats_req, &stats);
  EXPECT_GT(stats.evictions_total(), 0u);
}

TEST_F(MasterServiceTest, LeasedObjectsSurviveEvictionAndRefuseRemove) {
  // Fill the segment (1024 x 4 KiB) so eviction has real pressure.
  for (int round = 0; round < 2; ++round) {
    pb::BatchPutStartRequest start;
    start.set_client_id(1);
    start.set_request_id(1);
    for (int i = round * 512; i < (round + 1) * 512; ++i) {
      *start.add_objects() = Spec(absl::StrCat("k", i), 4096);
    }
    pb::BatchPutStartResponse start_resp;
    service_->BatchPutStart(start, &start_resp);
    pb::BatchPutCommitRequest commit;
    for (int i = round * 512; i < (round + 1) * 512; ++i) {
      commit.add_keys(absl::StrCat("k", i));
    }
    pb::BatchPutCommitResponse commit_resp;
    service_->BatchPutCommit(commit, &commit_resp);
  }

  // Grant "k500" a lease via lookup (the only renewal).
  pb::BatchLookupRequest lookup;
  lookup.add_keys("k500");
  lookup.set_renew_lease(true);
  pb::BatchLookupResponse lookup_resp;
  service_->BatchLookup(lookup, &lookup_resp);
  const uint64_t lease = lookup_resp.results(0).lease_deadline_ms();
  EXPECT_GT(lease, 0u);

  // Remove fails while leased (G5).
  pb::BatchRemoveRequest remove;
  remove.add_keys("k500");
  pb::BatchRemoveResponse remove_resp;
  service_->BatchRemove(remove, &remove_resp);
  EXPECT_EQ(remove_resp.results(0).status(), pb::STATUS_LEASED);

  // Allocation failure hints eviction; k500's lease protects it (G5),
  // the other 1023 lease-expired objects are evictable.
  pb::BatchPutStartRequest overflow;
  overflow.set_client_id(1);
  overflow.set_request_id(2);
  *overflow.add_objects() = Spec("overflow", 4096);
  pb::BatchPutStartResponse overflow_resp;
  service_->BatchPutStart(overflow, &overflow_resp);
  EXPECT_EQ(overflow_resp.results(0).status(), pb::STATUS_NO_CAPACITY);

  service_->RunMaintenanceOnce(static_cast<int64_t>(lease) - 1);
  service_->BatchLookup(lookup, &lookup_resp);
  EXPECT_EQ(lookup_resp.results(0).status(), pb::STATUS_OK);  // survived
  pb::GetStatsRequest stats_req;
  pb::GetStatsResponse stats;
  service_->GetStats(stats_req, &stats);
  EXPECT_GT(stats.evictions_total(), 0u);
  EXPECT_EQ(stats.object_count(), 1024u - stats.evictions_total());

  // After the lease expires it no longer protects: removal succeeds
  // (G5 expiry semantics, failure-model F17).
  fake_now_ = static_cast<int64_t>(lease) + 1;
  service_->RunMaintenanceOnce(fake_now_);
  service_->BatchRemove(remove, &remove_resp);
  EXPECT_EQ(remove_resp.results(0).status(), pb::STATUS_OK);
  service_->BatchLookup(lookup, &lookup_resp);
  EXPECT_EQ(lookup_resp.results(0).status(), pb::STATUS_NOT_FOUND);
}

TEST_F(MasterServiceTest, WorkerExpiryFencesSegmentsAndReclaimsObjects) {
  int64_t fake_now = 0;
  MasterOptions options = TestOptions([&fake_now] { return fake_now; });
  options.worker_lease_ttl_ms = 100;
  MasterService service(options);

  pb::RegisterWorkerRequest reg;
  reg.set_worker_name("w-exp");
  reg.set_hostname("h");
  pb::SegmentSpec* spec = reg.add_segments();
  spec->set_base(0x10000000ULL);
  spec->set_size(4ULL << 20);
  spec->set_name("seg");
  pb::RegisterWorkerResponse reg_resp;
  service.RegisterWorker(reg, &reg_resp);
  ASSERT_EQ(reg_resp.status(), pb::STATUS_OK);
  const uint32_t worker_id = reg_resp.worker_id();

  pb::BatchPutStartRequest start;
  start.set_client_id(1);
  start.set_request_id(1);
  pb::PutObjectSpec* object = start.add_objects();
  object->set_key("k");
  object->set_value_length(64);
  object->add_slice_lengths(64);
  pb::BatchPutStartResponse start_resp;
  service.BatchPutStart(start, &start_resp);
  EXPECT_EQ(start_resp.results(0).status(), pb::STATUS_OK);
  pb::BatchPutCommitRequest commit;
  commit.add_keys("k");
  pb::BatchPutCommitResponse commit_resp;
  service.BatchPutCommit(commit, &commit_resp);
  EXPECT_EQ(commit_resp.results(0).status(), pb::STATUS_OK);

  // Advance far past the worker lease TTL and run maintenance: the worker
  // is expired, its segment fenced, its objects reclaimed (F1).
  service.RunMaintenanceOnce(1'000'000);

  pb::GetStatsRequest stats_req;
  pb::GetStatsResponse stats;
  service.GetStats(stats_req, &stats);
  EXPECT_EQ(stats.object_count(), 0u);
  EXPECT_EQ(stats.segment_count(), 0u);

  // A heartbeat from the (now unknown) worker fails typed.
  pb::HeartbeatRequest hb;
  hb.set_worker_id(worker_id);
  hb.set_incarnation(reg_resp.incarnation());
  pb::HeartbeatResponse hb_resp;
  service.Heartbeat(hb, &hb_resp);
  EXPECT_EQ(hb_resp.status(), pb::STATUS_WORKER_EXPIRED);

  // A heartbeat before expiry would have kept the worker alive.
  pb::HeartbeatRequest alive;
  alive.set_worker_id(99);  // never registered
  pb::HeartbeatResponse alive_resp;
  service.Heartbeat(alive, &alive_resp);
  EXPECT_EQ(alive_resp.status(), pb::STATUS_WORKER_EXPIRED);
}

TEST_F(MasterServiceTest, AbortReclaimsAllocations) {
  pb::BatchPutStartRequest start;
  start.set_client_id(1);
  start.set_request_id(1);
  *start.add_objects() = Spec("doomed", 4096);
  pb::BatchPutStartResponse start_resp;
  service_->BatchPutStart(start, &start_resp);
  EXPECT_EQ(start_resp.results(0).status(), pb::STATUS_OK);

  pb::BatchPutAbortRequest abort;
  abort.set_client_id(1);
  abort.set_request_id(1);
  abort.add_keys("doomed");
  pb::StatusResponse abort_resp;
  service_->BatchPutAbort(abort, &abort_resp);
  EXPECT_EQ(abort_resp.status(), pb::STATUS_OK);

  pb::GetStatsRequest stats_req;
  pb::GetStatsResponse stats;
  service_->GetStats(stats_req, &stats);
  EXPECT_EQ(stats.object_count(), 0u);
  EXPECT_EQ(stats.allocated_bytes(), 0u);
}

TEST_F(MasterServiceTest, DrainRejectsNewPuts) {
  pb::DrainRequest drain;
  drain.set_timeout_ms(1000);
  pb::StatusResponse drain_resp;
  service_->Drain(drain, &drain_resp);
  EXPECT_EQ(drain_resp.status(), pb::STATUS_OK);

  pb::BatchPutStartRequest start;
  start.set_client_id(1);
  start.set_request_id(1);
  *start.add_objects() = Spec("late", 64);
  pb::BatchPutStartResponse resp;
  service_->BatchPutStart(start, &resp);
  EXPECT_EQ(resp.results(0).status(), pb::STATUS_DRAINING);
}

}  // namespace
}  // namespace omnikv::meta
