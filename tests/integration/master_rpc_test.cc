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

/// \file master_rpc_test.cc
/// \brief End-to-end test of the bRPC serving path: an in-process bRPC
/// server hosts `MasterRpcService` and the test drives it through a real
/// bRPC channel + generated stub, exercising the full serialization and
/// dispatch round trip (N8, docs/protocol.md §3).
/// \note Port selection: scans a small fixed range to survive parallel CI.

#include <gtest/gtest.h>

#include <memory>
#include <string>

#include "brpc/channel.h"
#include "brpc/server.h"
#include "omnikv/master/v1/master.pb.h"
#include "omnikv/meta/master_service.h"
#include "omnikv/rpc/master_rpc.h"

namespace omnikv {
namespace {

namespace pb = ::omnikv::master::v1;

/// \brief Searches for a free port and starts a bRPC server on it.
/// \param[in,out] server configured server to start
/// \param[in] service the RPC service to register (server owns it)
/// \return the listening port, or 0 on failure.
int StartMasterOnFreePort(brpc::Server* server,
                           omnikv::rpc::MasterRpcService* service) {
  if (server->AddService(service, brpc::SERVER_OWNS_SERVICE) != 0) {
    return 0;
  }
  for (int port = 51990; port < 52000; ++port) {
    brpc::ServerOptions options;
    if (server->Start(port, &options) == 0) return port;
  }
  return 0;
}

class MasterRpcTest : public ::testing::Test {
 protected:
  void SetUp() override {
    omnikv::meta::MasterOptions options;
    options.object_lease_ttl_ms = 60'000;
    options.put_lease_ttl_ms = 30'000;
    options.worker_lease_ttl_ms = 30'000;
    options.maintenance_interval_ms = 60'000;  // background thread dormant

    service_ = new omnikv::rpc::MasterRpcService(options);
    port_ = StartMasterOnFreePort(&server_, service_);
    ASSERT_NE(port_, 0) << "no free port in test range";

    brpc::ChannelOptions channel_options;
    channel_options.timeout_ms = 2000;
    ASSERT_EQ(channel_.Init("127.0.0.1", port_, &channel_options), 0);
    stub_ = std::make_unique<pb::MasterService::Stub>(&channel_);
  }

  void TearDown() override {
    server_.Stop(1000 /*ms*/);
    server_.Join();
  }

  brpc::Server server_;
  omnikv::rpc::MasterRpcService* service_ = nullptr;
  int port_ = 0;
  brpc::Channel channel_;
  std::unique_ptr<pb::MasterService::Stub> stub_;
};

TEST_F(MasterRpcTest, RegisterHeartbeatStatsRoundTrip) {
  pb::RegisterWorkerResponse reg_resp;
  {
    brpc::Controller cntl;
    pb::RegisterWorkerRequest reg;
    reg.set_worker_name("w0");
    reg.set_hostname("127.0.0.1:19555");
    pb::SegmentSpec* segment = reg.add_segments();
    segment->set_base(0x10000000ULL);
    segment->set_size(8ULL << 20);
    segment->set_name("seg0");
    stub_->RegisterWorker(&cntl, &reg, &reg_resp, nullptr);
    ASSERT_FALSE(cntl.Failed()) << cntl.ErrorText();
  }
  EXPECT_EQ(reg_resp.status(), pb::STATUS_OK);
  EXPECT_NE(reg_resp.worker_id(), 0u);
  EXPECT_EQ(reg_resp.incarnation(), 1u);

  {
    brpc::Controller cntl;
    pb::HeartbeatRequest hb;
    hb.set_worker_id(reg_resp.worker_id());
    hb.set_incarnation(reg_resp.incarnation());
    pb::HeartbeatResponse hb_resp;
    stub_->Heartbeat(&cntl, &hb, &hb_resp, nullptr);
    ASSERT_FALSE(cntl.Failed());
    EXPECT_EQ(hb_resp.status(), pb::STATUS_OK);
  }

  {
    brpc::Controller cntl;
    pb::GetStatsRequest stats_req;
    pb::GetStatsResponse stats;
    stub_->GetStats(&cntl, &stats_req, &stats, nullptr);
    ASSERT_FALSE(cntl.Failed());
    EXPECT_EQ(stats.status(), pb::STATUS_OK);
    EXPECT_EQ(stats.worker_count(), 1u);
    EXPECT_EQ(stats.segment_count(), 1u);
    EXPECT_EQ(stats.capacity_bytes(), 8ULL << 20);
  }
}


TEST_F(MasterRpcTest, BatchPutCommitLookupOverWire) {
  uint64_t incarnation = 1;
  {
    brpc::Controller cntl;
    pb::RegisterWorkerRequest reg;
    reg.set_worker_name("w1");
    reg.set_hostname("127.0.0.1:19556");
    pb::SegmentSpec* segment = reg.add_segments();
    segment->set_base(0x10000000ULL);
    segment->set_size(4ULL << 20);
    segment->set_name("seg0");
    pb::RegisterWorkerResponse reg_resp;
    stub_->RegisterWorker(&cntl, &reg, &reg_resp, nullptr);
    ASSERT_FALSE(cntl.Failed()) << cntl.ErrorText();
    ASSERT_EQ(reg_resp.status(), pb::STATUS_OK);
    incarnation = reg_resp.incarnation();
  }

  // Batch of 8 objects in one RPC: batch-first amortization (N1).
  {
    brpc::Controller cntl;
    pb::BatchPutStartRequest start;
    start.set_client_id(7);
    start.set_request_id(1);
    for (int i = 0; i < 8; ++i) {
      pb::PutObjectSpec* object = start.add_objects();
      object->set_key("key-" + std::to_string(i));
      object->set_value_length(4096);
      object->add_slice_lengths(4096);
    }
    pb::BatchPutStartResponse start_resp;
    stub_->BatchPutStart(&cntl, &start, &start_resp, nullptr);
    ASSERT_FALSE(cntl.Failed()) << cntl.ErrorText();
    ASSERT_EQ(start_resp.results_size(), 8);
    for (const auto& result : start_resp.results()) {
      ASSERT_EQ(result.status(), pb::STATUS_OK);
      ASSERT_EQ(result.replicas_size(), 1);
      ASSERT_EQ(result.replicas(0).slices_size(), 1);
      EXPECT_EQ(result.replicas(0).slices(0).length(), 4096u);
      EXPECT_EQ(result.replicas(0).slices(0).incarnation(), incarnation);
    }
  }

  {
    brpc::Controller cntl;
    pb::BatchPutCommitRequest commit;
    commit.set_client_id(7);
    commit.set_request_id(1);
    for (int i = 0; i < 8; ++i) commit.add_keys("key-" + std::to_string(i));
    pb::BatchPutCommitResponse commit_resp;
    stub_->BatchPutCommit(&cntl, &commit, &commit_resp, nullptr);
    ASSERT_FALSE(cntl.Failed());
    for (const auto& result : commit_resp.results()) {
      EXPECT_EQ(result.status(), pb::STATUS_OK);
    }
  }

  {
    brpc::Controller cntl;
    pb::BatchLookupRequest lookup;
    for (int i = 0; i < 8; ++i) lookup.add_keys("key-" + std::to_string(i));
    lookup.set_renew_lease(true);
    pb::BatchLookupResponse lookup_resp;
    stub_->BatchLookup(&cntl, &lookup, &lookup_resp, nullptr);
    ASSERT_FALSE(cntl.Failed());
    for (const auto& result : lookup_resp.results()) {
      EXPECT_EQ(result.status(), pb::STATUS_OK);
      EXPECT_EQ(result.value_length(), 4096u);
      EXPECT_GT(result.lease_deadline_ms(), 0u);
    }
  }

  {
    brpc::Controller cntl;
    pb::GetStatsRequest stats_req;
    pb::GetStatsResponse stats;
    stub_->GetStats(&cntl, &stats_req, &stats, nullptr);
    ASSERT_FALSE(cntl.Failed());
    EXPECT_EQ(stats.object_count(), 8u);
    EXPECT_EQ(stats.allocated_bytes(), 8u * 4096u);
  }
}


TEST_F(MasterRpcTest, UnknownWorkerHeartbeatIsTypedFailure) {
  brpc::Controller cntl;
  pb::HeartbeatRequest hb;
  hb.set_worker_id(9999);
  hb.set_incarnation(1);
  pb::HeartbeatResponse resp;
  stub_->Heartbeat(&cntl, &hb, &resp, nullptr);
  ASSERT_FALSE(cntl.Failed());
  // Typed domain error over the wire, not an RPC-level failure.
  EXPECT_EQ(resp.status(), pb::STATUS_WORKER_EXPIRED);
}

}  // namespace
}  // namespace omnikv
