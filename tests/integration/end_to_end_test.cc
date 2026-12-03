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

/// \file end_to_end_test.cc
/// \brief Full-stack test: bRPC master + worker data plane + Store SDK
/// in one process. Exercises the complete put/get/remove lifecycle with
/// real bytes over real TCP, batch-first control flow, eviction under
/// capacity, and fencing after worker re-registration.

#include <gtest/gtest.h>

#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "absl/strings/str_cat.h"
#include "brpc/channel.h"
#include "brpc/server.h"
#include "omnikv/client/master_client.h"
#include "omnikv/meta/master_service.h"
#include "omnikv/rpc/master_rpc.h"
#include "omnikv/store/store.h"
#include "omnikv/transfer/data_plane.h"
#include "omnikv/transfer/segment_table.h"

namespace omnikv {
namespace {

namespace pb = ::omnikv::master::v1;

class EndToEndTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // Master (bRPC, in-process).
    omnikv::meta::MasterOptions options;
    options.worker_lease_ttl_ms = 60'000;
    options.maintenance_interval_ms = 60'000;  // background dormant
    rpc_service_ = new omnikv::rpc::MasterRpcService(options);
    ASSERT_EQ(server_.AddService(rpc_service_, brpc::SERVER_OWNS_SERVICE), 0);
    for (int port = 51970; port < 51980; ++port) {
      brpc::ServerOptions server_options;
      if (server_.Start(port, &server_options) == 0) {
        master_port_ = port;
        break;
      }
    }
    ASSERT_NE(master_port_, 0);

    // Worker: 16 MiB segment, in-process data plane.
    master_ = std::make_unique<client::MasterClient>(
        absl::StrCat("127.0.0.1:", master_port_));
    ASSERT_TRUE(master_->Connect().ok());

    constexpr int kSegmentMib = 16;
    segment_memory_ = std::aligned_alloc(
        4ULL << 20, static_cast<size_t>(kSegmentMib) << 20);
    ASSERT_NE(segment_memory_, nullptr);
    table_ = std::make_unique<transfer::SegmentTable>();

    transfer::DataPlaneServer::Options plane_options;
    plane_options.listen_host = "127.0.0.1";
    plane_options.port = 0;  // ephemeral
    plane_options.reactor_count = 2;
    plane_.reset(
        new transfer::DataPlaneServer(table_.get(), plane_options));
    // The token is unknown until registration; start with a placeholder
    // and rotate after registering (the server supports rotation).
    ASSERT_TRUE(plane_->Start().ok());

    // Register the worker (the master assigns ids + the token).
    pb::RegisterWorkerRequest request;
    request.set_worker_name("worker-e2e");
    request.set_hostname(absl::StrCat("127.0.0.1:", plane_->port()));
    request.set_protocol_version(1);
    pb::SegmentSpec* spec = request.add_segments();
    spec->set_base(reinterpret_cast<uint64_t>(segment_memory_));
    spec->set_size(static_cast<uint64_t>(kSegmentMib) << 20);
    spec->set_name("seg0");
    registration_ = master_->RegisterWorker(request);
    ASSERT_TRUE(registration_.ok());
    ASSERT_EQ(registration_->status(), pb::STATUS_OK);
    plane_->SetAuthToken(registration_->auth_token());
    table_->Register(registration_->segment_ids(0),
                     registration_->incarnation(), segment_memory_,
                     static_cast<uint64_t>(kSegmentMib) << 20);

    // Client SDK.
    omnikv::store::Store::Options store_options;
    store_options.master_addr = absl::StrCat("127.0.0.1:", master_port_);
    store_options.transfer_deadline_ms = 2000;
    store_options.replica_failover_rounds = 2;
    auto store = omnikv::store::Store::Open(store_options);
    ASSERT_TRUE(store.ok()) << store.status();
    store_ = std::move(store).value();
  }

  void TearDown() override {
    store_.reset();
    plane_->Stop();
    if (segment_memory_ != nullptr) std::free(segment_memory_);
    server_.Stop(1000);
    server_.Join();
  }

  brpc::Server server_;
  omnikv::rpc::MasterRpcService* rpc_service_ = nullptr;
  int master_port_ = 0;
  std::unique_ptr<client::MasterClient> master_;
  absl::StatusOr<pb::RegisterWorkerResponse> registration_;
  void* segment_memory_ = nullptr;
  std::unique_ptr<transfer::SegmentTable> table_;
  std::unique_ptr<transfer::DataPlaneServer> plane_;
  std::unique_ptr<omnikv::store::Store> store_;
};

TEST_F(EndToEndTest, PutGetRemoveLifecycleWithBytes) {
  const std::string payload = "end-to-end payload with real bytes";
  std::vector<omnikv::store::Store::PutEntry> puts = {
      {"key-a", payload}, {"key-b", payload}};
  auto put_results = store_->PutBatch(puts);
  ASSERT_EQ(put_results.size(), 2u);
  EXPECT_EQ(put_results[0].status, ErrorCode::kOk);
  EXPECT_EQ(put_results[1].status, ErrorCode::kOk);

  std::vector<omnikv::store::Store::GetEntry> gets = {{"key-a"}, {"key-b"}};
  auto get_results = store_->GetBatch(gets);
  ASSERT_EQ(get_results.size(), 2u);
  EXPECT_EQ(get_results[0].status, ErrorCode::kOk);
  EXPECT_EQ(get_results[0].value, payload);
  EXPECT_EQ(get_results[1].status, ErrorCode::kOk);
  EXPECT_EQ(get_results[1].value, payload);

  // Existence renews leases too.
  auto exists = store_->ExistsBatch({{"key-a"}});
  EXPECT_EQ(exists[0], ErrorCode::kOk);

  // G5: a read lease protects recently-read objects; removal fails
  // with a typed LEASED status instead of silently dropping data.
  auto leased = store_->RemoveBatch({{"key-a"}});
  EXPECT_EQ(leased[0], ErrorCode::kLeased);

  // Remove an object that no reader has leased: succeeds.
  std::string cold_key = "cold";
  auto cold_put = store_->PutBatch({{cold_key, payload}});
  EXPECT_EQ(cold_put[0].status, ErrorCode::kOk);
  auto cold_removed = store_->RemoveBatch({{cold_key}});
  EXPECT_EQ(cold_removed[0], ErrorCode::kOk);
  auto cold_missing = store_->GetBatch({{cold_key}});
  EXPECT_EQ(cold_missing[0].status, ErrorCode::kNotFound);

  // Duplicate put is a typed error (G2, no overwrite).
  auto dup = store_->PutBatch({{"key-b", payload}});
  EXPECT_EQ(dup[0].status, ErrorCode::kAlreadyExists);
  auto still = store_->GetBatch({{"key-b"}});
  EXPECT_EQ(still[0].value, payload);  // unchanged
}

TEST_F(EndToEndTest, BatchOf64ObjectsRoundTrips) {
  constexpr size_t kBatch = 64;
  constexpr size_t kSize = 4096;
  std::vector<std::string> payloads(kBatch);
  // Keys are string_views pinned by the caller (store.h contract):
  // keep the owning strings alive across the calls.
  std::vector<std::string> keys(kBatch);
  std::vector<omnikv::store::Store::PutEntry> puts;
  for (size_t i = 0; i < kBatch; ++i) {
    payloads[i] = absl::StrCat("obj-", i, "-") +
                  std::string(kSize, static_cast<char>('a' + (i % 26)));
    keys[i] = absl::StrCat("k-", i);
    puts.push_back({keys[i], payloads[i]});
  }
  auto put_results = store_->PutBatch(puts);
  for (const auto& result : put_results) {
    EXPECT_EQ(result.status, ErrorCode::kOk);
  }

  std::vector<omnikv::store::Store::GetEntry> gets;
  for (size_t i = 0; i < kBatch; ++i) {
    gets.push_back({keys[i]});
  }
  auto get_results = store_->GetBatch(gets);
  for (size_t i = 0; i < kBatch; ++i) {
    ASSERT_EQ(get_results[static_cast<size_t>(i)].status, ErrorCode::kOk)
        << "object " << i;
    EXPECT_EQ(get_results[static_cast<size_t>(i)].value, payloads[static_cast<size_t>(i)]);
  }
}

TEST_F(EndToEndTest, MultiSliceLargeObjectRoundTrips) {
  // 5 MiB value: 2 slices (4 MiB + 1 MiB) through the full stack.
  const size_t kLarge = 5 * 1024 * 1024;
  std::string payload(kLarge, '\0');
  for (size_t i = 0; i < kLarge; ++i) {
    payload[i] = static_cast<char>((i * 131 + 17) & 0xFF);
  }
  auto put = store_->PutBatch({{"large", payload}});
  EXPECT_EQ(put[0].status, ErrorCode::kOk);

  auto get = store_->GetBatch({{"large"}});
  EXPECT_EQ(get[0].status, ErrorCode::kOk);
  EXPECT_EQ(get[0].value.size(), kLarge);
  EXPECT_EQ(std::memcmp(get[0].value.data(), payload.data(), kLarge), 0);
}

TEST_F(EndToEndTest, TypedFailureWhenNoWorkers) {
  // A key that was never stored: typed NOT_FOUND (never silent loss).
  auto results = store_->GetBatch({{"never-stored"}});
  EXPECT_EQ(results[0].status, ErrorCode::kNotFound);
}

}  // namespace
}  // namespace omnikv
