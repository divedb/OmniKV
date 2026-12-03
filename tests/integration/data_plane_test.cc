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

/// \file data_plane_test.cc
/// \brief Loopback tests of the data plane without the control plane:
/// a DataPlaneServer serves a local segment; a TransferEngine writes and
/// reads it through real TCP connections, multiplexed streams, chunked
/// frames, and the token-authenticated handshake (docs/protocol.md §4).

#include <gtest/gtest.h>

#include <cstring>
#include <string>
#include <vector>

#include "absl/strings/str_cat.h"
#include "omnikv/transfer/data_plane.h"
#include "omnikv/transfer/segment_table.h"
#include "omnikv/transfer/transfer_engine.h"

namespace omnikv::transfer {
namespace {

/// \brief Test fixture: a 16 MiB local segment served on loopback.
class DataPlaneTest : public ::testing::Test {
 protected:
  void SetUp() override {
    segment_.resize(kSegmentSize);
    table_ = std::make_unique<SegmentTable>();
    table_->Register(kSegmentId, kIncarnation, segment_.data(), kSegmentSize);

    DataPlaneServer::Options options;
    options.listen_host = "127.0.0.1";
    options.port = 0;  // ephemeral
    options.reactor_count = 2;
    options.auth_token = kToken;
    server_ = std::make_unique<DataPlaneServer>(table_.get(), options);
    ASSERT_TRUE(server_->Start().ok());
    endpoint_ = absl::StrCat("127.0.0.1:", server_->port());

    TransferEngine::Options engine_options;
    engine_options.reactor_count = 2;
    engine_options.default_deadline_ms = 2000;
    engine_ = std::make_unique<TransferEngine>(engine_options);
  }

  void TearDown() override {
    engine_.reset();  // engine stops before the server (connections)
    server_.reset();
    table_.reset();
  }

  /// \brief Builds a request against the test segment.
  TransferEngine::Request MakeRequest(bool is_write, uint64_t offset,
                                      void* buffer, size_t length) {
    TransferEngine::Request request;
    request.is_write = is_write;
    request.handle = wire::Handle{kSegmentId, kIncarnation, offset, length};
    request.buffer = buffer;
    request.length = length;
    request.endpoint = endpoint_;
    request.auth_token = kToken;
    return request;
  }

  static constexpr uint32_t kSegmentId = 1;
  static constexpr uint64_t kIncarnation = 3;
  static constexpr size_t kSegmentSize = 16ULL << 20;
  static constexpr char kToken[] = "test-token-0123456";

  std::vector<char> segment_;
  std::unique_ptr<SegmentTable> table_;
  std::unique_ptr<DataPlaneServer> server_;
  std::unique_ptr<TransferEngine> engine_;
  std::string endpoint_;
};

TEST_F(DataPlaneTest, WriteThenReadRoundTrip) {
  std::string payload = "hello omnikv data plane";
  std::vector<char> received(payload.size(), 0);

  TransferEngine::Request write =
      MakeRequest(true, 4096, payload.data(), payload.size());
  TransferEngine::Result write_result;
  ASSERT_TRUE(engine_
                  ->ExecuteBatch(absl::MakeConstSpan(&write, 1),
                                 absl::MakeSpan(&write_result, 1))
                  .ok());
  EXPECT_EQ(write_result.status, wire::Status::kCompleted);
  EXPECT_EQ(write_result.bytes, payload.size());
  // The write landed in segment memory at the validated offset.
  EXPECT_EQ(std::memcmp(segment_.data() + 4096, payload.data(),
                        payload.size()),
            0);

  TransferEngine::Request read =
      MakeRequest(false, 4096, received.data(), received.size());
  TransferEngine::Result read_result;
  ASSERT_TRUE(engine_
                  ->ExecuteBatch(absl::MakeConstSpan(&read, 1),
                                 absl::MakeSpan(&read_result, 1))
                  .ok());
  EXPECT_EQ(read_result.status, wire::Status::kCompleted);
  EXPECT_EQ(read_result.bytes, payload.size());
  EXPECT_EQ(std::memcmp(received.data(), payload.data(), payload.size()), 0);
}

TEST_F(DataPlaneTest, LargeTransferIsChunkedAndCorrect) {
  // 5 MiB: spans multiple 1 MiB write chunks and read chunks.
  const size_t kLarge = 5 * 1024 * 1024;
  std::vector<char> payload(kLarge);
  for (size_t i = 0; i < kLarge; ++i) {
    payload[i] = static_cast<char>((i * 31 + 7) & 0xFF);
  }
  std::vector<char> received(kLarge, 0);

  TransferEngine::Request write = MakeRequest(true, 0, payload.data(), kLarge);
  TransferEngine::Result write_result;
  ASSERT_TRUE(engine_
                  ->ExecuteBatch(absl::MakeConstSpan(&write, 1),
                                 absl::MakeSpan(&write_result, 1))
                  .ok());
  EXPECT_EQ(write_result.status, wire::Status::kCompleted);

  TransferEngine::Request read = MakeRequest(false, 0, received.data(), kLarge);
  TransferEngine::Result read_result;
  ASSERT_TRUE(engine_
                  ->ExecuteBatch(absl::MakeConstSpan(&read, 1),
                                 absl::MakeSpan(&read_result, 1))
                  .ok());
  EXPECT_EQ(read_result.status, wire::Status::kCompleted);
  EXPECT_EQ(read_result.bytes, kLarge);
  EXPECT_EQ(std::memcmp(received.data(), payload.data(), kLarge), 0);
}

TEST_F(DataPlaneTest, BatchMultiplexesStreamsOnOneEndpoint) {
  // 16 concurrent requests of distinct offsets through the same pool.
  constexpr size_t kBatch = 16;
  constexpr size_t kSize = 8192;
  std::vector<std::string> payloads(kBatch);
  std::vector<std::vector<char>> received(kBatch,
                                          std::vector<char>(kSize, 0));
  std::vector<TransferEngine::Request> requests;
  std::vector<TransferEngine::Result> results(kBatch);
  for (size_t i = 0; i < kBatch; ++i) {
    // Exactly kSize bytes: distinct offsets never overlap.
    const std::string prefix = absl::StrCat("batch-", i, "-");
    payloads[i] = prefix + std::string(kSize - prefix.size(), 'a');
    requests.push_back(
        MakeRequest(true, i * kSize, payloads[i].data(), kSize));
  }
  ASSERT_TRUE(engine_->ExecuteBatch(requests, absl::MakeSpan(results)).ok());
  for (const auto& result : results) {
    EXPECT_EQ(result.status, wire::Status::kCompleted);
  }
  for (size_t i = 0; i < kBatch; ++i) {
    EXPECT_EQ(
        std::memcmp(segment_.data() + i * kSize, payloads[i].data(), kSize),
        0);
  }

  requests.clear();
  for (size_t i = 0; i < kBatch; ++i) {
    requests.push_back(
        MakeRequest(false, i * kSize, received[i].data(), kSize));
  }
  results.assign(kBatch, TransferEngine::Result{});
  ASSERT_TRUE(engine_->ExecuteBatch(requests, absl::MakeSpan(results)).ok());
  for (size_t i = 0; i < kBatch; ++i) {
    EXPECT_EQ(results[i].status, wire::Status::kCompleted);
    EXPECT_EQ(std::memcmp(received[i].data(), payloads[i].data(), kSize), 0);
  }
}

TEST_F(DataPlaneTest, BadTokenFailsAuthentication) {
  std::string payload = "should not land";
  TransferEngine::Request write =
      MakeRequest(true, 0, payload.data(), payload.size());
  write.auth_token = "wrong-token-0000000";
  TransferEngine::Result result;
  ASSERT_TRUE(engine_
                  ->ExecuteBatch(absl::MakeConstSpan(&write, 1),
                                 absl::MakeSpan(&result, 1))
                  .ok());
  EXPECT_EQ(result.status, wire::Status::kAuthFailed);
  // Nothing was written.
  EXPECT_NE(std::memcmp(segment_.data(), payload.data(), payload.size()), 0);
}

TEST_F(DataPlaneTest, StaleIncarnationIsFenced) {
  std::string payload = "stale";
  TransferEngine::Request write =
      MakeRequest(true, 0, payload.data(), payload.size());
  write.handle.incarnation = kIncarnation - 1;  // pre-restart reference
  TransferEngine::Result result;
  ASSERT_TRUE(engine_
                  ->ExecuteBatch(absl::MakeConstSpan(&write, 1),
                                 absl::MakeSpan(&result, 1))
                  .ok());
  // G8: a stale positive reference fails typed, never writes.
  EXPECT_EQ(result.status, wire::Status::kFenced);
}

TEST_F(DataPlaneTest, OutOfRangeHandleIsRejected) {
  std::string payload = "oob";
  TransferEngine::Request write = MakeRequest(
      true, kSegmentSize - 2, payload.data(), payload.size());
  TransferEngine::Result result;
  ASSERT_TRUE(engine_
                  ->ExecuteBatch(absl::MakeConstSpan(&write, 1),
                                 absl::MakeSpan(&result, 1))
                  .ok());
  EXPECT_EQ(result.status, wire::Status::kOutOfRange);
}

TEST_F(DataPlaneTest, UnreachableEndpointFailsWithType) {
  // Nothing usable listens on port 1. Depending on the platform the
  // connect is refused (fast kPeerUnreachable) or blackholed (the batch
  // deadline fires kTimeout). Both are typed, bounded outcomes (F6/F7).
  std::string payload = "nobody home";
  TransferEngine::Request write =
      MakeRequest(true, 0, payload.data(), payload.size());
  write.endpoint = "127.0.0.1:1";
  TransferEngine::Result result;
  ASSERT_TRUE(engine_
                  ->ExecuteBatch(absl::MakeConstSpan(&write, 1),
                                 absl::MakeSpan(&result, 1), 2000)
                  .ok());
  EXPECT_TRUE(result.status == wire::Status::kPeerUnreachable ||
              result.status == wire::Status::kTimeout)
      << "status=" << static_cast<uint32_t>(result.status);
}

}  // namespace
}  // namespace omnikv::transfer
