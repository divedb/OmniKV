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

#include "omnikv/transfer/wire.h"

#include <gtest/gtest.h>

#include <cstring>
#include <string>

#include "omnikv/transfer/segment_table.h"

namespace omnikv::transfer::wire {
namespace {

TEST(WireTest, FrameHeaderRoundTrips) {
  const FrameHeader in{kFrameMagic, kProtocolVersion, FrameType::kWriteRequest,
                       0xDEADBEEF, kFlagLastFrame, 1234, 4096};
  char buf[kFrameHeaderSize];
  SerializeFrameHeader(in, buf);
  FrameHeader out;
  ASSERT_TRUE(DeserializeFrameHeader(buf, &out));
  EXPECT_EQ(out.magic, in.magic);
  EXPECT_EQ(out.version, in.version);
  EXPECT_EQ(out.type, in.type);
  EXPECT_EQ(out.stream_id, in.stream_id);
  EXPECT_EQ(out.flags, in.flags);
  EXPECT_EQ(out.deadline_ms, in.deadline_ms);
  EXPECT_EQ(out.length, in.length);
}

TEST(WireTest, FrameHeaderRejectsBadMagicAndVersion) {
  FrameHeader in{kFrameMagic, kProtocolVersion, FrameType::kReadRequest, 1, 0,
                 0, 0};
  char buf[kFrameHeaderSize];
  SerializeFrameHeader(in, buf);
  FrameHeader out;
  buf[0] = 'X';  // corrupt magic
  EXPECT_FALSE(DeserializeFrameHeader(buf, &out));
  SerializeFrameHeader(in, buf);
  buf[2] = 9;  // unsupported version
  EXPECT_FALSE(DeserializeFrameHeader(buf, &out));
}

TEST(WireTest, HandleRoundTrips) {
  const Handle in{7, 0x1234567890ABCDEFULL, 4096, 1 << 20};
  char buf[kHandleSize];
  SerializeHandle(in, buf);
  Handle out;
  ASSERT_TRUE(DeserializeHandle(buf, sizeof(buf), &out));
  EXPECT_EQ(out.segment_id, in.segment_id);
  EXPECT_EQ(out.incarnation, in.incarnation);
  EXPECT_EQ(out.offset, in.offset);
  EXPECT_EQ(out.length, in.length);
  EXPECT_FALSE(DeserializeHandle(buf, sizeof(buf) - 1, &out));
}

TEST(WireTest, HandshakeRoundTrips) {
  // Shorter than the fixed field: the token is zero padded and both
  // sides compare the padded blob (no truncation mismatches).
  const std::string token = "cluster-token-42";  // 16 chars
  const auto request = EncodeHandshakeRequest(token);
  ASSERT_EQ(request.size(), kHandshakeRequestSize);
  std::string parsed_token;
  ASSERT_TRUE(DeserializeHandshakeRequest(
      absl::string_view(request.data(), request.size()), &parsed_token));
  EXPECT_EQ(parsed_token.size(), kAuthTokenSize);
  EXPECT_EQ(parsed_token.compare(0, token.size(), token), 0);
  for (size_t i = token.size(); i < kAuthTokenSize; ++i) {
    EXPECT_EQ(parsed_token[i], '\0') << "padding at " << i;
  }

  const auto response = EncodeHandshakeResponse(/*status=*/0,
                                                kDefaultMaxFrameSize);
  ASSERT_EQ(response.size(), kHandshakeResponseSize);
  uint32_t status = 99;
  uint32_t max_frame = 0;
  ASSERT_TRUE(DeserializeHandshakeResponse(
      absl::string_view(response.data(), response.size()), &status,
      &max_frame));
  EXPECT_EQ(status, 0u);
  EXPECT_EQ(max_frame, kDefaultMaxFrameSize);
}

TEST(WireTest, StatusFramesRoundTrip) {
  const auto frame = EncodeStatusFrame(FrameType::kWriteAck, 42,
                                       Status::kCompleted);
  ASSERT_EQ(frame.size(), kFrameHeaderSize + kStatusSize);
  FrameHeader header;
  ASSERT_TRUE(DeserializeFrameHeader(frame.data(), &header));
  EXPECT_EQ(header.type, FrameType::kWriteAck);
  EXPECT_EQ(header.stream_id, 42u);
  EXPECT_EQ(DeserializeStatus(frame.data() + kFrameHeaderSize,
                              frame.size() - kFrameHeaderSize),
            Status::kCompleted);
}

TEST(WireTest, WriteRequestEncodesHandleAndLength) {
  const Handle handle{1, 2, 3, 4096};
  const std::string data(4096, 'x');
  const auto frame = EncodeWriteRequest(5, 100, handle, data, /*last=*/true);
  FrameHeader header;
  ASSERT_TRUE(DeserializeFrameHeader(frame.data(), &header));
  EXPECT_EQ(header.type, FrameType::kWriteRequest);
  EXPECT_EQ(header.length, kHandleSize + data.size());
  EXPECT_EQ(header.flags, kFlagLastFrame);
  Handle parsed;
  ASSERT_TRUE(DeserializeHandle(frame.data() + kFrameHeaderSize,
                                frame.size() - kFrameHeaderSize, &parsed));
  EXPECT_EQ(parsed.segment_id, handle.segment_id);
  EXPECT_EQ(parsed.length, handle.length);
}

}  // namespace
}  // namespace omnikv::transfer::wire

namespace omnikv::transfer {
namespace {

TEST(SegmentTableTest, ValidateAndResolveRules) {
  SegmentTable table;
  constexpr uint64_t kSize = 4ULL << 20;
  const auto segment = std::make_unique<std::array<char, kSize>>();
  table.Register(1, /*incarnation=*/7, segment->data(), kSize);

  wire::Handle ok{1, 7, 4096, 8192};
  void* base = nullptr;
  uint64_t length = 0;
  EXPECT_EQ(table.ValidateAndResolve(ok, &base, &length),
            SegmentTable::ValidationResult::kOk);
  EXPECT_EQ(base, segment->data() + 4096);
  EXPECT_EQ(length, 8192u);

  // Unknown segment.
  wire::Handle unknown{99, 7, 0, 1};
  EXPECT_EQ(table.ValidateAndResolve(unknown, &base, &length),
            SegmentTable::ValidationResult::kUnknownSegment);
  // Incarnation mismatch (stale client reference).
  wire::Handle stale{1, 6, 0, 1};
  EXPECT_EQ(table.ValidateAndResolve(stale, &base, &length),
            SegmentTable::ValidationResult::kFenced);
  // Out of range: offset + length beyond the segment (overflow-safe).
  wire::Handle oob{1, 7, kSize - 100, 200};
  EXPECT_EQ(table.ValidateAndResolve(oob, &base, &length),
            SegmentTable::ValidationResult::kOutOfRange);
  wire::Handle overflow{1, 7, 0, 0xFFFFFFFFFFFFFFFFULL};
  EXPECT_EQ(table.ValidateAndResolve(overflow, &base, &length),
            SegmentTable::ValidationResult::kOutOfRange);
}

TEST(SegmentTableTest, UnregisterFences) {
  SegmentTable table;
  std::vector<char> memory(4096);
  table.Register(5, 1, memory.data(), memory.size());
  table.Unregister(5);
  wire::Handle handle{5, 1, 0, 16};
  void* base = nullptr;
  uint64_t length = 0;
  EXPECT_EQ(table.ValidateAndResolve(handle, &base, &length),
            SegmentTable::ValidationResult::kUnknownSegment);
  EXPECT_EQ(table.Size(), 0u);
}

}  // namespace
}  // namespace omnikv::transfer
