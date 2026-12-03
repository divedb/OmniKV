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

#include "omnikv/core/status.h"

#include <gtest/gtest.h>

#include "absl/status/status.h"

namespace omnikv {
namespace {

TEST(StatusTest, ErrorCodeNamesAreCanonical) {
  static_assert(static_cast<int32_t>(ErrorCode::kOk) == 0);
  static_assert(static_cast<int32_t>(ErrorCode::kNotFound) == 200);
  static_assert(static_cast<int32_t>(ErrorCode::kFenced) == 203);
  static_assert(static_cast<int32_t>(ErrorCode::kUnsupportedVersion) == 602);
  EXPECT_EQ(ToString(ErrorCode::kNotFound), "NOT_FOUND");
  EXPECT_EQ(ToString(ErrorCode::kRetryAfterEviction), "RETRY_AFTER_EVICTION");
  EXPECT_EQ(ToString(ErrorCode::kOk), "OK");
}

TEST(StatusTest, IsOk) {
  EXPECT_TRUE(IsOk(ErrorCode::kOk));
  EXPECT_FALSE(IsOk(ErrorCode::kInternal));
}

TEST(StatusTest, MakeStatusRoundTripsDomainCode) {
  const absl::Status s = MakeStatus(ErrorCode::kFenced, "segment restarted");
  ASSERT_FALSE(s.ok());
  EXPECT_EQ(GetErrorCode(s), ErrorCode::kFenced);
  EXPECT_EQ(s.message(), "segment restarted");
}

TEST(StatusTest, MakeStatusMapsToSensibleAbseilCategory) {
  EXPECT_EQ(MakeStatus(ErrorCode::kNotFound, "x").code(),
            absl::StatusCode::kNotFound);
  EXPECT_EQ(MakeStatus(ErrorCode::kDeadlineExceeded, "x").code(),
            absl::StatusCode::kDeadlineExceeded);
  EXPECT_EQ(MakeStatus(ErrorCode::kAuthFailed, "x").code(),
            absl::StatusCode::kUnauthenticated);
}

TEST(StatusTest, PlainAbseilStatusYieldsUnknown) {
  const absl::Status s = absl::NotFoundError("plain");
  EXPECT_EQ(GetErrorCode(s), ErrorCode::kUnknown);
  EXPECT_EQ(GetErrorCode(absl::OkStatus()), ErrorCode::kOk);
}

TEST(StatusTest, MakeStatusRejectsSuccessCode) {
  // kOk must never produce an OK-looking error: the guard turns it into an
  // INTERNAL status so misuse is visible.
  const absl::Status s = MakeStatus(ErrorCode::kOk, "oops");
  EXPECT_EQ(s.code(), absl::StatusCode::kInternal);
}

TEST(StatusTest, HasErrorCode) {
  const absl::Status s = MakeStatus(ErrorCode::kLeased, "still reading");
  EXPECT_TRUE(HasErrorCode(s, ErrorCode::kLeased));
  EXPECT_FALSE(HasErrorCode(s, ErrorCode::kNotFound));
}

}  // namespace
}  // namespace omnikv
