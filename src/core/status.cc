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

#include <cstdio>
#include <string>
#include <string_view>

#include "absl/status/status.h"
#include "absl/strings/str_cat.h"

namespace omnikv {
namespace {

/// \brief absl payload type URL under which the domain code is stored.
constexpr absl::string_view kErrorCodeTypeUrl =
    "type.googleapis.com/omnikv.core.ErrorCode";

/// \brief Maps a domain code to the closest canonical absl status code.
/// \details
/// The mapping is deliberately coarse: ecosystem code that only understands
/// absl categories still behaves sensibly (e.g. retry on UNAVAILABLE,
/// fail on INVALID_ARGUMENT), while OmniKV-aware code branches on the exact
/// domain code via GetErrorCode().
absl::StatusCode ToAbseilStatusCode(ErrorCode code) noexcept {
  switch (code) {
    case ErrorCode::kOk:
      return absl::StatusCode::kOk;
    case ErrorCode::kCancelled:
    case ErrorCode::kTransferCanceled:
      return absl::StatusCode::kCancelled;
    case ErrorCode::kInvalidArgument:
    case ErrorCode::kInvalidKey:
    case ErrorCode::kBatchTooLarge:
    case ErrorCode::kMalformed:
    case ErrorCode::kOutOfRange:
      return absl::StatusCode::kInvalidArgument;
    case ErrorCode::kDeadlineExceeded:
    case ErrorCode::kTransferTimeout:
      return absl::StatusCode::kDeadlineExceeded;
    case ErrorCode::kNotFound:
      return absl::StatusCode::kNotFound;
    case ErrorCode::kAlreadyExists:
      return absl::StatusCode::kAlreadyExists;
    case ErrorCode::kLeased:
      return absl::StatusCode::kFailedPrecondition;
    case ErrorCode::kFenced:
    case ErrorCode::kWorkerExpired:
    case ErrorCode::kSegmentInvalid:
    case ErrorCode::kStaleHandle:
    case ErrorCode::kReplicaNotReady:
    case ErrorCode::kDraining:
      return absl::StatusCode::kFailedPrecondition;
    case ErrorCode::kNoCapacity:
    case ErrorCode::kRetryAfterEviction:
    case ErrorCode::kSegmentFull:
    case ErrorCode::kStagingFull:
    case ErrorCode::kTooManyObjects:
    case ErrorCode::kTooManyBatches:
    case ErrorCode::kOverloaded:
    case ErrorCode::kPeerUnreachable:
    case ErrorCode::kUnavailable:
      return absl::StatusCode::kUnavailable;
    case ErrorCode::kAuthFailed:
      return absl::StatusCode::kUnauthenticated;
    case ErrorCode::kInternal:
    case ErrorCode::kUnknown:
      return absl::StatusCode::kInternal;
    case ErrorCode::kNotImplemented:
    case ErrorCode::kUnsupportedVersion:
      return absl::StatusCode::kUnimplemented;
  }
  return absl::StatusCode::kInternal;
}

}  // namespace

std::string_view ToString(ErrorCode code) noexcept {
  switch (code) {
    case ErrorCode::kOk:
      return "OK";
    case ErrorCode::kCancelled:
      return "CANCELLED";
    case ErrorCode::kUnknown:
      return "UNKNOWN";
    case ErrorCode::kInvalidArgument:
      return "INVALID_ARGUMENT";
    case ErrorCode::kDeadlineExceeded:
      return "DEADLINE_EXCEEDED";
    case ErrorCode::kUnavailable:
      return "UNAVAILABLE";
    case ErrorCode::kInvalidKey:
      return "INVALID_KEY";
    case ErrorCode::kBatchTooLarge:
      return "BATCH_TOO_LARGE";
    case ErrorCode::kMalformed:
      return "MALFORMED";
    case ErrorCode::kNotFound:
      return "NOT_FOUND";
    case ErrorCode::kAlreadyExists:
      return "ALREADY_EXISTS";
    case ErrorCode::kLeased:
      return "LEASED";
    case ErrorCode::kFenced:
      return "FENCED";
    case ErrorCode::kReplicaNotReady:
      return "REPLICA_NOT_READY";
    case ErrorCode::kNoCapacity:
      return "NO_CAPACITY";
    case ErrorCode::kRetryAfterEviction:
      return "RETRY_AFTER_EVICTION";
    case ErrorCode::kSegmentFull:
      return "SEGMENT_FULL";
    case ErrorCode::kStagingFull:
      return "STAGING_FULL";
    case ErrorCode::kTooManyObjects:
      return "TOO_MANY_OBJECTS";
    case ErrorCode::kTooManyBatches:
      return "TOO_MANY_BATCHES";
    case ErrorCode::kTransferTimeout:
      return "TRANSFER_TIMEOUT";
    case ErrorCode::kTransferCanceled:
      return "TRANSFER_CANCELED";
    case ErrorCode::kOutOfRange:
      return "OUT_OF_RANGE";
    case ErrorCode::kAuthFailed:
      return "AUTH_FAILED";
    case ErrorCode::kOverloaded:
      return "OVERLOADED";
    case ErrorCode::kPeerUnreachable:
      return "PEER_UNREACHABLE";
    case ErrorCode::kStaleHandle:
      return "STALE_HANDLE";
    case ErrorCode::kDraining:
      return "DRAINING";
    case ErrorCode::kWorkerExpired:
      return "WORKER_EXPIRED";
    case ErrorCode::kSegmentInvalid:
      return "SEGMENT_INVALID";
    case ErrorCode::kInternal:
      return "INTERNAL";
    case ErrorCode::kNotImplemented:
      return "NOT_IMPLEMENTED";
    case ErrorCode::kUnsupportedVersion:
      return "UNSUPPORTED_VERSION";
  }
  return "UNKNOWN_CODE";
}

absl::Status MakeStatus(ErrorCode code, std::string_view message) {
  if (IsOk(code)) {
    // Reaching here means a caller tried to construct an error status for
    // success; surface it loudly instead of silently dropping the error.
    return absl::InternalError(
        "omnikv::MakeStatus called with kOk; original message: " +
        std::string(message));
  }
  absl::Status status(ToAbseilStatusCode(code), message);
  // Payload: the numeric domain code in decimal, so non-OmniKV tooling can
  // still echo it while OmniKV code parses it exactly.
  char buf[16];
  int n = std::snprintf(buf, sizeof(buf), "%d", static_cast<int>(code));
  (void)status.SetPayload(kErrorCodeTypeUrl, absl::Cord(std::string(buf, static_cast<size_t>(n))));
  return status;
}

ErrorCode GetErrorCode(const absl::Status& status) noexcept {
  if (status.ok()) return ErrorCode::kOk;
  auto payload = status.GetPayload(kErrorCodeTypeUrl);
  if (!payload.has_value()) return ErrorCode::kUnknown;
  std::string text;
  for (absl::string_view chunk : payload->Chunks()) text.append(chunk);
  int32_t value = 0;
  for (char c : text) {
    if (c < '0' || c > '9') return ErrorCode::kUnknown;
    value = value * 10 + (c - '0');
  }
  return static_cast<ErrorCode>(value);
}

}  // namespace omnikv
