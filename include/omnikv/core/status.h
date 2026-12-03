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

#ifndef OMNIKV_CORE_STATUS_H_
#define OMNIKV_CORE_STATUS_H_

#include <cstdint>
#include <string_view>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"

namespace omnikv {

/// \brief Domain error codes for all OmniKV operations.
/// \details
/// The numeric values are the wire contract (mirrored by
/// `omnikv.master.v1.StatusProto` in `src/proto/omnikv.proto` and documented
/// in `docs/protocol.md` §6). The registry is append-only: new codes may be
/// added, existing values and meanings never change. Ranges:
///
/// | Range | Category |
/// |---|---|
/// | 0 | success |
/// | 1–99 | generic |
/// | 100–199 | validation |
/// | 200–299 | metadata |
/// | 300–399 | allocation / capacity |
/// | 400–499 | transfer |
/// | 500–599 | worker lifecycle |
/// | 600–699 | internal |
///
/// \note Thread-safe: all functions are pure.
enum class ErrorCode : int32_t {
  kOk = 0,

  // 1..99 generic
  kCancelled = 1,
  kUnknown = 2,
  kInvalidArgument = 3,
  kDeadlineExceeded = 4,
  kUnavailable = 5,

  // 100..199 validation
  kInvalidKey = 100,
  kBatchTooLarge = 101,
  kMalformed = 102,

  // 200..299 metadata
  kNotFound = 200,
  kAlreadyExists = 201,
  kLeased = 202,
  kFenced = 203,
  kReplicaNotReady = 204,

  // 300..399 allocation / capacity
  kNoCapacity = 300,
  kRetryAfterEviction = 301,
  kSegmentFull = 302,
  kStagingFull = 303,
  kTooManyObjects = 304,
  kTooManyBatches = 305,

  // 400..499 transfer
  kTransferTimeout = 400,
  kTransferCanceled = 401,
  kOutOfRange = 402,
  kAuthFailed = 403,
  kOverloaded = 404,
  kPeerUnreachable = 405,
  kStaleHandle = 406,
  kDraining = 407,

  // 500..599 worker lifecycle
  kWorkerExpired = 500,
  kSegmentInvalid = 501,

  // 600..699 internal
  kInternal = 600,
  kNotImplemented = 601,
  kUnsupportedVersion = 602,
};

/// \brief Returns the canonical name for an error code, e.g. "NOT_FOUND".
/// \param[in] code error code to name
/// \return static string view; "UNKNOWN_CODE(<n>)" for unregistered values.
/// \note Never returns nullptr. Thread-safe.
std::string_view ToString(ErrorCode code) noexcept;

/// \brief Reports whether the code denotes success.
/// \param[in] code error code to test
/// \retval true `code` is `ErrorCode::kOk`.
/// \retval false any other value.
constexpr bool IsOk(ErrorCode code) noexcept { return code == ErrorCode::kOk; }

/// \brief Builds an `absl::Status` carrying an OmniKV domain error code.
/// \details
/// The domain code is stored as an absl payload (type URL
/// `omnikv.core.status/error_code`) so callers can recover it with
/// `GetErrorCode()` while the absl category is mapped to the closest
/// canonical status for generic ecosystem interop.
/// \param[in] code domain error code (must not be kOk)
/// \param[in] message human-readable detail (must remain valid for the
///            call; it is copied)
/// \return absl::Status with the payload attached.
/// \pre `code != ErrorCode::kOk`
/// \warning Passing kOk is a programming error; it returns an INTERNAL
///          status with a diagnostic message.
absl::Status MakeStatus(ErrorCode code, std::string_view message);

/// \brief Overload that formats the message with `absl::StrCat`-style args.
/// \param[in] code domain error code
/// \param[in] args message fragments (must support absl::StrCat)
/// \return absl::Status as in MakeStatus(code, message).
template <typename... Args>
absl::Status MakeStatusf(ErrorCode code, Args&&... args) {
  return MakeStatus(code, absl::StrCat(std::forward<Args>(args)...));
}

/// \brief Extracts the OmniKV domain code from an absl::Status.
/// \param[in] status status to inspect
/// \return the embedded domain code, or `ErrorCode::kUnknown` if the status
///         carries no OmniKV payload.
/// \note Thread-safe; O(1).
ErrorCode GetErrorCode(const absl::Status& status) noexcept;

/// \brief Returns true when the status carries the given domain code.
/// \param[in] status status to inspect
/// \param[in] code domain code to compare
/// \retval true status carries `code`.
/// \retval false otherwise.
inline bool HasErrorCode(const absl::Status& status, ErrorCode code) noexcept {
  return GetErrorCode(status) == code;
}

}  // namespace omnikv

#endif  // OMNIKV_CORE_STATUS_H_
