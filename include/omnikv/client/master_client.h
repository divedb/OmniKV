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

#ifndef OMNIKV_CLIENT_MASTER_CLIENT_H_
#define OMNIKV_CLIENT_MASTER_CLIENT_H_

#include <memory>

#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "omnikv/master/v1/master.pb.h"

namespace brpc {
class Channel;
}

namespace omnikv::client {

/// \brief Typed bRPC client for `omnikv.master.v1.MasterService`.
/// \details
/// Wraps a single persistent bRPC channel and the generated stub. Each
/// call uses its own `brpc::Controller` (bRPC forbids controller reuse
/// without Reset) and maps transport failures to `absl::Status` with
/// OmniKV domain codes while application-level statuses travel inside
/// the response messages (docs/protocol.md §3).
///
/// Thread-safety: safe for concurrent use from multiple threads
/// (brpc::Channel is thread-safe; controllers are call-local).
/// Blocking: every method blocks for the RPC round trip (bounded by
/// `timeout_ms`); no retries are performed here — retry policy belongs
/// to the store layer (docs/failure-model.md §3).
class MasterClient {
 public:
  /// \brief Constructs a client targeting the given master address.
  /// \param[in] master_addr "host:port" of the master's bRPC endpoint
  /// \param[in] timeout_ms per-call RPC timeout
  explicit MasterClient(absl::string_view master_addr, int timeout_ms = 2000);

  ~MasterClient();

  MasterClient(const MasterClient&) = delete;
  MasterClient& operator=(const MasterClient&) = delete;

  /// \brief Connects the channel (idempotent).
  /// \retval absl::OkStatus channel is usable
  /// \retval kUnavailable the master is unreachable
  absl::Status Connect();

  /// \brief Registers a worker and mounts its segments.
  /// \param[in] request worker identity + segment specs
  /// \return the registration response (worker id, incarnation, token).
  absl::StatusOr<::omnikv::master::v1::RegisterWorkerResponse> RegisterWorker(
      const ::omnikv::master::v1::RegisterWorkerRequest& request);

  /// \brief Renews a worker lease.
  absl::StatusOr<::omnikv::master::v1::HeartbeatResponse> Heartbeat(
      const ::omnikv::master::v1::HeartbeatRequest& request);

  /// \brief Gracefully unregisters a worker.
  absl::StatusOr<::omnikv::master::v1::StatusResponse> UnregisterWorker(
      const ::omnikv::master::v1::UnregisterWorkerRequest& request);

  /// \brief Allocates replica handles for a batch of objects.
  absl::StatusOr<::omnikv::master::v1::BatchPutStartResponse> BatchPutStart(
      const ::omnikv::master::v1::BatchPutStartRequest& request);

  /// \brief Commits a batch of puts (makes objects visible).
  absl::StatusOr<::omnikv::master::v1::BatchPutCommitResponse>
  BatchPutCommit(const ::omnikv::master::v1::BatchPutCommitRequest& request);

  /// \brief Best-effort abort of a batch of puts.
  absl::StatusOr<::omnikv::master::v1::StatusResponse> BatchPutAbort(
      const ::omnikv::master::v1::BatchPutAbortRequest& request);

  /// \brief Looks up replica lists, optionally renewing read leases.
  absl::StatusOr<::omnikv::master::v1::BatchLookupResponse> BatchLookup(
      const ::omnikv::master::v1::BatchLookupRequest& request);

  /// \brief Removes objects unless lease-protected.
  absl::StatusOr<::omnikv::master::v1::BatchRemoveResponse> BatchRemove(
      const ::omnikv::master::v1::BatchRemoveRequest& request);

  /// \brief Existence check (renews leases).
  absl::StatusOr<::omnikv::master::v1::BatchExistsResponse> BatchExists(
      const ::omnikv::master::v1::BatchExistsRequest& request);

  /// \brief Aggregated master statistics.
  absl::StatusOr<::omnikv::master::v1::GetStatsResponse> GetStats();

  /// \brief Puts the master into draining state.
  absl::Status Drain(uint32_t timeout_ms);

 private:
  /// \brief Runs one stub call with a fresh controller.
  /// \param[in] invoke lambda performing the stub call
  /// \return the response, or an absl::Status on transport failure.
  template <typename Response, typename Invoke>
  absl::StatusOr<Response> Call(Invoke&& invoke);

  const std::string master_addr_;
  const int timeout_ms_;
  std::unique_ptr<brpc::Channel> channel_;
  std::unique_ptr<::omnikv::master::v1::MasterService::Stub> stub_;
};

}  // namespace omnikv::client

#endif  // OMNIKV_CLIENT_MASTER_CLIENT_H_
