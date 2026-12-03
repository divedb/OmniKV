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

#include "omnikv/client/master_client.h"

#include <string>
#include <utility>

#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "brpc/channel.h"
#include "brpc/controller.h"  // brpc::Controller
#include "omnikv/core/status.h"

namespace omnikv::client {
namespace pb = ::omnikv::master::v1;

MasterClient::MasterClient(absl::string_view master_addr, int timeout_ms)
    : master_addr_(master_addr), timeout_ms_(timeout_ms) {
  channel_ = std::make_unique<brpc::Channel>();
}

MasterClient::~MasterClient() = default;

absl::Status MasterClient::Connect() {
  brpc::ChannelOptions options;
  options.timeout_ms = timeout_ms_;
  options.max_retry = 0;  // retry policy belongs to the store layer
  if (channel_->Init(master_addr_.c_str(), "", &options) != 0) {
    return MakeStatus(ErrorCode::kUnavailable,
                      absl::StrCat("master unreachable: ", master_addr_));
  }
  stub_ = std::make_unique<pb::MasterService::Stub>(channel_.get());
  return absl::OkStatus();
}

template <typename Response, typename Invoke>
absl::StatusOr<Response> MasterClient::Call(Invoke&& invoke) {
  if (stub_ == nullptr) {
    return MakeStatus(ErrorCode::kUnavailable, "client not connected");
  }
  brpc::Controller cntl;  // one controller per call (bRPC contract)
  cntl.set_timeout_ms(timeout_ms_);
  Response response;
  invoke(&cntl, &response);
  if (cntl.Failed()) {
    // Map bRPC controller failures to domain codes: deadline ->
    // kDeadlineExceeded, otherwise kUnavailable (retryable by the store
    // layer per docs/failure-model.md §3).
    if (cntl.ErrorCode() == brpc::ERPCTIMEDOUT) {
      return MakeStatus(ErrorCode::kDeadlineExceeded,
                        absl::StrCat("rpc timeout: ", cntl.ErrorText()));
    }
    return MakeStatus(ErrorCode::kUnavailable,
                      absl::StrCat("rpc failed: ", cntl.ErrorText()));
  }
  return std::move(response);
}

absl::StatusOr<pb::RegisterWorkerResponse> MasterClient::RegisterWorker(
    const pb::RegisterWorkerRequest& request) {
  return Call<pb::RegisterWorkerResponse>(
      [&](brpc::Controller* c, pb::RegisterWorkerResponse* r) {
        stub_->RegisterWorker(c, &request, r, nullptr);
      });
}

absl::StatusOr<pb::HeartbeatResponse> MasterClient::Heartbeat(
    const pb::HeartbeatRequest& request) {
  return Call<pb::HeartbeatResponse>(
      [&](brpc::Controller* c, pb::HeartbeatResponse* r) {
        stub_->Heartbeat(c, &request, r, nullptr);
      });
}

absl::StatusOr<pb::StatusResponse> MasterClient::UnregisterWorker(
    const pb::UnregisterWorkerRequest& request) {
  return Call<pb::StatusResponse>(
      [&](brpc::Controller* c, pb::StatusResponse* r) {
        stub_->UnregisterWorker(c, &request, r, nullptr);
      });
}

absl::StatusOr<pb::BatchPutStartResponse> MasterClient::BatchPutStart(
    const pb::BatchPutStartRequest& request) {
  return Call<pb::BatchPutStartResponse>(
      [&](brpc::Controller* c, pb::BatchPutStartResponse* r) {
        stub_->BatchPutStart(c, &request, r, nullptr);
      });
}

absl::StatusOr<pb::BatchPutCommitResponse> MasterClient::BatchPutCommit(
    const pb::BatchPutCommitRequest& request) {
  return Call<pb::BatchPutCommitResponse>(
      [&](brpc::Controller* c, pb::BatchPutCommitResponse* r) {
        stub_->BatchPutCommit(c, &request, r, nullptr);
      });
}

absl::StatusOr<pb::StatusResponse> MasterClient::BatchPutAbort(
    const pb::BatchPutAbortRequest& request) {
  return Call<pb::StatusResponse>(
      [&](brpc::Controller* c, pb::StatusResponse* r) {
        stub_->BatchPutAbort(c, &request, r, nullptr);
      });
}

absl::StatusOr<pb::BatchLookupResponse> MasterClient::BatchLookup(
    const pb::BatchLookupRequest& request) {
  return Call<pb::BatchLookupResponse>(
      [&](brpc::Controller* c, pb::BatchLookupResponse* r) {
        stub_->BatchLookup(c, &request, r, nullptr);
      });
}

absl::StatusOr<pb::BatchRemoveResponse> MasterClient::BatchRemove(
    const pb::BatchRemoveRequest& request) {
  return Call<pb::BatchRemoveResponse>(
      [&](brpc::Controller* c, pb::BatchRemoveResponse* r) {
        stub_->BatchRemove(c, &request, r, nullptr);
      });
}

absl::StatusOr<pb::BatchExistsResponse> MasterClient::BatchExists(
    const pb::BatchExistsRequest& request) {
  return Call<pb::BatchExistsResponse>(
      [&](brpc::Controller* c, pb::BatchExistsResponse* r) {
        stub_->BatchExists(c, &request, r, nullptr);
      });
}

absl::StatusOr<pb::GetStatsResponse> MasterClient::GetStats() {
  pb::GetStatsRequest request;
  return Call<pb::GetStatsResponse>(
      [&](brpc::Controller* c, pb::GetStatsResponse* r) {
        stub_->GetStats(c, &request, r, nullptr);
      });
}

absl::Status MasterClient::Drain(uint32_t timeout_ms) {
  pb::DrainRequest request;
  request.set_timeout_ms(timeout_ms);
  auto response = Call<pb::StatusResponse>(
      [&](brpc::Controller* c, pb::StatusResponse* r) {
        stub_->Drain(c, &request, r, nullptr);
      });
  if (!response.ok()) return response.status();
  if (response->status() != pb::STATUS_OK) {
    return MakeStatus(ErrorCode::kInternal, "drain rejected");
  }
  return absl::OkStatus();
}

}  // namespace omnikv::client
