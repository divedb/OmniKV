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

#include "omnikv/rpc/master_rpc.h"

#include "brpc/closure_guard.h"  // ClosureGuard

namespace omnikv::rpc {

MasterRpcService::MasterRpcService(const ::omnikv::meta::MasterOptions& options)
    : core_(options) {}

::omnikv::master::v1::GetStatsResponse MasterRpcService::GetStatsSnapshot() {
  ::omnikv::master::v1::GetStatsResponse response;
  core_.GetStats(::omnikv::master::v1::GetStatsRequest(), &response);
  return response;
}

void MasterRpcService::RegisterWorker(
    google::protobuf::RpcController*,
    const ::omnikv::master::v1::RegisterWorkerRequest* request,
    ::omnikv::master::v1::RegisterWorkerResponse* response,
    google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  core_.RegisterWorker(*request, response);
}

void MasterRpcService::Heartbeat(
    google::protobuf::RpcController*,
    const ::omnikv::master::v1::HeartbeatRequest* request,
    ::omnikv::master::v1::HeartbeatResponse* response,
    google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  core_.Heartbeat(*request, response);
}

void MasterRpcService::UnregisterWorker(
    google::protobuf::RpcController*,
    const ::omnikv::master::v1::UnregisterWorkerRequest* request,
    ::omnikv::master::v1::StatusResponse* response,
    google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  core_.UnregisterWorker(*request, response);
}

void MasterRpcService::BatchPutStart(
    google::protobuf::RpcController*,
    const ::omnikv::master::v1::BatchPutStartRequest* request,
    ::omnikv::master::v1::BatchPutStartResponse* response,
    google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  core_.BatchPutStart(*request, response);
}

void MasterRpcService::BatchPutCommit(
    google::protobuf::RpcController*,
    const ::omnikv::master::v1::BatchPutCommitRequest* request,
    ::omnikv::master::v1::BatchPutCommitResponse* response,
    google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  core_.BatchPutCommit(*request, response);
}

void MasterRpcService::BatchPutAbort(
    google::protobuf::RpcController*,
    const ::omnikv::master::v1::BatchPutAbortRequest* request,
    ::omnikv::master::v1::StatusResponse* response,
    google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  core_.BatchPutAbort(*request, response);
}

void MasterRpcService::BatchLookup(
    google::protobuf::RpcController*,
    const ::omnikv::master::v1::BatchLookupRequest* request,
    ::omnikv::master::v1::BatchLookupResponse* response,
    google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  core_.BatchLookup(*request, response);
}

void MasterRpcService::BatchRemove(
    google::protobuf::RpcController*,
    const ::omnikv::master::v1::BatchRemoveRequest* request,
    ::omnikv::master::v1::BatchRemoveResponse* response,
    google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  core_.BatchRemove(*request, response);
}

void MasterRpcService::BatchExists(
    google::protobuf::RpcController*,
    const ::omnikv::master::v1::BatchExistsRequest* request,
    ::omnikv::master::v1::BatchExistsResponse* response,
    google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  core_.BatchExists(*request, response);
}

void MasterRpcService::GetStats(
    google::protobuf::RpcController*,
    const ::omnikv::master::v1::GetStatsRequest* request,
    ::omnikv::master::v1::GetStatsResponse* response,
    google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  core_.GetStats(*request, response);
}

void MasterRpcService::Drain(
    google::protobuf::RpcController*,
    const ::omnikv::master::v1::DrainRequest* request,
    ::omnikv::master::v1::StatusResponse* response,
    google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  core_.Drain(*request, response);
}

}  // namespace omnikv::rpc
