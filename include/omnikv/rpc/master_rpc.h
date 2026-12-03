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

#ifndef OMNIKV_RPC_MASTER_RPC_H_
#define OMNIKV_RPC_MASTER_RPC_H_

#include "omnikv/master/v1/master.pb.h"
#include "omnikv/meta/master_service.h"

namespace omnikv::rpc {

/// \brief bRPC-facing adapter over `omnikv::meta::MasterService`.
/// \details
/// Each handler is a thin forwarder; `brpc::ClosureGuard` guarantees
/// `done->Run()` on every path (bRPC's completion contract). Handlers run
/// as bthreads on the server's worker pthreads; the core performs no
/// blocking I/O and no unbounded waits (docs/concurrency.md §5), so
/// bthreads are never stalled.
///
/// \note Thread-safety: `MasterService` methods are safe for concurrent
/// bthread invocation; this class adds no shared mutable state.
/// \see docs/protocol.md §3 for the service contract.
class MasterRpcService final : public ::omnikv::master::v1::MasterService {
 public:
  /// \brief Constructs the adapter with master configuration.
  /// \param[in] options master service options (ownership: copied).
  explicit MasterRpcService(const ::omnikv::meta::MasterOptions& options);

  /// \brief Snapshot of master statistics (Prometheus metrics endpoint).
  /// \note Thread-safe; safe to poll concurrently with RPC traffic.
  ::omnikv::master::v1::GetStatsResponse GetStatsSnapshot();

  void RegisterWorker(google::protobuf::RpcController* controller,
                      const ::omnikv::master::v1::RegisterWorkerRequest* request,
                      ::omnikv::master::v1::RegisterWorkerResponse* response,
                      google::protobuf::Closure* done) override;

  void Heartbeat(google::protobuf::RpcController* controller,
                 const ::omnikv::master::v1::HeartbeatRequest* request,
                 ::omnikv::master::v1::HeartbeatResponse* response,
                 google::protobuf::Closure* done) override;

  void UnregisterWorker(google::protobuf::RpcController* controller,
                        const ::omnikv::master::v1::UnregisterWorkerRequest* request,
                        ::omnikv::master::v1::StatusResponse* response,
                        google::protobuf::Closure* done) override;

  void BatchPutStart(google::protobuf::RpcController* controller,
                     const ::omnikv::master::v1::BatchPutStartRequest* request,
                     ::omnikv::master::v1::BatchPutStartResponse* response,
                     google::protobuf::Closure* done) override;

  void BatchPutCommit(google::protobuf::RpcController* controller,
                      const ::omnikv::master::v1::BatchPutCommitRequest* request,
                      ::omnikv::master::v1::BatchPutCommitResponse* response,
                      google::protobuf::Closure* done) override;

  void BatchPutAbort(google::protobuf::RpcController* controller,
                     const ::omnikv::master::v1::BatchPutAbortRequest* request,
                     ::omnikv::master::v1::StatusResponse* response,
                     google::protobuf::Closure* done) override;

  void BatchLookup(google::protobuf::RpcController* controller,
                   const ::omnikv::master::v1::BatchLookupRequest* request,
                   ::omnikv::master::v1::BatchLookupResponse* response,
                   google::protobuf::Closure* done) override;

  void BatchRemove(google::protobuf::RpcController* controller,
                   const ::omnikv::master::v1::BatchRemoveRequest* request,
                   ::omnikv::master::v1::BatchRemoveResponse* response,
                   google::protobuf::Closure* done) override;

  void BatchExists(google::protobuf::RpcController* controller,
                   const ::omnikv::master::v1::BatchExistsRequest* request,
                   ::omnikv::master::v1::BatchExistsResponse* response,
                   google::protobuf::Closure* done) override;

  void GetStats(google::protobuf::RpcController* controller,
                const ::omnikv::master::v1::GetStatsRequest* request,
                ::omnikv::master::v1::GetStatsResponse* response,
                google::protobuf::Closure* done) override;

  void Drain(google::protobuf::RpcController* controller,
             const ::omnikv::master::v1::DrainRequest* request,
             ::omnikv::master::v1::StatusResponse* response,
             google::protobuf::Closure* done) override;

 private:
  /// \brief Core service; fully qualified because the generated base's
  /// injected-class-name shadows it inside this class.
  ::omnikv::meta::MasterService core_;
};

}  // namespace omnikv::rpc

#endif  // OMNIKV_RPC_MASTER_RPC_H_
