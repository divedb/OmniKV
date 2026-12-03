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

#ifndef OMNIKV_RPC_METRICS_HTTP_H_
#define OMNIKV_RPC_METRICS_HTTP_H_

#include <atomic>
#include <functional>
#include <string>
#include <thread>

namespace omnikv::rpc {

/// \brief Minimal HTTP endpoint exposing Prometheus text metrics (F13).
/// \details
/// A dedicated accept thread answers `GET /metrics` with the output of a
/// caller-provided generator (typically backed by
/// `MasterRpcService::GetStatsSnapshot`). Intentionally tiny: the master
/// control plane already exposes bRPC's builtin `/vars`; this endpoint
/// adds the standard exposition format for scrapers.
///
/// Thread-safety: Start/Stop from one thread; the generator is invoked
/// on the server thread and must be thread-safe.
class MetricsHttpServer {
 public:
  /// \brief Constructs the server around a metrics generator.
  /// \param[in] generator returns the exposition-format body
  explicit MetricsHttpServer(std::function<std::string()> generator);

  ~MetricsHttpServer();

  MetricsHttpServer(const MetricsHttpServer&) = delete;
  MetricsHttpServer& operator=(const MetricsHttpServer&) = delete;

  /// \brief Starts listening.
  /// \param[in] host bind address (numeric)
  /// \param[in] port listen port
  /// \retval true serving
  bool Start(const std::string& host, int port);

  /// \brief Stops the server (idempotent).
  void Stop();

 private:
  /// \brief Accept loop body.
  void Serve();

  std::function<std::string()> generator_;
  int listen_fd_ = -1;
  std::thread thread_;
  std::atomic<bool> running_{false};
};

}  // namespace omnikv::rpc

#endif  // OMNIKV_RPC_METRICS_HTTP_H_
