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

/// \file master_main.cc
/// \brief The OmniKV master server executable: a bRPC server exposing
/// `omnikv.master.v1.MasterService` (see docs/protocol.md §3).
/// \details
/// Runtime surface (docs/architecture.md §6): gflags for `--port`
/// (default 51051) and lease/maintenance knobs; bRPC's builtin HTTP
/// endpoints (`/status`, `/vars`, `/connections`) serve operational
/// introspection on the same port. A dedicated Prometheus `/metrics`
/// endpoint is a near-term requirement (F13).

#include <gflags/gflags.h>

#include <string>

#include "absl/strings/str_cat.h"
#include "brpc/server.h"
#include "omnikv/master/v1/master.pb.h"
#include "omnikv/meta/master_service.h"
#include "omnikv/rpc/master_rpc.h"
#include "omnikv/rpc/metrics_http.h"

DEFINE_int32(port, 51051, "OmniKV master bRPC listen port");
DEFINE_int32(maintenance_interval_ms, 250,
             "Master maintenance loop period in milliseconds");
DEFINE_int32(worker_lease_ttl_ms, 30000,
             "Worker liveness TTL; workers must heartbeat within TTL/3");
DEFINE_int32(object_lease_ttl_ms, 60000,
             "Read-lease TTL granted on lookups");
DEFINE_int32(put_lease_ttl_ms, 30000,
             "Two-phase put budget before ALLOCATING reclaim");
DEFINE_int32(metrics_port, 51053, "Prometheus /metrics HTTP port");

int main(int argc, char* argv[]) {
  gflags::ParseCommandLineFlags(&argc, &argv, true);

  omnikv::meta::MasterOptions options;
  options.worker_lease_ttl_ms = FLAGS_worker_lease_ttl_ms;
  options.object_lease_ttl_ms = FLAGS_object_lease_ttl_ms;
  options.put_lease_ttl_ms = FLAGS_put_lease_ttl_ms;
  options.maintenance_interval_ms = FLAGS_maintenance_interval_ms;

  brpc::Server server;
  auto* service = new omnikv::rpc::MasterRpcService(options);
  if (server.AddService(service, brpc::SERVER_OWNS_SERVICE) != 0) {
    return 1;
  }

  brpc::ServerOptions server_options;
  if (server.Start(FLAGS_port, &server_options) != 0) {
    return 1;
  }

  // Prometheus exposition endpoint (F13); bRPC's builtin /vars remains
  // available on the bRPC port for operational introspection.
  omnikv::rpc::MetricsHttpServer metrics([&service]() {
    const auto stats = service->GetStatsSnapshot();
    std::string body;
    const auto gauge = [&body](const char* name, uint64_t value) {
      body += absl::StrCat("# TYPE omnikv_", name, " gauge\nomnikv_", name,
                           " ", value, "\n");
    };
    gauge("object_count", stats.object_count());
    gauge("worker_count", stats.worker_count());
    gauge("segment_count", stats.segment_count());
    gauge("capacity_bytes", stats.capacity_bytes());
    gauge("allocated_bytes", stats.allocated_bytes());
    body += absl::StrCat("# TYPE omnikv_evictions_total counter\n",
                         "omnikv_evictions_total ", stats.evictions_total(),
                         "\n");
    body += absl::StrCat("# TYPE omnikv_put_start_total counter\n",
                         "omnikv_put_start_total ", stats.put_start_total(),
                         "\n");
    body += absl::StrCat("# TYPE omnikv_put_commit_total counter\n",
                         "omnikv_put_commit_total ", stats.put_commit_total(),
                         "\n");
    body += absl::StrCat("# TYPE omnikv_lookup_total counter\n",
                         "omnikv_lookup_total ", stats.lookup_total(), "\n");
    return body;
  });
  if (!metrics.Start("0.0.0.0", FLAGS_metrics_port)) {
    return 1;
  }

  server.RunUntilAskedToQuit();
  metrics.Stop();
  return 0;
}
