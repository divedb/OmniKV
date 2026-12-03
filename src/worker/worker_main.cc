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

/// \file worker_main.cc
/// \brief The OmniKV worker: owns a memory segment, serves the data
/// plane, and registers with the master.
/// \details
/// Lifecycle (docs/architecture.md §6): allocate the segment (4 MiB
/// aligned) -> start the data-plane endpoint (ephemeral or fixed port)
/// -> `RegisterWorker` (receives worker id, incarnation, auth token;
/// the segment table is filled from the master-assigned ids) ->
/// heartbeat loop at TTL/3 (re-registers on WORKER_EXPIRED, e.g. after
/// a master restart) -> serve until SIGINT/SIGTERM (graceful
/// `UnregisterWorker`).
/// \see docs/failure-model.md F1 (crash = lease expiry + fencing).

#include <gflags/gflags.h>

#include <csignal>
#include <cstdlib>
#include <memory>
#include <string>
#include <thread>

#include "absl/log/absl_check.h"
#include "absl/log/absl_log.h"
#include "absl/strings/str_cat.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "omnikv/client/master_client.h"
#include "omnikv/master/v1/master.pb.h"
#include "omnikv/transfer/data_plane.h"
#include "omnikv/transfer/segment_table.h"

DEFINE_string(master, "127.0.0.1:51051", "Master bRPC address");
DEFINE_string(worker_name, "", "Stable worker identity (default: host:port)");
DEFINE_string(data_host, "127.0.0.1", "Advertised data-plane address");
DEFINE_int32(data_port, 0, "Data-plane port (0: ephemeral; printed at start)");
DEFINE_int32(segment_size_mib, 1024, "Segment size in MiB (multiple of 4)");
DEFINE_int32(reactor_count, 4, "Data-plane reactor threads");
DEFINE_int32(master_timeout_ms, 2000, "Master RPC timeout");

namespace {

std::atomic<bool> g_stop{false};

void HandleSignal(int) { g_stop.store(true); }

/// \brief Allocates a 4 MiB-aligned segment.
/// \param[in] size_mib segment size in MiB
/// \return the segment buffer (never null; exits on failure).
/// \brief 4 MiB-aligned segment memory (freed with std::free).
struct SegmentMemory {
  explicit SegmentMemory(int size_mib) {
    size_ = static_cast<size_t>(size_mib) << 20;
    ABSL_CHECK_EQ(size_ % (4ULL << 20), 0)
        << "segment size must be a multiple of 4 MiB";
    memory_ = std::aligned_alloc(4ULL << 20, size_);
    ABSL_CHECK(memory_ != nullptr) << "segment allocation failed";
  }
  ~SegmentMemory() { std::free(memory_); }
  void* get() const { return memory_; }
  size_t size() const { return size_; }

 private:
  void* memory_ = nullptr;
  size_t size_ = 0;
};

}  // namespace

int main(int argc, char* argv[]) {
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  std::signal(SIGINT, HandleSignal);
  std::signal(SIGTERM, HandleSignal);

  SegmentMemory segment(FLAGS_segment_size_mib);
  omnikv::transfer::SegmentTable table;

  // Start the data plane before registering so the advertised endpoint
  // is serving when the master hands its address to clients.
  omnikv::transfer::DataPlaneServer::Options plane_options;
  plane_options.listen_host = "0.0.0.0";
  plane_options.port = FLAGS_data_port;
  plane_options.reactor_count = FLAGS_reactor_count;
  omnikv::transfer::DataPlaneServer server(&table, plane_options);
  absl::Status started = server.Start();
  if (!started.ok()) {
    ABSL_LOG(ERROR) << "data-plane start failed: " << started;
    return 1;
  }
  const std::string advertised =
      absl::StrCat(FLAGS_data_host, ":", server.port());

  omnikv::client::MasterClient master(FLAGS_master, FLAGS_master_timeout_ms);
  absl::Status connected = master.Connect();
  if (!connected.ok()) {
    ABSL_LOG(ERROR) << "master unreachable: " << connected;
    return 1;
  }

  // Registration loop: initial registration + recovery after a master
  // restart (WORKER_EXPIRED re-registration, failure-model F4/F5).
  uint32_t worker_id = 0;
  uint64_t incarnation = 0;
  std::string worker_name =
      FLAGS_worker_name.empty() ? advertised : FLAGS_worker_name;
  while (!g_stop.load()) {
    omnikv::master::v1::RegisterWorkerRequest request;
    request.set_worker_name(worker_name);
    request.set_hostname(advertised);
    request.set_protocol_version(1);
    omnikv::master::v1::SegmentSpec* spec = request.add_segments();
    spec->set_base(reinterpret_cast<uint64_t>(segment.get()));
    spec->set_size(segment.size());
    spec->set_name("segment-0");
    auto response = master.RegisterWorker(request);
    if (!response.ok() || response->status() != ::omnikv::master::v1::STATUS_OK) {
      ABSL_LOG(ERROR) << "registration failed; retrying in 1s";
      absl::SleepFor(absl::Seconds(1));
      continue;
    }
    worker_id = response->worker_id();
    incarnation = response->incarnation();
    server.SetAuthToken(response->auth_token());
    table.Register(response->segment_ids(0), incarnation, segment.get(),
                   segment.size());
    ABSL_LOG(INFO) << "worker " << worker_name << " id=" << worker_id
                   << " incarnation=" << incarnation
                   << " data-plane=" << advertised
                   << " segment=" << FLAGS_segment_size_mib << "MiB";

    // Heartbeat loop at TTL/3 (worker lease renewal).
    while (!g_stop.load()) {
      absl::SleepFor(absl::Milliseconds(response->lease_ttl_ms() / 3));
      if (g_stop.load()) break;
      omnikv::master::v1::HeartbeatRequest heartbeat;
      heartbeat.set_worker_id(worker_id);
      heartbeat.set_incarnation(incarnation);
      auto beat = master.Heartbeat(heartbeat);
      if (beat.ok() && beat->status() == ::omnikv::master::v1::STATUS_OK) continue;
      ABSL_LOG(WARNING) << "heartbeat failed (" << beat.status()
                        << "); re-registering";
      table.Unregister(response->segment_ids(0));
      break;  // outer loop re-registers (new incarnation, new token)
    }
  }

  // Graceful shutdown: unmount the segment; the master reclaims its
  // objects (F19; the data plane stops with the process).
  omnikv::master::v1::UnregisterWorkerRequest unregister;
  unregister.set_worker_id(worker_id);
  unregister.set_incarnation(incarnation);
  auto shutdown = master.UnregisterWorker(unregister);
  (void)shutdown;
  server.Stop();
  return 0;
}
