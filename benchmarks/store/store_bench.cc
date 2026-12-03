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

/// \file store_bench.cc
/// \brief Phase-1 benchmark: validates requirements N1 (small-object
/// batch latency) and N2 (large-object throughput) against the measured
/// environment ceilings (docs/research/environment.md).
/// \details
/// Topology: one master (bRPC) + one worker (data plane + segment), all
/// in-process, mirroring the integration test harness. Reported:
/// - 64 x 4 KiB batch put/get round trips (p50/p99, per-batch and
///   per-object), the N1 shape;
/// - 24 MiB single-object put/get throughput (N2 shape);
/// - 1-object 4 KiB put/get for single-object comparison.
/// Run: build/src/benchmarks/omnikv_store_bench [--rounds N]

#include <gflags/gflags.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "absl/strings/str_cat.h"
#include "brpc/server.h"
#include "omnikv/client/master_client.h"
#include "omnikv/master/v1/master.pb.h"
#include "omnikv/meta/master_service.h"
#include "omnikv/rpc/master_rpc.h"
#include "omnikv/store/store.h"
#include "omnikv/transfer/data_plane.h"
#include "omnikv/transfer/segment_table.h"

DEFINE_int32(rounds, 200, "Batch rounds per scenario");
DEFINE_int32(batch_objects, 64, "Objects per batch (N1 shape)");
DEFINE_int32(object_kib, 4, "Object size in KiB (N1 shape)");
DEFINE_int32(large_mib, 24, "Large-object size in MiB (N2 shape)");

namespace {

using omnikv::ErrorCode;
using omnikv::store::Store;
namespace pb = ::omnikv::master::v1;

/// \brief Percentile helper (values sorted).
double Percentile(std::vector<double>& values, double p) {
  std::sort(values.begin(), values.end());
  const size_t index = static_cast<size_t>(
      p / 100.0 * static_cast<double>(values.size() - 1));
  return values[index];
}

/// \brief Full in-process deployment (master + worker + segment).
class BenchCluster {
 public:
  explicit BenchCluster(int segment_mib) {
    omnikv::meta::MasterOptions options;
    options.worker_lease_ttl_ms = 60'000;
    options.maintenance_interval_ms = 60'000;
    rpc_service_ = new omnikv::rpc::MasterRpcService(options);
    if (server_.AddService(rpc_service_, brpc::SERVER_OWNS_SERVICE) != 0) {
      std::exit(1);
    }
    brpc::ServerOptions server_options;
    if (server_.Start(51960, &server_options) != 0) std::exit(1);

    segment_ = std::aligned_alloc(4ULL << 20,
                                  static_cast<size_t>(segment_mib) << 20);
    plane_.reset(new omnikv::transfer::DataPlaneServer(
        &table_, {.listen_host = "127.0.0.1",
                  .port = 0,
                  .reactor_count = 4,
                  .auth_token = ""}));
    if (!plane_->Start().ok()) std::exit(1);

    omnikv::client::MasterClient master("127.0.0.1:51960");
    if (!master.Connect().ok()) std::exit(1);
    pb::RegisterWorkerRequest request;
    request.set_worker_name("bench-worker");
    request.set_hostname(absl::StrCat("127.0.0.1:", plane_->port()));
    request.set_protocol_version(1);
    pb::SegmentSpec* spec = request.add_segments();
    spec->set_base(reinterpret_cast<uint64_t>(segment_));
    spec->set_size(static_cast<uint64_t>(segment_mib) << 20);
    spec->set_name("bench-seg");
    auto registration = master.RegisterWorker(request);
    if (!registration.ok()) std::exit(1);
    plane_->SetAuthToken(registration->auth_token());
    table_.Register(registration->segment_ids(0), registration->incarnation(),
                    segment_, static_cast<uint64_t>(segment_mib) << 20);
  }

  ~BenchCluster() {
    plane_->Stop();
    std::free(segment_);
    server_.Stop(1000);
    server_.Join();
  }

 private:
  brpc::Server server_;
  omnikv::rpc::MasterRpcService* rpc_service_ = nullptr;
  void* segment_ = nullptr;
  omnikv::transfer::SegmentTable table_;
  std::unique_ptr<omnikv::transfer::DataPlaneServer> plane_;
};

/// \brief Runs put+get rounds over batches and reports latencies.
void BenchBatchRoundTrips(Store* store, int objects, int kib, int rounds,
                          const char* label) {
  std::vector<std::string> keys(static_cast<size_t>(objects));
  std::vector<std::string> values(static_cast<size_t>(objects));
  std::vector<Store::PutEntry> puts;
  std::vector<Store::GetEntry> gets;
  for (int i = 0; i < objects; ++i) {
    keys[static_cast<size_t>(i)] =
        absl::StrCat(label, "-", kib, "k-", i, "-", clock());
    values[static_cast<size_t>(i)] =
        std::string(static_cast<size_t>(kib) << 10, static_cast<char>('a' + i % 26));
    puts.push_back({keys[static_cast<size_t>(i)], values[static_cast<size_t>(i)]});
    gets.push_back({keys[static_cast<size_t>(i)]});
  }

  std::vector<double> put_ms, get_ms;
  for (int round = 0; round < rounds; ++round) {
    // Fresh keys per round (immutable objects; no overwrite semantics).
    for (int i = 0; i < objects; ++i) {
      keys[static_cast<size_t>(i)] =
          absl::StrCat(label, "-r", round, "-k", i);
      puts[static_cast<size_t>(i)].key = keys[static_cast<size_t>(i)];
      gets[static_cast<size_t>(i)].key = keys[static_cast<size_t>(i)];
    }
    auto t0 = std::chrono::steady_clock::now();
    auto put_results = store->PutBatch(puts);
    auto t1 = std::chrono::steady_clock::now();
    auto get_results = store->GetBatch(gets);
    auto t2 = std::chrono::steady_clock::now();
    for (const auto& result : put_results) {
      if (result.status != ErrorCode::kOk) {
        std::fprintf(stderr, "put failed: %d\n", static_cast<int>(result.status));
        std::exit(1);
      }
    }
    for (const auto& result : get_results) {
      if (result.status != ErrorCode::kOk) {
        std::fprintf(stderr, "get failed: %d\n", static_cast<int>(result.status));
        std::exit(1);
      }
    }
    put_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    get_ms.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
  }

  const double batch_bytes =
      static_cast<double>(objects) * (static_cast<double>(kib) * 1024.0);
  const double put_p50 = Percentile(put_ms, 50);
  const double put_p99 = Percentile(put_ms, 99);
  const double get_p50 = Percentile(get_ms, 50);
  const double get_p99 = Percentile(get_ms, 99);
  std::printf(
      "%s batch put %dx%dKiB: p50 %.3f ms p99 %.3f ms | get: p50 %.3f ms "
      "p99 %.3f ms | per-object: put %.1f us get %.1f us | %.1f MB/s put, "
      "%.1f MB/s get\n",
      label, objects, kib, put_p50, put_p99, get_p50, get_p99,
      put_p50 * 1000.0 / objects, get_p50 * 1000.0 / objects,
      batch_bytes / 1024.0 / 1024.0 / (put_p50 / 1000.0),
      batch_bytes / 1024.0 / 1024.0 / (get_p50 / 1000.0));
}

/// \brief Large-object throughput (N2).
void BenchLargeObject(Store* store, int mib, int rounds) {
  std::string value(static_cast<size_t>(mib) << 20, 'L');
  double put_total = 0, get_total = 0;
  for (int round = 0; round < rounds; ++round) {
    const std::string key = absl::StrCat("large-", round);
    auto t0 = std::chrono::steady_clock::now();
    auto put = store->PutBatch({{key, value}});
    auto t1 = std::chrono::steady_clock::now();
    auto get = store->GetBatch({{key}});
    auto t2 = std::chrono::steady_clock::now();
    if (put[0].status != ErrorCode::kOk || get[0].status != ErrorCode::kOk ||
        get[0].value.size() != value.size()) {
      std::fprintf(stderr, "large-object round failed\n");
      std::exit(1);
    }
    put_total += std::chrono::duration<double, std::milli>(t1 - t0).count();
    get_total += std::chrono::duration<double, std::milli>(t2 - t1).count();
  }
  const double mib_d = static_cast<double>(mib);
  std::printf("large %d MiB object: put %.1f MB/s get %.1f MB/s\n", mib,
              mib_d / (put_total / 1000.0 / rounds),
              mib_d / (get_total / 1000.0 / rounds));
}

}  // namespace

int main(int argc, char* argv[]) {
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  std::printf("omnikv_store_bench (in-process master + worker; see "
              "docs/research/environment.md for host ceilings)\n");

  BenchCluster cluster(1024);  // 1 GiB segment

  omnikv::store::Store::Options options;
  options.master_addr = "127.0.0.1:51960";
  options.transfer_deadline_ms = 10'000;
  auto opened = omnikv::store::Store::Open(options);
  if (!opened.ok()) {
    std::fprintf(stderr, "store open failed: %s\n",
                 opened.status().message().data());
    return 1;
  }
  auto store = std::move(opened).value();

  BenchBatchRoundTrips(store.get(), FLAGS_batch_objects, FLAGS_object_kib,
                       FLAGS_rounds, "batch");
  BenchBatchRoundTrips(store.get(), 1, FLAGS_object_kib, FLAGS_rounds,
                       "single");
  BenchLargeObject(store.get(), FLAGS_large_mib, 5);
  return 0;
}
