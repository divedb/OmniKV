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

#ifndef OMNIKV_STORE_STORE_H_
#define OMNIKV_STORE_STORE_H_

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "omnikv/core/status.h"

namespace omnikv::transfer {
class TransferEngine;
}

namespace omnikv::client {
class MasterClient;
}

namespace omnikv::store {

/// \brief Client SDK: batch-first object store over the OmniKV control
///        and data planes.
/// \details
/// Put flow (docs/architecture.md §5): `BatchPutStart` (1 RPC) ->
/// parallel writes per slice/replica (1 transfer batch, eventfd-completed)
/// -> `BatchPutCommit` for objects whose writes succeeded and
/// `BatchPutAbort` for the rest. Get flow: `BatchLookup` (1 RPC, renewing
/// read leases) -> transfers with replica failover in candidate order.
/// Every result carries a typed domain status — nothing is swallowed
/// (F10, fixes the Mooncake silent-KV-loss defect).
///
/// Buffer pinning (memory-management.md §3): value buffers are pinned for
/// the duration of each call; the underlying transfer engine is
/// eventfd-asynchronous (F3) and never busy-polls.
///
/// Thread-safety: one Store may be used from multiple threads
/// concurrently (bRPC channel + connection pools are shared safely).
/// \see docs/requirements.md F1-F3, F10; docs/correctness.md G1-G4.
class Store {
 public:
  /// \brief Store configuration.
  struct Options {
    /// \brief Master bRPC address "host:port".
    std::string master_addr = "127.0.0.1:51051";
    /// \brief Master RPC timeout.
    int master_timeout_ms = 2000;
    /// \brief Data-plane transfer deadline.
    uint32_t transfer_deadline_ms = 5000;
    /// \brief Transfer reactor count.
    int reactor_count = 4;
    /// \brief Connections per endpoint.
    int connections_per_endpoint = 4;
    /// \brief Replica failover rounds on Get (candidate order).
    int replica_failover_rounds = 3;
    /// \brief Objects per Put/Get batch (<= master's 512 limit).
    size_t max_batch_objects = 512;
  };

  /// \brief A put request: key + immutable value bytes.
  /// \warning Both views are pinned by the CALLER for the duration of
  ///          the call (memory-management.md §3): temporary strings must
  ///          be kept alive in owning storage.
  struct PutEntry {
    absl::string_view key;
    absl::string_view value;
  };

  /// \brief Per-object put outcome.
  struct PutResult {
    ErrorCode status = ErrorCode::kOk;
  };

  /// \brief A get request.
  struct GetEntry {
    absl::string_view key;
  };

  /// \brief Per-object get outcome (value is moved out on success).
  struct GetResult {
    ErrorCode status = ErrorCode::kNotFound;
    std::string value;
  };

  /// \brief Opens a store connected to a master.
  /// \param[in] options configuration
  /// \return the connected store, or an error status (master unreachable).
  static absl::StatusOr<std::unique_ptr<Store>> Open(const Options& options);

  ~Store();

  Store(const Store&) = delete;
  Store& operator=(const Store&) = delete;

  /// \brief Stores a batch of objects (two-phase, batch-first).
  /// \param[in] entries keys and values (values pinned for the call)
  /// \return per-object typed results, aligned with `entries`
  /// \retval kInvalidArgument batch exceeds max_batch_objects
  /// \note Values ≤ 256 MiB are split into 4 MiB slices automatically.
  /// \note Re-put of an existing key returns kAlreadyExists per object.
  std::vector<PutResult> PutBatch(absl::Span<const PutEntry> entries);

  /// \brief Retrieves a batch of objects with replica failover.
  /// \param[in] entries keys to fetch
  /// \return per-object typed results; successful values are complete.
  /// \note A lease is renewed for every hit (G5/G6).
  std::vector<GetResult> GetBatch(absl::Span<const GetEntry> entries);

  /// \brief Removes objects unless lease-protected.
  /// \param[in] keys keys to remove
  /// \return per-key typed results (kLeased when protected, G5).
  std::vector<ErrorCode> RemoveBatch(absl::Span<const absl::string_view> keys);

  /// \brief Existence check (renews leases on hits).
  /// \return per-key kOk or kNotFound.
  std::vector<ErrorCode> ExistsBatch(absl::Span<const absl::string_view> keys);

 private:
  explicit Store(const Options& options);

  Options options_;
  std::unique_ptr<client::MasterClient> master_;
  std::unique_ptr<transfer::TransferEngine> engine_;
};

}  // namespace omnikv::store

#endif  // OMNIKV_STORE_STORE_H_
