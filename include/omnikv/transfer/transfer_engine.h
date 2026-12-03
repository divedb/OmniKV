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

#ifndef OMNIKV_TRANSFER_TRANSFER_ENGINE_H_
#define OMNIKV_TRANSFER_TRANSFER_ENGINE_H_

#include <cstddef>
#include <memory>
#include <string>

#include "absl/status/status.h"
#include "absl/types/span.h"
#include "omnikv/transfer/wire.h"

namespace omnikv::transfer {

/// \brief Client-side data-plane engine: executes batches of capability
///        transfers with eventfd-notified completion.
/// \details
/// Batches are groups of READ or WRITE requests addressed by capability
/// handles (docs/architecture.md §4.1). Requests are grouped by
/// endpoint, each endpoint keeps a pool of connections (round-robin,
/// multiplexed by stream id), and all I/O runs on reactor threads.
/// Completion is eventfd-based (F3): the engine's `ExecuteBatch` waits
/// on the batch's eventfd and the remaining-request counter — never a
/// busy poll (docs/concurrency.md §4).
///
/// Buffer lifetime (memory-management.md §3): caller buffers are pinned
/// for the duration of `ExecuteBatch`; the engine returns only after
/// every request reached a terminal state (success, typed failure, or
/// timeout), so reactors hold no references afterwards.
///
/// Timeout semantics (failure-model F6): when the batch deadline
/// elapses, all connections carrying unfinished requests are closed,
/// which deterministically terminates their streams with
/// wire::Status::kTimeout on the reactor threads before ExecuteBatch
/// returns.
///
/// Thread-safety: ExecuteBatch may be called concurrently from multiple
/// threads; connections are shared across batches. Partial-failure
/// semantics: each request carries its own status (typed, surfaced —
/// never swallowed).
class TransferEngine {
 public:
  /// \brief Engine configuration.
  struct Options {
    /// \brief Reactor threads for client I/O.
    int reactor_count = 4;
    /// \brief Connections maintained per endpoint.
    int connections_per_endpoint = 4;
    /// \brief Default batch deadline in ms.
    uint32_t default_deadline_ms = 5000;
  };

  /// \brief One transfer request.
  struct Request {
    /// \brief true: send `buffer` to the handle (WRITE);
    /// false: fill `buffer` from the handle (READ).
    bool is_write;
    /// \brief Capability resolved by the master (never a raw address).
    wire::Handle handle;
    /// \brief Caller-owned buffer, pinned for the call.
    void* buffer;
    /// \brief Bytes to transfer (must equal handle.length).
    size_t length;
    /// \brief Data-plane endpoint "host:port" (from the master).
    std::string endpoint;
    /// \brief Auth token for that endpoint (from the master).
    std::string auth_token;
  };

  /// \brief Per-request outcome.
  struct Result {
    wire::Status status = wire::Status::kFailed;
    /// \brief Bytes confirmed transferred (reads: bytes received).
    uint64_t bytes = 0;
  };

  /// \brief Constructs the engine with options and starts its reactors.
  explicit TransferEngine(const Options& options);

  /// \brief Constructs the engine with default options.
  TransferEngine();

  ~TransferEngine();

  TransferEngine(const TransferEngine&) = delete;
  TransferEngine& operator=(const TransferEngine&) = delete;

  /// \brief Executes a batch of transfers to completion.
  /// \param[in] requests transfers (may mix endpoints; buffers pinned)
  /// \param[out] results per-request outcomes (same length)
  /// \param[in] deadline_ms batch deadline (0: options default)
  /// \retval absl::OkStatus every request reached a terminal state
  /// \retval kInvalidArgument sizes mismatch or a request is malformed
  /// \note Results carry the interesting statuses; this return value
  ///       only reports engine-level misuse.
  absl::Status ExecuteBatch(absl::Span<const Request> requests,
                            absl::Span<Result> results,
                            uint32_t deadline_ms = 0);

  /// \brief Maps a wire status to the domain error code.
  static absl::Status ToDomainStatus(wire::Status status);

 private:
  struct BatchState;  // internal (defined in the .cc)
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace omnikv::transfer

#endif  // OMNIKV_TRANSFER_TRANSFER_ENGINE_H_
