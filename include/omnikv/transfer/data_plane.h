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

#ifndef OMNIKV_TRANSFER_DATA_PLANE_H_
#define OMNIKV_TRANSFER_DATA_PLANE_H_

#include <memory>
#include <string>

#include "absl/status/status.h"
#include "omnikv/transfer/segment_table.h"

namespace omnikv::transfer {

/// \brief The worker-side data-plane endpoint: serves capability-checked
///        READ/WRITE frames over pooled connections.
/// \details
/// Architecture (docs/architecture.md §4.2): N reactor threads, each with
/// its own SO_REUSEPORT listener (kernel-distributed accepts; no accept
/// thread, no cross-reactor state). Every accepted connection performs
/// the token-authenticated handshake (protocol.md §4.1), then request
/// frames are validated against the worker's `SegmentTable`
/// (protocol.md §4.4: no byte is touched unless the handle resolves) and
/// executed:
/// - WRITE_REQ: payload is copied into the segment at the validated
///   offset; WRITE_ACK is emitted on the LAST chunk of the stream.
/// - READ_REQ: READ_DATA chunks are streamed directly from segment
///   memory (zero-copy references; the table pins the memory),
///   terminated by READ_EOF.
///
/// Writes are idempotent per handle (immutable objects; replayed chunks
/// write identical bytes), which makes connection teardown at any point
/// safe (correctness G3/G9, failure-model F8).
///
/// Thread-safety: Start/Stop from one owning thread; SetAuthToken is
/// safe concurrent with serving. Frame handlers run on reactor threads
/// and touch only the SegmentTable (internally locked) and the send
/// queue via the connection's deadlock-free return-channel design.
class DataPlaneServer {
 public:
  /// \brief Configuration for the data-plane endpoint.
  struct Options {
    /// \brief Bind address.
    std::string listen_host = "0.0.0.0";
    /// \brief Listen port; 0 selects an ephemeral port (see port()).
    int port = 0;
    /// \brief Reactor (and listener, via SO_REUSEPORT) count.
    int reactor_count = 4;
    /// \brief Auth token accepted at the handshake (the worker's token
    /// issued by master registration).
    std::string auth_token;
  };

  /// \brief Constructs the endpoint over a segment table.
  /// \param[in] table segment registry used for validation (not owned;
  ///            must outlive the server)
  /// \param[in] options configuration
  DataPlaneServer(SegmentTable* table, Options options);

  ~DataPlaneServer();

  DataPlaneServer(const DataPlaneServer&) = delete;
  DataPlaneServer& operator=(const DataPlaneServer&) = delete;

  /// \brief Starts listeners and reactor threads.
  /// \retval absl::OkStatus serving on port()
  /// \retval kInternal port binding failed
  absl::Status Start();

  /// \brief Stops reactors and disposes connections (idempotent).
  void Stop();

  /// \brief Returns the actual listening port (valid after Start).
  int port() const;

  /// \brief Rotates the accepted auth token (worker re-registration).
  /// \note New handshakes validate against the new token immediately;
  ///       existing connections are unaffected until they close.
  void SetAuthToken(const std::string& token);

  /// \brief Number of live connections (diagnostics/metrics).
  size_t ConnectionCount();

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace omnikv::transfer

#endif  // OMNIKV_TRANSFER_DATA_PLANE_H_
