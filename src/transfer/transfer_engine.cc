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

#include "omnikv/transfer/transfer_engine.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

#include "absl/log/absl_check.h"
#include "absl/strings/str_cat.h"
#include "omnikv/core/status.h"
#include "net.h"

namespace omnikv::transfer {

namespace {
/// \brief Write chunk size (mirrors the server's read chunk).
constexpr uint32_t kWriteChunkSize = wire::kDefaultMaxFrameSize;

/// \brief Monotonic milliseconds.
int64_t NowMs() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

/// \brief Splits "host:port" into its parts.
bool ParseEndpoint(const std::string& endpoint, std::string* host,
                   int* port) {
  const size_t colon = endpoint.rfind(':');
  if (colon == std::string::npos || colon == 0 ||
      colon + 1 == endpoint.size()) {
    return false;
  }
  *host = endpoint.substr(0, colon);
  *port = std::atoi(endpoint.c_str() + colon + 1);
  return *port > 0 && *port <= 65535;
}

}  // namespace

/// \brief Shared, heap-kept batch state: reactors hold shared ownership
/// so an early engine return can never dangle a callback (docs/
/// memory-management.md §5 slot-lifetime rules).
struct TransferEngine::BatchState {
  explicit BatchState(size_t request_count)
      : requests(request_count), remaining(request_count) {
    completion_fd = ::eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
    ABSL_CHECK_GE(completion_fd, 0);
  }

  ~BatchState() {
    if (completion_fd >= 0) ::close(completion_fd);
  }

  /// \brief Per-request progress. Reactor-thread-only fields are safe
  /// because each request has exactly one stream on one connection.
  struct RequestState {
    void* buffer = nullptr;       // pinned by the caller
    size_t length = 0;
    bool is_write = false;        // terminal reporting semantics
    uint64_t read_offset = 0;     // reactor thread only (reads)
    bool poisoned = false;        // reactor thread only (overrun guard)
    std::atomic<uint32_t> status{
        static_cast<uint32_t>(wire::Status::kFailed)};
    std::atomic<uint64_t> bytes{0};
  };

  std::vector<RequestState> requests;
  std::atomic<uint64_t> remaining{0};
  int completion_fd = -1;

  /// \brief Records a terminal state for one request (reactor thread).
  /// \note Atomics + eventfd only: safe under the connection lock.
  void FinishOne(size_t index, wire::Status status, uint64_t bytes) {
    requests[index].status.store(static_cast<uint32_t>(status),
                                 std::memory_order_release);
    requests[index].bytes.store(bytes, std::memory_order_release);
    if (remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
      // Last request: signal completion AFTER publishing results.
      const uint64_t one = 1;
      const ssize_t n = ::write(completion_fd, &one, sizeof(one));
      (void)n;
    }
  }
};

/// \brief One endpoint's connection pool.
struct EndpointPool {
  std::vector<Connection*> connections;
  size_t next = 0;
};

/// \brief Internal engine implementation.
class TransferEngine::Impl {
 public:
  explicit Impl(const Options& options) : options_(options) {
    const int reactor_count =
        options_.reactor_count > 0 ? options_.reactor_count : 1;
    for (int i = 0; i < reactor_count; ++i) {
      auto reactor = std::make_unique<Reactor>(i);
      absl::Status started = reactor->Start(/*listener=*/-1, nullptr);
      ABSL_CHECK(started.ok()) << "reactor start failed";
      reactors_.push_back(std::move(reactor));
    }
  }

  ~Impl() {
    // Reactor::Stop disposes every connection; dispose callbacks drop
    // them from the pools before the maps are cleared below.
    for (auto& reactor : reactors_) reactor->Stop();
    {
      std::lock_guard<std::mutex> guard(pools_mu_);
      pools_.clear();
    }
    all_connections_.clear();
  }

  absl::Status ExecuteBatch(absl::Span<const Request> requests,
                            absl::Span<Result> results,
                            uint32_t deadline_ms) {
    if (requests.size() != results.size() || requests.empty()) {
      return MakeStatus(ErrorCode::kInvalidArgument,
                        "request/result span mismatch or empty batch");
    }
    const uint32_t deadline =
        deadline_ms == 0 ? options_.default_deadline_ms : deadline_ms;
    const int64_t deadline_abs = NowMs() + deadline;

    auto batch = std::make_shared<BatchState>(requests.size());
    std::vector<Connection*> involved;  // for timeout-close (deduped)

    for (size_t i = 0; i < requests.size(); ++i) {
      const Request& request = requests[i];
      if (request.length != request.handle.length ||
          request.buffer == nullptr) {
        batch->FinishOne(i, wire::Status::kMalformed, 0);
        continue;
      }
      Connection* connection =
          AcquireConnection(request.endpoint, request.auth_token);
      if (connection == nullptr) {
        batch->FinishOne(i, wire::Status::kPeerUnreachable, 0);
        continue;
      }
      if (involved.empty() || involved.back() != connection) {
        involved.push_back(connection);
      }
      batch->requests[i].buffer = request.buffer;
      batch->requests[i].length = request.length;
      batch->requests[i].is_write = request.is_write;

      auto state = batch;  // shared ownership for the stream hooks
      const uint32_t stream_id = connection->OpenStream({
          .on_frame = [state, i](const wire::FrameHeader& /*header*/,
                                 absl::string_view payload) {
            // READ_DATA chunk: copy into the destination buffer.
            BatchState::RequestState& rs = state->requests[i];
            const uint64_t offset = rs.read_offset;
            if (!rs.poisoned && offset + payload.size() <= rs.length) {
              std::memcpy(static_cast<char*>(rs.buffer) + offset,
                          payload.data(), payload.size());
              rs.read_offset = offset + payload.size();
              rs.bytes.fetch_add(payload.size(), std::memory_order_relaxed);
            } else {
              // Overrun: poison the request; the terminal hook reports
              // kMalformed exactly once (no double terminalization).
              rs.poisoned = true;
            }
          },
          .on_terminal = [state, i](wire::Status status) {
            BatchState::RequestState& rs = state->requests[i];
            if (rs.poisoned) status = wire::Status::kMalformed;
            // Writes confirm the full handle length on success (the
            // server ACKs the whole stream); reads count received bytes.
            const uint64_t bytes =
                rs.is_write && status == wire::Status::kCompleted
                    ? rs.length
                    : rs.bytes.load();
            state->FinishOne(i, status, bytes);
          },
      });

      if (request.is_write) {
        SubmitWrite(connection, stream_id, deadline, request);
      } else {
        SubmitRead(connection, stream_id, deadline, request);
      }
    }

    // Wait for all terminals (eventfd-notified; no busy polling).
    while (batch->remaining.load(std::memory_order_acquire) > 0) {
      const int64_t now = NowMs();
      if (now >= deadline_abs) break;
      struct pollfd pfd{batch->completion_fd, POLLIN, 0};
      const int ready =
          ::poll(&pfd, 1, static_cast<int>(deadline_abs - now));
      if (ready < 0 && errno != EINTR) break;
      uint64_t count = 0;  // drain the wake counter; `remaining` decides
      while (::read(batch->completion_fd, &count, sizeof(count)) ==
             sizeof(count)) {
      }
    }

    if (batch->remaining.load(std::memory_order_acquire) > 0) {
      // Deadline elapsed: close the involved connections. Closes
      // deterministically terminate their streams on the reactor
      // threads, so no callback outlives this call (buffer pinning).
      for (Connection* connection : involved) {
        connection->Close(wire::Status::kTimeout);
      }
      while (batch->remaining.load(std::memory_order_acquire) > 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
    }

    for (size_t i = 0; i < requests.size(); ++i) {
      results[i].status = static_cast<wire::Status>(
          batch->requests[i].status.load(std::memory_order_acquire));
      results[i].bytes =
          batch->requests[i].bytes.load(std::memory_order_acquire);
    }
    return absl::OkStatus();
  }

 private:
  /// \brief Returns a pooled connection for an endpoint.
  /// \param[in] endpoint "host:port" of the worker data plane
  /// \param[in] auth_token token presented at the handshake
  Connection* AcquireConnection(const std::string& endpoint,
                                const std::string& auth_token) {
    std::string host;
    int port = 0;
    if (!ParseEndpoint(endpoint, &host, &port)) return nullptr;
    std::lock_guard<std::mutex> guard(pools_mu_);
    auto& pool = pools_[endpoint];
    if (pool == nullptr) pool = std::make_unique<EndpointPool>();
    // Connections are per-endpoint, so the token is stable per pool.
    if (pool->connections.size() <
        static_cast<size_t>(options_.connections_per_endpoint)) {
      Connection* connection = Connect(host, port, auth_token);
      if (connection != nullptr) pool->connections.push_back(connection);
      return connection;
    }
    // Round-robin over the established pool.
    Connection* pooled = pool->connections[pool->next];
    pool->next = (pool->next + 1) % pool->connections.size();
    if (pooled->IsClosed()) {
      // The dispose callback removes it shortly; connect a fresh one.
      Connection* fresh = Connect(host, port, auth_token);
      if (fresh != nullptr) pool->connections.push_back(fresh);
      return fresh;
    }
    return pooled;
  }

  /// \brief Opens a non-blocking client connection and registers it.
  Connection* Connect(const std::string& host, int port,
                      const std::string& auth_token) {
    const int fd =
        ::socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (fd < 0) return nullptr;
    struct sockaddr_in address;
    std::memset(&address, 0, sizeof(address));
    address.sin_family = AF_INET;
    address.sin_port = htons(static_cast<uint16_t>(port));
    if (::inet_pton(AF_INET, host.c_str(), &address.sin_addr) != 1) {
      ::close(fd);
      return nullptr;  // v1: numeric hosts only (documented)
    }
    const int rc = ::connect(fd, reinterpret_cast<struct sockaddr*>(&address),
                             sizeof(address));
    if (rc != 0 && errno != EINPROGRESS) {
      ::close(fd);
      return nullptr;
    }
    auto connection = std::make_unique<Connection>(
        fd, Connection::Role::kClient, auth_token,
        /*validator=*/nullptr, /*request_handler=*/nullptr);
    Connection* raw = connection.get();
    all_connections_.emplace(fd, std::move(connection));
    raw->SetDisposeCallback([this](Connection* closed) {
      all_connections_.erase(closed->fd());
      std::lock_guard<std::mutex> guard(pools_mu_);
      for (auto& [endpoint, pool] : pools_) {
        auto& conns = pool->connections;
        for (auto it = conns.begin(); it != conns.end(); ++it) {
          if (*it == closed) {
            conns.erase(it);
            return;
          }
        }
      }
    });
    raw->Register(reactors_[next_reactor_++ % reactors_.size()].get());
    return raw;
  }

  /// \brief Enqueues WRITE chunks for one request (zero-copy payload).
  void SubmitWrite(Connection* connection, uint32_t stream_id,
                   uint32_t deadline_ms, const Request& request) {
    // Chunks are self-contained frames: each carries an offset-scoped
    // handle (protocol.md §4.2), so the server validates and writes each
    // chunk independently — idempotent replays write identical bytes.
    const char* data = static_cast<const char*>(request.buffer);
    uint64_t offset = 0;
    uint64_t remaining = request.length;
    while (remaining > 0) {
      const uint32_t chunk =
          remaining > kWriteChunkSize ? kWriteChunkSize
                                     : static_cast<uint32_t>(remaining);
      const bool last = (chunk == remaining);
      wire::Handle chunk_handle = request.handle;
      chunk_handle.offset = request.handle.offset + offset;
      chunk_handle.length = chunk;
      // Header carries frame header + handle; the chunk rides as a
      // zero-copy send segment referencing the pinned caller buffer.
      connection->Enqueue(
          wire::EncodeWriteRequest(stream_id, deadline_ms, chunk_handle,
                                   absl::string_view(data, chunk), last),
          data, chunk);
      data += chunk;
      offset += chunk;
      remaining -= chunk;
    }
    if (request.length == 0) {  // empty value: single LAST frame
      connection->Enqueue(
          wire::EncodeWriteRequest(stream_id, deadline_ms, request.handle,
                                   absl::string_view(), true),
          nullptr, 0);
    }
  }

  /// \brief Enqueues the READ request.
  void SubmitRead(Connection* connection, uint32_t stream_id,
                  uint32_t deadline_ms, const Request& request) {
    connection->Enqueue(
        wire::EncodeReadRequest(stream_id, deadline_ms, request.handle),
        nullptr, 0);
  }

  const Options options_;
  std::vector<std::unique_ptr<Reactor>> reactors_;
  size_t next_reactor_ = 0;

  std::mutex pools_mu_;
  std::unordered_map<std::string, std::unique_ptr<EndpointPool>> pools_;
  std::unordered_map<int, std::unique_ptr<Connection>> all_connections_;
};

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

TransferEngine::TransferEngine(const Options& options)
    : impl_(std::make_unique<Impl>(options)) {}

TransferEngine::TransferEngine() : TransferEngine(Options{}) {}

TransferEngine::~TransferEngine() = default;

absl::Status TransferEngine::ExecuteBatch(
    absl::Span<const Request> requests, absl::Span<Result> results,
    uint32_t deadline_ms) {
  return impl_->ExecuteBatch(requests, results, deadline_ms);
}

absl::Status TransferEngine::ToDomainStatus(wire::Status status) {
  switch (status) {
    case wire::Status::kCompleted:
      return absl::OkStatus();
    case wire::Status::kTimeout:
      return MakeStatus(ErrorCode::kTransferTimeout, "transfer timed out");
    case wire::Status::kCanceled:
      return MakeStatus(ErrorCode::kTransferCanceled, "transfer canceled");
    case wire::Status::kFenced:
      return MakeStatus(ErrorCode::kFenced, "segment fenced");
    case wire::Status::kOutOfRange:
      return MakeStatus(ErrorCode::kOutOfRange, "handle out of range");
    case wire::Status::kAuthFailed:
      return MakeStatus(ErrorCode::kAuthFailed, "data-plane auth failed");
    case wire::Status::kOverloaded:
      return MakeStatus(ErrorCode::kOverloaded, "data-plane overloaded");
    case wire::Status::kMalformed:
      return MakeStatus(ErrorCode::kMalformed, "malformed frame");
    case wire::Status::kFailed:
    case wire::Status::kPeerUnreachable:
      return MakeStatus(ErrorCode::kPeerUnreachable, "peer unreachable");
  }
  return MakeStatus(ErrorCode::kInternal, "unknown wire status");
}

}  // namespace omnikv::transfer
