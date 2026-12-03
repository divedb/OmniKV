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

#include "omnikv/transfer/data_plane.h"

#include <netinet/in.h>
#include <sys/socket.h>

#include <cstring>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

#include "absl/log/absl_check.h"
#include "absl/log/absl_log.h"
#include "absl/strings/str_cat.h"
#include "omnikv/core/status.h"
#include "net.h"

namespace omnikv::transfer {

namespace {
/// \brief Maximum bytes per READ_DATA chunk (mirrors wire default).
constexpr uint32_t kReadChunkSize = wire::kDefaultMaxFrameSize;
}  // namespace

/// \brief Internal implementation of the data-plane server.
class DataPlaneServer::Impl {
 public:
  Impl(SegmentTable* table, Options options)
      : table_(table), options_(std::move(options)) {
    SetAuthToken(options_.auth_token);
  }

  ~Impl() { Stop(); }

  absl::Status Start() {
    ABSL_CHECK(!running_.exchange(true)) << "Start called twice";
    const int reactor_count =
        options_.reactor_count > 0 ? options_.reactor_count : 1;
    int bound_port = options_.port;
    for (int i = 0; i < reactor_count; ++i) {
      // One listener per reactor: SO_REUSEPORT lets the kernel
      // distribute accepts without a shared accept thread. After the
      // first (possibly ephemeral) bind, later listeners reuse the port.
      int listener = CreateListener(bound_port);
      if (listener < 0) {
        Stop();
        return MakeStatus(ErrorCode::kInternal,
                          absl::StrCat("bind failed on ", options_.listen_host,
                                       ":", bound_port));
      }
      listeners_.push_back(listener);
      if (port_ == 0) {
        struct sockaddr_in address;
        socklen_t len = sizeof(address);
        ::getsockname(listener, reinterpret_cast<struct sockaddr*>(&address),
                      &len);
        port_ = ntohs(address.sin_port);
        bound_port = port_;
      }
      auto reactor = std::make_unique<Reactor>(i);
      Reactor* reactor_raw = reactor.get();
      // Push before Start: the accept handler runs on the reactor thread
      // and must find this reactor registered.
      reactors_.push_back(std::move(reactor));
      absl::Status started = reactor_raw->Start(
          listener,
          [this, reactor_raw](int fd) { OnAccept(reactor_raw, fd); });
      if (!started.ok()) {
        Stop();
        return started;
      }
    }
    return absl::OkStatus();
  }

  void Stop() {
    if (!running_.exchange(false)) return;
    // Reactor::Stop disposes every connection (terminals + dispose
    // callbacks fire on the reactor thread, then the final sweep runs
    // after the loop exits).
    for (auto& reactor : reactors_) reactor->Stop();
    for (int listener : listeners_) ::close(listener);
    listeners_.clear();
    reactors_.clear();
    {
      std::lock_guard<std::mutex> guard(conns_mu_);
      connections_.clear();
    }
  }

  int port() const { return port_; }

  void SetAuthToken(const std::string& token) {
    absl::WriterMutexLock guard(token_mu_);
    // Store the zero-padded wire form so the handshake comparison is
    // exact over the full fixed-size field (no truncation mismatch).
    auth_token_.assign(wire::kAuthTokenSize, '\0');
    const size_t n =
        token.size() < wire::kAuthTokenSize ? token.size() : wire::kAuthTokenSize;
    auth_token_.replace(0, n, token, 0, n);
  }

  size_t ConnectionCount() {
    std::lock_guard<std::mutex> guard(conns_mu_);
    return connections_.size();
  }

 private:
  /// \brief Binds a SO_REUSEPORT listener on the given port.
  int CreateListener(int port) {
    const int fd = ::socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC,
                            0);
    if (fd < 0) return -1;
    int reuse = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_REUSEPORT, &reuse, sizeof(reuse));
    struct sockaddr_in address;
    std::memset(&address, 0, sizeof(address));
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = ::htonl(INADDR_ANY);  // v1: bind all interfaces
    address.sin_port = htons(static_cast<uint16_t>(port));
    if (::bind(fd, reinterpret_cast<struct sockaddr*>(&address),
               sizeof(address)) != 0 ||
        ::listen(fd, 128) != 0) {
      ::close(fd);
      return -1;
    }
    return fd;
  }

  /// \brief Creates a server connection for an accepted socket.
  /// \note Runs on the accepting reactor's thread; the connection is
  /// pinned to that reactor (share-nothing, docs/concurrency.md §4).
  void OnAccept(Reactor* reactor, int fd) {
    std::string token;
    {
      absl::ReaderMutexLock guard(token_mu_);
      token = auth_token_;
    }
    auto connection = std::make_unique<Connection>(
        fd, Connection::Role::kServer, /*auth_token=*/std::string(),
        /*validator=*/[this](absl::string_view presented) {
          absl::ReaderMutexLock guard(token_mu_);
          return presented == absl::string_view(auth_token_);
        },
        /*request_handler=*/
        [this](const wire::FrameHeader& header, absl::string_view payload) {
          return HandleRequest(header, payload);
        });
    Connection* raw = connection.get();
    {
      std::lock_guard<std::mutex> guard(conns_mu_);
      connections_.emplace(fd, std::move(connection));
    }
    raw->SetDisposeCallback([this](Connection* closed) {
      std::lock_guard<std::mutex> guard(conns_mu_);
      connections_.erase(closed->fd());
    });
    raw->Register(reactor);
  }

  /// \brief Dispatches request frames (WRITE_REQ / READ_REQ / CANCEL).
  std::vector<Connection::PendingSend> HandleRequest(
      const wire::FrameHeader& header, absl::string_view payload) {
    switch (header.type) {
      case wire::FrameType::kWriteRequest:
        return HandleWrite(header, payload);
      case wire::FrameType::kReadRequest:
        return HandleRead(header, payload);
      case wire::FrameType::kCancel:
        // v1 servers stream reads eagerly; CANCEL is advisory. Streams
        // are terminated by connection teardown if the client is gone.
        return {};
      default:
        return {MakeErrorFrame(header.stream_id, wire::Status::kMalformed)};
    }
  }

  /// \brief Validates and applies one WRITE_REQ chunk.
  std::vector<Connection::PendingSend> HandleWrite(
      const wire::FrameHeader& header, absl::string_view payload) {
    wire::Handle handle;
    if (!wire::DeserializeHandle(payload.data(), payload.size(), &handle)) {
      return {MakeErrorFrame(header.stream_id, wire::Status::kMalformed)};
    }
    const size_t handle_bytes = wire::kHandleSize;
    if (payload.size() < handle_bytes || handle.length != payload.size() - handle_bytes) {
      return {MakeErrorFrame(header.stream_id, wire::Status::kMalformed)};
    }
    void* base = nullptr;
    uint64_t validated_length = 0;
    const auto result =
        table_->ValidateAndResolve(handle, &base, &validated_length);
    if (result != SegmentTable::ValidationResult::kOk) {
      // Typed failure: FENCED / OUT_OF_RANGE — no byte was touched.
      return {MakeErrorFrame(header.stream_id,
                             SegmentTable::ToWireStatus(result))};
    }
    ABSL_DCHECK(validated_length == handle.length);
    // Idempotent write of immutable data (G3/G9): replaying a chunk
    // writes identical bytes, so partial-then-retry is safe.
    std::memcpy(base, payload.data() + handle_bytes, handle.length);
    if (header.flags & wire::kFlagLastFrame) {
      return {MakeAckFrame(header.stream_id)};
    }
    return {};  // intermediate chunk: no ACK yet
  }

  /// \brief Validates a READ_REQ and streams the bytes back.
  std::vector<Connection::PendingSend> HandleRead(
      const wire::FrameHeader& header, absl::string_view payload) {
    wire::Handle handle;
    if (!wire::DeserializeHandle(payload.data(), payload.size(), &handle)) {
      return {MakeErrorFrame(header.stream_id, wire::Status::kMalformed)};
    }
    void* base = nullptr;
    uint64_t validated_length = 0;
    const auto result =
        table_->ValidateAndResolve(handle, &base, &validated_length);
    if (result != SegmentTable::ValidationResult::kOk) {
      return {MakeErrorFrame(header.stream_id,
                             SegmentTable::ToWireStatus(result))};
    }
    // Zero-copy: frames reference segment memory directly (pinned by the
    // segment table for the worker's lifetime).
    std::vector<Connection::PendingSend> replies;
    const char* data = static_cast<const char*>(base);
    uint64_t remaining = validated_length;
    while (remaining > 0) {
      const uint32_t chunk =
          remaining > kReadChunkSize ? kReadChunkSize
                                     : static_cast<uint32_t>(remaining);
      const bool last = (chunk == remaining);
      replies.push_back(Connection::PendingSend{
          wire::EncodeReadDataHeader(header.stream_id, chunk, last),
          data, chunk});
      data += chunk;
      remaining -= chunk;
    }
    // Zero-length read: still emit a final (empty) data frame.
    if (validated_length == 0) {
      replies.push_back(Connection::PendingSend{
          wire::EncodeReadDataHeader(header.stream_id, 0, true), nullptr, 0});
    }
    replies.push_back(MakeEofFrame(header.stream_id));
    return replies;
  }

  static Connection::PendingSend MakeAckFrame(uint32_t stream_id) {
    return Connection::PendingSend{
        wire::EncodeStatusFrame(wire::FrameType::kWriteAck, stream_id,
                                wire::Status::kCompleted),
        nullptr, 0};
  }

  static Connection::PendingSend MakeEofFrame(uint32_t stream_id) {
    return Connection::PendingSend{
        wire::EncodeStatusFrame(wire::FrameType::kReadEof, stream_id,
                                wire::Status::kCompleted),
        nullptr, 0};
  }

  static Connection::PendingSend MakeErrorFrame(uint32_t stream_id,
                                                wire::Status status) {
    return Connection::PendingSend{
        wire::EncodeStatusFrame(wire::FrameType::kError, stream_id, status),
        nullptr, 0};
  }

  SegmentTable* const table_;
  const Options options_;
  int port_ = 0;
  std::atomic<bool> running_{false};
  std::vector<std::unique_ptr<Reactor>> reactors_;
  std::vector<int> listeners_;
  std::mutex conns_mu_;
  std::unordered_map<int, std::unique_ptr<Connection>> connections_;
  absl::Mutex token_mu_;
  std::string auth_token_ ABSL_GUARDED_BY(token_mu_);
};

DataPlaneServer::DataPlaneServer(SegmentTable* table, Options options)
    : impl_(std::make_unique<Impl>(table, std::move(options))) {}

DataPlaneServer::~DataPlaneServer() = default;

absl::Status DataPlaneServer::Start() { return impl_->Start(); }

void DataPlaneServer::Stop() { impl_->Stop(); }

int DataPlaneServer::port() const { return impl_->port(); }

void DataPlaneServer::SetAuthToken(const std::string& token) {
  impl_->SetAuthToken(token);
}

size_t DataPlaneServer::ConnectionCount() {
  return impl_->ConnectionCount();
}

}  // namespace omnikv::transfer
