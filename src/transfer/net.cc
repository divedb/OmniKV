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

#include "net.h"

#include <fcntl.h>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/uio.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <utility>

#include "absl/log/absl_check.h"
#include "absl/log/absl_log.h"
#include "absl/status/status.h"
#include "omnikv/core/status.h"

namespace omnikv::transfer {

namespace {
/// \brief Read chunk for the receive path.
constexpr size_t kReadChunk = 64 * 1024;
/// \brief Per-connection send backlog bound (bytes) before OVERLOADED.
constexpr size_t kMaxSendBacklog = 256ULL << 20;
/// \brief Maximum iovecs per writev batch.
constexpr int kMaxIov = 16;
/// \brief Epoll wait timeout in ms (bounds stop latency).
constexpr int kEpollTimeoutMs = 10;
}  // namespace

// ---------------------------------------------------------------------------
// Connection
// ---------------------------------------------------------------------------

Connection::Connection(int fd, Role role, const std::string& auth_token,
                       TokenValidator validator, RequestHandler request_handler)
    : fd_(fd),
      role_(role),
      auth_token_(auth_token),
      validator_(std::move(validator)),
      request_handler_(std::move(request_handler)) {
  ABSL_DCHECK(fd_ >= 0);
  // Non-blocking mode is required by the reactor contract.
  const int flags = fcntl(fd_, F_GETFL, 0);
  ABSL_CHECK_EQ(fcntl(fd_, F_SETFL, flags | O_NONBLOCK), 0);
  // Disable Nagle: the protocol is request/response with small headers
  // (24-byte ACKs); delayed-ACK + Nagle interaction would add tens of
  // milliseconds per round trip (measured: 48ms p50 without it).
  const int nodelay = 1;
  (void)::setsockopt(fd_, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
  // A server socket is connected by definition; a client socket begins
  // in the connecting state and completes on its first EPOLLOUT.
  connect_done_ = (role_ == Role::kServer);
  // Queue the handshake at construction so no frame can ever precede
  // it in the send queue (submit threads may enqueue concurrently with
  // the reactor's connect completion). FlushLocked only runs from
  // reactor callbacks, so nothing is written before the connect
  // completes.
  if (role_ == Role::kClient) SendHandshakeLocked();
}

Connection::~Connection() { ::close(fd_); }

void Connection::SetDisposeCallback(DisposeCallback callback) {
  dispose_ = std::move(callback);
}

void Connection::Register(Reactor* reactor) {
  {
    std::lock_guard<std::mutex> guard(mu_);
    reactor_ = reactor;
  }
  reactor->RegisterConnection(this);
}

bool Connection::IsClosed() const {
  std::lock_guard<std::mutex> guard(mu_);
  return closed_;
}

uint32_t Connection::OpenStream(StreamHooks hooks) {
  const uint32_t stream_id =
      next_stream_id_.fetch_add(1, std::memory_order_relaxed);
  std::lock_guard<std::mutex> guard(mu_);
  streams_.emplace(stream_id, std::move(hooks));
  return stream_id;
}

void Connection::CloseStream(uint32_t stream_id) {
  std::lock_guard<std::mutex> guard(mu_);
  streams_.erase(stream_id);
}

void Connection::Enqueue(std::vector<char> header, const char* payload,
                         size_t payload_len) {
  std::lock_guard<std::mutex> guard(mu_);
  if (closed_) return;
  send_backlog_ += header.size() + payload_len;
  if (send_backlog_ > kMaxSendBacklog) {
    FailLocked(wire::Status::kOverloaded);
    return;
  }
  send_queue_.push_back(SendItem{std::move(header), payload, payload_len, 0});
  UpdateEpollInterestLocked();
}

void Connection::Close(wire::Status reason) {
  Reactor* reactor = nullptr;
  {
    std::lock_guard<std::mutex> guard(mu_);
    if (closed_) return;
    CloseLocked(reason);
    reactor = reactor_;
  }
  // Reactor fires stream terminals and disposes on its own thread.
  if (reactor != nullptr) reactor->Wake();
}

void Connection::CloseLocked(wire::Status reason) {
  closed_ = true;
  close_reason_ = reason;
}

size_t Connection::StreamCount() {
  std::lock_guard<std::mutex> guard(mu_);
  return streams_.size();
}

void Connection::OnWritable() {
  std::lock_guard<std::mutex> guard(mu_);
  if (closed_) return;
  if (!connect_done_) {
    // Client: the non-blocking connect just completed (or failed).
    int so_error = 0;
    socklen_t len = sizeof(so_error);
    if (getsockopt(fd_, SOL_SOCKET, SO_ERROR, &so_error, &len) != 0 ||
        so_error != 0) {
      FailLocked(wire::Status::kPeerUnreachable);
      return;
    }
    connect_done_ = true;
  }
  FlushLocked();
}

void Connection::SendHandshakeLocked() {
  if (role_ != Role::kClient) return;
  std::vector<char> request = wire::EncodeHandshakeRequest(auth_token_);
  send_backlog_ += request.size();
  send_queue_.push_back(SendItem{std::move(request), nullptr, 0, 0});
}

bool Connection::ProcessHandshakeLocked() {
  const size_t need = role_ == Role::kClient ? wire::kHandshakeResponseSize
                                             : wire::kHandshakeRequestSize;
  if (recv_buf_.size() - recv_consumed_ < need) return true;

  const char* data = recv_buf_.data() + recv_consumed_;
  recv_consumed_ += need;

  if (role_ == Role::kClient) {
    uint32_t status = 1;
    uint32_t max_frame = 0;
    if (!wire::DeserializeHandshakeResponse(absl::string_view(data, need),
                                            &status, &max_frame)) {

      FailLocked(wire::Status::kMalformed);
      return false;
    }

    if (status != 0) {
      FailLocked(wire::Status::kAuthFailed);
      return false;
    }
    established_ = true;
    return false;  // buffered frames (if any) are processed next
  }

  // Server: validate the presented token (cluster membership).
  std::string token;
  if (!wire::DeserializeHandshakeRequest(absl::string_view(data, need),
                                         &token)) {

    FailLocked(wire::Status::kMalformed);
    return false;
  }
  const bool accepted = validator_ && validator_(token);

  std::vector<char> response = wire::EncodeHandshakeResponse(
      accepted ? 0 : static_cast<uint32_t>(wire::Status::kAuthFailed),
      wire::kDefaultMaxFrameSize);
  send_backlog_ += response.size();
  send_queue_.push_back(SendItem{std::move(response), nullptr, 0, 0});
  if (!accepted) {
    // Deliver the reject, then close: FlushLocked honors the flag.
    flush_then_close_ = true;
    CloseLocked(wire::Status::kAuthFailed);
    return false;
  }
  established_ = true;
  return false;
}

void Connection::OnReadable() {
  std::lock_guard<std::mutex> guard(mu_);
  if (closed_) return;
  // Read until EAGAIN or EOF. On EOF, buffered bytes are still parsed
  // first: a peer may deliver its final response and close in one burst
  // (e.g. the handshake reject path), and losing those bytes would turn
  // a typed status (AUTH_FAILED) into a generic transport failure.
  bool eof = false;
  char chunk[kReadChunk];
  while (true) {
    const ssize_t n = ::read(fd_, chunk, sizeof(chunk));
    if (n > 0) {
      recv_buf_.insert(recv_buf_.end(), chunk, chunk + n);
      continue;
    }
    if (n == 0) {
      eof = true;
      break;
    }
    if (errno == EINTR) continue;
    if (errno == EAGAIN || errno == EWOULDBLOCK) break;
    FailLocked(wire::Status::kFailed);
    return;
  }
  if (!established_ && ProcessHandshakeLocked()) return;  // need more
  if (established_) ProcessFramesLocked();
  // Compact the consumed prefix.
  if (recv_consumed_ > 0) {
    recv_buf_.erase(recv_buf_.begin(),
                    recv_buf_.begin() + static_cast<ptrdiff_t>(recv_consumed_));
    recv_consumed_ = 0;
  }
  FlushLocked();
  if (eof && !closed_) FailLocked(wire::Status::kPeerUnreachable);
}

void Connection::ProcessFramesLocked() {
  while (recv_buf_.size() - recv_consumed_ >= wire::kFrameHeaderSize) {
    wire::FrameHeader header;
    if (!wire::DeserializeFrameHeader(recv_buf_.data() + recv_consumed_,
                                      &header)) {
      FailLocked(wire::Status::kMalformed);
      return;
    }
    const size_t frame_size = wire::kFrameHeaderSize + header.length;
    if (recv_buf_.size() - recv_consumed_ < frame_size) {
      // Frame larger than one chunk: keep accumulating (bounded by
      // kDefaultMaxFrameSize + handle for request frames).
      if (header.length > wire::kDefaultMaxFrameSize + wire::kHandleSize) {
        FailLocked(wire::Status::kMalformed);
        return;
      }
      return;
    }
    absl::string_view payload(recv_buf_.data() + recv_consumed_ +
                                  wire::kFrameHeaderSize,
                              header.length);
    DispatchFrameLocked(header, payload);
    recv_consumed_ += frame_size;
    if (closed_) return;  // a frame may have failed the connection
  }
}

void Connection::DispatchFrameLocked(const wire::FrameHeader& header,
                                     absl::string_view payload) {
  const bool is_request =
      header.type == wire::FrameType::kWriteRequest ||
      header.type == wire::FrameType::kReadRequest ||
      header.type == wire::FrameType::kCancel;
  if (is_request) {
    if (role_ == Role::kServer && request_handler_) {
      // The handler returns response frames; enqueue locally (we hold
      // mu_, so bypass the locking Enqueue).
      std::vector<PendingSend> replies = request_handler_(header, payload);
      for (PendingSend& reply : replies) {
        send_backlog_ += reply.header.size() + reply.payload_len;
        send_queue_.push_back(SendItem{std::move(reply.header),
                                       reply.payload, reply.payload_len, 0});
      }
      UpdateEpollInterestLocked();
    }
    return;
  }
  // Response frames: dispatch to the stream that opened them.
  auto it = streams_.find(header.stream_id);
  if (it == streams_.end()) return;  // late frame after terminal: ignore
  StreamHooks hooks = it->second;
  switch (header.type) {
    case wire::FrameType::kWriteAck:
    case wire::FrameType::kReadEof:
    case wire::FrameType::kError: {
      const wire::Status status =
          wire::DeserializeStatus(payload.data(), payload.size());
      streams_.erase(it);
      if (hooks.on_terminal) hooks.on_terminal(status);
      return;
    }
    case wire::FrameType::kReadData:
      if (hooks.on_frame) hooks.on_frame(header, payload);
      return;
    default:
      FailLocked(wire::Status::kMalformed);
      return;
  }
}

void Connection::FailLocked(wire::Status reason) { CloseLocked(reason); }

void Connection::OnHangup() {
  std::lock_guard<std::mutex> guard(mu_);
  if (closed_) return;
  // Flush whatever is still writable, then fail on the next read if the
  // peer is really gone (RDHUP may coexist with readable data).
  FlushLocked();
  if (!closed_) CloseLocked(wire::Status::kPeerUnreachable);
}

void Connection::FlushLocked() {
  if (closed_ && !flush_then_close_) return;
  while (!send_queue_.empty()) {
    // Build an iovec batch over the front items. The batch must be a
    // strict PREFIX of the byte stream: an item's payload always
    // follows its header, and later items never overtake an earlier
    // item's unsent bytes. (A previous version skipped a partially
    // sent item's payload and emitted the next item's header first,
    // corrupting the frame order on the wire.)
    struct iovec iov[kMaxIov];
    int count = 0;
    size_t batch_bytes = 0;
    for (const SendItem& item : send_queue_) {
      if (count >= kMaxIov) break;
      if (item.sent < item.header.size()) {
        iov[count].iov_base =
            const_cast<char*>(item.header.data() + item.sent);
        iov[count].iov_len = item.header.size() - item.sent;
        batch_bytes += iov[count].iov_len;
        ++count;
      }
      const size_t payload_off = item.sent > item.header.size()
                                     ? item.sent - item.header.size()
                                     : 0;
      if (payload_off < item.payload_len) {
        if (count >= kMaxIov) break;  // keep byte order: stop mid-item
        iov[count].iov_base = const_cast<char*>(item.payload + payload_off);
        iov[count].iov_len = item.payload_len - payload_off;
        batch_bytes += iov[count].iov_len;
        ++count;
      }
    }
    if (count == 0) break;
    const ssize_t written = ::writev(fd_, iov, count);
    if (written > 0) {
      size_t remaining = static_cast<size_t>(written);
      send_backlog_ -= remaining;
      while (remaining > 0 && !send_queue_.empty()) {
        SendItem& item = send_queue_.front();
        const size_t item_total = item.header.size() + item.payload_len;
        if (remaining >= item_total - item.sent) {
          remaining -= item_total - item.sent;
          send_queue_.pop_front();
        } else {
          item.sent += remaining;
          remaining = 0;
        }
      }
      continue;
    }
    if (written < 0 && (errno == EINTR)) continue;
    if (written < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) break;
    FailLocked(wire::Status::kFailed);
    return;
  }
  if (send_queue_.empty()) {
    if (flush_then_close_ && !closed_) CloseLocked(wire::Status::kAuthFailed);
    UpdateEpollInterestLocked();  // disarm EPOLLOUT
  }
}

void Connection::UpdateEpollInterestLocked() {
  if (reactor_ == nullptr) return;
  struct epoll_event event;
  std::memset(&event, 0, sizeof(event));
  event.data.ptr = this;
  event.events = EPOLLIN | EPOLLRDHUP;
  if (!send_queue_.empty() || !connect_done_) event.events |= EPOLLOUT;
  ::epoll_ctl(reactor_->epfd(), EPOLL_CTL_MOD, fd_, &event);
}

void Connection::FinalizeOnReactor() {
  Reactor* reactor = nullptr;
  {
    std::lock_guard<std::mutex> guard(mu_);
    if (!closed_) CloseLocked(close_reason_);
    reactor = reactor_;
  }
  // Fire terminal hooks for streams that never completed (G7: crash-safe
  // completion — a wedged or failed connection still terminates streams).
  std::unordered_map<uint32_t, StreamHooks> streams;
  {
    std::lock_guard<std::mutex> guard(mu_);
    streams.swap(streams_);
  }
  for (auto& [id, hooks] : streams) {
    if (hooks.on_terminal) hooks.on_terminal(close_reason_);
  }
  if (reactor != nullptr) reactor->DeregisterConnection(this);
  if (dispose_) dispose_(this);
}

// ---------------------------------------------------------------------------
// Reactor
// ---------------------------------------------------------------------------

Reactor::Reactor(int index) : index_(index) {
  epfd_ = ::epoll_create1(EPOLL_CLOEXEC);
  ABSL_CHECK_GE(epfd_, 0);
  wake_fd_ = ::eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  ABSL_CHECK_GE(wake_fd_, 0);
  struct epoll_event event;
  std::memset(&event, 0, sizeof(event));
  event.data.fd = wake_fd_;
  event.events = EPOLLIN;
  ::epoll_ctl(epfd_, EPOLL_CTL_ADD, wake_fd_, &event);
}

Reactor::~Reactor() {
  Stop();
  if (epfd_ >= 0) ::close(epfd_);
  if (wake_fd_ >= 0) ::close(wake_fd_);
}

absl::Status Reactor::Start(int listener_fd, AcceptHandler accept) {
  listener_fd_ = listener_fd;
  accept_ = std::move(accept);
  if (listener_fd_ >= 0) {
    struct epoll_event event;
    std::memset(&event, 0, sizeof(event));
    event.data.fd = listener_fd_;
    event.events = EPOLLIN;
    if (::epoll_ctl(epfd_, EPOLL_CTL_ADD, listener_fd_, &event) != 0) {
      return MakeStatus(ErrorCode::kInternal, "epoll add listener failed");
    }
  }
  stop_.store(false, std::memory_order_release);
  thread_ = std::thread([this] { Run(); });
  return absl::OkStatus();
}

void Reactor::Stop() {
  if (stop_.exchange(true, std::memory_order_acq_rel)) return;
  Wake();
  if (thread_.joinable()) thread_.join();
  // Disposal of remaining connections happens on the reactor thread; if
  // the loop already exited, run one final sweep here (Stop is called on
  // the owner thread before connection teardown, so this is safe).
  SweepClosed();
}

void Reactor::Wake() {
  const uint64_t one = 1;
  const ssize_t n = ::write(wake_fd_, &one, sizeof(one));
  (void)n;  // EAGAIN means the counter is saturated: a wake is pending.
}

void Reactor::RegisterConnection(Connection* connection) {
  {
    std::lock_guard<std::mutex> guard(conns_mu_);
    connections_[connection->fd()] = connection;
  }
  struct epoll_event event;
  std::memset(&event, 0, sizeof(event));
  event.data.ptr = connection;
  // EPOLLOUT so client connects and queued sends proceed promptly.
  event.events = EPOLLIN | EPOLLOUT | EPOLLRDHUP;
  ::epoll_ctl(epfd_, EPOLL_CTL_ADD, connection->fd(), &event);
  Wake();
}

void Reactor::DeregisterConnection(Connection* connection) {
  ::epoll_ctl(epfd_, EPOLL_CTL_DEL, connection->fd(), nullptr);
  std::lock_guard<std::mutex> guard(conns_mu_);
  connections_.erase(connection->fd());
}

void Reactor::Run() {
  std::vector<struct epoll_event> events(64);
  while (!stop_.load(std::memory_order_acquire)) {
    const int nevents =
        ::epoll_wait(epfd_, events.data(), static_cast<int>(events.size()),
                     kEpollTimeoutMs);
    if (nevents < 0) {
      if (errno == EINTR) continue;
      break;
    }
    ProcessEvents(events, nevents);
    if (listener_fd_ >= 0) AcceptPending();
    SweepClosed();
  }
  // Final sweep disposes everything (Stop() joins this thread first).
  SweepClosed();
}

void Reactor::ProcessEvents(const std::vector<struct epoll_event>& events,
                            int nevents) {
  for (int i = 0; i < nevents; ++i) {
    if (events[static_cast<size_t>(i)].data.fd == wake_fd_) {
      OnWake();
      continue;
    }
    if (events[static_cast<size_t>(i)].data.fd == listener_fd_) {
      continue;  // handled after batch
    }
    auto* connection =
        static_cast<Connection*>(events[static_cast<size_t>(i)].data.ptr);
    const uint32_t ev = events[static_cast<size_t>(i)].events;
    if (ev & (EPOLLERR | EPOLLHUP)) {
      connection->OnHangup();
      continue;
    }
    // EPOLLRDHUP with EPOLLIN: the peer wrote and then closed — the read
    // path drains the data and fails the connection on EOF itself.
    if (ev & EPOLLIN) {
      connection->OnReadable();
    } else if (ev & EPOLLRDHUP) {
      connection->OnHangup();
    }
    if (ev & EPOLLOUT) connection->OnWritable();
  }
}

void Reactor::OnWake() {
  uint64_t value = 0;
  while (::read(wake_fd_, &value, sizeof(value)) == sizeof(value)) {
  }
}

void Reactor::AcceptPending() {
  while (true) {
    const int fd = ::accept4(listener_fd_, nullptr, nullptr,
                             SOCK_NONBLOCK | SOCK_CLOEXEC);
    if (fd < 0) {
      if (errno == EINTR) continue;
      return;  // EAGAIN or transient
    }
    if (accept_) accept_(fd);
  }
}

void Reactor::SweepClosed() {
  // Snapshot under the lock; dispose callbacks may modify the map.
  std::vector<Connection*> closed;
  {
    std::lock_guard<std::mutex> guard(conns_mu_);
    for (auto& [fd, connection] : connections_) {
      if (connection->IsClosed()) closed.push_back(connection);
    }
  }
  for (Connection* connection : closed) {
    connection->FinalizeOnReactor();
  }
}

}  // namespace omnikv::transfer
