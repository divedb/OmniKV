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

/// \file net.h
/// \brief Internal connection + reactor layer of the OmniKV data plane.
/// \details
/// Shared by the client-side `TransferEngine` and the worker-side
/// `DataPlaneServer`. A `Connection` is a non-blocking TCP socket
/// speaking the v1 wire protocol (docs/protocol.md §4): optional client
/// connect phase, token-authenticated handshake, then multiplexed
/// frames. A `Reactor` is an epoll loop that owns all I/O for its
/// registered connections (share-nothing, docs/concurrency.md §4);
/// connections are pinned to one reactor for their lifetime.
///
/// Threading model (normative):
/// - `Enqueue`/`OpenStream`/`CloseStream`/`Close`: any thread.
/// - `OnReadable`/`OnWritable`/`OnHangup`/`FinalizeOnReactor`:
///   reactor thread only.
/// - Stream hooks and the server request handler run on the reactor
///   thread; hooks must not re-enter the same Connection and must not
///   acquire locks held by submit threads while they enqueue (engine
///   hooks satisfy this: atomics + eventfd only).
/// - Terminal hooks fire exactly once per stream, including on
///   connection close (crash-safe completion).

#ifndef OMNIKV_TRANSFER_NET_H_
#define OMNIKV_TRANSFER_NET_H_

#include <sys/epoll.h>

#include <atomic>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "absl/status/status.h"
#include "absl/strings/string_view.h"
#include "omnikv/transfer/wire.h"

namespace omnikv::transfer {

class Reactor;

/// \brief One non-blocking TCP connection speaking the v1 wire protocol.
class Connection {
 public:
  /// \brief Connection role (drives the handshake direction).
  enum class Role { kClient, kServer };

  /// \brief Stream-level hooks (client side; see threading notes).
  struct StreamHooks {
    /// \brief Invoked for each non-terminal frame of the stream.
    std::function<void(const wire::FrameHeader&, absl::string_view)> on_frame;
    /// \brief Invoked exactly once when the stream terminates.
    std::function<void(wire::Status)> on_terminal;
  };

  /// \brief A response frame the server handler wants written.
  /// \details Handlers return frames instead of writing them inline so
  /// they never re-enter the connection lock (deadlock-free by design).
  struct PendingSend {
    std::vector<char> header;  // frame header (+ small inline payload)
    const char* payload;       // big payload (referenced, not owned)
    size_t payload_len;
  };

  /// \brief Server-side handler for request frames (WRITE_REQ etc.).
  /// \param header frame header (stream_id identifies the exchange)
  /// \param payload frame payload (handle and/or data)
  /// \return frames to enqueue in order (may be empty).
  using RequestHandler =
      std::function<std::vector<PendingSend>(const wire::FrameHeader&,
                                             absl::string_view payload)>;

  /// \brief Server-side token validator (cluster membership check).
  using TokenValidator = std::function<bool(absl::string_view)>;

  /// \brief Invoked by the owning reactor after teardown; owner destroys.
  using DisposeCallback = std::function<void(Connection*)>;

  /// \brief Constructs a connection around an existing socket.
  /// \param[in] fd connected (client: connecting) socket; non-blocking
  /// \param[in] role client presents the token, server validates it
  /// \param[in] auth_token client: token to present
  /// \param[in] validator server: accepts the peer's token
  /// \param[in] request_handler server: processes request frames
  Connection(int fd, Role role, const std::string& auth_token,
             TokenValidator validator, RequestHandler request_handler);

  ~Connection();

  Connection(const Connection&) = delete;
  Connection& operator=(const Connection&) = delete;

  /// \brief Sets the owner dispose callback (call before Register).
  void SetDisposeCallback(DisposeCallback callback);

  /// \brief Registers with a reactor (adds to epoll; wakes the loop).
  void Register(Reactor* reactor);

  // --- Thread-safe API (submit threads) -----------------------------------

  /// \brief Opens a stream and returns its id.
  uint32_t OpenStream(StreamHooks hooks);

  /// \brief Drops a stream without firing its terminal hook.
  void CloseStream(uint32_t stream_id);

  /// \brief Queues a frame for sending (zero-copy payload).
  /// \param[in] header frame header + inline payload bytes
  /// \param[in] payload optional big payload (pinned by the caller until
  ///            the stream terminates; memory-management.md §3)
  /// \param[in] payload_len payload bytes
  void Enqueue(std::vector<char> header, const char* payload,
               size_t payload_len);

  /// \brief Requests close (idempotent). Open streams receive
  ///        on_terminal(reason) on the reactor thread.
  void Close(wire::Status reason);

  /// \brief Reports whether the connection is closed or closing.
  bool IsClosed() const;

  /// \brief Returns the socket descriptor.
  int fd() const { return fd_; }

  // --- Reactor-thread API ---------------------------------------------------

  /// \brief Handles EPOLLIN: reads, parses, dispatches, flushes.
  void OnReadable();

  /// \brief Handles EPOLLOUT: client connect completion + flushing.
  void OnWritable();

  /// \brief Handles EPOLLERR/EPOLLHUP/EPOLLRDHUP.
  void OnHangup();

  /// \brief Fires remaining stream terminals and invokes the dispose
  ///        callback. Must be the last method ever called on the object.
  void FinalizeOnReactor();

  /// \brief Number of streams currently open (diagnostics).
  size_t StreamCount();

 private:
  /// \brief Internal close (mu_ already held).
  void CloseLocked(wire::Status reason);

  /// \brief Sends the client handshake (after connect completes).
  void SendHandshakeLocked();

  /// \brief Consumes handshake bytes; returns true when more are needed.
  bool ProcessHandshakeLocked();

  /// \brief Parses and dispatches complete frames from the recv buffer.
  void ProcessFramesLocked();

  /// \brief Dispatches one frame (stream hooks or request handler).
  void DispatchFrameLocked(const wire::FrameHeader& header,
                            absl::string_view payload);

  /// \brief Fails the connection (I/O error, malformed, backlog bound).
  void FailLocked(wire::Status reason);

  /// \brief Writes queued bytes; arms/disarms EPOLLOUT.
  void FlushLocked();

  /// \brief Updates epoll interest after queue/state changes.
  void UpdateEpollInterestLocked();

  struct SendItem {
    std::vector<char> header;
    const char* payload;
    size_t payload_len;
    size_t sent;
  };

  const int fd_;
  const Role role_;
  const std::string auth_token_;
  const TokenValidator validator_;
  const RequestHandler request_handler_;
  Reactor* reactor_ = nullptr;
  DisposeCallback dispose_;

  mutable std::mutex mu_;
  wire::Status close_reason_{wire::Status::kFailed};
  bool closed_{false};
  bool connect_done_{false};
  bool established_{false};
  bool flush_then_close_{false};
  std::deque<SendItem> send_queue_;
  size_t send_backlog_{0};
  std::vector<char> recv_buf_;
  size_t recv_consumed_{0};
  std::unordered_map<uint32_t, StreamHooks> streams_;
  std::atomic<uint32_t> next_stream_id_{1};
};

/// \brief An epoll event loop owning a set of connections.
/// \details
/// Share-nothing reactor: every connection is registered with exactly
/// one reactor; all I/O happens on the reactor thread. Server reactors
/// additionally own a listening socket (SO_REUSEPORT distribution) and
/// accept new connections themselves. A wake eventfd lets other threads
/// prompt interest re-evaluation (queued sends, closes).
class Reactor {
 public:
  /// \brief Creates a reactor (no thread yet).
  explicit Reactor(int index);

  ~Reactor();

  Reactor(const Reactor&) = delete;
  Reactor& operator=(const Reactor&) = delete;

  /// \brief Handler for accepted sockets (server role).
  using AcceptHandler = std::function<void(int fd)>;

  /// \brief Starts the reactor thread.
  /// \param[in] listener_fd optional listening socket (server)
  /// \param[in] accept handler that creates + registers a connection
  /// \retval absl::OkStatus thread running
  absl::Status Start(int listener_fd, AcceptHandler accept);

  /// \brief Stops the loop and disposes all connections (idempotent).
  void Stop();

  /// \brief Registers a connection (thread-safe; wakes the loop).
  void RegisterConnection(Connection* connection);

  /// \brief Removes a connection from epoll (dispose path).
  void DeregisterConnection(Connection* connection);

  /// \brief Wakes the event loop (thread-safe).
  void Wake();

  /// \brief Returns the epoll descriptor.
  int epfd() const { return epfd_; }

 private:
  /// \brief Main loop body (runs until stop_).
  void Run();

  /// \brief Processes one epoll event batch.
  void ProcessEvents(const std::vector<struct epoll_event>& events,
                     int nevents);

  /// \brief Drains the wake eventfd.
  void OnWake();

  /// \brief Accepts pending connections on the listener.
  void AcceptPending();

  /// \brief Disposes closed connections (terminals + owner callback).
  void SweepClosed();

  const int index_;
  int epfd_ = -1;
  int wake_fd_ = -1;
  int listener_fd_ = -1;
  AcceptHandler accept_;
  std::thread thread_;
  std::atomic<bool> stop_{false};

  std::mutex conns_mu_;
  std::unordered_map<int, Connection*> connections_;
};

}  // namespace omnikv::transfer

#endif  // OMNIKV_TRANSFER_NET_H_
