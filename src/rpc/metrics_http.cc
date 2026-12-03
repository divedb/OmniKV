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

#include "omnikv/rpc/metrics_http.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cstring>
#include <utility>

#include "absl/log/absl_check.h"

namespace omnikv::rpc {

namespace {
/// \brief Reads one small HTTP request and answers GET /metrics.
void ServeConnection(int fd, const std::function<std::string()>& generator) {
  char buffer[2048];
  std::string request;
  while (request.find("\r\n\r\n") == std::string::npos &&
         request.size() < sizeof(buffer)) {
    const ssize_t n = ::read(fd, buffer, sizeof(buffer));
    if (n <= 0) {
      ::close(fd);
      return;
    }
    request.append(buffer, static_cast<size_t>(n));
  }
  const bool is_metrics_get = request.rfind("GET /metrics", 0) == 0;
  if (!is_metrics_get) {
    static const char not_found[] =
        "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n";
    (void)!::write(fd, not_found, sizeof(not_found) - 1);
    ::close(fd);
    return;
  }
  const std::string body = generator();
  std::string response = "HTTP/1.1 200 OK\r\n";
  response += "Content-Type: text/plain; version=0.0.4\r\n";
  response += "Content-Length: " + std::to_string(body.size()) + "\r\n";
  response += "Connection: close\r\n\r\n";
  response += body;
  size_t sent = 0;
  while (sent < response.size()) {
    const ssize_t n =
        ::write(fd, response.data() + sent, response.size() - sent);
    if (n <= 0) break;
    sent += static_cast<size_t>(n);
  }
  ::close(fd);
}
}  // namespace

MetricsHttpServer::MetricsHttpServer(std::function<std::string()> generator)
    : generator_(std::move(generator)) {}

MetricsHttpServer::~MetricsHttpServer() { Stop(); }

bool MetricsHttpServer::Start(const std::string& host, int port) {
  ABSL_CHECK(!running_.exchange(true)) << "Start called twice";
  listen_fd_ = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
  if (listen_fd_ < 0) return false;
  int reuse = 1;
  ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
  struct sockaddr_in address;
  std::memset(&address, 0, sizeof(address));
  address.sin_family = AF_INET;
  address.sin_addr.s_addr = ::inet_addr(host.c_str());
  address.sin_port = htons(static_cast<uint16_t>(port));
  if (::bind(listen_fd_, reinterpret_cast<struct sockaddr*>(&address),
             sizeof(address)) != 0 ||
      ::listen(listen_fd_, 16) != 0) {
    ::close(listen_fd_);
    listen_fd_ = -1;
    running_ = false;
    return false;
  }
  thread_ = std::thread([this] { Serve(); });
  return true;
}

void MetricsHttpServer::Stop() {
  if (!running_.exchange(false)) return;
  if (listen_fd_ >= 0) {
    ::shutdown(listen_fd_, SHUT_RDWR);
    ::close(listen_fd_);
    listen_fd_ = -1;
  }
  if (thread_.joinable()) thread_.join();
}

void MetricsHttpServer::Serve() {
  while (running_.load()) {
    const int fd = ::accept4(listen_fd_, nullptr, nullptr, SOCK_CLOEXEC);
    if (fd < 0) {
      if (!running_.load()) break;
      continue;
    }
    ServeConnection(fd, generator_);
  }
}

}  // namespace omnikv::rpc
