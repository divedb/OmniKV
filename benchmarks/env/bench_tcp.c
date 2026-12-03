// bench_tcp.c — TCP loopback microbenchmark for OmniKV environment
// characterization: throughput (1 and 4 streams) and round-trip latency
// (ping-pong). Uses TCP_NODELAY. Server runs in a thread of the same process.
#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

static double now_sec(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void die(const char *m) { perror(m); exit(1); }

typedef enum { MODE_THROUGHPUT, MODE_PINGPONG } bench_mode_t;

typedef struct {
  bench_mode_t mode;
  int port;
  int conns;             // for throughput
  volatile uint64_t total_bytes;
} server_ctx_t;

static void *server_thread(void *arg) {
  server_ctx_t *ctx = (server_ctx_t *)arg;
  int lfd = socket(AF_INET, SOCK_STREAM, 0);
  if (lfd < 0) die("socket");
  int one = 1;
  setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  struct sockaddr_in addr = {0};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = htons(ctx->port);
  if (bind(lfd, (struct sockaddr *)&addr, sizeof(addr)) < 0) die("bind");
  if (listen(lfd, 16) < 0) die("listen");

  pthread_t workers[8];
  int accepted = 0;
  while (1) {
    int cfd = accept(lfd, NULL, NULL);
    if (cfd < 0) die("accept");
    int one_ = 1;
    setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one_, sizeof(one_));
    // handle each connection inline sequentially (loopback bench: few conns)
    if (ctx->mode == MODE_THROUGHPUT) {
      char buf[1 << 20];
      uint64_t n;
      while ((n = read(cfd, buf, sizeof(buf))) > 0) __atomic_fetch_add(&ctx->total_bytes, n, __ATOMIC_RELAXED);
    } else {
      char buf[8192];
      ssize_t n;
      while ((n = read(cfd, buf, 8192)) > 0) {
        ssize_t off = 0;
        while (off < n) {
          ssize_t w = write(cfd, buf + off, n - off);
          if (w <= 0) die("write");
          off += w;
        }
      }
    }
    close(cfd);
    accepted++;
    if (ctx->mode == MODE_PINGPONG && accepted >= 1) break;
    (void)workers;
  }
  close(lfd);
  return NULL;
}

static void bench_throughput(int nstreams, size_t total_per_stream) {
  server_ctx_t ctx = {.mode = MODE_THROUGHPUT, .port = 19555, .conns = nstreams, .total_bytes = 0};
  pthread_t sth;
  pthread_create(&sth, NULL, server_thread, &ctx);
  usleep(100000);

  int fds[8]; char *buf = malloc(1 << 20); memset(buf, 7, 1 << 20);
  for (int i = 0; i < nstreams; i++) {
    fds[i] = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in addr = {0};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(19555);
    if (connect(fds[i], (struct sockaddr *)&addr, sizeof(addr)) < 0) die("connect");
    int one = 1;
    setsockopt(fds[i], IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
  }
  double t0 = now_sec();
  size_t sent = 0;
  while (sent < total_per_stream) {
    for (int i = 0; i < nstreams; i++) {
      size_t chunk = 256 << 10;
      if (write(fds[i], buf, chunk) != (ssize_t)chunk) die("write");
    }
    sent += 256 << 10;
  }
  double dt = now_sec() - t0;
  for (int i = 0; i < nstreams; i++) { shutdown(fds[i], SHUT_WR); read(fds[i], buf, 16); close(fds[i]); }
  pthread_join(sth, NULL);
  printf("TCP loopback throughput (%d stream%s): %.2f GB/s (%.0f MB/s)\n",
         nstreams, nstreams > 1 ? "s" : "", (double)sent * nstreams / dt / 1e9,
         (double)sent * nstreams / dt / 1e6);
  free(buf);
}

static void bench_pingpong(void) {
  server_ctx_t ctx = {.mode = MODE_PINGPONG, .port = 19556, .conns = 1, .total_bytes = 0};
  pthread_t sth;
  pthread_create(&sth, NULL, server_thread, &ctx);
  usleep(100000);

  int fd = socket(AF_INET, SOCK_STREAM, 0);
  struct sockaddr_in addr = {0};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = htons(19556);
  if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) < 0) die("connect");
  int one = 1;
  setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

  enum { N = 20000 };
  static double lat[N];
  char buf[4096]; memset(buf, 1, sizeof(buf));
  // warmup
  for (int i = 0; i < 200; i++) {
    write(fd, buf, 4096);
    ssize_t r = 0; while (r < 4096) { ssize_t k = read(fd, buf + r, 4096 - r); if (k <= 0) die("read"); r += k; }
  }
  for (int i = 0; i < N; i++) {
    double t0 = now_sec();
    write(fd, buf, 4096);
    ssize_t r = 0; while (r < 4096) { ssize_t k = read(fd, buf + r, 4096 - r); if (k <= 0) die("read"); r += k; }
    lat[i] = (now_sec() - t0) * 1e6;  // us
  }
  for (int a = 1; a < N; a++) { double v = lat[a]; int b = a - 1; while (b >= 0 && lat[b] > v) { lat[b + 1] = lat[b]; b--; } lat[b + 1] = v; }
  printf("TCP loopback RTT (4KB ping-pong, us): min=%.1f p50=%.1f p90=%.1f p99=%.1f max=%.1f\n",
         lat[0], lat[N / 2], lat[N * 9 / 10], lat[(int)(N * 0.99)], lat[N - 1]);
  close(fd);
  pthread_join(sth, NULL);
}

int main(void) {
  printf("bench_tcp: loopback TCP characterization\n");
  bench_throughput(1, 512UL << 20);
  bench_throughput(4, 128UL << 20);
  bench_pingpong();
  return 0;
}
