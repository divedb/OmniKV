// bench_tcp.c — TCP loopback microbenchmark for OmniKV environment
// characterization: throughput (1 and 4 streams) and round-trip latency
// (ping-pong). Uses TCP_NODELAY. Server runs in threads of the same
// process; each accepted connection is handled by its own worker thread
// so multi-stream tests measure true parallelism.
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
  int accept_limit;                 // server exits after this many conns finish
  volatile int done_conns;          // completed connections
  pthread_cond_t done_cv;
  pthread_mutex_t done_mu;
} server_ctx_t;

typedef struct { server_ctx_t *ctx; int cfd; } conn_arg_t;

static void handle_conn(server_ctx_t *ctx, int cfd) {
  int one = 1;
  setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
  if (ctx->mode == MODE_THROUGHPUT) {
    char buf[1 << 20];
    uint64_t n;
    while ((n = read(cfd, buf, sizeof(buf))) > 0) {
    }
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
  pthread_mutex_lock(&ctx->done_mu);
  ctx->done_conns++;
  pthread_cond_broadcast(&ctx->done_cv);
  pthread_mutex_unlock(&ctx->done_mu);
}

static void *conn_thread(void *arg) {
  conn_arg_t *ca = (conn_arg_t *)arg;
  handle_conn(ca->ctx, ca->cfd);
  free(ca);
  return NULL;
}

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

  pthread_attr_t attr;
  pthread_attr_init(&attr);
  pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
  int accepted = 0;
  while (accepted < ctx->accept_limit) {
    int cfd = accept(lfd, NULL, NULL);
    if (cfd < 0) die("accept");
    accepted++;
    conn_arg_t *ca = malloc(sizeof(conn_arg_t));
    ca->ctx = ctx;
    ca->cfd = cfd;
    pthread_t t;
    pthread_create(&t, &attr, conn_thread, ca);
  }
  // all expected connections spawned; wait for their completion
  pthread_mutex_lock(&ctx->done_mu);
  while (ctx->done_conns < ctx->accept_limit) {
    pthread_cond_wait(&ctx->done_cv, &ctx->done_mu);
  }
  pthread_mutex_unlock(&ctx->done_mu);
  close(lfd);
  return NULL;
}

static void bench_throughput(int nstreams, size_t total_per_stream) {
  server_ctx_t ctx = {.mode = MODE_THROUGHPUT, .port = 19555, .accept_limit = nstreams, .done_conns = 0};
  pthread_cond_init(&ctx.done_cv, NULL);
  pthread_mutex_init(&ctx.done_mu, NULL);
  pthread_t sth;
  pthread_create(&sth, NULL, server_thread, &ctx);
  usleep(100000);

  int fds[8];
  char *buf = malloc(1 << 20);
  memset(buf, 7, 1 << 20);
  for (int i = 0; i < nstreams; i++) {
    fds[i] = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in addr = {0};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(19555);
    if (connect(fds[i], (struct sockaddr *)&addr, sizeof(addr)) < 0) die("connect");
    int one = 1;
    setsockopt(fds[i], IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    int sndbuf = 4 << 20;
    setsockopt(fds[i], SOL_SOCKET, SO_SNDBUF, &sndbuf, sizeof(sndbuf));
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
  for (int i = 0; i < nstreams; i++) {
    shutdown(fds[i], SHUT_WR);
    close(fds[i]);
  }
  pthread_join(sth, NULL);
  printf("TCP loopback throughput (%d stream%s): %.2f GB/s (%.0f MB/s)\n",
         nstreams, nstreams > 1 ? "s" : "",
         (double)sent * nstreams / dt / 1e9, (double)sent * nstreams / dt / 1e6);
  free(buf);
}

static void bench_pingpong(void) {
  server_ctx_t ctx = {.mode = MODE_PINGPONG, .port = 19556, .accept_limit = 1, .done_conns = 0};
  pthread_cond_init(&ctx.done_cv, NULL);
  pthread_mutex_init(&ctx.done_mu, NULL);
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
  char buf[4096];
  memset(buf, 1, sizeof(buf));
  for (int i = 0; i < 200; i++) {  // warmup
    if (write(fd, buf, 4096) != 4096) die("write");
    ssize_t r = 0;
    while (r < 4096) {
      ssize_t k = read(fd, buf + r, 4096 - r);
      if (k <= 0) die("read");
      r += k;
    }
  }
  for (int i = 0; i < N; i++) {
    double t0 = now_sec();
    if (write(fd, buf, 4096) != 4096) die("write");
    ssize_t r = 0;
    while (r < 4096) {
      ssize_t k = read(fd, buf + r, 4096 - r);
      if (k <= 0) die("read");
      r += k;
    }
    lat[i] = (now_sec() - t0) * 1e6;  // us
  }
  for (int a = 1; a < N; a++) {
    double v = lat[a];
    int b = a - 1;
    while (b >= 0 && lat[b] > v) { lat[b + 1] = lat[b]; b--; }
    lat[b + 1] = v;
  }
  printf("TCP loopback RTT (4KB ping-pong, us): min=%.1f p50=%.1f p90=%.1f p99=%.1f max=%.1f\n",
         lat[0], lat[N / 2], lat[N * 9 / 10], lat[(int)(N * 0.99)], lat[N - 1]);
  shutdown(fd, SHUT_WR);
  close(fd);
  pthread_join(sth, NULL);
}

int main(void) {
  setvbuf(stdout, NULL, _IOLBF, 0);
  printf("bench_tcp: loopback TCP characterization\n");
  bench_throughput(1, 256UL << 20);
  bench_throughput(4, 64UL << 20);
  bench_pingpong();
  return 0;
}
