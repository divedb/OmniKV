// bench_mem.c — memory subsystem microbenchmark for OmniKV environment
// characterization. Measures memcpy/read/write bandwidth across working-set
// sizes and thread counts. Results are informational, not a stress test.
//
// DSE-defeat: every measured loop is bracketed with compiler barriers so the
// compiler cannot eliminate stores to memory that is never read.
#include <errno.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_sec(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static double gb_s(double bytes, double sec) { return bytes / sec / 1e9; }

static inline void barrier_ptr(void *p) { __asm__ volatile("" ::"r"(p) : "memory"); }
static inline void barrier_u64(uint64_t v) { __asm__ volatile("" ::"r"(v) : "memory"); }

static void *xalloc(size_t n) {
  void *p = aligned_alloc(64, (n + 63) & ~(size_t)63);
  if (!p) { perror("aligned_alloc"); exit(1); }
  return p;
}

// Single-threaded memcpy across sizes.
static void bench_memcpy_sizes(void) {
  printf("\n== memcpy bandwidth (single thread) ==\n");
  printf("%10s  %10s\n", "size", "GB/s");
  size_t sizes[] = {4 << 10, 64 << 10, 1 << 20, 4 << 20, 64 << 20, 256 << 20};
  for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); i++) {
    size_t n = sizes[i];
    char *src = xalloc(n), *dst = xalloc(n);
    memset(src, 1, n);
    int reps = n >= (64 << 20) ? 5 : 20;
    memcpy(dst, src, n);  // warmup
    barrier_ptr(dst);
    double best = 0;
    for (int r = 0; r < reps; r++) {
      double t0 = now_sec();
      memcpy(dst, src, n);
      barrier_ptr(dst);
      double dt = now_sec() - t0;
      if (dt > 1e-9) { double bw = gb_s((double)n, dt); if (bw > best) best = bw; }
    }
    printf("%10zu  %10.2f\n", n, best);
    free(src); free(dst);
  }
}

// Read bandwidth: sum every 8th uint64 (touches every cache line once).
static double bench_read(size_t n) {
  uint64_t *buf = xalloc(n);
  memset(buf, 1, n);
  barrier_ptr(buf);
  uint64_t sink = 0;
  double t0 = now_sec();
  for (size_t i = 0; i < n / sizeof(uint64_t); i += 8) sink += buf[i];
  barrier_u64(sink);
  double dt = now_sec() - t0;
  free(buf);
  return gb_s((double)n, dt);
}

// Write bandwidth: store every uint64 (full streaming writes).
static double bench_write(size_t n) {
  uint64_t *buf = xalloc(n);
  barrier_ptr(buf);
  double t0 = now_sec();
  for (size_t i = 0; i < n / sizeof(uint64_t); i++) buf[i] = i;
  barrier_ptr(buf);
  double dt = now_sec() - t0;
  free(buf);
  return gb_s((double)n, dt);
}

typedef struct { size_t n; double bw; int fn; } targs_t;

static void *thread_fn(void *arg) {
  targs_t *a = (targs_t *)arg;
  if (a->fn == 0) {  // memcpy
    char *src = xalloc(a->n), *dst = xalloc(a->n);
    memset(src, 2, a->n);
    memcpy(dst, src, a->n);  // warm
    barrier_ptr(dst);
    double t0 = now_sec();
    for (int r = 0; r < 4; r++) memcpy(dst, src, a->n);
    barrier_ptr(dst);
    double dt = now_sec() - t0;
    a->bw = gb_s((double)a->n * 4, dt);
    free(src); free(dst);
  } else if (a->fn == 1) {
    a->bw = bench_read(a->n);
  } else {
    a->bw = bench_write(a->n);
  }
  return NULL;
}

static void bench_threads(int max_threads) {
  printf("\n== multi-thread scaling (64MB per thread) ==\n");
  printf("%8s  %10s  %10s  %10s\n", "threads", "memcpy", "read", "write");
  int counts[] = {1, 2, 4, 8, 16, max_threads};
  for (int c = 0; c < (int)(sizeof(counts) / sizeof(counts[0])); c++) {
    int nt = counts[c];
    if (nt > max_threads) continue;
    double agg[3] = {0, 0, 0};
    for (int fn = 0; fn < 3; fn++) {
      pthread_t th[64]; targs_t args[64];
      for (int i = 0; i < nt; i++) { args[i].n = 64 << 20; args[i].fn = fn; args[i].bw = 0; pthread_create(&th[i], NULL, thread_fn, &args[i]); }
      for (int i = 0; i < nt; i++) pthread_join(th[i], NULL);
      for (int i = 0; i < nt; i++) agg[fn] += args[i].bw;
    }
    printf("%8d  %10.2f  %10.2f  %10.2f\n", nt, agg[0], agg[1], agg[2]);
  }
}

// Small-copy latency: 64B..1MB memcpy latency in ns.
static void bench_copy_latency(void) {
  printf("\n== copy latency (single thread, ns) ==\n");
  printf("%10s  %10s  %10s\n", "size", "p50(ns)", "p99(ns)");
  size_t sizes[] = {64, 512, 4096, 16384, 65536, 1 << 20};
  for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); i++) {
    size_t n = sizes[i];
    char *src = xalloc(n), *dst = xalloc(n);
    memset(src, 3, n);
    enum { N = 2000 };
    static double lat[N];
    for (int r = 0; r < N; r++) {
      double t0 = now_sec();
      memcpy(dst, src, n);
      barrier_ptr(dst);
      lat[r] = (now_sec() - t0) * 1e9;
    }
    for (int a = 1; a < N; a++) { double v = lat[a]; int b = a - 1; while (b >= 0 && lat[b] > v) { lat[b + 1] = lat[b]; b--; } lat[b + 1] = v; }
    printf("%10zu  %10.1f  %10.1f\n", n, lat[N / 2], lat[(int)(N * 0.99)]);
    free(src); free(dst);
  }
}

int main(void) {
  printf("bench_mem: memory subsystem characterization\n");
  bench_memcpy_sizes();
  printf("\n== streaming bandwidth (single thread, 512MB working set) ==\n");
  printf("read:  %.2f GB/s\n", bench_read(512UL << 20));
  printf("write: %.2f GB/s\n", bench_write(512UL << 20));
  bench_threads(32);
  bench_copy_latency();
  return 0;
}
