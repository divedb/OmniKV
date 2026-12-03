# Environment microbenchmarks

Standalone, dependency-free C benchmarks used to characterize the
development host before and during OmniKV development. Results are recorded
in `docs/research/environment.md`; raw outputs go to `results/<date>/`
(gitignored).

## Build

```bash
gcc -O2 -pthread -o bench_mem bench_mem.c
gcc -O2 -pthread -o bench_tcp bench_tcp.c
```

## Usage

```bash
./bench_mem    # memcpy/read/write bandwidth, scaling, copy latency
./bench_tcp    # loopback TCP throughput (1/4 streams) + 4 KiB RTT
```

Both programs are self-describing (parameters printed with results) and are
safe to run alongside co-tenant services: they use bounded working sets
(≤ 4 GiB for the 32-thread scaling test) and ephemeral ports 19555/19556.

## Methodology notes

- `bench_mem` brackets every measured loop with compiler barriers
  (`__asm__ volatile`) to defeat dead-store elimination; the first version
  of this benchmark was invalidated by exactly that (see git history).
- Run each benchmark ≥ 3× and record medians; note co-tenant load using
  `scripts/env_snapshot.sh`.
- `bench_tcp` uses TCP_NODELAY and a same-process server thread; it
  characterizes the kernel loopback path, not NIC hardware.
