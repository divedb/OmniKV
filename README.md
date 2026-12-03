# OmniKV

**A high-performance distributed KV cache infrastructure for LLM inference.**

OmniKV is a from-scratch, production-quality distributed KV cache store inspired
by [Mooncake](https://github.com/kvcache-ai/Mooncake) (FAST '25). It preserves
the architectural ideas that make Mooncake valuable — transfer-engine-based
data plane, metadata-driven placement, worker-owned memory segments — while
redesigning the components where analysis and measurement demonstrate concrete
limitations (RPC overhead, memory lifecycle, eviction, failure fencing).

- **RPC backbone:** Apache bRPC (control plane + general RPC), decoupled
  high-performance data path.
- **Language standard:** C++20, Google C++ style, Abseil for common
  infrastructure.
- **Portability baseline:** TCP-only loopback or LAN operation with no RDMA,
  GPU, or SPDK required; optional acceleration paths are compile-time and
  runtime selectable.
- **Correctness first:** explicit, documented consistency, lease, and failure
  semantics; benchmark-driven optimization only against documented guarantees.

## Status

Phase 0 (analysis and design) complete; Phase 1 (MVP) in progress. The
control-plane core (master service, metadata, worker registry, allocator,
leases, eviction, bRPC serving) is implemented and tested — 35 unit +
integration tests green. The data plane (transfer engine) is next.

### Building (development host)

```bash
git submodule update --init --recursive
scripts/build_deps.sh build        # abseil -> protobuf -> brpc (pinned, ccache)
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++-14 \
  -DOMNIKV_DEPS_PREFIX=$(pwd)/build/deps-prefix
cmake --build build
(cd build && ctest)
```

Requires GCC 14 (Ubuntu 24.04's GCC 13.3 has a libstdc++ `<format>` /
`__int128` defect that breaks bRPC; `scripts/build_deps.sh` pins g++-14
automatically). `omnikv_master` lands in `build/src/`; bRPC's builtin HTTP
endpoints (`/status`, `/vars`) serve on the same port.

See `docs/` for the full plan:

| Document | Content |
|---|---|
| `docs/research/mooncake-analysis.md` | Deep analysis of the Mooncake reference implementation |
| `docs/research/environment.md` | Hardware/software environment inventory and measured ceilings |
| `docs/requirements.md` | Scope, functional and non-functional requirements, non-goals |
| `docs/architecture.md` | OmniKV architecture and module design |
| `docs/protocol.md` | Wire protocols and RPC service definitions |
| `docs/concurrency.md` | Threading and execution model |
| `docs/memory-management.md` | Memory ownership, buffers, allocation |
| `docs/correctness.md` | Consistency and visibility guarantees |
| `docs/failure-model.md` | Failure semantics and recovery |

## Repository layout

```
docs/        design and research documents (phase-gated)
include/     public C++ headers (omnikv/...)
src/         implementation (one directory per module)
third_party/ pinned git submodules (brpc, abseil, protobuf, googletest, benchmark)
tests/       unit and integration tests (GoogleTest)
benchmarks/  reproducible benchmark suites
scripts/     development, CI, and deployment helpers
```

## License

Apache License 2.0 (see `LICENSE`).

## References

- Mooncake: KV Cache-centric Disaggregated Architecture for LLM Serving,
  FAST '25 — and the Mooncake open-source repository (Apache 2.0).
- Apache bRPC, Abseil, Protocol Buffers, GoogleTest, Google Benchmark.
