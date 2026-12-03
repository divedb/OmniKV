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

**Phase 1 (MVP) complete and measured.** The full stack — bRPC control
plane (batch-first, leases, eviction, fencing), capability-based TCP
data plane, master + worker binaries, C++ Store SDK, and the **nanobind
Python SDK** (sync + asyncio wrappers, GIL-released blocking calls,
zero-copy buffer-protocol inputs, pip-installable wheel) — is
implemented: 54/54 C++ tests and 16/16 Python tests green.

Measured (dev host, TCP loopback): 64×4 KiB batch put p50 1.5 ms
(23 µs/object); **vs Mooncake v0.3.1 on identical workloads: 11.7×
batch-put and 7.1× batch-get** (docs/requirements.md §8.2); 24 MiB
objects at 1.6–2.2 GB/s via C++ and 1.7–2.1 GB/s through the Python
SDK (0.95–1.23× Mooncake across runs, same-session comparison; the
Python get path still materializes two copies — documented follow-up).

```bash
# Python SDK (after the CMake configure with -DOMNIKV_WITH_PYTHON=ON)
PYTHONPATH=build/python python3 -m unittest discover -s tests/python -v

# Head-to-head vs Mooncake (isolated stacks; the owner's demo is untouched)
python3 benchmarks/store/compare_mooncake.py --rounds 30
```

Near-term (documented): vLLM V1-style connector; Python get-path
out-buffer API (removes the remaining copies on large reads).

### Building (development host)

```bash
git submodule update --init --recursive
scripts/build_deps.sh build        # abseil -> protobuf -> brpc (pinned, ccache)
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++-14 \
  -DOMNIKV_DEPS_PREFIX=$(pwd)/build/deps-prefix \
  -DOMNIKV_WITH_PYTHON=ON          # nanobind SDK (build/python/omnikv)
cmake --build build
(cd build && ctest)                # C++ suites
PYTHONPATH=build/python python3 -m unittest discover -s tests/python -v
```

Python wheel (scikit-build-core; deps built once, then cached):

```bash
CXX=g++-14 OMNIKV_DEPS_PREFIX=$(pwd)/build/deps-prefix \
  pip wheel . --no-deps -w dist    # dist/omnikv-*.whl (cp312, Linux)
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
