#!/usr/bin/env bash
# build_deps.sh — build pinned third_party/ dependencies into build/deps.
#
# Usage: scripts/build_deps.sh [build-dir]   (default: build)
# Idempotent; safe to re-run (uses ccache when available).
set -euo pipefail

BUILD_DIR="${1:-build}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [ ! -d "${REPO_ROOT}/third_party/brpc" ] || \
   [ ! -d "${REPO_ROOT}/third_party/protobuf" ]; then
  echo "error: third_party submodules missing; run:" >&2
  echo "  git submodule update --init --recursive" >&2
  exit 1
fi

# protobuf needs its own nested submodule (utf8_range).
git -C "${REPO_ROOT}/third_party/protobuf" submodule update --init --depth 1

DEPS_BUILD="${REPO_ROOT}/${BUILD_DIR}/deps"
DEPS_PREFIX="${REPO_ROOT}/${BUILD_DIR}/deps-prefix"

# GCC 13.3 (Ubuntu 24.04 default) has a libstdc++ <format> bug: the
# std::formatter<__int128, wchar_t> partial specializations are ambiguous
# and get eagerly instantiated in bRPC/protobuf TUs (GCC PR fixed in 13.4/14).
# Pin g++-14 for the dependency builds unless the caller overrides CXX.
OMNIKV_CXX="${CXX:-g++-14}"
OMNIKV_CC="${CC:-gcc-14}"
if ! command -v "${OMNIKV_CXX}" >/dev/null; then
  echo "note: ${OMNIKV_CXX} not found, falling back to default compiler" >&2
  OMNIKV_CXX="$(command -v c++ || true)"
  OMNIKV_CC="$(command -v cc || true)"
fi

cmake -S "${REPO_ROOT}/cmake/deps" -B "${DEPS_BUILD}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER="${OMNIKV_CXX}" \
  -DCMAKE_C_COMPILER="${OMNIKV_CC}" \
  -DOMNIKV_DEPS_PREFIX="${DEPS_PREFIX}" \
  -G Ninja

cmake --build "${DEPS_BUILD}" --parallel "$(nproc)"

echo
echo "deps installed to: ${DEPS_PREFIX}"
echo "configure the main project with:"
echo "  cmake -S ${REPO_ROOT} -B ${REPO_ROOT}/${BUILD_DIR} -G Ninja \\"
echo "    -DOMNIKV_DEPS_PREFIX=${DEPS_PREFIX}"
