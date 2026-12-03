#!/usr/bin/env bash
# env_snapshot.sh — record host context for reproducible benchmarking.
# Usage: scripts/env_snapshot.sh [output_file]
# Writes a timestamped environment record (uname, CPU, memory, load,
# co-tenant services) used to interpret benchmark results.
set -euo pipefail

OUT="${1:-env_snapshot_$(date +%Y%m%d_%H%M%S).txt}"

{
  echo "# OmniKV environment snapshot"
  echo "# date: $(date -Is)"
  echo "# host: $(hostname)"
  echo
  echo "## Kernel / OS"
  uname -a
  grep PRETTY_NAME /etc/os-release 2>/dev/null || true
  echo
  echo "## CPU"
  lscpu 2>/dev/null | grep -E 'Model name|^CPU\(s\)|NUMA|Thread|Core|Socket|MHz' || true
  echo
  echo "## Memory"
  free -h
  echo
  echo "## Load"
  cat /proc/loadavg
  uptime
  echo
  echo "## Co-tenant services (mooncake/vllm/etcd)"
  ps aux | grep -iE 'mooncake|vllm|etcd' | grep -v grep || echo "none"
  echo
  echo "## Listening ports"
  ss -tunlp 2>/dev/null | head -30 || true
} > "$OUT"

echo "snapshot written to $OUT" >&2
