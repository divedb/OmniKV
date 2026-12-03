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

#include "omnikv/meta/segment_allocator.h"

#include <algorithm>

#include "absl/log/absl_check.h"
#include "absl/log/absl_log.h"

namespace omnikv::meta {
namespace {

/// \brief Builds the fixed size-class table once.
/// \details For each power-of-two anchor p in [64, kSlabSize] the table
/// contains p, 1.25p, 1.5p, 1.75p (8-byte aligned). Every common slice
/// size (a power of two) maps to an exact class — zero internal
/// fragmentation — while the worst case between classes remains ~25%.
/// The table is strictly increasing; ClassFor() binary-searches it.
std::array<uint32_t, SegmentAllocator::kClassCount> BuildClassTable() {
  std::array<uint32_t, SegmentAllocator::kClassCount> table{};
  size_t i = 0;
  for (uint64_t anchor = SegmentAllocator::kMinClassSize;
       anchor <= SegmentAllocator::kSlabSize && i < table.size();
       anchor *= 2) {
    for (uint64_t mult = 4; mult <= 7 && i < table.size(); ++mult) {
      // mult/4 in {1, 1.25, 1.5, 1.75}; anchor is a multiple of 64, so
      // anchor*mult/4 is a multiple of 16 — 8-aligned by construction.
      const uint64_t size = anchor * mult / 4;
      if (size > SegmentAllocator::kSlabSize) break;
      table[i++] = static_cast<uint32_t>(size);
    }
  }
  // The largest class must be exactly kSlabSize so whole-slab requests
  // (slice lengths up to 4 MiB) have a class.
  table[SegmentAllocator::kClassCount - 1] =
      static_cast<uint32_t>(SegmentAllocator::kSlabSize);
  ABSL_DCHECK(i == SegmentAllocator::kClassCount)
      << "class table fill mismatch: " << i;
  return table;
}

const std::array<uint32_t, SegmentAllocator::kClassCount>& ClassTable() {
  static const auto table = BuildClassTable();
  return table;
}

}  // namespace

SegmentAllocator::SegmentAllocator(uint64_t segment_size)
    : segment_size_(segment_size), slab_count_(segment_size / kSlabSize) {
  ABSL_CHECK(segment_size != 0 && segment_size % kSlabSize == 0)
      << "segment size must be a nonzero multiple of kSlabSize, got "
      << segment_size;
  free_slabs_.reserve(static_cast<size_t>(slab_count_));
  for (uint64_t i = 0; i < slab_count_; ++i) {
    free_slabs_.push_back(i);
  }
  slab_live_.assign(static_cast<size_t>(slab_count_), 0);
  for (size_t c = 0; c < kClassCount; ++c) {
    classes_[c] = std::make_unique<SizeClass>(ClassSize(c));
  }
}

size_t SegmentAllocator::ClassFor(uint32_t length) noexcept {
  ABSL_DCHECK(length >= 1 && length <= kSlabSize);
  if (length == 0) return 0;
  if (length > kSlabSize) return kClassCount - 1;
  const auto& table = ClassTable();
  // Upper bound: first class with slot_size >= length.
  const size_t idx = static_cast<size_t>(
      std::lower_bound(table.begin(), table.end(), length) - table.begin());
  return idx == kClassCount ? kClassCount - 1 : idx;
}

uint32_t SegmentAllocator::ClassSize(size_t class_index) noexcept {
  ABSL_DCHECK(class_index < kClassCount);
  return ClassTable()[class_index];
}

bool SegmentAllocator::AcquireSlab(SizeClass& size_class) {
  std::lock_guard<std::mutex> pool_guard(slab_pool_mutex_);
  if (free_slabs_.empty()) return false;
  const uint64_t slab = free_slabs_.back();
  free_slabs_.pop_back();
  size_class.slab_indices.push_back(slab);
  size_class.live_slabs++;
  // Carve slots for the whole slab into the free list.
  const uint64_t base = slab * kSlabSize;
  const uint32_t slots_per_slab =
      static_cast<uint32_t>(kSlabSize / size_class.slot_size);
  for (uint32_t s = 0; s < slots_per_slab; ++s) {
    size_class.free_slots.push_back(base + s * size_class.slot_size);
  }
  slab_live_[static_cast<size_t>(slab)] = 0;
  return true;
}

void SegmentAllocator::ReleaseSlab(SizeClass& size_class, size_t slab_pos) {
  const uint64_t slab = size_class.slab_indices[slab_pos];
  size_class.slab_indices[slab_pos] = size_class.slab_indices.back();
  size_class.slab_indices.pop_back();
  size_class.live_slabs--;
  std::lock_guard<std::mutex> pool_guard(slab_pool_mutex_);
  free_slabs_.push_back(slab);
}

std::optional<uint64_t> SegmentAllocator::Allocate(uint32_t length) {
  if (length == 0 || length > kSlabSize) return std::nullopt;
  SizeClass& size_class = *classes_[ClassFor(length)];
  std::lock_guard<std::mutex> guard(size_class.mutex);
  if (size_class.free_slots.empty() && !AcquireSlab(size_class)) {
    return std::nullopt;  // segment full for this class (and no free slabs)
  }
  ABSL_DCHECK(!size_class.free_slots.empty());
  const uint64_t offset = size_class.free_slots.back();
  size_class.free_slots.pop_back();
  const size_t slab = static_cast<size_t>(offset / kSlabSize);
  ++slab_live_[slab];
  allocated_bytes_.fetch_add(size_class.slot_size, std::memory_order_relaxed);
  return offset;
}

void SegmentAllocator::Free(uint64_t offset, uint32_t length) {
  if (length == 0 || length > kSlabSize) return;
  SizeClass& size_class = *classes_[ClassFor(length)];
  std::lock_guard<std::mutex> guard(size_class.mutex);
  const size_t slab = static_cast<size_t>(offset / kSlabSize);
  if (slab >= slab_count_) return;  // defensive: out of range
  if (slab_live_[slab] == 0) {
    // Double-free guard: ignore frees of inactive slabs.
    ABSL_LOG_IF(WARNING, true) << "free of inactive slab offset=" << offset;
    return;
  }
  --slab_live_[slab];
  size_class.free_slots.push_back(offset);
  allocated_bytes_.fetch_sub(size_class.slot_size, std::memory_order_relaxed);
  // Release fully-free slabs back to the pool so other classes can reuse
  // them (fixes the Mooncake never-release-slab fragmentation issue).
  if (slab_live_[slab] == 0) {
    for (size_t pos = 0; pos < size_class.slab_indices.size(); ++pos) {
      if (size_class.slab_indices[pos] == slab) {
        const uint32_t slots_per_slab =
            static_cast<uint32_t>(kSlabSize / size_class.slot_size);
        uint32_t slots_on_free = 0;
        for (uint64_t off : size_class.free_slots) {
          if (off / kSlabSize == slab) ++slots_on_free;
        }
        if (slots_on_free == slots_per_slab) {
          std::erase_if(size_class.free_slots, [slab](uint64_t off) {
            return off / kSlabSize == slab;
          });
          ReleaseSlab(size_class, pos);
        }
        break;
      }
    }
  }
}

void SegmentAllocator::FreeSlotHistogram(std::vector<uint32_t>& out) const {
  out.assign(kClassCount, 0);
  for (size_t c = 0; c < kClassCount; ++c) {
    std::lock_guard<std::mutex> guard(classes_[c]->mutex);
    out[c] = static_cast<uint32_t>(classes_[c]->free_slots.size());
  }
}

}  // namespace omnikv::meta
