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

#ifndef OMNIKV_META_SEGMENT_ALLOCATOR_H_
#define OMNIKV_META_SEGMENT_ALLOCATOR_H_

#include <array>
#include <cstdint>
#include <mutex>
#include <optional>
#include <vector>

#include "omnikv/core/status.h"

namespace omnikv::meta {

/// \brief Slab-based segregated size-class allocator over a worker-owned
///        memory segment, addressed by offsets.
/// \details
/// The master owns allocation *metadata only*; the bytes live in a worker
/// process (docs/architecture.md §3.6). Consequently this allocator hands
/// out offsets relative to the segment base — it never dereferences
/// anything, and the wire never carries raw addresses
/// (docs/correctness.md G8).
///
/// Layout: the segment is divided into slabs of `kSlabSize` (4 MiB). Each
/// slab is dedicated to one size class on first use and carved into fixed
/// slots. Freed slots return to their class free-list; a slab whose live
/// count drops to zero returns to the free-slab pool (unlike the Mooncake
/// reference, which never releases slabs — evidence register §5). Classes
/// follow a ~1.25 ratio from `kMinClassSize` to `kSlabSize`; the worst-case
/// internal fragmentation just above a class boundary is therefore ~25%,
/// traded for O(1) allocate/free and exact accounting of class-rounded
/// bytes (fixes the accounting defect MC-§7.15).
///
/// Thread-safety: safe for concurrent use; each size class has its own
/// mutex, so distinct classes never contend (docs/concurrency.md §2).
/// Lock ordering: only one class mutex is ever held at a time; the slab
/// pool mutex is taken only when a class needs a new slab or releases one.
///
/// \see docs/memory-management.md §2
class SegmentAllocator {
 public:
  /// \brief Constructs an allocator over `[0, size)` offsets.
  /// \param[in] segment_size total segment size in bytes; must be a
  ///            multiple of `kSlabSize`.
  /// \pre `segment_size % kSlabSize == 0`
  /// \post capacity() == segment_size
  explicit SegmentAllocator(uint64_t segment_size);

  /// \brief Allocates a slot of at least `length` bytes.
  /// \param[in] length requested bytes; must be in
  ///            `[1, kSlabSize]` (larger values are split into slices by
  ///            the caller per protocol.md §2).
  /// \return the offset of the slot on success; `std::nullopt` when the
  ///         segment has no capacity for the request (caller maps this to
  ///         `ErrorCode::kNoCapacity` and may trigger eviction).
  /// \note Blocking: takes at most one class mutex and briefly the slab
  ///       pool mutex on slow path. Never allocates heap memory on the
  ///       fast path (free-list pop).
  std::optional<uint64_t> Allocate(uint32_t length);

  /// \brief Returns a previously allocated slot to its class.
  /// \param[in] offset slot offset returned by Allocate
  /// \param[in] length the *requested* length used at allocation time
  ///            (determines the size class).
  /// \retval true slot freed (or unknown offset ignored defensively).
  /// \note Idempotent for double-free within the same generation of the
  ///       segment: the master frees each live handle exactly once; a
  ///       stale double-free is masked because the offset simply re-enters
  ///       the free list (bounded by segment capacity).
  void Free(uint64_t offset, uint32_t length);

  /// \brief Reports class-rounded bytes currently allocated.
  /// \return allocated bytes (rounded to size classes), not raw requested
  ///         bytes — the number capacity decisions use.
  [[nodiscard]] uint64_t allocated_bytes() const noexcept {
    return allocated_bytes_.load(std::memory_order_relaxed);
  }

  /// \brief Reports the segment capacity in bytes.
  [[nodiscard]] uint64_t capacity_bytes() const noexcept {
    return segment_size_;
  }

  /// \brief Reports class-rounded free bytes (capacity - allocated).
  [[nodiscard]] uint64_t free_bytes() const noexcept {
    return segment_size_ - allocated_bytes();
  }

  /// \brief Number of free slots per size class (index-aligned with
  ///        SizeClassCount()).
  /// \param[out] out filled with per-class free slot counts.
  void FreeSlotHistogram(std::vector<uint32_t>& out) const;

  /// \brief Slab size in bytes; every segment and allocation class
  ///        boundary is derived from it.
  static constexpr uint64_t kSlabSize = 4ULL << 20;

  /// \brief Smallest class size in bytes.
  static constexpr uint32_t kMinClassSize = 64;

  /// \brief Number of size classes.
  /// \details Classes anchor every power of two from 64 B to kSlabSize
  /// (common KV slice sizes get zero internal fragmentation) with three
  /// 1.25-ratio intermediates between consecutive anchors; 16 anchors
  /// yield 64 classes plus the final whole-slab class.
  static constexpr size_t kClassCount = 65;

  /// \brief Returns the class index for a given length.
  /// \param[in] length requested allocation length (1..kSlabSize)
  /// \return class index; kClassCount-1 for the largest class.
  static size_t ClassFor(uint32_t length) noexcept;

  /// \brief Returns the slot size of a class.
  /// \param[in] class_index index in [0, kClassCount)
  /// \pre `class_index < kClassCount`
  static uint32_t ClassSize(size_t class_index) noexcept;

 private:
  struct SizeClass {
    mutable std::mutex mutex;
    const uint32_t slot_size;
    std::vector<uint64_t> free_slots;             // offsets of free slots
    std::vector<uint64_t> slab_indices;           // slabs owned by class
    uint32_t live_slabs{0};
    SizeClass(uint32_t slot) : slot_size(slot) {}
  };

  /// \brief Takes a free slab for a class (slow path).
  /// \param[in] size_class class acquiring a slab
  /// \retval true slab acquired; the class may carve slots.
  /// \note Caller must hold size_class.mutex.
  bool AcquireSlab(SizeClass& size_class);

  /// \brief Releases a fully-free slab back to the pool.
  /// \note Caller must hold size_class.mutex; takes slab_pool_mutex_.
  void ReleaseSlab(SizeClass& size_class, size_t slab_pos);

  const uint64_t segment_size_;
  const uint64_t slab_count_;

  std::mutex slab_pool_mutex_;
  std::vector<uint64_t> free_slabs_;                // slab indices

  std::array<std::unique_ptr<SizeClass>, kClassCount> classes_;
  /// Live slots per slab. Guarded by the owning SizeClass's mutex (a slab
  /// belongs to exactly one class at any time; pool transitions happen
  /// under the class mutex + slab_pool_mutex_).
  std::vector<uint32_t> slab_live_;

  std::atomic<uint64_t> allocated_bytes_{0};
};

}  // namespace omnikv::meta

#endif  // OMNIKV_META_SEGMENT_ALLOCATOR_H_
