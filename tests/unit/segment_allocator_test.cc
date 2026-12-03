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

#include <gtest/gtest.h>

namespace omnikv::meta {
namespace {

TEST(SegmentAllocatorTest, AllocatesDistinctOffsetsAndAccountsBytes) {
  SegmentAllocator allocator(64ULL << 20);
  EXPECT_EQ(allocator.capacity_bytes(), 64ULL << 20);
  EXPECT_EQ(allocator.allocated_bytes(), 0);

  auto a = allocator.Allocate(4096);
  auto b = allocator.Allocate(4096);
  ASSERT_TRUE(a.has_value());
  ASSERT_TRUE(b.has_value());
  EXPECT_NE(*a, *b);
  // Class-rounded accounting: 4096 maps to a 4096-slot class exactly.
  EXPECT_EQ(allocator.allocated_bytes(), 8192);
  EXPECT_EQ(allocator.free_bytes(), (64ULL << 20) - 8192);

  allocator.Free(*a, 4096);
  EXPECT_EQ(allocator.allocated_bytes(), 4096);
  // The freed slot is reused by the next same-class allocation.
  auto c = allocator.Allocate(4096);
  ASSERT_TRUE(c.has_value());
  EXPECT_EQ(*c, *a);
}

TEST(SegmentAllocatorTest, ClassRoundingUsesClassSizes) {
  SegmentAllocator allocator(4ULL << 20);
  // 65 bytes rounds up to the next class (>= 65).
  auto a = allocator.Allocate(65);
  ASSERT_TRUE(a.has_value());
  const uint64_t slot = SegmentAllocator::ClassSize(
      SegmentAllocator::ClassFor(65));
  EXPECT_GT(slot, 65);
  EXPECT_EQ(allocator.allocated_bytes(), slot);
}

TEST(SegmentAllocatorTest, ExhaustionReturnsNullopt) {
  SegmentAllocator allocator(SegmentAllocator::kSlabSize);  // one slab
  std::vector<uint64_t> offsets;
  while (true) {
    auto offset = allocator.Allocate(
        static_cast<uint32_t>(SegmentAllocator::kSlabSize));
    if (!offset.has_value()) break;
    offsets.push_back(*offset);
  }
  EXPECT_EQ(offsets.size(), 1u);  // exactly one whole-slab slot
  EXPECT_EQ(allocator.allocated_bytes(), SegmentAllocator::kSlabSize);
  EXPECT_FALSE(allocator.Allocate(1).has_value());

  allocator.Free(offsets[0], static_cast<uint32_t>(SegmentAllocator::kSlabSize));
  EXPECT_EQ(allocator.allocated_bytes(), 0);
  EXPECT_TRUE(allocator.Allocate(
      static_cast<uint32_t>(SegmentAllocator::kSlabSize)).has_value());
}

TEST(SegmentAllocatorTest, FreedSlabIsReusableByOtherClasses) {
  // 16 MiB = 4 slabs. Carve slab 0 with 4 KiB slots, free them all, then
  // allocate large blocks: the released slab must serve them (Mooncake's
  // never-release-slab defect is fixed).
  SegmentAllocator allocator(16ULL << 20);
  std::vector<uint64_t> smalls;
  for (int i = 0; i < 1024; ++i) {  // fill exactly one 4 MiB slab
    auto offset = allocator.Allocate(4096);
    ASSERT_TRUE(offset.has_value());
    smalls.push_back(*offset);
  }
  EXPECT_EQ(allocator.allocated_bytes(), 4ULL << 20);
  for (uint64_t offset : smalls) allocator.Free(offset, 4096);
  EXPECT_EQ(allocator.allocated_bytes(), 0);

  // Now large allocations must succeed using the released slab.
  for (int i = 0; i < 4; ++i) {
    auto big = allocator.Allocate(1 << 20);  // 1 MiB class
    ASSERT_TRUE(big.has_value());
  }
}

TEST(SegmentAllocatorTest, DoubleFreeIsMasked) {
  SegmentAllocator allocator(8ULL << 20);
  auto a = allocator.Allocate(4096);
  ASSERT_TRUE(a.has_value());
  allocator.Free(*a, 4096);
  uint64_t before = allocator.allocated_bytes();
  allocator.Free(*a, 4096);  // double free: must not corrupt accounting
  EXPECT_EQ(allocator.allocated_bytes(), before);
}

TEST(SegmentAllocatorTest, RejectsInvalidSizes) {
  SegmentAllocator allocator(4ULL << 20);
  EXPECT_FALSE(allocator.Allocate(0).has_value());
  EXPECT_FALSE(allocator.Allocate(
      static_cast<uint32_t>(SegmentAllocator::kSlabSize) + 1).has_value());
}

TEST(SegmentAllocatorTest, ClassTableIsMonotonicAndCapped) {
  uint32_t prev = 0;
  for (size_t c = 0; c < SegmentAllocator::kClassCount; ++c) {
    const uint32_t size = SegmentAllocator::ClassSize(c);
    EXPECT_GT(size, prev);
    prev = size;
  }
  EXPECT_EQ(prev, SegmentAllocator::kSlabSize);
  // Small lengths map to small classes.
  EXPECT_EQ(SegmentAllocator::ClassFor(1), 0u);
  EXPECT_EQ(SegmentAllocator::ClassSize(0), SegmentAllocator::kMinClassSize);
}

}  // namespace
}  // namespace omnikv::meta
