#include <gtest/gtest.h>

#include <cstdint>
#include <stdexcept>

#include "Fusion/core/memory/alloc/AllocContext.h"
#include "Fusion/core/memory/alloc/ArenaAllocator.h"
#include "Fusion/core/memory/storage/TensorBuffer.hpp"

namespace {
constexpr std::size_t kSmallBlock = 256;
constexpr Alignment kAlign16{16};
constexpr Alignment kAlign128{128};

bool is_aligned(const void *p, std::size_t a) {
   return (reinterpret_cast<std::uintptr_t>(p) % a) == 0;
}
} // namespace

TEST(ArenaAllocatorTest, defaults_are_one_mib_doubling) {
   const ArenaOptions opts{};
   EXPECT_EQ(opts.initial_block_bytes, std::size_t{1} << 20);
   EXPECT_EQ(opts.growth_factor, 2);
}

TEST(ArenaAllocatorTest, no_blocks_until_first_allocation) {
   const ArenaAllocator arena;
   EXPECT_EQ(arena.block_count(), 0);
   EXPECT_EQ(arena.capacity_bytes(), 0);
}

TEST(ArenaAllocatorTest, allocations_are_aligned_and_disjoint) {
   ArenaAllocator arena({.initial_block_bytes = kSmallBlock});
   void *a = arena.allocate(10, kAlign16);
   void *b = arena.allocate(10, kAlign16);
   void *c = arena.allocate(10, kAlign128);

   EXPECT_TRUE(is_aligned(a, 16));
   EXPECT_TRUE(is_aligned(b, 16));
   EXPECT_TRUE(is_aligned(c, 128));
   EXPECT_GE(static_cast<std::byte *>(b) - static_cast<std::byte *>(a), 10);
   EXPECT_GT(c, b);
   EXPECT_EQ(arena.live_allocations(), 3);
   EXPECT_EQ(arena.block_count(), 1);

   arena.deallocate(a);
   arena.deallocate(b);
   arena.deallocate(c);
}

TEST(ArenaAllocatorTest, grows_by_doubling_when_block_is_full) {
   ArenaAllocator arena({.initial_block_bytes = kSmallBlock});
   void *a = arena.allocate(200, kAlign16);
   void *b = arena.allocate(200, kAlign16); // does not fit in block 0
   EXPECT_EQ(arena.block_count(), 2);
   EXPECT_EQ(arena.capacity_bytes(), kSmallBlock + (2 * kSmallBlock));
   arena.deallocate(a);
   arena.deallocate(b);
}

TEST(ArenaAllocatorTest, oversized_request_gets_a_block_big_enough) {
   ArenaAllocator arena({.initial_block_bytes = kSmallBlock});
   constexpr std::size_t kBig = 10'000;
   void *p = arena.allocate(kBig, kAlign128);
   EXPECT_TRUE(is_aligned(p, 128));
   EXPECT_EQ(arena.block_count(), 1);
   EXPECT_GE(arena.capacity_bytes(), kBig);
   arena.deallocate(p);
}

TEST(ArenaAllocatorTest, deallocate_only_decrements_live_count) {
   ArenaAllocator arena({.initial_block_bytes = kSmallBlock});
   void *p = arena.allocate(64, kAlign16);
   const std::size_t used = arena.used_bytes();
   arena.deallocate(p);
   EXPECT_EQ(arena.live_allocations(), 0);
   EXPECT_EQ(arena.used_bytes(), used); // memory is not reclaimed until reset
}

TEST(ArenaAllocatorTest, deallocate_without_live_allocations_throws) {
   ArenaAllocator arena({.initial_block_bytes = kSmallBlock});
   void *p = arena.allocate(8, kAlign16);
   arena.deallocate(p);
   EXPECT_THROW(arena.deallocate(p), std::exception);
}

TEST(ArenaAllocatorTest, reset_with_live_allocations_throws) {
   ArenaAllocator arena({.initial_block_bytes = kSmallBlock});
   void *p = arena.allocate(8, kAlign16);
   EXPECT_THROW(arena.reset(), std::exception);
   arena.deallocate(p);
   EXPECT_NO_THROW(arena.reset());
}

TEST(ArenaAllocatorTest, reset_rewinds_and_keeps_blocks_for_reuse) {
   ArenaAllocator arena({.initial_block_bytes = kSmallBlock});
   void *first = arena.allocate(200, kAlign16);
   void *second = arena.allocate(200, kAlign16);
   arena.deallocate(first);
   arena.deallocate(second);
   const std::size_t blocks = arena.block_count();
   const std::size_t capacity = arena.capacity_bytes();

   arena.reset();
   EXPECT_EQ(arena.used_bytes(), 0);

   // Same workload again: identical addresses, no new blocks.
   void *again_first = arena.allocate(200, kAlign16);
   void *again_second = arena.allocate(200, kAlign16);
   EXPECT_EQ(again_first, first);
   EXPECT_EQ(again_second, second);
   EXPECT_EQ(arena.block_count(), blocks);
   EXPECT_EQ(arena.capacity_bytes(), capacity);
   arena.deallocate(again_first);
   arena.deallocate(again_second);
}

TEST(ArenaAllocatorTest, works_as_scoped_allocator_for_buffers) {
   ArenaAllocator arena({.initial_block_bytes = kSmallBlock});
   {
      const fusion::alloc::AllocScope scope(arena);
      const TensorBuffer buf = TensorBuffer::allocate_elements<float>(8);
      EXPECT_EQ(buf.allocator(), &arena);
      EXPECT_EQ(arena.live_allocations(), 1);
   }
   EXPECT_EQ(arena.live_allocations(), 0);
   EXPECT_NO_THROW(arena.reset());
}
