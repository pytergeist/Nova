#include <gtest/gtest.h>

#include <cstddef>
#include <exception>
#include <vector>

#include "Fusion/core/memory/alloc/ArenaPool.h"

namespace {
constexpr std::size_t kBytes = 64;
constexpr Alignment kAlignment{64};
} // namespace

TEST(ArenaPoolTest, starts_with_no_arenas) {
   const ArenaPool pool;

   EXPECT_EQ(pool.arena_count(), 0U);
   EXPECT_EQ(pool.active_count(), 0U);
}

TEST(ArenaPoolTest, simultaneous_acquisitions_return_distinct_arenas) {
   ArenaPool pool;

   ArenaAllocator &first = pool.acquire();
   ArenaAllocator &second = pool.acquire();

   EXPECT_NE(&first, &second);
   EXPECT_EQ(pool.arena_count(), 2U);
   EXPECT_EQ(pool.active_count(), 2U);

   // A general-purpose pool permits release in a non-LIFO order.
   pool.release(first);
   EXPECT_EQ(pool.active_count(), 1U);

   ArenaAllocator &reused = pool.acquire();
   EXPECT_EQ(&reused, &first);
   EXPECT_EQ(pool.active_count(), 2U);

   // Reacquiring first must mark it in use again.
   ArenaAllocator &third = pool.acquire();
   EXPECT_NE(&third, &first);
   EXPECT_NE(&third, &second);
   EXPECT_EQ(pool.arena_count(), 3U);
   EXPECT_EQ(pool.active_count(), 3U);

   pool.release(second);
   pool.release(third);
   pool.release(reused);
   EXPECT_EQ(pool.active_count(), 0U);
   EXPECT_EQ(pool.arena_count(), 3U);
}

TEST(ArenaPoolTest, release_rewinds_arena_and_retains_backing_blocks) {
   ArenaPool pool;
   ArenaAllocator &arena = pool.acquire();

   void *p = arena.allocate(kBytes, kAlignment);
   const std::size_t blocks = arena.block_count();
   const std::size_t capacity = arena.capacity_bytes();
   ASSERT_GT(arena.used_bytes(), 0U);
   ASSERT_GT(capacity, 0U);
   arena.deallocate(p);

   pool.release(arena);

   EXPECT_EQ(pool.active_count(), 0U);
   EXPECT_EQ(pool.arena_count(), 1U);
   EXPECT_EQ(arena.live_allocations(), 0U);
   EXPECT_EQ(arena.used_bytes(), 0U);
   EXPECT_EQ(arena.block_count(), blocks);
   EXPECT_EQ(arena.capacity_bytes(), capacity);

   ArenaAllocator &reused = pool.acquire();
   EXPECT_EQ(&reused, &arena);
   EXPECT_EQ(pool.active_count(), 1U);
   void *again = reused.allocate(kBytes, kAlignment);
   EXPECT_EQ(again, p);
   EXPECT_EQ(reused.capacity_bytes(), capacity);
   reused.deallocate(again);
   pool.release(reused);
}

TEST(ArenaPoolTest, releasing_foreign_arena_throws_without_changing_pool) {
   ArenaPool pool;
   ArenaAllocator &owned = pool.acquire();
   ArenaAllocator foreign;

   EXPECT_THROW(pool.release(foreign), std::exception);
   EXPECT_EQ(pool.active_count(), 1U);
   EXPECT_EQ(pool.arena_count(), 1U);

   pool.release(owned);
   EXPECT_EQ(pool.active_count(), 0U);
}

TEST(ArenaPoolTest, double_release_throws_without_changing_pool) {
   ArenaPool pool;
   ArenaAllocator &arena = pool.acquire();
   pool.release(arena);

   EXPECT_THROW(pool.release(arena), std::exception);
   EXPECT_EQ(pool.active_count(), 0U);
   EXPECT_EQ(pool.arena_count(), 1U);

   ArenaAllocator &reused = pool.acquire();
   EXPECT_EQ(&reused, &arena);
   pool.release(reused);
}

TEST(ArenaPoolTest,
     release_with_live_allocations_throws_and_can_be_retried) {
   ArenaPool pool;
   ArenaAllocator &first = pool.acquire();
   void *p = first.allocate(kBytes, kAlignment);
   const std::size_t used = first.used_bytes();

   EXPECT_THROW(pool.release(first), std::exception);
   EXPECT_EQ(pool.active_count(), 0U);
   EXPECT_EQ(pool.retired_count(), 1U);
   EXPECT_EQ(first.live_allocations(), 1U);
   EXPECT_EQ(first.used_bytes(), used);

   ArenaAllocator &second = pool.acquire();
   EXPECT_NE(&second, &first);
   EXPECT_EQ(pool.active_count(), 1U);
   EXPECT_EQ(pool.retired_count(), 1U);
   EXPECT_EQ(pool.arena_count(), 2U);

   first.deallocate(p);

   EXPECT_NO_THROW(pool.release(first));
   EXPECT_EQ(first.used_bytes(), 0U);
   EXPECT_EQ(pool.active_count(), 1U);
   EXPECT_EQ(pool.retired_count(), 0U);

   ArenaAllocator &reused = pool.acquire();
   EXPECT_EQ(&reused, &first);
   EXPECT_EQ(pool.arena_count(), 2U);
   EXPECT_EQ(pool.active_count(), 2U);

   pool.release(reused);
   pool.release(second);

   EXPECT_EQ(pool.active_count(), 0U);
   EXPECT_EQ(pool.retired_count(), 0U);
}

TEST(ArenaPoolTest, arena_addresses_remain_stable_when_pool_grows) {
   ArenaPool pool;
   ArenaAllocator &first = pool.acquire();
   auto *p = static_cast<std::byte *>(first.allocate(kBytes, kAlignment));
   constexpr std::byte marker{0x42};
   p[0] = marker;

   std::vector<ArenaAllocator *> others;
   constexpr std::size_t kAdditionalArenas = 64;
   for (std::size_t i = 0; i < kAdditionalArenas; ++i) {
      ArenaAllocator &arena = pool.acquire();
      EXPECT_NE(&arena, &first);
      others.push_back(&arena);
   }

   EXPECT_EQ(pool.arena_count(), kAdditionalArenas + 1);
   EXPECT_EQ(first.live_allocations(), 1U);
   EXPECT_EQ(p[0], marker);

   // The original allocator reference remains valid after vector growth.
   first.deallocate(p);
   EXPECT_NO_THROW(pool.release(first));
   for (ArenaAllocator *arena : others) {
      pool.release(*arena);
   }
   EXPECT_EQ(pool.active_count(), 0U);
}

TEST(ArenaPoolTest, repeated_nested_acquisitions_do_not_grow_reserved_capacity) {
   ArenaPool pool;
   ArenaAllocator &outer = pool.acquire();
   auto *outer_data =
       static_cast<std::byte *>(outer.allocate(kBytes, kAlignment));
   constexpr std::byte marker{0x42};
   outer_data[0] = marker;
   const std::size_t outer_used = outer.used_bytes();
   const std::size_t outer_capacity = outer.capacity_bytes();

   // Warm up the inner arena, then retain its backing blocks.
   ArenaAllocator &inner = pool.acquire();
   void *warm = inner.allocate(kBytes, kAlignment);
   inner.deallocate(warm);
   const std::size_t inner_capacity = inner.capacity_bytes();
   const std::size_t inner_blocks = inner.block_count();
   pool.release(inner);

   constexpr int kIterations = 1000;
   for (int i = 0; i < kIterations; ++i) {
      SCOPED_TRACE(i);
      ArenaAllocator &next = pool.acquire();
      EXPECT_EQ(&next, &inner);
      EXPECT_EQ(next.used_bytes(), 0U);
      void *p = next.allocate(kBytes, kAlignment);
      next.deallocate(p);
      pool.release(next);

      EXPECT_EQ(pool.active_count(), 1U);
      EXPECT_EQ(pool.arena_count(), 2U);
      EXPECT_EQ(next.used_bytes(), 0U);
      EXPECT_EQ(next.capacity_bytes(), inner_capacity);
      EXPECT_EQ(next.block_count(), inner_blocks);
      EXPECT_EQ(outer.used_bytes(), outer_used);
      EXPECT_EQ(outer.capacity_bytes(), outer_capacity);
      EXPECT_EQ(outer.live_allocations(), 1U);
      EXPECT_EQ(outer_data[0], marker);
   }

   outer.deallocate(outer_data);
   pool.release(outer);
   EXPECT_EQ(pool.active_count(), 0U);
   EXPECT_EQ(outer.used_bytes(), 0U);
}
