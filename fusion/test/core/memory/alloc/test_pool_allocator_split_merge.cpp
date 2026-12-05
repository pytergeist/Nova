#include <cstddef>
#include <gtest/gtest.h>
#include <vector>

#include "Fusion/core/memory/alloc/AllocTypes.h"
#include "Fusion/core/memory/alloc/FUAllocator.h"
#include "Fusion/core/memory/alloc/Pool.h"
#include "alloc_test_helpers.h"

#include "Fusion/common/Log.hpp"

namespace {
class FUAllocatorSplitMergeTest : public ::testing::Test {
 protected:
   FUAllocator alloc;
};

const Chunk *find_chunk_by_ptr(const FUAllocator &alloc, void *ptr) {
   for (const auto &chunk : alloc.chunks()) {
      if (chunk.ptr == ptr && chunk.size > 0) {
         return &chunk;
      }
   }
   return nullptr;
}
} // namespace

TEST_F(FUAllocatorSplitMergeTest,
       allocation_splits_chunk_when_remainder_is_large_enough) {
   const void *ptr1 =
       alloc.allocate(alloc_test::kLargeBlock, kDefaultAlignment);
   ASSERT_NE(ptr1, nullptr);

   const void *ptr2 =
       alloc.allocate(alloc_test::kSmallBlock, kDefaultAlignment);
   ASSERT_NE(ptr2, nullptr);

   int live_chunk_count = 0;
   int free_chunk_count = 0;
   for (const Chunk &chunk : alloc.chunks()) {
      if (chunk.in_use) {
         live_chunk_count++;
      } else {
         free_chunk_count++;
      }
   }

   EXPECT_EQ(live_chunk_count, 2);
   EXPECT_EQ(free_chunk_count, 1);
}

TEST_F(FUAllocatorSplitMergeTest,
       allocation_does_not_split_when_remainder_too_small) {
   const void *ptr1 = alloc.allocate(alloc_test::kTinySize, kDefaultAlignment);
   ASSERT_NE(ptr1, nullptr);

   int nonzero_chunks = 0;
   for (const Chunk &chunk : alloc.chunks()) {
      if (chunk.size > 0) {
         nonzero_chunks++;
      }
   }

   EXPECT_EQ(nonzero_chunks, 1);
}

TEST_F(FUAllocatorSplitMergeTest,
       freeing_chunk_can_merge_with_next_free_chunk) {
   const void *p1 = alloc.allocate(alloc_test::kLargeBlock, kDefaultAlignment);
   ASSERT_NE(p1, nullptr);

   void *p2 = alloc.allocate(alloc_test::kSmallBlock, kDefaultAlignment);
   ASSERT_NE(p2, nullptr);

   alloc.deallocate(p2);

   bool found_free_128 = false;
   for (const auto &chunk : alloc.chunks()) {
      if (chunk.size == alloc_test::kLargeBlock && !chunk.in_use) {
         found_free_128 = true;
      }
   }

   EXPECT_TRUE(found_free_128);
}

TEST_F(FUAllocatorSplitMergeTest,
       freeing_chunk_can_merge_with_previous_free_chunk) {
   const void *ptr1 =
       alloc.allocate(alloc_test::kLargeBlock, kDefaultAlignment);
   ASSERT_NE(ptr1, nullptr);

   void *ptr2 = alloc.allocate(alloc_test::kSmallBlock, kDefaultAlignment);
   ASSERT_NE(ptr2, nullptr);

   void *ptr3 = alloc.allocate(alloc_test::kSmallBlock, kDefaultAlignment);
   ASSERT_NE(ptr3, nullptr);

   alloc.deallocate(ptr2);
   alloc.deallocate(ptr3);

   EXPECT_GE(alloc_test::count_free_chunks(alloc, 128), 1);
   EXPECT_EQ(alloc_test::count_free_chunks(alloc, 64), 0);
}

TEST_F(FUAllocatorSplitMergeTest,
       previous_merged_chunk_appears_in_larger_bucket) {
   const void *ptr1 =
       alloc.allocate(alloc_test::kLargeBlock, kDefaultAlignment);
   ASSERT_NE(ptr1, nullptr);

   void *ptr2 = alloc.allocate(alloc_test::kSmallBlock, kDefaultAlignment);
   ASSERT_NE(ptr2, nullptr);

   void *ptr3 = alloc.allocate(alloc_test::kSmallBlock, kDefaultAlignment);
   ASSERT_NE(ptr3, nullptr);

   alloc.deallocate(ptr2);
   alloc.deallocate(ptr3);

   const std::vector<ChunkID> free_chunks_128 = alloc.get_free_chunks(128);
   const std::vector<ChunkID> free_chunks_64 = alloc.get_free_chunks(64);
   EXPECT_FALSE(free_chunks_128.empty());
   EXPECT_TRUE(free_chunks_64.empty());
}

TEST_F(FUAllocatorSplitMergeTest, next_merged_chunk_appears_in_larger_bucket) {
   const void *ptr1 =
       alloc.allocate(alloc_test::kLargeBlock, kDefaultAlignment);
   ASSERT_NE(ptr1, nullptr);

   void *ptr2 = alloc.allocate(alloc_test::kSmallBlock, kDefaultAlignment);
   ASSERT_NE(ptr2, nullptr);

   alloc.deallocate(ptr2);

   const std::vector<ChunkID> free_chunks_128 = alloc.get_free_chunks(128);
   const std::vector<ChunkID> free_chunks_64 = alloc.get_free_chunks(64);
   EXPECT_FALSE(free_chunks_128.empty());
   EXPECT_TRUE(free_chunks_64.empty());
}

TEST_F(FUAllocatorSplitMergeTest,
       adjacent_freed_chunk_should_coalesce_regardless_of_free_order) {
   // TODO: seed allocation curr needed due to strict rounding and fitting in
   // allocator layer
   const void *seed =
       alloc.allocate(alloc_test::kLargeBlock, kDefaultAlignment);
   ASSERT_NE(seed, nullptr);

   void *ptr1 = alloc.allocate(alloc_test::kSmallBlock, kDefaultAlignment);
   ASSERT_NE(ptr1, nullptr);

   void *ptr2 = alloc.allocate(alloc_test::kSmallBlock, kDefaultAlignment);
   ASSERT_NE(ptr2, nullptr);

   alloc.deallocate(ptr2);
   alloc.deallocate(ptr1);

   int total_free = 0;
   int nonzero_free_chunks = 0;

   for (const Chunk &chunk : alloc.chunks()) {
      if (chunk.size == 0) {
         continue;
      }
      if (!chunk.in_use) {
         total_free += static_cast<int>(chunk.size);
         nonzero_free_chunks++;
      }
   }

   EXPECT_EQ(nonzero_free_chunks, 1);
   EXPECT_GE(total_free, 128);
}

TEST_F(FUAllocatorSplitMergeTest,
       adjacent_freed_chunks_should_coalesce_in_reverse_order) {
   // TODO: seed allocation curr needed due to strict rounding and fitting in
   // allocator layer
   const void *seed =
       alloc.allocate(alloc_test::kLargeBlock, kDefaultAlignment);
   ASSERT_NE(seed, nullptr);

   void *ptr1 = alloc.allocate(alloc_test::kSmallBlock, kDefaultAlignment);
   ASSERT_NE(ptr1, nullptr);

   void *ptr2 = alloc.allocate(alloc_test::kSmallBlock, kDefaultAlignment);
   ASSERT_NE(ptr2, nullptr);

   alloc.deallocate(ptr1);
   alloc.deallocate(ptr2);

   int total_free = 0;
   int nonzero_free_chunks = 0;

   for (const Chunk &chunk : alloc.chunks()) {
      if (chunk.size == 0) {
         continue;
      }
      if (!chunk.in_use) {
         total_free += static_cast<int>(chunk.size);
         nonzero_free_chunks++;
      }
   }

   EXPECT_EQ(nonzero_free_chunks, 1);
   EXPECT_GE(total_free, 128);
}
