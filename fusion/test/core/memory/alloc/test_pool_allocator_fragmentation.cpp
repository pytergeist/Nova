#include <cstddef>
#include <gtest/gtest.h>
#include <vector>

#include "Fusion/core/memory/alloc/AllocTypes.h"
#include "Fusion/core/memory/alloc/FUAllocator.h"
#include "Fusion/core/memory/alloc/Pool.h"
#include "alloc_test_helpers.h"

namespace {
class FUAllocatorFragmentationTest : public ::testing::Test {
 protected:
   FUAllocator alloc;
};
} // namespace

TEST_F(FUAllocatorFragmentationTest,
       alternating_free_pattern_leaves_fragmented_free_space) {
   std::vector<void *> ptrs;
   constexpr int kNumBlocks = 8;
   for (int i = 0; i < kNumBlocks; ++i) {
      ptrs.push_back(
          alloc.allocate(alloc_test::kSmallBlock, kDefaultAlignment));
      ASSERT_NE(ptrs.back(), nullptr);
   }

   for (int i = 0; i < kNumBlocks; i += 2) {
      alloc.deallocate(ptrs.at(i));
   }

   int free_64_chunks = 0;
   for (const auto &chunk : alloc.chunks()) {
      if (chunk.size == alloc_test::kSmallBlock && !chunk.in_use) {
         free_64_chunks++;
      }
   }

   EXPECT_GE(free_64_chunks, 4);
}

TEST_F(FUAllocatorFragmentationTest,
       free_order_should_not_affect_coalescing_outcome) {
   const void *seed =
       alloc.allocate(alloc_test::kLargeBlock, kDefaultAlignment);
   ASSERT_NE(seed, nullptr);

   void *ptr1 = alloc.allocate(alloc_test::kSmallBlock, kDefaultAlignment);
   void *ptr2 = alloc.allocate(alloc_test::kSmallBlock, kDefaultAlignment);
   ASSERT_NE(ptr1, nullptr);
   ASSERT_NE(ptr2, nullptr);

   alloc.deallocate(ptr2);
   alloc.deallocate(ptr1);

   EXPECT_EQ(alloc_test::count_free_chunks(alloc, 64), 0);
   EXPECT_EQ(alloc_test::count_free_chunks(alloc, 128), 1);
}

TEST_F(FUAllocatorFragmentationTest,
       large_allocation_reuese_coalesced_space_without_growing_pool) {
   const void *seed =
       alloc.allocate(alloc_test::kLargeBlock, kDefaultAlignment);
   ASSERT_NE(seed, nullptr);

   void *a = alloc.allocate(alloc_test::kSmallBlock, kDefaultAlignment);
   void *b = alloc.allocate(alloc_test::kSmallBlock, kDefaultAlignment);
   ASSERT_NE(a, nullptr);
   ASSERT_NE(b, nullptr);

   alloc.deallocate(a);
   alloc.deallocate(b);

   const std::size_t chunk_count_before = alloc.chunks().size();

   const void *big = alloc.allocate(alloc_test::kLargeBlock, kDefaultAlignment);
   ASSERT_NE(big, nullptr);

   const std::size_t chunk_count_after = alloc.chunks().size();

   EXPECT_EQ(chunk_count_after, chunk_count_before);
}