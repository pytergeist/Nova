#include <gtest/gtest.h>

#include <array>
#include <cstddef>

#include "Fusion/core/memory/alloc/FUAllocator.h"
#include "alloc_test_helpers.h"

using alloc_test::is_aligned;

namespace {
constexpr std::size_t kPoolSize = 4096;
constexpr Alignment kPageAlignment{4096};
constexpr Alignment kSmallAlignment{16};

// Leaves one free region of kPoolSize bytes for later requests to split.
void warm_up(FUAllocator &alloc, const Alignment alignment) {
   alloc.deallocate(alloc.allocate(kPoolSize, alignment));
}
} // namespace

TEST(FUAllocatorAlignmentTest, sub_minimum_request_does_not_misalign_the_next) {
   FUAllocator alloc;
   warm_up(alloc, kDefaultAlignment);
   for (const std::size_t size : {1U, 4U, 40U, 63U}) {
      EXPECT_TRUE(is_aligned(alloc.allocate(size, kDefaultAlignment),
                             kDefaultAlignment));
   }
}

TEST(FUAllocatorAlignmentTest, over_aligned_request_skips_unsuitable_chunks) {
   FUAllocator alloc;
   warm_up(alloc, kDefaultAlignment);
   // Offset the remaining free space so it cannot be page aligned throughout.
   alloc.allocate(alloc_test::kSmallBlock, kDefaultAlignment);
   for (int i = 0; i < 4; ++i) {
      EXPECT_TRUE(
          is_aligned(alloc.allocate(alloc_test::kSmallBlock, kPageAlignment),
                     kPageAlignment));
   }
}

TEST(FUAllocatorAlignmentTest, region_grown_for_small_alignment_is_reusable) {
   FUAllocator alloc;
   warm_up(alloc, kSmallAlignment);
   EXPECT_TRUE(is_aligned(alloc.allocate(kPoolSize, kDefaultAlignment),
                          kDefaultAlignment));
   EXPECT_EQ(alloc.stats().region_count, 1U);
}

TEST(FUAllocatorCoalesceTest, interleaved_frees_restore_the_whole_region) {
   FUAllocator alloc;
   constexpr std::size_t kRegion = 256;
   void *region = alloc.allocate(kRegion, kDefaultAlignment);
   alloc.deallocate(region);

   std::array<void *, 4> blocks{};
   for (void *&block : blocks) {
      block = alloc.allocate(alloc_test::kSmallBlock, kDefaultAlignment);
   }
   for (const std::size_t i : {0U, 2U, 1U, 3U}) {
      alloc.deallocate(blocks.at(i));
   }

   EXPECT_EQ(alloc.allocate(kRegion, kDefaultAlignment), region);
   EXPECT_EQ(alloc.stats().region_count, 1U);
}
