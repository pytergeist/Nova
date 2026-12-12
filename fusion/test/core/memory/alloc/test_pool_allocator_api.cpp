#include <cstddef>
#include <gtest/gtest.h>
#include <vector>

#include "Fusion/core/memory/alloc/AllocTypes.h"
#include "Fusion/core/memory/alloc/FUAllocator.h"
#include "Fusion/core/memory/alloc/Pool.h"
#include "alloc_test_helpers.h"

namespace {
class FUAllocatorTest : public ::testing::Test {
 protected:
   FUAllocator alloc;
};
} // namespace

TEST_F(FUAllocatorTest, allocation_returns_non_null) {
   const void *ptr = alloc.allocate(alloc_test::kSmallBlock, kDefaultAlignment);
   ASSERT_NE(ptr, nullptr);
}

TEST_F(FUAllocatorTest, zero_size_allocation_succeeds) {
   const void *ptr = alloc.allocate(0, kDefaultAlignment);
   ASSERT_NE(ptr, nullptr);
}

TEST_F(FUAllocatorTest, deallocation_null_ptr_does_nothing) {
   EXPECT_NO_THROW(alloc.deallocate(nullptr));
}

TEST_F(FUAllocatorTest, allocated_chunk_is_marked_in_use) {
   const void *ptr = alloc.allocate(alloc_test::kSmallBlock, kDefaultAlignment);
   ASSERT_NE(ptr, nullptr);

   const std::optional<Chunk> chunk = alloc_test::find_chunk(alloc, ptr);
   if (!chunk.has_value()) {
      FAIL() << "no chunk found for allocated pointer";
   }
   EXPECT_TRUE(chunk->in_use);
   EXPECT_EQ(chunk->requested_size, 64);
}

TEST_F(FUAllocatorTest, exact_power_of_two_request_keeps_requested_size) {
   const void *ptr = alloc.allocate(alloc_test::kLargeBlock, kDefaultAlignment);
   ASSERT_NE(ptr, nullptr);

   const std::optional<Chunk> chunk = alloc_test::find_chunk(alloc, ptr);
   if (!chunk.has_value()) {
      FAIL() << "no chunk found for allocated pointer";
   }
   EXPECT_TRUE(chunk->in_use);
   EXPECT_EQ(chunk->requested_size, 128);
}

TEST_F(FUAllocatorTest, non_power_of_two_request_rounds_up) {
   const void *ptr = alloc.allocate(alloc_test::kOddSize, kDefaultAlignment);
   ASSERT_NE(ptr, nullptr);

   const std::optional<Chunk> chunk = alloc_test::find_chunk(alloc, ptr);
   if (!chunk.has_value()) {
      FAIL() << "no chunk found for allocated pointer";
   }
   EXPECT_TRUE(chunk->in_use);
   EXPECT_EQ(chunk->size, alloc_test::kLargeBlock);
   EXPECT_EQ(chunk->requested_size, alloc_test::kOddSize);
}

TEST_F(FUAllocatorTest, deallocate_marks_chunks_as_free) {
   void *ptr = alloc.allocate(alloc_test::kOddSize, kDefaultAlignment);
   ASSERT_NE(ptr, nullptr);

   alloc.deallocate(ptr);

   const std::optional<Chunk> chunk = alloc_test::find_chunk(alloc, ptr);
   if (!chunk.has_value()) {
      FAIL() << "no chunk found for allocated pointer";
   }
   EXPECT_FALSE(chunk->in_use);
   EXPECT_EQ(chunk->requested_size, 0);
}

TEST_F(FUAllocatorTest, reuses_freed_chunk_for_same_size_allocation) {
   void *ptr1 = alloc.allocate(alloc_test::kSmallBlock, kDefaultAlignment);
   ASSERT_NE(ptr1, nullptr);

   alloc.deallocate(ptr1);

   const void *ptr2 =
       alloc.allocate(alloc_test::kSmallBlock, kDefaultAlignment);
   ASSERT_NE(ptr2, nullptr);
   EXPECT_EQ(ptr1, ptr2);
}

TEST_F(FUAllocatorTest, deallocating_foreign_pointer_throws) {
   int x = 0;
   EXPECT_THROW(alloc.deallocate(&x), std::runtime_error);
}

TEST_F(FUAllocatorTest, double_free_throws) {
   void *ptr = alloc.allocate(alloc_test::kSmallBlock, kDefaultAlignment);
   ASSERT_NE(ptr, nullptr);

   alloc.deallocate(ptr);

   EXPECT_THROW(alloc.deallocate(ptr), std::runtime_error);
}
