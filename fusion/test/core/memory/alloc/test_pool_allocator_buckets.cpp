#include <algorithm>
#include <cstddef>
#include <gtest/gtest.h>
#include <vector>

#include "Fusion/core/memory/alloc/AllocTypes.h"
#include "Fusion/core/memory/alloc/FUAllocator.h"
#include "Fusion/core/memory/alloc/Pool.h"
#include "alloc_test_helpers.h"

namespace {
class FUAllocatorBucketTest : public ::testing::Test {
 protected:
   FUAllocator alloc;
};

bool contains_id(const std::vector<ChunkID> &ids, ChunkID id) {
   return std::ranges::find(ids, id) != ids.end();
}
} // namespace

TEST_F(FUAllocatorBucketTest, freed_chunk_is_inserted_into_matching_bucket) {
   void *ptr = alloc.allocate(alloc_test::kSmallBlock, kDefaultAlignment);
   ASSERT_NE(ptr, nullptr);
   ChunkID id = kInvalidChunkID;
   for (const Chunk &chunk : alloc.chunks()) {
      if (chunk.ptr == ptr && chunk.size > 0) {
         id = chunk.chunk_id;
         break;
      }
   }
   ASSERT_NE(id, kInvalidChunkID);
   alloc.deallocate(ptr);

   const std::vector<ChunkID> free_chunks = alloc.get_free_chunks(64);
   EXPECT_TRUE(contains_id(free_chunks, id));
}

TEST_F(FUAllocatorBucketTest, reallocated_chunk_is_removed_from_free_bucket) {
   void *ptr = alloc.allocate(alloc_test::kSmallBlock, kDefaultAlignment);
   ASSERT_NE(ptr, nullptr);
   ChunkID id = kInvalidChunkID;
   for (const Chunk &chunk : alloc.chunks()) {
      if (chunk.ptr == ptr && chunk.size > 0) {
         id = chunk.chunk_id;
         break;
      }
   }
   ASSERT_NE(id, kInvalidChunkID);
   alloc.deallocate(ptr);

   const std::vector<ChunkID> free_before = alloc.get_free_chunks(64);

   const void *ptr2 =
       alloc.allocate(alloc_test::kSmallBlock, kDefaultAlignment);
   ASSERT_NE(ptr2, nullptr);

   const std::vector<ChunkID> free_after = alloc.get_free_chunks(64);

   EXPECT_FALSE(contains_id(free_after, id));
}

TEST_F(FUAllocatorBucketTest, missing_bucket_returns_empty_vector) {
   const std::vector<ChunkID> free_chunks = alloc.get_free_chunks(64);
   EXPECT_TRUE(free_chunks.empty());
}

TEST_F(FUAllocatorBucketTest, larger_free_bucket_can_satisfy_smaller_request) {
   void *ptr = alloc.allocate(alloc_test::kLargeBlock, kDefaultAlignment);
   ASSERT_NE(ptr, nullptr);

   alloc.deallocate(ptr);

   const std::vector<ChunkID> free_128_chunks = alloc.get_free_chunks(128);
   ASSERT_FALSE(free_128_chunks.empty());

   const void *sptr =
       alloc.allocate(alloc_test::kSmallBlock, kDefaultAlignment);
   ASSERT_NE(sptr, nullptr);
   EXPECT_EQ(sptr, ptr);
}

TEST_F(FUAllocatorBucketTest, larger_free_bucket_split_by_smaller_request) {
   void *ptr = alloc.allocate(alloc_test::kLargeBlock, kDefaultAlignment);
   ASSERT_NE(ptr, nullptr);

   alloc.deallocate(ptr);

   const std::vector<ChunkID> free_128_chunks_before =
       alloc.get_free_chunks(128);
   ASSERT_FALSE(free_128_chunks_before.empty());

   const void *sptr =
       alloc.allocate(alloc_test::kSmallBlock, kDefaultAlignment);
   ASSERT_NE(sptr, nullptr);
   const std::vector<ChunkID> free_128_chunks_after =
       alloc.get_free_chunks(128);
   const std::vector<ChunkID> free_64_chunks = alloc.get_free_chunks(64);
   EXPECT_TRUE(free_128_chunks_after.empty());
   EXPECT_EQ(free_64_chunks.size(), 1);
}

TEST_F(FUAllocatorBucketTest, exact_size_chunk_returns_to_expected_bucket) {
   void *ptr = alloc.allocate(alloc_test::kLargeBlock, kDefaultAlignment);
   ASSERT_NE(ptr, nullptr);

   ChunkID id = kInvalidChunkID;
   for (const Chunk &chunk : alloc.chunks()) {
      if (chunk.ptr == ptr && chunk.size > 0) {
         id = chunk.chunk_id;
         break;
      }
   }
   ASSERT_NE(id, kInvalidChunkID);
   alloc.deallocate(ptr);
   const std::vector<ChunkID> free_chunks = alloc.get_free_chunks(128);
   EXPECT_TRUE(contains_id(free_chunks, id));
}

namespace {
void expect_bucket_holds_only_free_chunks(const FUAllocator &alloc,
                                          const std::size_t bucket_size) {
   for (const ChunkID id : alloc.get_free_chunks(bucket_size)) {
      const Chunk chunk = alloc.chunks().at(id);
      EXPECT_FALSE(chunk.in_use);
      EXPECT_EQ(chunk.size, bucket_size);
   }
}
} // namespace

TEST_F(FUAllocatorBucketTest, bucket_contains_only_free_chunks) {
   const void *ptr1 =
       alloc.allocate(alloc_test::kSmallBlock, kDefaultAlignment);
   const void *ptr2 =
       alloc.allocate(alloc_test::kLargeBlock, kDefaultAlignment);
   ASSERT_NE(ptr1, nullptr);
   ASSERT_NE(ptr2, nullptr);

   const std::vector<std::size_t> buckets{64, 128};

   for (const std::size_t bucket_size : buckets) {
      expect_bucket_holds_only_free_chunks(alloc, bucket_size);
   }
}

TEST_F(FUAllocatorBucketTest,
       freed_bucket_matches_actual_free_chunks_of_bucket_size) {
   void *p1 = alloc.allocate(alloc_test::kSmallBlock, kDefaultAlignment);
   void *p2 = alloc.allocate(alloc_test::kLargeBlock, kDefaultAlignment);
   ASSERT_NE(p1, nullptr);
   ASSERT_NE(p2, nullptr);

   alloc.deallocate(p1);
   alloc.deallocate(p2);

   const std::vector<std::size_t> buckets{64, 128};

   for (const std::size_t bucket_size : buckets) {
      std::vector<ChunkID> expected;
      for (const auto &chunk : alloc.chunks()) {
         if (chunk.size == 0 || chunk.in_use) {
            continue;
         }
         if ((std::size_t{1} << (std::bit_width(chunk.size) - 1)) ==
             bucket_size) {
            expected.push_back(chunk.chunk_id);
         }
      }

      std::vector<ChunkID> actual = alloc.get_free_chunks(bucket_size);

      std::ranges::sort(expected);
      std::ranges::sort(actual);

      EXPECT_EQ(actual, expected);
   }
}