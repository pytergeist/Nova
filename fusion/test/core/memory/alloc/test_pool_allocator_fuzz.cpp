#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>

#include <span>

#include <memory>
#include <random>
#include <vector>

#include "Fusion/core/memory/alloc/FUAllocator.h"
#include "alloc_test_helpers.h"

namespace {
class FUAllocatorFuzzTest : public ::testing::Test {
 protected:
   FUAllocator alloc;
};

// Fixed seed so fuzz failures are reproducible.
constexpr std::uint32_t kFuzzSeed = 420420;

bool overlaps(const Chunk &a, const Chunk &b) {
   const std::span<const std::byte> a_bytes(static_cast<std::byte *>(a.ptr),
                                            a.size);
   const std::span<const std::byte> b_bytes(static_cast<std::byte *>(b.ptr),
                                            b.size);
   const std::byte *a_begin = a_bytes.data();
   const std::byte *a_end = std::to_address(a_bytes.end());
   const std::byte *b_begin = b_bytes.data();
   const std::byte *b_end = std::to_address(b_bytes.end());

   return (a_begin < b_end) && (b_begin < a_end);
}

void validate_empty_chunk(const Chunk &chunk) {
   EXPECT_EQ(chunk.ptr, nullptr);
   EXPECT_EQ(chunk.requested_size, 0U);
   EXPECT_FALSE(chunk.in_use);
}

void validate_requested_size(const Chunk &chunk) {
   if (chunk.in_use) {
      EXPECT_GT(chunk.requested_size, 0U);
   } else {
      EXPECT_EQ(chunk.requested_size, 0U);
   }
}

void validate_chunk_fields(const Chunk &chunk) {
   if (chunk.size == 0) {
      validate_empty_chunk(chunk);
      return;
   }
   EXPECT_NE(chunk.ptr, nullptr);
   validate_requested_size(chunk);
}

void validate_prev_link(const Chunk &chunk, const std::vector<Chunk> &chunks) {
   if (chunk.prev == kInvalidChunkID) {
      return;
   }
   ASSERT_LT(static_cast<std::size_t>(chunk.prev), chunks.size());
   EXPECT_EQ(chunks.at(chunk.prev).next, chunk.chunk_id);
}

void validate_next_link(const Chunk &chunk, const std::vector<Chunk> &chunks) {
   if (chunk.next == kInvalidChunkID) {
      return;
   }
   ASSERT_LT(static_cast<std::size_t>(chunk.next), chunks.size());
   EXPECT_EQ(chunks.at(chunk.next).prev, chunk.chunk_id);
}

void validate_chunk_links(const Chunk &chunk,
                          const std::vector<Chunk> &chunks) {
   if (chunk.size == 0) {
      return;
   }
   validate_prev_link(chunk, chunks);
   validate_next_link(chunk, chunks);
}

// Every free chunk must be findable by allocate(), and free neighbours must
// already have been merged.
void validate_free_chunk(const FUAllocator &alloc, const Chunk &chunk,
                         const std::vector<Chunk> &chunks) {
   if (chunk.size == 0 || chunk.in_use) {
      return;
   }
   EXPECT_TRUE(alloc.is_reusable(chunk));
   if (chunk.next != kInvalidChunkID) {
      EXPECT_TRUE(chunks.at(chunk.next).in_use);
   }
}

void validate_live_chunks_disjoint(const std::vector<Chunk> &chunks) {
   std::vector<const Chunk *> live_chunks;
   for (const Chunk &chunk : chunks) {
      if (chunk.size > 0 && chunk.in_use) {
         live_chunks.push_back(&chunk);
      }
   }
   for (std::size_t i = 0; i < live_chunks.size(); ++i) {
      for (std::size_t j = i + 1; j < live_chunks.size(); ++j) {
         EXPECT_FALSE(overlaps(*live_chunks.at(i), *live_chunks.at(j)));
      }
   }
}

void validate_bucket(const FUAllocator &alloc, const std::vector<Chunk> &chunks,
                     const std::size_t bucket_size) {
   for (const ChunkID chunk_id : alloc.get_free_chunks(bucket_size)) {
      ASSERT_LT(static_cast<std::size_t>(chunk_id), chunks.size());
      const Chunk &chunk = chunks.at(chunk_id);
      EXPECT_GT(chunk.size, 0U);
      EXPECT_FALSE(chunk.in_use);
   }
}

void validate_allocator_invariants(const FUAllocator &alloc) {
   const std::vector<Chunk> chunks = alloc.chunks();

   for (const Chunk &chunk : chunks) {
      validate_chunk_fields(chunk);
      validate_chunk_links(chunk, chunks);
      validate_free_chunk(alloc, chunk, chunks);
      EXPECT_TRUE(alloc_test::is_aligned(chunk.ptr, kDefaultAlignment));
   }

   validate_live_chunks_disjoint(chunks);

   for (const std::size_t bucket_size :
        {1UL, 2UL, 4UL, 8UL, 16UL, 32UL, 64UL, 128UL, 256UL, 512UL, 1024UL,
         2048UL, 4096UL}) {
      validate_bucket(alloc, chunks, bucket_size);
   }
}
} // namespace

TEST_F(FUAllocatorFuzzTest,
       random_allocate_free_seqwuence_maintains_invariants) {
   // Fixed seed: fuzz runs must be reproducible.
   std::mt19937 rng(kFuzzSeed); // NOLINT(bugprone-random-generator-seed)
   std::uniform_int_distribution<int> coin(0, 1);
   const std::vector<std::size_t> sizes = {1,  2,  3,  8,   16,
                                           24, 64, 70, 128, 256};
   std::uniform_int_distribution<std::size_t> size_pick(0, sizes.size() - 1);

   std::vector<void *> live_ptrs;

   constexpr int kSteps = 1000;
   for (int step = 0; step < kSteps; ++step) {
      const bool should_allocate = live_ptrs.empty() || coin(rng) == 0;

      if (should_allocate) {
         const std::size_t size = sizes.at(size_pick(rng));
         live_ptrs.push_back(alloc.allocate(size, kDefaultAlignment));
         ASSERT_NE(live_ptrs.back(), nullptr);
      } else {
         std::uniform_int_distribution<std::size_t> index_pick(
             0, live_ptrs.size() - 1);
         const std::size_t idx = index_pick(rng);

         void *ptr = live_ptrs.at(idx);
         alloc.deallocate(ptr);
         live_ptrs.erase(live_ptrs.begin() + static_cast<std::ptrdiff_t>(idx));
      }

      validate_allocator_invariants(alloc);
   }

   for (void *ptr : live_ptrs) {
      alloc.deallocate(ptr);
      validate_allocator_invariants(alloc);
   }
}

TEST_F(FUAllocatorFuzzTest, random_free_order_maintains_invariants) {
   // Fixed seed: fuzz runs must be reproducible.
   std::mt19937 rng(kFuzzSeed); // NOLINT(bugprone-random-generator-seed)
   // Only the first kNumDrawnSizes entries (8..512 bytes) are drawn.
   constexpr int kNumDrawnSizes = 7;
   std::uniform_int_distribution<int> size_pick(0, kNumDrawnSizes - 1);

   const std::vector<std::size_t> sizes = {
       8,    16,   32,   64,    128,   256,   512,    1024,
       2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144};

   std::vector<void *> ptrs;

   constexpr int kNumAllocations = 200;
   for (int i = 0; i < kNumAllocations; ++i) {
      ptrs.push_back(
          alloc.allocate(sizes.at(size_pick(rng)), kDefaultAlignment));
      ASSERT_NE(ptrs.back(), nullptr);
   }

   validate_allocator_invariants(alloc);

   std::shuffle(ptrs.begin(), ptrs.end(), rng);

   for (void *ptr : ptrs) {
      alloc.deallocate(ptr);
      validate_allocator_invariants(alloc);
   }
}

TEST_F(FUAllocatorFuzzTest,
       repeated_same_size_allocate_free_maintains_invariants) {
   constexpr int kIterations = 500;
   for (int i = 0; i < kIterations; ++i) {
      void *ptr = alloc.allocate(alloc_test::kSmallBlock, kDefaultAlignment);
      ASSERT_NE(ptr, nullptr);
      validate_allocator_invariants(alloc);

      alloc.deallocate(ptr);
      validate_allocator_invariants(alloc);
   }
}