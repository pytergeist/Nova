#ifndef FUSION_TEST_ALLOC_TEST_HELPERS_H
#define FUSION_TEST_ALLOC_TEST_HELPERS_H

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "Fusion/core/memory/alloc/FUAllocator.h"

namespace alloc_test {

// Request sizes used across the allocator tests. Two adjacent small blocks
// coalesce into exactly one large block.
inline constexpr std::size_t kSmallBlock = 64;
inline constexpr std::size_t kLargeBlock = 2 * kSmallBlock;
// Not a power of two; rounds up to kLargeBlock.
inline constexpr std::size_t kOddSize = 100;
inline constexpr std::size_t kTinySize = 16;

// First non-empty chunk whose base pointer is `ptr`.
inline std::optional<Chunk> find_chunk(const FUAllocator &alloc,
                                       const void *ptr) {
   const std::vector<Chunk> chunks = alloc.chunks();
   const auto it = std::ranges::find_if(chunks, [ptr](const Chunk &chunk) {
      return chunk.ptr == ptr && chunk.size > 0;
   });
   if (it == chunks.end()) {
      return std::nullopt;
   }
   return *it;
}

// Number of non-empty, free chunks of exactly `size` bytes.
inline std::size_t count_free_chunks(const FUAllocator &alloc,
                                     const std::size_t size) {
   const std::vector<Chunk> chunks = alloc.chunks();
   return static_cast<std::size_t>(
       std::ranges::count_if(chunks, [size](const Chunk &chunk) {
          return chunk.size == size && !chunk.in_use;
       }));
}

inline bool is_aligned(const void *ptr, const Alignment alignment) {
   return std::bit_cast<std::uintptr_t>(ptr) % alignment.value == 0;
}

} // namespace alloc_test

#endif // FUSION_TEST_ALLOC_TEST_HELPERS_H
