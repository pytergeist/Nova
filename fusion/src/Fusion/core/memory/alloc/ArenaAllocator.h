#ifndef FUSION_ALLOC_ARENA_ALLOCATOR_H
#define FUSION_ALLOC_ARENA_ALLOCATOR_H

// Bump-pointer arena for short-lived (scratch / per-step) memory.
//
// - allocate() bumps a cursor through a chain of blocks obtained from a
//   CPUSubAllocator. When the current block is full the arena moves to the
//   next existing block that fits, or appends a new block sized
//   max(previous_block * growth_factor, request + alignment slack).
// - deallocate() does not free memory; it only decrements the live-allocation
//   count. Memory is reclaimed in bulk by reset().
// - reset() requires that no allocation is still live (FUSION_CHECK) and then
//   rewinds every block. Blocks are kept, so steady-state workloads (one reset
//   per training step) stop requesting memory after the first few steps.
// - Not thread-safe. Intended to be used through an AllocScope on one thread.

#include <cstddef>
#include <vector>

#include "AllocTypes.h"
#include "AllocatorInterface.h"
#include "CPUSubAllocator.h"

struct ArenaOptions {
   static constexpr std::size_t kDefaultInitialBlockBytes = std::size_t{1}
                                                            << 20; // 1 MiB
   static constexpr std::size_t kDefaultGrowthFactor = 2;

   std::size_t initial_block_bytes = kDefaultInitialBlockBytes;
   std::size_t growth_factor = kDefaultGrowthFactor;
};

class ArenaAllocator final : public IAllocator {
 public:
   ArenaAllocator() : ArenaAllocator(ArenaOptions{}) {}
   explicit ArenaAllocator(ArenaOptions options);
   ~ArenaAllocator() override;

   ArenaAllocator(const ArenaAllocator &) = delete;
   ArenaAllocator &operator=(const ArenaAllocator &) = delete;
   ArenaAllocator(ArenaAllocator &&) = delete;
   ArenaAllocator &operator=(ArenaAllocator &&) = delete;

   void *allocate(std::size_t size, Alignment alignment) override;
   void deallocate(void *p) override;

   // Rewinds all blocks. Fails if any allocation is still live.
   void rewind();

   std::size_t live_allocations() const noexcept { return live_; }
   std::size_t block_count() const noexcept { return blocks_.size(); }
   // Total bytes reserved from the sub-allocator across all blocks.
   std::size_t capacity_bytes() const noexcept;
   // Bytes consumed (including alignment padding) since the last reset.
   std::size_t used_bytes() const noexcept;

 private:
   struct Block {
      std::byte *base;
      std::size_t size;
      std::size_t offset;
   };

   // Returns the aligned allocation in `block`, or nullptr if it does not fit.
   static void *try_bump(Block &block, std::size_t size, Alignment alignment);
   Block &append_block(std::size_t min_bytes);

   ArenaOptions options_;
   CPUSubAllocator sub_;
   std::vector<Block> blocks_;
   std::size_t current_{0};
   std::size_t live_{0};
};

#endif // FUSION_ALLOC_ARENA_ALLOCATOR_H
