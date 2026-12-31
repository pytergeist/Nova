#include "ArenaAllocator.h"

#include <algorithm>
#include <iterator>
#include <memory>
#include <string>

#include "Fusion/common/error/Check.h"

namespace {
bool is_pow2(std::size_t x) noexcept { return x != 0 && (x & (x - 1)) == 0; }
} // namespace

ArenaAllocator::ArenaAllocator(const ArenaOptions options) : options_(options) {
   FUSION_CHECK(options_.initial_block_bytes > 0,
                "ArenaAllocator: initial_block_bytes must be > 0");
   FUSION_CHECK(options_.growth_factor >= 1,
                "ArenaAllocator: growth_factor must be >= 1");
}

ArenaAllocator::~ArenaAllocator() {
   for (const Block &b : blocks_) {
      sub_.deallocate_region(b.base);
   }
}

void *ArenaAllocator::try_bump(Block &block, const std::size_t size,
                               const Alignment alignment) {
   void *cursor =
       std::next(block.base, static_cast<std::ptrdiff_t>(block.offset));
   std::size_t space = block.size - block.offset;
   // On success std::align advances `cursor` and shrinks `space` by the
   // padding.
   if (std::align(alignment.value, size, cursor, space) == nullptr) {
      return nullptr;
   }
   block.offset = (block.size - space) + size;
   return cursor;
}

ArenaAllocator::Block &
ArenaAllocator::append_block(const std::size_t min_bytes) {
   const std::size_t grown = blocks_.empty()
                                 ? options_.initial_block_bytes
                                 : blocks_.back().size * options_.growth_factor;
   const std::size_t size = std::max(grown, min_bytes);
   void *region = sub_.allocate_region(kDefaultAlignment, size);
   blocks_.push_back(Block{
       .base = static_cast<std::byte *>(region), .size = size, .offset = 0});
   return blocks_.back();
}

void *ArenaAllocator::allocate(std::size_t size, const Alignment alignment) {
   FUSION_CHECK(is_pow2(alignment.value),
                "ArenaAllocator: alignment must be a power of two");
   size = std::max<std::size_t>(size, 1);

   // Try the current block, then any later (already reserved) block.
   for (; current_ < blocks_.size(); ++current_) {
      if (void *p = try_bump(blocks_.at(current_), size, alignment)) {
         ++live_;
         return p;
      }
   }

   // Worst-case alignment padding is (alignment - 1) on top of the request.
   Block &block = append_block(size + alignment.value - 1);
   current_ = blocks_.size() - 1;
   void *p = try_bump(block, size, alignment);
   FUSION_CHECK(p != nullptr, "ArenaAllocator: fresh block too small");
   ++live_;
   return p;
}

void ArenaAllocator::deallocate(void *p) {
   if (p == nullptr) {
      return;
   }
   FUSION_CHECK(
       live_ > 0,
       "ArenaAllocator::deallocate: no live allocations (double free?)");
   --live_;
}

void ArenaAllocator::rewind() {
   FUSION_CHECK(live_ == 0, "ArenaAllocator::reset: " + std::to_string(live_) +
                                " allocation(s) still live; a tensor outlived "
                                "the arena's scope");
   for (Block &b : blocks_) {
      b.offset = 0;
   }
   current_ = 0;
}

std::size_t ArenaAllocator::capacity_bytes() const noexcept {
   std::size_t total = 0;
   for (const Block &b : blocks_) {
      total += b.size;
   }
   return total;
}

std::size_t ArenaAllocator::used_bytes() const noexcept {
   std::size_t total = 0;
   for (const Block &b : blocks_) {
      total += b.offset;
   }
   return total;
}
