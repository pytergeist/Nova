#ifndef FUSION_ALLOC_MEMORY_STATS_H
#define FUSION_ALLOC_MEMORY_STATS_H

#include <algorithm>
#include <cstddef>

// Always-on counters kept by an allocator.
//
//   requested <= allocated <= reserved
//
// allocated - requested is rounding waste; reserved - allocated is memory the
// pool holds from the sub-allocator but is not currently handing out.
struct MemoryStats {
   std::size_t requested_bytes = 0; // what live callers asked for
   std::size_t allocated_bytes = 0; // live chunk sizes, after rounding
   std::size_t reserved_bytes = 0;  // regions acquired from the sub-allocator

   std::size_t peak_requested_bytes = 0;
   std::size_t peak_allocated_bytes = 0;
   std::size_t peak_reserved_bytes = 0;

   std::size_t alloc_count = 0;
   std::size_t free_count = 0;
   std::size_t region_count = 0;

   // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
   void on_alloc(std::size_t requested, std::size_t allocated) noexcept {
      requested_bytes += requested;
      allocated_bytes += allocated;
      ++alloc_count;
      peak_requested_bytes = std::max(peak_requested_bytes, requested_bytes);
      peak_allocated_bytes = std::max(peak_allocated_bytes, allocated_bytes);
   }

   // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
   void on_free(std::size_t requested, std::size_t allocated) noexcept {
      requested_bytes -= requested;
      allocated_bytes -= allocated;
      ++free_count;
   }

   void on_region_acquire(std::size_t size) noexcept {
      reserved_bytes += size;
      ++region_count;
      peak_reserved_bytes = std::max(peak_reserved_bytes, reserved_bytes);
   }

   void reset_peaks() noexcept {
      peak_requested_bytes = requested_bytes;
      peak_allocated_bytes = allocated_bytes;
      peak_reserved_bytes = reserved_bytes;
   }
};

#endif // FUSION_ALLOC_MEMORY_STATS_H
