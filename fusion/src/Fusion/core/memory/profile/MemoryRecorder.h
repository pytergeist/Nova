#ifndef FUSION_MEMORY_PROFILE_MEMORY_RECORDER_H
#define FUSION_MEMORY_PROFILE_MEMORY_RECORDER_H

// Records allocator activity into a fixed-size ring buffer.
//
// - Off by default. When off, allocators pay one branch per call.
// - The buffer is allocated once by start(), so recording never allocates and
//   is safe inside noexcept deallocation paths.
// - When full, the oldest events are overwritten and counted in dropped().
//   Every memory event carries the allocator's totals, so usage curves stay
//   exact even when history has been lost.
// - Not thread-safe, like FUAllocator: record from one thread at a time.
//
// This layer only captures. Analysis and export live in Python (nova.memory).

#include <cstddef>
#include <cstdint>
#include <vector>

#include "Fusion/core/memory/alloc/MemoryStats.h"

#include "MemoryTag.h"

namespace fusion::memory {

enum class EventKind : std::uint8_t {
   kAlloc = 0,
   kFree = 1,
   kRegionAcquire = 2,
   kTagBegin = 3,
   kTagEnd = 4,
};

struct MemoryEvent {
   std::uint64_t time_ns = 0; // steady clock, since start()
   std::uint64_t address = 0;
   std::uint64_t requested_size = 0;
   std::uint64_t size = 0;

   // Totals for the allocator immediately after this event.
   std::uint64_t requested_bytes = 0;
   std::uint64_t allocated_bytes = 0;
   std::uint64_t reserved_bytes = 0;

   std::uint32_t allocator_id = 0;
   TagID tag = kNoTag; // for kFree, the tag the memory was allocated under
   EventKind kind = EventKind::kAlloc;
};

// The allocation, free or region an allocator is reporting.
struct MemoryBlock {
   const void *ptr = nullptr;
   std::size_t requested_size = 0;
   std::size_t size = 0;
   TagID tag = kNoTag;
};

namespace detail {
// Constant-initialised, so it is safe to read during static destruction, when
// the default allocator may still be freeing tensors.
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
inline constinit bool recording = false;
} // namespace detail

inline bool is_recording() noexcept { return detail::recording; }

class MemoryRecorder {
 public:
   static constexpr std::size_t kDefaultCapacity = std::size_t{1} << 18U;

   MemoryRecorder() = default;
   ~MemoryRecorder() { stop(); }

   MemoryRecorder(const MemoryRecorder &) = delete;
   MemoryRecorder &operator=(const MemoryRecorder &) = delete;
   MemoryRecorder(MemoryRecorder &&) = delete;
   MemoryRecorder &operator=(MemoryRecorder &&) = delete;

   // Discards any previous recording. Throws if already recording.
   void start(std::size_t capacity = kDefaultCapacity);
   // Stops recording; events stay readable until the next start().
   void stop() noexcept;

   // Both are no-ops when not recording.
   void record_memory(EventKind kind, std::uint32_t allocator_id,
                      const MemoryBlock &block,
                      const MemoryStats &stats) noexcept;
   void record_tag(EventKind kind, TagID tag) noexcept;

   // Retained events, oldest first.
   std::vector<MemoryEvent> events() const;
   std::size_t dropped() const noexcept;

 private:
   void push(MemoryEvent event) noexcept;

   std::vector<MemoryEvent> ring_;
   std::size_t total_ = 0; // events recorded, including overwritten ones
   std::uint64_t start_ns_ = 0;
};

// The process-wide recorder.
MemoryRecorder &recorder();

} // namespace fusion::memory

#endif // FUSION_MEMORY_PROFILE_MEMORY_RECORDER_H
