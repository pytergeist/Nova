#include "MemoryRecorder.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <stdexcept>

namespace fusion::memory {

namespace {
std::uint64_t now_ns() noexcept {
   const auto now = std::chrono::steady_clock::now().time_since_epoch();
   return static_cast<std::uint64_t>(
       std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
}
} // namespace

MemoryRecorder &recorder() {
   static MemoryRecorder instance;
   return instance;
}

void MemoryRecorder::start(std::size_t capacity) {
   if (is_recording()) {
      throw std::logic_error("MemoryRecorder: already recording");
   }
   if (capacity == 0) {
      throw std::invalid_argument("MemoryRecorder: capacity must be > 0");
   }
   ring_.assign(capacity, MemoryEvent{});
   total_ = 0;
   start_ns_ = now_ns();
   detail::recording = true;
}

// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
void MemoryRecorder::stop() noexcept { detail::recording = false; }

void MemoryRecorder::record_memory(EventKind kind, std::uint32_t allocator_id,
                                   const MemoryBlock &block,
                                   const MemoryStats &stats) noexcept {
   push({.address = std::bit_cast<std::uintptr_t>(block.ptr),
         .requested_size = block.requested_size,
         .size = block.size,
         .requested_bytes = stats.requested_bytes,
         .allocated_bytes = stats.allocated_bytes,
         .reserved_bytes = stats.reserved_bytes,
         .allocator_id = allocator_id,
         .tag = block.tag,
         .kind = kind});
}

void MemoryRecorder::record_tag(EventKind kind, TagID tag) noexcept {
   push({.tag = tag, .kind = kind});
}

void MemoryRecorder::push(MemoryEvent event) noexcept {
   if (!is_recording()) {
      return;
   }
   event.time_ns = now_ns() - start_ns_;
   // noexcept: the index is reduced modulo the (non-zero) size.
   // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
   ring_[total_ % ring_.size()] = event;
   ++total_;
}

std::vector<MemoryEvent> MemoryRecorder::events() const {
   if (total_ <= ring_.size()) {
      return {ring_.begin(),
              ring_.begin() + static_cast<std::ptrdiff_t>(total_)};
   }
   std::vector<MemoryEvent> out(ring_.size());
   const auto oldest =
       ring_.begin() + static_cast<std::ptrdiff_t>(total_ % ring_.size());
   std::ranges::rotate_copy(ring_, oldest, out.begin());
   return out;
}

std::size_t MemoryRecorder::dropped() const noexcept {
   return total_ > ring_.size() ? total_ - ring_.size() : 0;
}

} // namespace fusion::memory
