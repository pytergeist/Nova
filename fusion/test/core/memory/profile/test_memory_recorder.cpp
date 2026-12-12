#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include "Fusion/core/memory/alloc/FUAllocator.h"
#include "Fusion/core/memory/profile/MemoryRecorder.h"

using fusion::memory::EventKind;
using fusion::memory::MemoryEvent;
using fusion::memory::recorder;

namespace {
constexpr std::size_t kOddSize = 100; // rounds up to kRounded
constexpr std::size_t kRounded = 128;
constexpr std::size_t kPoolSize = 1024;

class MemoryRecorderTest : public ::testing::Test {
 protected:
   void TearDown() override { recorder().stop(); }
   FUAllocator alloc;
};
} // namespace

TEST_F(MemoryRecorderTest, stats_track_requested_allocated_and_reserved) {
   void *p = alloc.allocate(kOddSize, kDefaultAlignment);
   EXPECT_EQ(alloc.stats().requested_bytes, kOddSize);
   EXPECT_EQ(alloc.stats().allocated_bytes, kRounded);
   EXPECT_EQ(alloc.stats().reserved_bytes, kRounded);

   alloc.deallocate(p);
   EXPECT_EQ(alloc.stats().requested_bytes, 0U);
   EXPECT_EQ(alloc.stats().allocated_bytes, 0U);
   EXPECT_EQ(alloc.stats().reserved_bytes, kRounded);
   EXPECT_EQ(alloc.stats().peak_allocated_bytes, kRounded);
   EXPECT_EQ(alloc.stats().alloc_count, 1U);
   EXPECT_EQ(alloc.stats().free_count, 1U);

   alloc.reset_peak_stats();
   EXPECT_EQ(alloc.stats().peak_allocated_bytes, 0U);
}

TEST_F(MemoryRecorderTest, rejected_double_free_leaves_stats_unchanged) {
   void *p = alloc.allocate(kOddSize, kDefaultAlignment);
   alloc.deallocate(p);
   EXPECT_THROW(alloc.deallocate(p), std::runtime_error);
   EXPECT_EQ(alloc.stats().allocated_bytes, 0U);
   EXPECT_EQ(alloc.stats().free_count, 1U);
}

TEST_F(MemoryRecorderTest, records_nothing_unless_started) {
   recorder().start();
   recorder().stop();
   alloc.deallocate(alloc.allocate(kOddSize, kDefaultAlignment));
   EXPECT_TRUE(recorder().events().empty());
}

TEST_F(MemoryRecorderTest, records_region_alloc_and_free_with_totals) {
   recorder().start();
   void *p = alloc.allocate(kOddSize, kDefaultAlignment);
   alloc.deallocate(p);
   recorder().stop();

   const std::vector<MemoryEvent> events = recorder().events();
   ASSERT_EQ(events.size(), 3U);
   EXPECT_EQ(events.at(0).kind, EventKind::kRegionAcquire);
   EXPECT_EQ(events.at(0).reserved_bytes, kRounded);
   EXPECT_EQ(events.at(1).kind, EventKind::kAlloc);
   EXPECT_EQ(events.at(1).requested_size, kOddSize);
   EXPECT_EQ(events.at(1).size, kRounded);
   EXPECT_EQ(events.at(1).allocated_bytes, kRounded);
   EXPECT_EQ(events.at(1).allocator_id, alloc.id());
   EXPECT_EQ(events.at(2).kind, EventKind::kFree);
   EXPECT_EQ(events.at(2).address, events.at(1).address);
   EXPECT_EQ(events.at(2).requested_size, kOddSize);
   EXPECT_EQ(events.at(2).allocated_bytes, 0U);
   EXPECT_TRUE(std::ranges::is_sorted(events, {}, &MemoryEvent::time_ns));
}

TEST_F(MemoryRecorderTest, full_buffer_keeps_newest_events_in_order) {
   constexpr std::size_t kCapacity = 3;
   constexpr std::size_t kAllocs = 5;
   // Grow the pool first so only allocations are recorded.
   alloc.deallocate(alloc.allocate(kPoolSize, kDefaultAlignment));

   recorder().start(kCapacity);
   for (std::size_t i = 1; i <= kAllocs; ++i) {
      alloc.allocate(i, kDefaultAlignment);
   }
   recorder().stop();

   const std::vector<MemoryEvent> events = recorder().events();
   ASSERT_EQ(events.size(), kCapacity);
   EXPECT_EQ(recorder().dropped(), kAllocs - kCapacity);
   EXPECT_EQ(events.at(0).requested_size, 3U);
   EXPECT_EQ(events.at(1).requested_size, 4U);
   EXPECT_EQ(events.at(2).requested_size, 5U);
}

TEST_F(MemoryRecorderTest, start_rejects_misuse_and_resets_history) {
   EXPECT_THROW(recorder().start(0), std::invalid_argument);
   recorder().start();
   EXPECT_THROW(recorder().start(), std::logic_error);
   alloc.allocate(kOddSize, kDefaultAlignment);
   recorder().stop();
   EXPECT_FALSE(recorder().events().empty());

   recorder().start();
   EXPECT_TRUE(recorder().events().empty());
   EXPECT_EQ(recorder().dropped(), 0U);
}
