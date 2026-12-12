#include <gtest/gtest.h>

#include <optional>
#include <vector>

#include "../alloc/alloc_test_helpers.h"

#include "Fusion/core/memory/alloc/FUAllocator.h"
#include "Fusion/core/memory/profile/MemoryRecorder.h"
#include "Fusion/core/memory/profile/MemoryTag.h"

using fusion::memory::current_tag;
using fusion::memory::EventKind;
using fusion::memory::intern_tag;
using fusion::memory::kNoTag;
using fusion::memory::MemoryEvent;
using fusion::memory::recorder;
using fusion::memory::TagID;
using fusion::memory::TagScope;

namespace {
class MemoryTagTest : public ::testing::Test {
 protected:
   void TearDown() override { recorder().stop(); }
};
} // namespace

TEST_F(MemoryTagTest, scope_is_inert_when_not_recording) {
   const TagScope scope("op");
   EXPECT_EQ(current_tag(), kNoTag);
}

TEST_F(MemoryTagTest, scopes_nest_into_paths_and_restore) {
   recorder().start();
   {
      const TagScope outer("outer");
      const TagID outer_id = current_tag();
      {
         const TagScope inner("inner");
         EXPECT_EQ(current_tag(), intern_tag(outer_id, "inner"));
         EXPECT_NE(current_tag(), intern_tag(kNoTag, "inner"));
      }
      EXPECT_EQ(current_tag(), outer_id);
   }
   EXPECT_EQ(current_tag(), kNoTag);
}

TEST_F(MemoryTagTest, scope_restores_tag_if_recording_stops_inside_it) {
   recorder().start();
   {
      const TagScope scope("op");
      recorder().stop();
   }
   EXPECT_EQ(current_tag(), kNoTag);
}

TEST_F(MemoryTagTest, free_is_attributed_to_the_allocating_tag) {
   FUAllocator alloc;
   void *p = nullptr;
   TagID tag = kNoTag;

   recorder().start();
   {
      const TagScope scope("op");
      tag = current_tag();
      p = alloc.allocate(alloc_test::kSmallBlock, kDefaultAlignment);
   }
   const std::optional<Chunk> chunk = alloc_test::find_chunk(alloc, p);
   if (!chunk.has_value()) {
      FAIL() << "no chunk found for allocated pointer";
   }
   EXPECT_EQ(chunk->tag, tag);

   alloc.deallocate(p);
   const std::vector<MemoryEvent> events = recorder().events();
   EXPECT_EQ(events.back().kind, EventKind::kFree);
   EXPECT_EQ(events.back().tag, tag);
}
