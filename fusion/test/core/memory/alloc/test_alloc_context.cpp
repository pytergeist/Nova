#include <gtest/gtest.h>

#include <thread>

#include "../storage/counting_allocator.h"

#include "Fusion/core/memory/alloc/AllocContext.h"
#include "Fusion/core/memory/alloc/DefaultAllocator.h"
#include "Fusion/core/memory/storage/TensorBuffer.hpp"

using fusion::alloc::AllocScope;
using fusion::alloc::current_allocator;
using fusion::alloc::with_allocator;

namespace {
constexpr std::size_t kBytes = 128;
} // namespace

TEST(AllocContextTest, defaults_to_default_allocator) {
   EXPECT_EQ(&current_allocator(), &default_allocator());
}

TEST(AllocContextTest, scope_sets_and_restores_current_allocator) {
   CountingAllocator alloc;
   {
      const AllocScope scope(alloc);
      EXPECT_EQ(&current_allocator(), &alloc);
   }
   EXPECT_EQ(&current_allocator(), &default_allocator());
}

TEST(AllocContextTest, scopes_nest) {
   CountingAllocator outer;
   CountingAllocator inner;
   {
      const AllocScope s1(outer);
      {
         const AllocScope s2(inner);
         EXPECT_EQ(&current_allocator(), &inner);
      }
      EXPECT_EQ(&current_allocator(), &outer);
   }
   EXPECT_EQ(&current_allocator(), &default_allocator());
}

TEST(AllocContextTest, with_allocator_scopes_the_callable) {
   CountingAllocator alloc;
   const IAllocator *seen =
       with_allocator(alloc, [] { return &current_allocator(); });
   EXPECT_EQ(seen, &alloc);
   EXPECT_EQ(&current_allocator(), &default_allocator());
}

TEST(AllocContextTest, scope_is_thread_local) {
   CountingAllocator alloc;
   const AllocScope scope(alloc);

   const IAllocator *other_thread = nullptr;
   std::thread t([&] { other_thread = &current_allocator(); });
   t.join();

   EXPECT_EQ(&current_allocator(), &alloc);
   EXPECT_EQ(other_thread, &default_allocator());
}

TEST(AllocContextTest, buffer_allocate_uses_current_allocator) {
   CountingAllocator alloc;
   {
      const AllocScope scope(alloc);
      const TensorBuffer buf = TensorBuffer::allocate(kBytes);
      EXPECT_EQ(buf.allocator(), &alloc);
      EXPECT_EQ(alloc.allocate_calls(), 1);
      EXPECT_EQ(alloc.last_size(), kBytes);
   }
   EXPECT_EQ(alloc.active_allocations(), 0);
}

TEST(AllocContextTest, buffer_outliving_scope_frees_to_its_own_allocator) {
   CountingAllocator alloc;
   TensorBuffer buf;
   {
      const AllocScope scope(alloc);
      buf = TensorBuffer::allocate_elements<float>(4);
   }
   // Scope is gone, but the buffer still remembers where it came from.
   EXPECT_EQ(buf.allocator(), &alloc);
   EXPECT_EQ(alloc.active_allocations(), 1);

   buf = TensorBuffer{};
   EXPECT_EQ(alloc.deallocate_calls(), 1);
   EXPECT_EQ(alloc.active_allocations(), 0);
}
