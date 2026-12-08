#include <gtest/gtest.h>

#include <vector>

#include <span>

#include "Fusion/core/memory/alloc/AllocContext.h"
#include "Fusion/core/memory/storage/TensorBuffer.hpp"
#include "counting_allocator.h"

namespace {
constexpr std::size_t kBufferBytes = 128;
constexpr std::size_t kFloatCount = 16;
constexpr std::size_t kIntCount = 5;
} // namespace

TEST(TensorBufferTest, default_constructed_buffer_is_empty) {
   TensorBuffer buffer;

   EXPECT_TRUE(buffer.empty());
   EXPECT_EQ(buffer.size_bytes(), 0);
   EXPECT_FALSE(static_cast<bool>(buffer));
   EXPECT_EQ(buffer.data(), nullptr);
}

TEST(TensorBufferTest, allocate_creates_non_empty_buffer) {
   CountingAllocator alloc;
   const fusion::alloc::AllocScope scope(alloc);
   TensorBuffer buffer =
       TensorBuffer::allocate(kBufferBytes, kDefaultAlignment);

   EXPECT_FALSE(buffer.empty());
   EXPECT_EQ(buffer.size_bytes(), 128);
   EXPECT_TRUE(static_cast<bool>(buffer));
   EXPECT_NE(buffer.data(), nullptr);

   EXPECT_EQ(alloc.allocate_calls(), 1);
   EXPECT_EQ(alloc.deallocate_calls(), 0);
   EXPECT_EQ(alloc.last_size(), 128);
   EXPECT_EQ(alloc.last_alignment(), 64);
}

TEST(TensorBufferTest, allocate_elements_uses_element_count) {
   CountingAllocator alloc;
   const fusion::alloc::AllocScope scope(alloc);
   TensorBuffer buffer =
       TensorBuffer::allocate_elements<float>(kFloatCount, kDefaultAlignment);

   EXPECT_FALSE(buffer.empty());
   EXPECT_EQ(buffer.size_bytes(), 16 * sizeof(float));
   EXPECT_EQ(buffer.size<float>(), 16);
   EXPECT_NE(buffer.data(), nullptr);
}

TEST(TensorBufferTest, zero_size_allocation_returns_empty_buffer) {
   CountingAllocator alloc;
   const fusion::alloc::AllocScope scope(alloc);
   TensorBuffer buffer = TensorBuffer::allocate(0, kDefaultAlignment);

   EXPECT_TRUE(buffer.empty());
   EXPECT_EQ(buffer.size_bytes(), 0);
   EXPECT_FALSE(static_cast<bool>(buffer));
   EXPECT_EQ(buffer.data(), nullptr);
}

TEST(TensorBufferTest, copy_from_copies_values_into_buffer) {
   CountingAllocator alloc;
   const fusion::alloc::AllocScope scope(alloc);
   TensorBuffer buffer =
       TensorBuffer::allocate_elements<float>(4, kDefaultAlignment);
   const std::vector<int> src{1, 2, 3, 4};
   buffer.copy_from(src);

   const int *ptr = buffer.data<int>();
   ASSERT_NE(ptr, nullptr);
   const std::span<const int> got(ptr, src.size());
   EXPECT_EQ(std::vector<int>(got.begin(), got.end()), src);
}

TEST(TensorBufferTest, copy_from_with_offset_copies_to_correct_location) {
   CountingAllocator alloc;
   const fusion::alloc::AllocScope scope(alloc);
   TensorBuffer buffer =
       TensorBuffer::allocate_elements<int>(kIntCount, kDefaultAlignment);

   const std::vector<int> initial{10, 20, 30, 40, 50};
   buffer.copy_from(initial);

   const std::vector<int> patch{111, 222};
   buffer.copy_from(patch, 2);

   const int *ptr = buffer.data<int>();
   ASSERT_NE(ptr, nullptr);
   const std::span<const int> got(ptr, initial.size());
   EXPECT_EQ(std::vector<int>(got.begin(), got.end()),
             (std::vector<int>{10, 20, 111, 222, 50}));
}

TEST(TensorBufferTest, copy_from_throws_when_destination_too_small) {
   CountingAllocator alloc;
   const fusion::alloc::AllocScope scope(alloc);
   TensorBuffer buffer =
       TensorBuffer::allocate_elements<int>(4, kDefaultAlignment);

   const std::vector<int> initial{1, 2, 3, 4, 5};

   EXPECT_THROW(buffer.copy_from(initial), std::out_of_range);
}

TEST(TensorBufferTest, copy_from_throws_when_source_is_empty) {
   CountingAllocator alloc;
   const fusion::alloc::AllocScope scope(alloc);
   TensorBuffer buffer =
       TensorBuffer::allocate_elements<int>(2, kDefaultAlignment);

   const std::vector<int> src{};

   EXPECT_THROW(buffer.copy_from(src), std::out_of_range);
}

TEST(TensorBufferTest, data_ptr_respects_element_offset) {
   CountingAllocator alloc;
   const fusion::alloc::AllocScope scope(alloc);
   TensorBuffer buffer =
       TensorBuffer::allocate_elements<int>(4, kDefaultAlignment);
   const std::vector<int> src{1, 2, 3, 4};
   buffer.copy_from(src);
   const int *base = buffer.data_ptr<int>(0);
   const int *offset = buffer.data_ptr<int>(2);

   ASSERT_NE(base, nullptr);
   ASSERT_NE(offset, nullptr);
   EXPECT_EQ(*base, 1);
   EXPECT_EQ(*offset, 3);
   EXPECT_EQ(offset, std::span<const int>(base, src.size()).subspan(2).data());
}

TEST(TensorBufferTest, begin_and_end_spans_whole_buffer) {
   CountingAllocator alloc;
   const fusion::alloc::AllocScope scope(alloc);
   TensorBuffer buffer =
       TensorBuffer::allocate_elements<int>(3, kDefaultAlignment);
   const std::vector<int> src{1, 2, 3};
   buffer.copy_from(src);

   const int *begin = buffer.begin<int>();
   const int *end = buffer.end<int>();
   ASSERT_NE(begin, nullptr);
   ASSERT_NE(end, nullptr);
   const std::span<const int> got(begin, end);
   EXPECT_EQ(std::vector<int>(got.begin(), got.end()), src);
}

TEST(TensorBufferTest, destructor_returns_memory_to_allocator) {
   CountingAllocator alloc;
   const fusion::alloc::AllocScope scope(alloc);
   const void *raw_ptr = nullptr;

   {
      TensorBuffer buffer =
          TensorBuffer::allocate(kBufferBytes, kDefaultAlignment);
      raw_ptr = buffer.data();
      EXPECT_EQ(alloc.allocate_calls(), 1);
      EXPECT_EQ(alloc.deallocate_calls(), 0);
      EXPECT_EQ(alloc.active_allocations(), 1);
   }

   EXPECT_EQ(alloc.deallocate_calls(), 1);
   EXPECT_EQ(alloc.active_allocations(), 0);
   EXPECT_EQ(alloc.last_deallocated_ptr(), raw_ptr);
}

TEST(TensorBufferTest,
     move_construction_transfers_ownership_without_double_free) {
   CountingAllocator alloc;
   const fusion::alloc::AllocScope scope(alloc);
   const void *raw_ptr = nullptr;
   {
      TensorBuffer buffer =
          TensorBuffer::allocate(kBufferBytes, kDefaultAlignment);
      raw_ptr = buffer.data();
      TensorBuffer moved(std::move(buffer));
      EXPECT_EQ(moved.data(), raw_ptr);
      EXPECT_EQ(alloc.allocate_calls(), 1);
      EXPECT_EQ(alloc.deallocate_calls(), 0);
      EXPECT_EQ(alloc.active_allocations(), 1);
   }
   EXPECT_EQ(alloc.deallocate_calls(), 1);
   EXPECT_EQ(alloc.active_allocations(), 0);
}

TEST(TensorBufferTest,
     move_assignment_transfers_ownership_without_double_free) {
   CountingAllocator alloc;
   const fusion::alloc::AllocScope scope(alloc);
   const void *raw_ptr = nullptr;
   {
      TensorBuffer buffer =
          TensorBuffer::allocate(kBufferBytes, kDefaultAlignment);
      raw_ptr = buffer.data();
      TensorBuffer moved;
      moved = std::move(buffer);
      EXPECT_EQ(moved.data(), raw_ptr);
      EXPECT_EQ(alloc.allocate_calls(), 1);
      EXPECT_EQ(alloc.deallocate_calls(), 0);
      EXPECT_EQ(alloc.active_allocations(), 1);
   }
   EXPECT_EQ(alloc.deallocate_calls(), 1);
   EXPECT_EQ(alloc.active_allocations(), 0);
}

TEST(TensorBufferTest, swap_exchanges_contents_and_sizes) {
   CountingAllocator alloc;
   const fusion::alloc::AllocScope scope(alloc);

   TensorBuffer a = TensorBuffer::allocate_elements<int>(2, kDefaultAlignment);
   TensorBuffer b = TensorBuffer::allocate_elements<int>(4, kDefaultAlignment);

   const std::vector<int> va{1, 2};
   const std::vector<int> vb{1, 2, 3, 4};

   a.copy_from(va);
   b.copy_from(vb);

   const void *a_ptr_before = a.data();
   const void *b_ptr_before = b.data();

   a.swap(b);

   EXPECT_EQ(a.data(), b_ptr_before);
   EXPECT_EQ(b.data(), a_ptr_before);
   EXPECT_EQ(a.size<int>(), 4);
   EXPECT_EQ(b.size<int>(), 2);

   const int *a_data = a.data<int>();
   const int *b_data = b.data<int>();
   ASSERT_NE(a_data, nullptr);
   ASSERT_NE(b_data, nullptr);

   const std::span<const int> a_got(a_data, a.size<int>());
   const std::span<const int> b_got(b_data, b.size<int>());
   EXPECT_EQ(std::vector<int>(a_got.begin(), a_got.end()),
             (std::vector<int>{1, 2, 3, 4}));
   EXPECT_EQ(std::vector<int>(b_got.begin(), b_got.end()),
             (std::vector<int>{1, 2}));
}

TEST(TensorBufferTest, multiple_buffers_each_release_exactly_once) {
   CountingAllocator alloc;
   const fusion::alloc::AllocScope scope(alloc);
   {
      const TensorBuffer a =
          TensorBuffer::allocate(kBufferBytes, kDefaultAlignment);
      const TensorBuffer b = TensorBuffer::allocate(64, kDefaultAlignment);
      const TensorBuffer c = TensorBuffer::allocate(256, kDefaultAlignment);
      EXPECT_EQ(alloc.allocate_calls(), 3);
      EXPECT_EQ(alloc.deallocate_calls(), 0);
      EXPECT_EQ(alloc.active_allocations(), 3);
   }
   EXPECT_EQ(alloc.deallocate_calls(), 3);
   EXPECT_EQ(alloc.active_allocations(), 0);
}
