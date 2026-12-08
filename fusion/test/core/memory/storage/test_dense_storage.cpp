#include <gtest/gtest.h>

#include <span>
#include <vector>

#include "counting_allocator.h"

#include "Fusion/core/device/Device.h"
#include "Fusion/core/memory/alloc/AllocContext.h"
#include "Fusion/core/memory/storage/DenseStorage.hpp"

TEST(DenseStorageTest, construct_from_count_allocates_requested_elements) {
   CountingAllocator alloc;
   const fusion::alloc::AllocScope scope(alloc);
   const std::vector<std::size_t> shape{2, 3};
   const std::size_t count = shape.at(0) * shape.at(1);
   NDTensorStorage<float> storage(shape, count, Device{DeviceType::CPU, 0});

   EXPECT_NE(storage.data_ptr(), nullptr);
   EXPECT_EQ(storage.size(), 6);
   EXPECT_EQ(storage.data().size_bytes(), 6U * sizeof(float));

   EXPECT_EQ(alloc.allocate_calls(), 1);
   EXPECT_EQ(alloc.last_size(), 6 * sizeof(float));
}

TEST(DenseStorageTest, size_returns_element_count) {
   CountingAllocator alloc;
   const fusion::alloc::AllocScope scope(alloc);
   const std::vector<std::size_t> shape{4};
   const std::vector<float> values{2, 3, 5, 7};
   const NDTensorStorage<float> storage(shape, values,
                                        Device{DeviceType::CPU, 0});
   EXPECT_EQ(storage.size(), values.size());
}

TEST(DenseStorageTest, device_returns_constructor_device) {
   CountingAllocator alloc;
   const fusion::alloc::AllocScope scope(alloc);
   const std::vector<std::size_t> shape{4};
   const std::vector<float> values{2, 3, 5, 7};
   const Device device{DeviceType::CPU, 0};
   const NDTensorStorage<float> storage(shape, values, device);
   EXPECT_EQ(storage.device(), device);
}

TEST(DenseStorageTest, data_accessor_returns_underlying_buffer) {
   CountingAllocator alloc;
   const fusion::alloc::AllocScope scope(alloc);
   const std::vector<std::size_t> shape{4};
   const std::vector<float> values{2, 3, 5, 7};
   const Device device{DeviceType::CPU, 0};
   NDTensorStorage<float> storage(shape, values, device);

   TensorBuffer &buffer = storage.data();

   EXPECT_FALSE(buffer.empty());
   EXPECT_EQ(buffer.size<float>(), values.size());
   EXPECT_EQ(buffer.data<float>(), storage.data_ptr());
}

TEST(DenseStorageTest, const_data_ptr_returns_typed_pointer) {
   CountingAllocator alloc;
   const fusion::alloc::AllocScope scope(alloc);
   const std::vector<std::size_t> shape{4};
   const std::vector<float> values{2, 3, 5, 7};
   const Device device{DeviceType::CPU, 0};
   NDTensorStorage<float> storage(shape, values, device);

   const float *ptr = storage.data_ptr();
   EXPECT_NE(ptr, nullptr);
   const std::span<const float> got(ptr, values.size());
   EXPECT_EQ(std::vector<float>(got.begin(), got.end()), values);
}

TEST(DenseStorageTest, destructor_returns_memory_to_allocator) {
   CountingAllocator alloc;
   const fusion::alloc::AllocScope scope(alloc);
   {
      const std::vector<std::size_t> shape{4};
      const std::vector<float> values{2, 3, 5, 7};
      const Device device{DeviceType::CPU, 0};
      const NDTensorStorage<float> storage(shape, values, device);

      EXPECT_EQ(alloc.allocate_calls(), 1);
      EXPECT_EQ(alloc.deallocate_calls(), 0);
      EXPECT_EQ(alloc.active_allocations(), 1);
   }

   EXPECT_EQ(alloc.deallocate_calls(), 1);
   EXPECT_EQ(alloc.active_allocations(), 0);
}
