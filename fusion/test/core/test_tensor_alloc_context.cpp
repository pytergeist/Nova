#include <gtest/gtest.h>

#include <vector>

#include "memory/storage/counting_allocator.h"

#include "Fusion/core/memory/alloc/AllocContext.h"
#include "Fusion/core/memory/alloc/DefaultAllocator.h"
#include "Fusion/core/tensor/CoreFactory.hpp"
#include "Fusion/core/tensor/DenseTensor.hpp"

using fusion::alloc::AllocScope;
using fusion::alloc::with_allocator;

namespace {
const Device kTestCPU{DeviceType::CPU, 0};

const IAllocator *alloc_of(const DenseTensor<float> &t) {
   return t.get_storage()->data().allocator();
}

DenseTensor<float> make(const std::vector<std::size_t> &shape, float v) {
   std::size_t n = 1;
   for (const std::size_t d : shape) {
      n *= d;
   }
   return DenseTensor<float>(shape, std::vector<float>(n, v), DType::FLOAT32,
                             kTestCPU);
}
} // namespace

TEST(TensorAllocContextTest, tensor_outside_scope_uses_default_allocator) {
   const DenseTensor<float> t = make({2, 2}, 1.0F);
   EXPECT_EQ(alloc_of(t), &default_allocator());
}

TEST(TensorAllocContextTest, tensor_inside_scope_uses_scoped_allocator) {
   CountingAllocator alloc;
   const AllocScope scope(alloc);

   const DenseTensor<float> t = make({2, 3}, 1.0F);
   EXPECT_EQ(alloc_of(t), &alloc);
   EXPECT_EQ(alloc.allocate_calls(), 1);
   EXPECT_EQ(alloc.last_size(), 6 * sizeof(float));
}

TEST(TensorAllocContextTest, op_outputs_inside_scope_use_scoped_allocator) {
   CountingAllocator alloc;
   const AllocScope scope(alloc);

   const DenseTensor<float> a = make({2, 2}, 2.0F);
   const DenseTensor<float> b = make({2, 2}, 3.0F);

   EXPECT_EQ(alloc_of(a + b), &alloc);           // binary elementwise
   EXPECT_EQ(alloc_of(a * 2.0F), &alloc);        // scalar elementwise
   EXPECT_EQ(alloc_of(a.exp()), &alloc);         // unary
   EXPECT_EQ(alloc_of(a.sum(0, false)), &alloc); // reduction
   EXPECT_EQ(alloc_of(a.matmul(b)), &alloc);     // contraction
}

TEST(TensorAllocContextTest, ops_on_scoped_inputs_outside_scope_use_default) {
   CountingAllocator alloc;
   const DenseTensor<float> a =
       with_allocator(alloc, [] { return make({2, 2}, 2.0F); });

   // Allocation follows the *current* context, not the inputs' allocator.
   const DenseTensor<float> out = a + a;
   EXPECT_EQ(alloc_of(a), &alloc);
   EXPECT_EQ(alloc_of(out), &default_allocator());
}

TEST(TensorAllocContextTest, tensor_outliving_scope_frees_to_its_allocator) {
   CountingAllocator alloc;
   {
      DenseTensor<float> t;
      {
         const AllocScope scope(alloc);
         t = make({4}, 1.0F);
      }
      EXPECT_EQ(alloc.active_allocations(), 1);
   }
   EXPECT_EQ(alloc.deallocate_calls(), 1);
   EXPECT_EQ(alloc.active_allocations(), 0);
}

TEST(TensorAllocContextTest, factories_use_scoped_allocator) {
   CountingAllocator alloc;
   const AllocScope scope(alloc);

   const Tensor<float> z = zeros<float>({3, 3}, kTestCPU);
   const Tensor<float> soa = empty_soa<float>(8, 3, kTestCPU);
   const Tensor<float> aosoa = empty_aosoa<float>(8, 3, 4, kTestCPU);
   const Tensor<float> zl = zeros_like(z);

   EXPECT_EQ(alloc_of(z.dense()), &alloc);
   EXPECT_EQ(alloc_of(soa.soa().base()), &alloc);
   EXPECT_EQ(alloc_of(aosoa.aosoa().base()), &alloc);
   EXPECT_EQ(alloc_of(zl.dense()), &alloc);
}
