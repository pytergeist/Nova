#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

#include "Fusion/core/tensor/DenseTensor.hpp"

TEST(ExecutionCPUReductionTest,
     tag_fallback_reduction_accumulates_into_output) {
   const std::array<float, 5> a{1., 2., 3., 4., 5.};
   std::array<float, 1> out{1.};
   fusion::execution::cpu::detail::reduction_scalar_fallback<float, SumSIMD>(
       out.data(), a.data(), {.out = 0, .operand = 1},
       static_cast<std::int64_t>(a.size()));

   EXPECT_FLOAT_EQ(out.at(0), 16.);
}

TEST(ExecutionCPUReductionTest, tag_fallback_reduction_respects_strides) {
   const std::array<float, 5> a{1., 2., 3., 4., 5.};
   std::array<float, 1> out{1.};
   fusion::execution::cpu::detail::reduction_scalar_fallback<float, SumSIMD>(
       out.data(), a.data(), {.out = 0, .operand = 2}, 3);

   EXPECT_FLOAT_EQ(out.at(0), 10.);
}

TEST(ExecutionCPUReductionTest,
     reduction_tag_global_fastpath_sums_all_elements) {
   const std::vector<float> a_data{1, 2, 3, 4, 5, 6};
   DenseTensor<float> a({2, 3}, a_data, DType::FLOAT32,
                        Device{DeviceType::CPU, 0});
   DenseTensor<float> out({1}, DType::FLOAT32, Device{DeviceType::CPU, 0});
   std::ranges::fill(out, 0.0F); // reduction accumulates into out

   const fusion::planning::ReductionContext ctx =
       fusion::planning::make_reduction_context(
           a, fusion::planning::kGlobalReduceAxis, false);
   ASSERT_TRUE(ctx.fastpath);
   ASSERT_EQ(ctx.fast_len, 6);

   fusion::execution::cpu::reduction<float, SumTag>(out.get_ptr(), a.get_ptr(),
                                                    out.flat_size(), ctx);

   EXPECT_FLOAT_EQ(out.at(0), 21.);
}

TEST(ExecutionCPUReductionTest,
     reduction_tag_axis_path_reduces_requested_axis) {
   const std::vector<float> a_data{
       1, 2, 3, 4, 5, 6,
   };
   DenseTensor<float> a({2, 3}, a_data, DType::FLOAT32,
                        Device{DeviceType::CPU, 0});
   DenseTensor<float> out({2}, DType::FLOAT32, Device{DeviceType::CPU, 0});
   std::ranges::fill(out, 0.0F); // reduction accumulates into out

   const fusion::planning::ReductionContext ctx =
       fusion::planning::make_reduction_context(a, 1, false);
   ASSERT_FALSE(ctx.fastpath);
   ASSERT_EQ(ctx.out_shape, (std::vector<std::size_t>{2}));

   fusion::execution::cpu::reduction<float, SumTag>(out.get_ptr(), a.get_ptr(),
                                                    out.flat_size(), ctx);

   EXPECT_FLOAT_EQ(out.at(0), 6.);
   EXPECT_FLOAT_EQ(out.at(1), 15.);
}