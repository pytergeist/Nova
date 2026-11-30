#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "Fusion/common/ByteCast.hpp"
#include "Fusion/compiler/planning/OpContextBuilders.h"
#include "Fusion/core/tensor/DenseTensor.hpp"
#include "Fusion/execution/iter/DenseIter.hpp"

namespace {

using BinarySegment = fusion::dense::iter::DenseSegmentView<2, 1>;

// Elementwise plan with {out, lhs, rhs} operands, all affine.
fusion::planning::ElementwisePlan make_affine_plan(const std::size_t out_ndim) {
   fusion::planning::ElementwisePlan plan{};
   plan.exec.core.num_operands = 3;
   plan.exec.core.out_ndim = out_ndim;
   plan.exec.core.itemsize = sizeof(float);

   plan.exec.access.operands.resize(3);
   for (auto &access : plan.exec.access.operands) {
      access.access = fusion::fuir::AccessKind::Affine;
   }
   return plan;
}

void expect_segment_pointers(const BinarySegment &segment,
                             const std::array<std::byte *, 1> &outputs,
                             const std::array<const std::byte *, 2> &inputs) {
   EXPECT_EQ(segment.outputs.at(0), outputs.at(0));
   EXPECT_EQ(segment.inputs.at(0), inputs.at(0));
   EXPECT_EQ(segment.inputs.at(1), inputs.at(1));
}

void expect_segment_strides(const BinarySegment &segment,
                            const std::int64_t stride) {
   EXPECT_EQ(segment.output_byte_stride.at(0).stride, stride);
   EXPECT_EQ(segment.input_byte_stride.at(0).stride, stride);
   EXPECT_EQ(segment.input_byte_stride.at(1).stride, stride);
}

} // namespace

TEST(DenseIterTest, for_each_outer_then_inner_with_zero_dim_calls_inner_once) {
   const fusion::planning::ElementwisePlan plan = make_affine_plan(0);
   const fusion::dense::iter::DenseIterPlanView view =
       fusion::dense::iter::dense_iter_view(plan);

   float out = 0.0F;
   const float a = 1.0F;
   const float b = 1.0F;

   const std::array<std::byte *, 1> outputs{fusion::as_bytes(&out)};
   const std::array<const std::byte *, 2> inputs{fusion::as_bytes(&a),
                                                 fusion::as_bytes(&b)};

   int calls = 0;
   fusion::dense::iter::for_each_outer_then_inner<2, 1>(
       view, outputs, inputs, [&](const BinarySegment &segment) {
          ++calls;
          EXPECT_EQ(segment.len, 1);
          expect_segment_pointers(segment, outputs, inputs);
          expect_segment_strides(segment, 0);
       });

   EXPECT_EQ(calls, 1);
}

TEST(DenseIterTest, for_each_outer_then_inner_2_dim_calls_inner_per_outer_row) {
   constexpr std::size_t rows = 2;
   constexpr std::size_t cols = 3;
   constexpr auto elem_bytes = static_cast<std::int64_t>(sizeof(float));

   fusion::planning::ElementwisePlan plan = make_affine_plan(2);

   auto &dense =
       std::get<fusion::planning::DenseTraversalPlan>(plan.exec.traversal);
   dense.loop = {
       fusion::lowering::LoopDim{.size = rows,
                                 .kind = fusion::fuir::IndexKind::Independent},
       fusion::lowering::LoopDim{.size = cols,
                                 .kind = fusion::fuir::IndexKind::Independent},
   };
   for (auto &access : plan.exec.access.operands) {
      access.affine.byte_stride_per_loop = {
          static_cast<std::int64_t>(cols) * elem_bytes,
          elem_bytes,
      };
   }

   const fusion::dense::iter::DenseIterPlanView view =
       fusion::dense::iter::dense_iter_view(plan);

   TensorBuffer out = TensorBuffer::allocate_elements_with<float>(
       &default_allocator(), rows * cols);
   const TensorBuffer a = TensorBuffer::allocate_elements_with<float>(
       &default_allocator(), rows * cols);
   const TensorBuffer b = TensorBuffer::allocate_elements_with<float>(
       &default_allocator(), rows * cols);

   const std::array<std::byte *, 1> outputs{
       fusion::as_bytes(out.data<float>())};
   const std::array<const std::byte *, 2> inputs{
       fusion::as_bytes(a.data<float>()), fusion::as_bytes(b.data<float>())};

   int calls = 0;
   fusion::dense::iter::for_each_outer_then_inner<2, 1>(
       view, outputs, inputs, [&](const BinarySegment &segment) {
          ++calls;
          EXPECT_EQ(segment.len, static_cast<std::int64_t>(cols));
          expect_segment_strides(segment, elem_bytes);
       });

   EXPECT_EQ(calls, static_cast<int>(rows));
}
