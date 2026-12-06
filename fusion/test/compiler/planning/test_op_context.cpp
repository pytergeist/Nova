#include <gtest/gtest.h>

#include <array>

#include <vector>

#include "Fusion/compiler/planning/OpContextBuilders.h"
#include "Fusion/core/tensor/DenseTensor.hpp"

TEST(OpContextTest, contig_elem_strides_returns_row_major_strides_for_2d_shape) {
   const std::vector<std::size_t> shape{2, 3};
   EXPECT_EQ(fusion::planning::contig_elem_strides(shape),
             (std::vector<std::int64_t>{3, 1}));
}

TEST(OpContextTest, contig_elem_strides_returns_row_major_strides_for_3d_shape) {
   const std::vector<std::size_t> shape{2, 3, 4};
   EXPECT_EQ(fusion::planning::contig_elem_strides(shape),
             (std::vector<std::int64_t>{12, 4, 1}));
}

TEST(OpContextTest, contig_elem_strides_returns_row_major_strides_for_4d_shape) {
   const std::vector<std::size_t> shape{2, 3, 4, 5};
   EXPECT_EQ(fusion::planning::contig_elem_strides(shape),
             (std::vector<std::int64_t>{60, 20, 5, 1}));
}

TEST(OpContextTest, make_desc_from_shape_uses_provided_strides) {
   const std::vector<std::size_t> shape{2, 3};
   const std::array<std::int64_t, 2> strides{5, 1};

   const fusion::fuir::OperandDescription desc =
       fusion::planning::make_desc_from_shape<float>(shape, strides.data());

   EXPECT_EQ(desc.ndims(), 2);
   EXPECT_EQ(desc.shape, shape);
   EXPECT_EQ(desc.strides, (std::vector<std::int64_t>{5, 1}));
   EXPECT_EQ(desc.itemsize, sizeof(float));
}

TEST(OpContextTest,
     make_desc_from_shape_builds_contiguous_strides_when_strides_null) {
   const std::vector<std::size_t> shape{2, 3, 4};

   const fusion::fuir::OperandDescription desc =
       fusion::planning::make_desc_from_shape<float>(shape, nullptr);

   EXPECT_EQ(desc.ndims(), 3);
   EXPECT_EQ(desc.shape, shape);
   EXPECT_EQ(desc.strides, (std::vector<std::int64_t>{12, 4, 1}));
   EXPECT_EQ(desc.itemsize, sizeof(float));
}

TEST(OpContextTest, make_desc_from_tensor_copies_shape_and_strides) {
   const DenseTensor<float> t({2, 3}, std::vector<float>{1, 2, 3, 4, 5, 6},
                              DType::FLOAT32, Device{DeviceType::CPU, 0});

   const fusion::fuir::OperandDescription desc =
       fusion::planning::make_desc_from_tensor(t);

   EXPECT_EQ(desc.ndims(), 2);
   EXPECT_EQ(desc.shape, (std::vector<std::size_t>{2, 3}));
   EXPECT_EQ(desc.strides, (std::vector<std::int64_t>{3, 1}));
   EXPECT_EQ(desc.itemsize, sizeof(float));
}

TEST(OpContextTest,
     make_binary_op_context_uses_fastpath_for_same_shape_contiguous_inputs) {
   const DenseTensor<float> a({2, 3}, std::vector<float>{1, 2, 3, 4, 5, 6},
                              DType::FLOAT32, Device{DeviceType::CPU, 0});
   const DenseTensor<float> b({2, 3}, std::vector<float>{6, 5, 4, 3, 2, 1},
                              DType::FLOAT32, Device{DeviceType::CPU, 0});

   const fusion::planning::BinaryEwiseContext meta =
       fusion::planning::make_binary_ewise_context(a, b);

   EXPECT_EQ(meta.exec, fusion::planning::BinaryExecKind::FlatContiguous);
   EXPECT_EQ(meta.out_shape, (std::vector<std::size_t>{2, 3}));
   EXPECT_EQ(meta.fast_len, 6);
}

TEST(OpContextTest,
     make_binary_op_context_builds_broadcast_output_shape_for_broadcast_case) {
   const DenseTensor<float> a({2, 3}, std::vector<float>{1, 2, 3, 4, 5, 6},
                              DType::FLOAT32, Device{DeviceType::CPU, 0});
   const DenseTensor<float> b({1, 3}, std::vector<float>{10, 20, 30},
                              DType::FLOAT32, Device{DeviceType::CPU, 0});

   const fusion::planning::BinaryEwiseContext meta =
       fusion::planning::make_binary_ewise_context(a, b);

   EXPECT_NE(meta.exec, fusion::planning::BinaryExecKind::FlatContiguous);
   EXPECT_EQ(meta.out_shape, (std::vector<std::size_t>{2, 3}));
   EXPECT_EQ(meta.lhs.shape, (std::vector<std::size_t>{2, 3}));
   EXPECT_EQ(meta.rhs.shape, (std::vector<std::size_t>{1, 3}));
   EXPECT_EQ(meta.out.shape, (std::vector<std::size_t>{2, 3}));
}

TEST(OpContextTest, make_unary_op_context_uses_fastpath_for_contiguous_input) {
   const DenseTensor<float> a({2, 3}, std::vector<float>{1, 2, 3, 4, 5, 6},
                              DType::FLOAT32, Device{DeviceType::CPU, 0});
   const fusion::planning::UnaryEwiseContext meta =
       fusion::planning::make_unary_ewise_context(a);

   EXPECT_TRUE(meta.fastpath);
   EXPECT_EQ(meta.out_shape, (std::vector<std::size_t>{2, 3}));
   EXPECT_EQ(meta.fast_len, 6);
}

TEST(OpContextTest,
     make_reduction_op_context_global_reduce_without_keepdim_uses_fastpath) {
   const DenseTensor<float> a({2, 3}, std::vector<float>{1, 2, 3, 4, 5, 6},
                              DType::FLOAT32, Device{DeviceType::CPU, 0});

   const fusion::planning::ReductionContext meta =
       fusion::planning::make_reduction_context(
           a, fusion::planning::kGlobalReduceAxis, false);

   EXPECT_TRUE(meta.fastpath);
   EXPECT_EQ(meta.out_shape, (std::vector<std::size_t>{1}));
   EXPECT_EQ(meta.fast_len, 6);
   EXPECT_EQ(meta.reduce_len, 6);
}

TEST(
    OpContextTest,
    make_reduction_op_context_axis_reduce_without_keepdim_sets_expected_output_shape) {
   const DenseTensor<float> a({2, 3, 4}, std::vector<float>(24, 1),
                              DType::FLOAT32, Device{DeviceType::CPU, 0});

   const fusion::planning::ReductionContext meta =
       fusion::planning::make_reduction_context(a, 1, false);

   EXPECT_FALSE(meta.fastpath);
   EXPECT_EQ(meta.out_shape, (std::vector<std::size_t>{2, 4}));
   EXPECT_EQ(meta.reduction_axis, 1);
   EXPECT_FALSE(meta.keepdim);
   EXPECT_EQ(meta.reduce_len, 3);
}

TEST(OpContextTest,
     make_reduction_op_context_axis_reduce_with_keepdim_sets_expected_output_shape) {
   const DenseTensor<float> a({2, 3, 4}, std::vector<float>(24, 1.0),
                              DType::FLOAT32, Device{DeviceType::CPU, 0});

   const fusion::planning::ReductionContext meta =
       fusion::planning::make_reduction_context(a, 1, true);

   EXPECT_FALSE(meta.fastpath);
   EXPECT_EQ(meta.out_shape, (std::vector<std::size_t>{2, 1, 4}));
   EXPECT_EQ(meta.reduction_axis, 1);
   EXPECT_TRUE(meta.keepdim);
   EXPECT_EQ(meta.reduce_len, 3);
}

TEST(OpContextTest, make_contraction_op_context_einsum_infers_matmul_output_shape) {
   const DenseTensor<float> a({2, 4}, std::vector<float>(8, 1.0),
                              DType::FLOAT32, Device{DeviceType::CPU, 0});
   const DenseTensor<float> b({4, 3}, std::vector<float>(12, 1.0),
                              DType::FLOAT32, Device{DeviceType::CPU, 0});

   const fusion::fuir::binding::OperandLabelBinding binding{
       .op_axis_labels =
           {
               {0, 1}, // Out: [i, j]
               {0, 2}, // A:     [i, k]
               {2, 1}, // B:     [k, j]
           },
       .out_labels = {0, 1},
   };

   const fusion::planning::ContractionContext meta =
       fusion::planning::make_contraction_context_einsum(a, b, binding);

   EXPECT_EQ(meta.out_shape, (std::vector<std::size_t>{2, 3}));
   EXPECT_EQ(meta.lhs.shape, (std::vector<std::size_t>{2, 4}));
   EXPECT_EQ(meta.rhs.shape, (std::vector<std::size_t>{4, 3}));
   EXPECT_EQ(meta.out.shape, (std::vector<std::size_t>{2, 3}));
   EXPECT_TRUE(meta.fastpath);
}

TEST(OpContextTest, make_contraction_op_context_einsum_stores_binding) {
   const DenseTensor<float> a({2, 4}, std::vector<float>(8, 1.0F),
                              DType::FLOAT32, Device{DeviceType::CPU, 0});
   const DenseTensor<float> b({4, 3}, std::vector<float>(12, 1.0F),
                              DType::FLOAT32, Device{DeviceType::CPU, 0});

   const fusion::fuir::binding::OperandLabelBinding binding{
       .op_axis_labels =
           {
               {0, 1}, // Out: [i, j]
               {0, 2}, // A:     [i, k]
               {2, 1}, // B:     [k, j]
           },
       .out_labels = {0, 1},
   };

   fusion::planning::ContractionContext meta =
       fusion::planning::make_contraction_context_einsum(a, b, binding);

   EXPECT_EQ(meta.binding.out_labels, (std::vector<fusion::fuir::Label>{0, 1}));
   ASSERT_EQ(meta.binding.op_axis_labels.size(), 3);
   EXPECT_EQ(meta.binding.op_axis_labels.at(0),
             (std::vector<fusion::fuir::Label>{0, 1}));
   EXPECT_EQ(meta.binding.op_axis_labels.at(1),
             (std::vector<fusion::fuir::Label>{0, 2}));
   EXPECT_EQ(meta.binding.op_axis_labels.at(2),
             (std::vector<fusion::fuir::Label>{2, 1}));
}