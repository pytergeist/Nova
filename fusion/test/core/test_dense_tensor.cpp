#include <gtest/gtest.h>

#include <span>

#include <vector>

#include "Fusion/core/tensor/DenseTensor.hpp"

// TODO: create a make_tensor helper

TEST(DenseTensorTest, default_constructed_tensor_is_uninitialised) {
   const DenseTensor<float> t;

   EXPECT_FALSE(t.is_initialised());
   EXPECT_TRUE(t.empty());
   EXPECT_TRUE(t.shape().empty());
   EXPECT_TRUE(t.strides().empty());
}

TEST(DenseTensorTest, construct_from_shape_and_data_initialises_storage) {
   const std::vector<float> t_data{1, 2, 3, 4, 5, 6};
   DenseTensor<float> t({2, 3}, t_data, DType::FLOAT32,
                        Device{DeviceType::CPU, 0});

   EXPECT_TRUE(t.is_initialised());
   EXPECT_FALSE(t.empty());
   EXPECT_NE(t.get_ptr(), nullptr);
}

TEST(DenseTensorTest, construct_from_shape_and_data_preserves_shape_and_strides) {
   const std::vector<float> t_data{1, 2, 3, 4, 5, 6};
   const DenseTensor<float> t({2, 3}, t_data, DType::FLOAT32,
                              Device{DeviceType::CPU, 0});

   EXPECT_EQ(t.shape(), (std::vector<std::size_t>{2, 3}));
   EXPECT_EQ(t.strides(), (std::vector<std::int64_t>{3, 1}));
   EXPECT_EQ(t.rank(), 2);
   EXPECT_EQ(t.ndims(), 2);
   EXPECT_TRUE(t.is_contiguous());
}

TEST(DenseTensorTest, construct_from_shape_and_data_copies_values) {
   const std::vector<float> t_data{1, 2, 3, 4, 5, 6};
   DenseTensor<float> t({2, 3}, t_data, DType::FLOAT32,
                        Device{DeviceType::CPU, 0});

   ASSERT_NE(t.get_ptr(), nullptr);
   EXPECT_FLOAT_EQ(t.at(0), 1.0);
   EXPECT_FLOAT_EQ(t.at(1), 2.0);
   EXPECT_FLOAT_EQ(t.at(2), 3.0);
   EXPECT_FLOAT_EQ(t.at(3), 4.0);
   EXPECT_FLOAT_EQ(t.at(4), 5.0);
   EXPECT_FLOAT_EQ(t.at(5), 6.0);
}

TEST(DenseTensorTest, construct_from_shape_only_allocates_storage) {
   DenseTensor<float> t({2, 3}, DType::FLOAT32, Device{DeviceType::CPU, 0});

   EXPECT_TRUE(t.is_initialised());
   EXPECT_FALSE(t.empty());
   EXPECT_EQ(t.shape(), (std::vector<std::size_t>{2, 3}));
   EXPECT_EQ(t.strides(), (std::vector<std::int64_t>{3, 1}));
   EXPECT_EQ(t.flat_size(), 6);
   EXPECT_NE(t.get_ptr(), nullptr);
}

TEST(DenseTensorTest, construct_rejects_empty_shape) {
   EXPECT_THROW((DenseTensor<float>({}, std::vector<float>{}, DType::FLOAT32,
                                    Device{DeviceType::CPU, 0})),
                std::runtime_error);
}

TEST(DenseTensorTest, construct_rejects_data_size_mismatch) {
   EXPECT_THROW(
       (DenseTensor<float>({2, 3}, std::vector<float>{1, 2, 3}, DType::FLOAT32,
                           Device{DeviceType::CPU, 0})),
       std::runtime_error);
}

// TODO: Depricate this test once multiple backends added
TEST(DenseTensorTest, construct_rejects_non_cpu_device) {
   EXPECT_THROW(
       (DenseTensor<float>({2, 3}, std::vector<float>{1, 2, 3, 4, 5, 6},
                           DType::FLOAT32, Device{DeviceType::CUDA, 0})),
       std::runtime_error);
}

TEST(DenseTensorTest, dtype_size_matches_dtype) {
   const std::vector<float> t_data{1, 2};
   const DenseTensor<float> t({2}, t_data, DType::FLOAT32,
                              Device{DeviceType::CPU, 0});

   EXPECT_EQ(t.dtype(), DType::FLOAT32);
   EXPECT_EQ(t.dtype_size(), sizeof(float));
}

TEST(DenseTensorTest, size_and_flat_size_match_number_of_elements) {
   const std::vector<float> t_data{1, 2, 3, 4, 5, 6};
   const DenseTensor<float> t({2, 3}, t_data, DType::FLOAT32,
                              Device{DeviceType::CPU, 0});

   EXPECT_EQ(t.size(), 6);
   EXPECT_EQ(t.flat_size(), 6);
}

TEST(DenseTensorTest, get_ptr_returns_underlying_storage_pointer) {
   const std::vector<float> t_data{1, 2, 3, 4};
   DenseTensor<float> t({2, 2}, t_data, DType::FLOAT32,
                        Device{DeviceType::CPU, 0});

   EXPECT_EQ(t.get_ptr(), t.raw_data().data<float>());
}

TEST(DenseTensorTest, begin_end_span_whole_tensor) {
   const std::vector<float> t_data{1, 2, 3, 4};
   DenseTensor<float> t({2, 2}, t_data, DType::FLOAT32,
                        Device{DeviceType::CPU, 0});

   EXPECT_EQ(t.end() - t.begin(), 4);
   const std::span<const float> values(t.begin(), t.end());
   EXPECT_EQ(std::vector<float>(values.begin(), values.end()),
             (std::vector<float>{1, 2, 3, 4}));
}

TEST(DenseTensorTest, clear_sets_all_elements_to_zero) {
   const std::vector<float> t_data{1, 2, 3, 4};
   DenseTensor<float> t({2, 2}, t_data, DType::FLOAT32,
                        Device{DeviceType::CPU, 0});

   t.clear();

   EXPECT_FLOAT_EQ(t.at(0), 0.0);
   EXPECT_FLOAT_EQ(t.at(1), 0.0);
   EXPECT_FLOAT_EQ(t.at(2), 0.0);
   EXPECT_FLOAT_EQ(t.at(3), 0.0);
}

TEST(DenseTensorTest, view_returns_matching_metadata_and_pointer) {
   const std::vector<float> t_data{1, 2, 3, 4, 5, 6};
   DenseTensor<float> t({2, 3}, t_data, DType::FLOAT32,
                        Device{DeviceType::CPU, 0});

   TensorView<float> v = t.view();

   EXPECT_EQ(v.shape(), t.shape());
   EXPECT_EQ(v.strides(), t.strides());
   EXPECT_EQ(v.rank(), t.rank());
   EXPECT_EQ(v.ndims(), t.ndims());
   EXPECT_EQ(v.data(), t.get_ptr());
}

TEST(DenseTensorTest, copy_construction_preserves_contents) {
   const std::vector<float> a_data{1, 2, 3, 4};
   const DenseTensor<float> a({2, 2}, a_data, DType::FLOAT32,
                              Device{DeviceType::CPU, 0});

   // The copy is the subject under test.
   const DenseTensor<float> b(a); // NOLINT(performance-unnecessary-copy-initialization)

   EXPECT_EQ(b.shape(), a.shape());
   EXPECT_EQ(b.strides(), a.strides());
   EXPECT_FLOAT_EQ(b.at(0), 1.0);
   EXPECT_FLOAT_EQ(b.at(3), 4.0);
}

TEST(DenseTensorTest, move_construction_preserves_contents) {
   const std::vector<float> a_data{1, 2, 3, 4};
   DenseTensor<float> a({2, 2}, a_data, DType::FLOAT32,
                        Device{DeviceType::CPU, 0});

   const DenseTensor<float> b(std::move(a));

   EXPECT_TRUE(b.is_initialised());
   EXPECT_EQ(b.shape(), (std::vector<std::size_t>{2, 2}));
   EXPECT_EQ(b.strides(), (std::vector<std::int64_t>{2, 1}));
   EXPECT_FLOAT_EQ(b.at(0), 1.0);
   EXPECT_FLOAT_EQ(b.at(3), 4.0);
}

TEST(DenseTensorTest, constructed_tensor_has_single_ownership_of_storage) {
   const std::vector<float> a_data{1, 2, 3, 4};
   const DenseTensor<float> a({2, 2}, a_data, DType::FLOAT32,
                              Device{DeviceType::CPU, 0});

   EXPECT_EQ(a.storage_use_count(), 1);
}

TEST(DenseTensorTest, move_construction_transfers_single_ownership_of_storage) {
   const std::vector<float> a_data{1, 2, 3, 4};
   DenseTensor<float> a({2, 2}, a_data, DType::FLOAT32,
                        Device{DeviceType::CPU, 0});

   const DenseTensor<float> b(std::move(a));
   EXPECT_EQ(b.storage_use_count(), 1);
   // Deliberately inspects the moved-from state.
   EXPECT_EQ(a.storage_use_count(), 0); // NOLINT(bugprone-use-after-move,clang-analyzer-cplusplus.Move)
}

TEST(DenseTensorTest, move_assignment_transfers_single_ownership) {
   const std::vector<float> a_data{1, 2, 3, 4};
   DenseTensor<float> a({2, 2}, a_data, DType::FLOAT32,
                        Device{DeviceType::CPU, 0});

   DenseTensor<float> b;
   b = std::move(a);
   EXPECT_EQ(b.storage_use_count(), 1);
   // Deliberately inspects the moved-from state.
   EXPECT_EQ(a.storage_use_count(), 0); // NOLINT(bugprone-use-after-move,clang-analyzer-cplusplus.Move)
}

TEST(DenseTensorTest, tensor_view_does_not_increment_use_count) {
   const std::vector<float> a_data{1, 2, 3, 4};
   DenseTensor<float> a({2, 2}, a_data, DType::FLOAT32,
                        Device{DeviceType::CPU, 0});

   const TensorView<float> b = a.view();

   EXPECT_EQ(a.storage_use_count(), 1);
}
