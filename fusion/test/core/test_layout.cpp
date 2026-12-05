#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "Fusion/core/Layout.h"

using fusion::core::calc_contiguous;

TEST(LayoutTest, rank_zero_is_contiguous) {
   EXPECT_TRUE(calc_contiguous({}, {}));
}

TEST(LayoutTest, row_major_strides_are_contiguous) {
   const std::vector<std::size_t> shape{2, 3};
   const std::vector<std::int64_t> strides{3, 1};
   EXPECT_TRUE(calc_contiguous(shape, strides));
}

TEST(LayoutTest, transposed_strides_are_not_contiguous) {
   const std::vector<std::size_t> shape{2, 3};
   const std::vector<std::int64_t> strides{1, 2};
   EXPECT_FALSE(calc_contiguous(shape, strides));
}

TEST(LayoutTest, size_one_dims_ignore_stride) {
   const std::vector<std::size_t> shape{1, 3};
   const std::vector<std::int64_t> strides{4, 1};
   EXPECT_TRUE(calc_contiguous(shape, strides));
}

TEST(LayoutTest, mismatched_rank_is_not_contiguous) {
   const std::vector<std::size_t> shape{2, 3};
   const std::vector<std::int64_t> strides{1};
   EXPECT_FALSE(calc_contiguous(shape, strides));
   EXPECT_FALSE(calc_contiguous({}, strides));
}
