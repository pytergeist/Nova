#ifndef FUSION_AUTODIFF_GRAD_SHAPE_HPP
#define FUSION_AUTODIFF_GRAD_SHAPE_HPP

// Shape adjustments between a value's gradient and the value itself.

#include <cstddef>
#include <utility>
#include <vector>

#include "Fusion/common/Checks.hpp"
#include "Fusion/compiler/planning/OpContext.h"
#include "Fusion/core/tensor/CoreFactory.hpp"
#include "Fusion/core/tensor/Tensor.hpp"
#include "Fusion/ops/OpParams.hpp"

namespace autodiff {

// Undoes broadcasting: an input that was broadcast contributed to several
// outputs, so its gradient is the sum over the broadcast dimensions. Returns
// `grad` as is when it already matches `value`.
template <typename T>
Tensor<T> unbroadcast(const Tensor<T> &grad, const Tensor<T> &value) {
   if (!grad.is_dense() || !value.is_dense() || grad.shape() == value.shape()) {
      return grad;
   }
   const std::vector<std::size_t> target = value.shape();

   Tensor<T> out = grad;
   while (out.rank() > target.size()) {
      out = out.sum(0, /*keepdim=*/false);
   }
   for (std::size_t axis = 0; axis < out.rank(); ++axis) {
      if (target.at(axis) == 1 && out.shape().at(axis) != 1) {
         out = out.sum(axis, /*keepdim=*/true);
      }
   }
   FUSION_CHECK(out.shape() == target,
                "gradient shape is not a broadcast of its input's shape");
   return out;
}

// Undoes a reduction: spreads the gradient of x.sum(axis, keepdim) back over x.
template <typename T>
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
Tensor<T> expand_reduced(const Tensor<T> &grad, const Tensor<T> &x,
                         const ReductionParam &param) {
   std::vector<std::size_t> shape = x.shape();
   if (param.reduction_axis == fusion::planning::kGlobalReduceAxis) {
      shape.assign(shape.size(), 1);
   } else {
      shape.at(param.reduction_axis) = 1;
   }
   std::vector<T> data(grad.begin(), grad.end());
   const auto kept = Tensor<T>::from_dense(DenseTensor<T>(
       std::move(shape), std::move(data), grad.dtype(), grad.device()));
   return ones_like(x) * kept;
}

} // namespace autodiff

#endif // FUSION_AUTODIFF_GRAD_SHAPE_HPP
