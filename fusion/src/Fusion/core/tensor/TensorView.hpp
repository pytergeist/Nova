#ifndef TENSOR_VIEW_H
#define TENSOR_VIEW_H

#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

// TODO: this is the storage layer - core is leaking in here
#include "../dtype/Dtype.h"
#include "Fusion/core/Layout.h"

template <typename T> class TensorView {
 public:
   struct Dims {
      std::size_t rank;
      std::size_t ndims;
   };

   TensorView() = default;
   TensorView(T *data, std::vector<size_t> shape, std::vector<int64_t> strides,
              const Dims dims, DType dtype = DType::FLOAT32)
       : data_(data), shape_(std::move(shape)), strides_(std::move(strides)),
         rank_(dims.rank), ndims_(dims.ndims), dtype_(dtype) {};

   TensorView(const TensorView &) = delete;
   TensorView &operator=(const TensorView &) = delete;
   TensorView(TensorView &&) noexcept = delete;
   TensorView &operator=(TensorView &&) noexcept = delete;
   ~TensorView() = default;

   const std::vector<std::size_t> &shape() const noexcept { return shape_; }

   const std::vector<std::int64_t> &strides() const noexcept { return strides_; }

   std::size_t rank() const noexcept { return rank_; }

   std::size_t ndims() const noexcept { return ndims_; }

   T *data() noexcept { return data_; };
   const T *data() const noexcept { return data_; };

   bool is_contiguous() const noexcept {
      return fusion::core::calc_contiguous(shape_, strides_);
   }

 private:
   T *data_ = nullptr;
   std::vector<std::size_t> shape_;
   std::vector<std::int64_t> strides_;
   std::size_t rank_{0};
   std::size_t ndims_{0};
   DType dtype_{DType::FLOAT32};
};

#endif // TENSOR_VIEW_H
