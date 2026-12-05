#ifndef FUSION_AUTODIFF_AD_FACTORY_HPP
#define FUSION_AUTODIFF_AD_FACTORY_HPP

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "Fusion/autodiff/ADTensor.hpp"
#include "Fusion/core/tensor/CoreFactory.hpp"

namespace fusion::factory {

// -----------------------------------------------------------------------------
// ADTensor factories
// -----------------------------------------------------------------------------

template <typename T> ADTensor<T> ad_zeros_like(const ADTensor<T> &other) {
   const Tensor<T> value = zeros_like(other.base());
   return ADTensor<T>(std::move(value), other.requires_grad());
}

template <typename T> ADTensor<T> ad_ones_like(const ADTensor<T> &other) {
   const Tensor<T> value = ones_like(other.base());
   return ADTensor<T>(std::move(value), other.requires_grad());
}

template <typename T>
ADTensor<T> ad_zeros(const std::vector<std::size_t> &shape, Device device,
                     bool requires_grad = false, DType dtype = DType::FLOAT32,
                     IAllocator *allocator = nullptr) {
   Tensor<T> value = zeros<T>(shape, device, dtype, allocator);
   return ADTensor<T>(std::move(value), requires_grad);
}

template <typename T>
ADTensor<T> ad_ones(const std::vector<std::size_t> &shape, Device device,
                    bool requires_grad = false, DType dtype = DType::FLOAT32,
                    IAllocator *allocator = nullptr) {
   Tensor<T> value = ones<T>(shape, device, dtype, allocator);
   return ADTensor<T>(std::move(value), requires_grad);
}

template <typename T>
ADTensor<T> ad_empty(const std::vector<std::size_t> &shape, Device device,
                     bool requires_grad = false, DType dtype = DType::FLOAT32,
                     IAllocator *allocator = nullptr) {
   Tensor<T> value = empty<T>(shape, device, dtype, allocator);
   return ADTensor<T>(std::move(value), requires_grad);
}

template <typename T>
ADTensor<T>
ad_from_vector(const std::vector<std::size_t> &shape, std::vector<T> data,
               Device device, bool requires_grad = false,
               DType dtype = DType::FLOAT32, IAllocator *allocator = nullptr) {
   Tensor<T> value =
       from_vector<T>(shape, std::move(data), device, dtype, allocator);
   return ADTensor<T>(std::move(value), requires_grad);
}

template <typename T>
ADTensor<T> ad_empty_soa(std::uint64_t n_items, std::size_t dim, Device device,
                         bool requires_grad = false,
                         DType dtype = DType::FLOAT32,
                         IAllocator *allocator = nullptr) {
   Tensor<T> value = empty_soa<T>(n_items, dim, device, dtype, allocator);
   return ADTensor<T>(std::move(value), requires_grad);
}

template <typename T>
ADTensor<T>
ad_empty_aosoa(std::uint64_t n_items, std::size_t dim, std::size_t tile,
               Device device, bool requires_grad = false,
               DType dtype = DType::FLOAT32, IAllocator *allocator = nullptr) {
   Tensor<T> value =
       empty_aosoa<T>(n_items, dim, tile, device, dtype, allocator);
   return ADTensor<T>(std::move(value), requires_grad);
}

} // namespace fusion::factory

// Global compatibility aliases (unqualified zeros<T>(...) etc.); prefer
// fusion::factory::... explicitly.
using fusion::factory::ad_empty;
using fusion::factory::ad_empty_aosoa;
using fusion::factory::ad_empty_soa;
using fusion::factory::ad_from_vector;
using fusion::factory::ad_ones;
using fusion::factory::ad_ones_like;
using fusion::factory::ad_zeros;
using fusion::factory::ad_zeros_like;

#endif // FUSION_AUTODIFF_AD_FACTORY_HPP
