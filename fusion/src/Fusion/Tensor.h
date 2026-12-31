#ifndef FUSION_PUBLIC_TENSOR_H
#define FUSION_PUBLIC_TENSOR_H

#include "Fusion/autodiff/ADTensor.h"
#include "Fusion/core/tensor/AoSoATensor.h"
#include "Fusion/core/tensor/DenseTensor.h"
#include "Fusion/core/tensor/SoATensor.h"
#include "Fusion/core/tensor/Tensor.h"

namespace fusion {

template <typename T> using ValueTensor = Tensor<T>;

template <typename T> using DifferentiableTensor = ADTensor<T>;

template <typename T> using DenseTensor = DenseTensor<T>;

} // namespace fusion

#endif // FUSION_PUBLIC_TENSOR_H