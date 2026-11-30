#ifndef TENSOR_HELPERS_H
#define TENSOR_HELPERS_H

#include <algorithm>
#include <pybind11/numpy.h>
#include <stdexcept>
#include <vector>

#include "Fusion/Tensor.h"
#include "Fusion/autodiff/ADTensor.hpp"

namespace py = pybind11;

namespace tensor_py_helpers {
template <typename T>
inline py::array_t<float> tensor_to_numpy(const ADTensor<float> &t) {
   // Grab the shape vector
   const auto &shape = t.shape();
   const size_t ndim = shape.size();
   const size_t total = t.base().flat_size();

   // Build Python-side shape and stride arrays
   const std::vector<ssize_t> py_shape(shape.begin(), shape.end());
   std::vector<ssize_t> py_strides(ndim);
   // C‐contiguous: stride of last dim is sizeof(float)
   ssize_t running = sizeof(float);
   for (std::size_t i = ndim; i-- > 0;) {
      py_strides.at(i) = running;
      running *= static_cast<ssize_t>(shape.at(i));
   }

   // Allocate the array
   py::array_t<float> arr(py_shape, py_strides);
   auto buf = arr.request();
   float *dst = static_cast<float *>(buf.ptr);

   // Copy from our flat std::vector<float>
   const auto &src = t.base().raw_data();
   if (t.size() != total) {
      throw std::runtime_error("tensor_to_numpy: size mismatch");
   }
   std::ranges::copy(t, dst);

   return arr;
}

} // namespace tensor_py_helpers

#endif // TENSOR_HELPERS_H
