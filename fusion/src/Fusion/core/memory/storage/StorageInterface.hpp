#ifndef TENSOR_STORAGE_H
#define TENSOR_STORAGE_H

#include <cstddef>
#include <vector>

#include "Fusion/core/device/Device.h"

#include "TensorBuffer.hpp"
template <typename T> class ITensorStorage {
 public:
   ITensorStorage() = default;
   virtual ~ITensorStorage() = default;

   // Polymorphic interface: no copying or moving (prevents slicing).
   ITensorStorage(const ITensorStorage &) = delete;
   ITensorStorage &operator=(const ITensorStorage &) = delete;
   ITensorStorage(ITensorStorage &&) = delete;
   ITensorStorage &operator=(ITensorStorage &&) = delete;

   // raw data access - this allows access to either
   // mutable or immutable raw data in child class
   virtual TensorBuffer &data() = 0;
   virtual const TensorBuffer &data() const = 0; // check this
   virtual T *data_ptr() = 0;
   virtual const T *data_ptr() const = 0;

   [[nodiscard]] virtual size_t size() const = 0;
   [[nodiscard]] virtual Device device() const = 0;
};

#endif // TENSOR_STORAGE_H
