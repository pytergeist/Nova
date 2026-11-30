#ifndef DENSE_STORAGE_H
#define DENSE_STORAGE_H

#include <algorithm>

#include "Fusion/common/Log.hpp"

#include "StorageInterface.hpp"
#include "TensorBuffer.hpp"

#include "Fusion/core/memory/alloc/AllocatorInterface.h"

#include <cstddef>

// TODO: Who owns shapes and strides here? should it be storage layer or Tensor
// wrappers?
template <typename T> class NDTensorStorage : public ITensorStorage<T> {

 public: // TODO: Be careful here - do we want this ptr to be mutable?
   explicit NDTensorStorage(std::vector<size_t> shape, const std::vector<T> &data,
                            Device device, IAllocator *allocator)
       : shape_(std::move(shape)), data_(copy_data_to_buff(data, allocator)),
         device_(device), allocator_(allocator) {};

   ~NDTensorStorage() override = default;

   // Owns a non-copyable TensorBuffer and is only held via shared_ptr.
   NDTensorStorage(const NDTensorStorage &) = delete;
   NDTensorStorage &operator=(const NDTensorStorage &) = delete;
   NDTensorStorage(NDTensorStorage &&) = delete;
   NDTensorStorage &operator=(NDTensorStorage &&) = delete;

   explicit NDTensorStorage(std::vector<size_t> shape, std::size_t count,
                            Device device, IAllocator *allocator)
       : shape_(std::move(shape)),
         data_(TensorBuffer::allocate_elements_with<T>(allocator, count)),
         device_(device), allocator_(allocator) {}

   TensorBuffer init_buff_size(std::vector<size_t> &shape,
                               IAllocator *allocator) {
      size_t s = get_storage_size(shape);
      TensorBuffer buff = TensorBuffer::allocate_elements_with<T>(allocator, s);
      buff.data_as<T>();
      return buff;
   }

   std::size_t get_storage_size(std::vector<size_t> &shape) {
      std::size_t size = 1;
      for (const unsigned long i : shape) {
         size *= i;
      }
      return size;
   }

   TensorBuffer copy_data_to_buff(const std::vector<T> &vec,
                                  IAllocator *allocator) {
      TensorBuffer buff =
          TensorBuffer::allocate_elements_with<T>(allocator, vec.size());
      buff.data_as<T>();
      buff.copy_from<T>(vec, 0); // TODO: dynamically calculate the byte offset
      return buff;
   }

   TensorBuffer &data() override { return data_; }
   const TensorBuffer &data() const override { return data_; }
   T *data_ptr() override { return data_.data<T>(); }
   const T *data_ptr() const override { return data_.data<T>(); }

   [[nodiscard]] std::size_t size() const override { return data_.size<T>(); }
   [[nodiscard]] Device device() const override { return device_; }

 private:
   std::vector<size_t> shape_, strides_;
   TensorBuffer data_;
   IAllocator *allocator_;
   Device device_;
};

#endif // DENSE_STORAGE_H
