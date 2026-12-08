#ifndef TENSOR_BUFFER_H
#define TENSOR_BUFFER_H

#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <span>
#include <stdexcept>
#include <vector>

#include "Fusion/common/ByteCast.hpp"
#include "Fusion/common/Log.hpp"
#include "Fusion/common/error/Check.h"

#include "Fusion/core/memory/alloc/AllocContext.h"
#include "Fusion/core/memory/alloc/AllocTypes.h"
#include "Fusion/core/memory/alloc/AllocatorInterface.h"

// TODO: this is only used in test - move somewhere else
inline void *aligned_alloc_bytes(size_t alignment, size_t size) {
   if (alignment < alignof(void *) || (alignment & (alignment - 1)) != 0) {
      throw std::invalid_argument(
          "alignment must be a power of two and >= alignof(void*)");
   }

   void *p = nullptr;
   const int rc = posix_memalign(&p, alignment, size);
   if (rc != 0 || p == nullptr) {
      throw std::bad_alloc();
   }
   return p;
}

class TensorBuffer {
 public:
   TensorBuffer() = default;

   // Allocates from the current context allocator (see AllocContext.h). This
   // is the path tensors/storage use; the allocator is not a dependency of the
   // buffer's owner.
   static TensorBuffer allocate(std::size_t size_bytes,
                                Alignment alignment = kDefaultAlignment) {
      return allocate_with(&fusion::alloc::current_allocator(), size_bytes,
                           alignment);
   }

   template <typename T>
   static TensorBuffer
   allocate_elements(std::size_t count,
                     Alignment alignment = kDefaultAlignment) {
      return allocate(count * sizeof(T), alignment);
   }

   // Explicit low-level form: allocate from a specific allocator.
   static TensorBuffer allocate_with(IAllocator *alloc, std::size_t size_bytes,
                                     Alignment alignment = kDefaultAlignment) {
      if (size_bytes == 0) {
         return {};
      }
      FUSION_CHECK(alloc != nullptr, "allocate_with: allocator is null");
      void *p = alloc->allocate(size_bytes, alignment);
      return TensorBuffer(p, size_bytes, alignment, alloc);
   }

   template <typename T>
   static TensorBuffer
   allocate_elements_with(IAllocator *alloc, std::size_t count,
                          Alignment alignment = kDefaultAlignment) {
      return allocate_with(alloc, count * sizeof(T), alignment);
   }

   // The whole allocation as bytes.
   std::span<std::byte> bytes() noexcept {
      return {static_cast<std::byte *>(ptr_.get()), size_};
   }
   std::span<const std::byte> bytes() const noexcept {
      return {static_cast<const std::byte *>(ptr_.get()), size_};
   }

   template <typename T> T *data_as(std::size_t byte_off = 0) noexcept {
      return fusion::from_bytes<T>(bytes().subspan(byte_off).data());
   }

   template <typename T>
   const T *data_as(std::size_t byte_off = 0) const noexcept {
      return fusion::from_bytes<T>(bytes().subspan(byte_off).data());
   }

   TensorBuffer(const TensorBuffer &) = delete;
   TensorBuffer &operator=(const TensorBuffer &) = delete;
   TensorBuffer(TensorBuffer &&) noexcept = default;
   TensorBuffer &operator=(TensorBuffer &&) noexcept = default;
   ~TensorBuffer() = default;

   void *data() noexcept { return ptr_.get(); };
   const void *data() const noexcept { return ptr_.get(); };

   template <typename T> T *data() noexcept { return data_as<T>(0); }

   template <typename T> const T *data() const noexcept {
      return data_as<const T>(0);
   }

   // Typed view over the whole buffer (size_bytes() / sizeof(T) elements).
   template <typename T> std::span<T> as_span() noexcept {
      return {data<T>(), size<T>()};
   }
   template <typename T> std::span<const T> as_span() const noexcept {
      return {data<T>(), size<T>()};
   }

   template <typename T> T *data_ptr(std::size_t elem_off = 0) noexcept {
      return data_as<T>(elem_off * sizeof(T));
   }

   template <typename T>
   const T *data_ptr(std::size_t elem_off = 0) const noexcept {
      return data_as<const T>(elem_off * sizeof(T));
   }

   void swap(TensorBuffer &other) noexcept {
      std::swap(ptr_, other.ptr_);
      std::swap(size_, other.size_);
      std::swap(alignment_, other.alignment_);
   }

   template <typename T> std::size_t size() const noexcept {
      return size_ / sizeof(T);
   };
   std::size_t size_bytes() const noexcept { return size_; };
   bool empty() const noexcept { return size_ == 0; };
   std::size_t alignment() const noexcept { return alignment_; };
   // The allocator this buffer's memory came from (and will be returned to).
   IAllocator *allocator() const noexcept { return ptr_.get_deleter().alloc; }
   explicit operator bool() const noexcept { return ptr_ != nullptr; };

   template <typename T>
   void copy_from(const std::vector<T> &src, std::size_t dst_elem_offset = 0) {
      if (size_bytes() == 0 || src.empty()) {
         throw std::out_of_range("copy_from: dst buffer or src is empty");
      }

      const std::size_t needed_bytes =
          (dst_elem_offset + src.size()) * sizeof(T);
      if (needed_bytes > size_bytes()) {
         throw std::out_of_range(
             "copy_from: dst buffer too small for copy (with offset)");
      }

      std::memcpy(data_ptr<T>(dst_elem_offset), src.data(),
                  src.size() * sizeof(T));
   }

   template <typename T> T *begin() noexcept { return data_ptr<T>(0); }

   template <typename T> const T *begin() const noexcept {
      return data_as<const T>(0);
   }

   template <typename T> T *end() noexcept {
      return std::to_address(as_span<T>().end());
   }

   template <typename T> const T *end() const noexcept {
      return std::to_address(as_span<T>().end());
   }

 private:
   struct Deleter {
      IAllocator *alloc{};
      size_t size{};
      size_t alignment{};

      void operator()(void *p) const noexcept {
         if (p == nullptr) {
            return;
         }
         if (alloc != nullptr) {
            alloc->deallocate(p);
         } else {
            // Deleter is noexcept: logging may allocate/throw, so swallow.
            try {
               fusionlog::logi("Alloc non null");
            } catch (...) { // NOLINT(bugprone-empty-catch)
            }
         }
      }
   };
   std::unique_ptr<void, Deleter> ptr_{nullptr, Deleter{}};
   size_t size_{0};
   size_t alignment_{alignof(std::max_align_t)};

   TensorBuffer(void *raw, size_t size, size_t alignment, IAllocator *alloc)
       : ptr_(raw,
              Deleter{.alloc = alloc, .size = size, .alignment = alignment}),
         size_(size), alignment_(alignment) {};
};

#endif // TENSOR_BUFFER_H
