#ifndef FUSION_AUTODIFF_TENSOR_ID_GENERATOR
#define FUSION_AUTODIFF_TENSOR_ID_GENERATOR

#include <atomic>

#include "ADTypes.h"


class TensorIDGenerator {

   public:
      static TensorID next() noexcept {

         return TensorID{.idx = tensor_id_.fetch_add(1, std::memory_order_relaxed)};
      }

   private:
      inline static std::atomic<std::int64_t> tensor_id_{0};

};

#endif // FUSION_AUTODIFF_TENSOR_ID_GENERATOR