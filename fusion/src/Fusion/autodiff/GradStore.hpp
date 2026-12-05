#ifndef FUSION_AUTODIFF_GRAD_STORE_HPP
#define FUSION_AUTODIFF_GRAD_STORE_HPP

#include <vector>

#include "ADTypes.h"

#include "Fusion/core/tensor/Tensor.hpp"

struct LeafGradBinding {
   ValueID vid;
   GradSlotID slot;

   bool operator==(const LeafGradBinding &other) const noexcept {
      return vid == other.vid && slot == other.slot;
   }
};

struct LeafGradBindingHash {
   std::size_t operator()(const LeafGradBinding &b) const noexcept {
      const std::size_t h1 = std::hash<ValueID>{}(b.vid);
      const std::size_t h2 = std::hash<GradSlotID>{}(b.slot);

      // boost::hash_combine-style mixing.
      constexpr std::size_t kGoldenRatio = 0x9e3779b97f4a7c15ULL;
      constexpr int kLeftShift = 6;
      constexpr int kRightShift = 2;
      return h1 ^
             (h2 + kGoldenRatio + (h1 << kLeftShift) + (h1 >> kRightShift));
   }
};

template <typename T> class GradStore {
 public:
   GradStore() = default;
   GradStore(const GradStore &) = delete;
   GradStore &operator=(const GradStore &) = delete;
   GradStore(GradStore &&) noexcept = delete;
   GradStore &operator=(GradStore &&) noexcept = delete;
   ~GradStore() = default;

   GradSlotID allocate() {
      slots_.emplace_back(std::nullopt);
      return static_cast<GradSlotID>(slots_.size() - 1);
   }

   Tensor<T> get(const GradSlotID slot) {
      FUSION_CHECK(has(slot), "No gradient available in GradStore");
      const std::optional<Tensor<T>> &entry =
          slots_.at(static_cast<std::size_t>(slot));
      FUSION_INTERNAL_ASSERT(entry.has_value(),
                             "GradStore: has() and slot state disagree");
      return *entry;
   }

   bool has(const GradSlotID slot) const noexcept {
      if (slot < 0) {
         return false;
      }
      const auto idx = static_cast<std::size_t>(slot);
      // noexcept: index is bounds-checked in the same expression.
      // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
      return idx < slots_.size() && slots_[idx].has_value();
   }

   void set(const GradSlotID slot, const Tensor<T> &grad) {
      ::fusion::bounds_check(slot, slots_.size());
      slots_.at(static_cast<std::size_t>(slot)) = grad;
   }

   void reset_slot(const GradSlotID slot) {
      ::fusion::bounds_check(slot, slots_.size());
      slots_.at(static_cast<std::size_t>(slot)).reset();
   }

   void clear_all() { slots_.clear(); }

   bool empty() const { return slots_.empty(); }

 private:
   std::vector<std::optional<Tensor<T>>> slots_{};
};

template <typename T> class AutodiffRunTime {
 public:
   GradStore<T> &grad_store() { return grad_store_; }

   void clear() noexcept { grad_store_.clear_all(); }

 private:
   GradStore<T> grad_store_;
};

#endif // FUSION_AUTODIFF_GRAD_STORE_HPP