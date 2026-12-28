#ifndef FUSION_AUTODIFF_GRAD_STORE_HPP
#define FUSION_AUTODIFF_GRAD_STORE_HPP

#include <vector>

#include "ADTypes.h"

#include "Fusion/core/tensor/Tensor.hpp"

template <typename T>
struct GradSlot {
   bool occupied{false};
   std::optional<Tensor<T>> grad;

   void reset() {grad.reset();}
   void release() {
      occupied = false;
      grad.reset();
   }

   bool released_slot() const {return !occupied && !grad.has_value();};
   bool occupied_slot() const {return occupied && grad.has_value();};
   bool unoccupied_slot() {return occupied && !grad.has_value();};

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
      slots_.emplace_back(GradSlot<T>{.occupied = true, .grad = std::nullopt});
      return static_cast<GradSlotID>(slots_.size() - 1);
   }

   void validate_slot(const GradSlotID slot) const {
      ::fusion::bounds_check(slot, slots_.size());
   }

   Tensor<T> get(const GradSlotID slot) {
      FUSION_CHECK(has(slot), "No gradient available in GradStore");
      const std::optional<Tensor<T>> &entry =
          slots_.at(static_cast<std::size_t>(slot)).grad;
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
      return idx < slots_.size() && slots_.at(idx).occupied_slot();
   }

   void set(const GradSlotID slot, const Tensor<T> &grad) {
      validate_slot(slot);

      auto &entry = slots_.at(static_cast<std::size_t>(slot));

      FUSION_CHECK(entry.occupied,
                   "Cannot write gradient to a released slot");

      entry.grad = grad;
   }

   GradSlotID find_slot() {
      // naive impl find faster method for searching for empty
      // slot is being initialised after a tensor has assigned a grad
      // slot - therefore need a gradslot where we can distinguish
      // occupied from available (both with std::nullopt)
      for (std::int64_t i = 0; i < slots_.size(); ++i) {
         if (slots_.at(i).released_slot()) {
            slots_.at(i).occupied = true;
            return GradSlotID{.idx = i};
         }
      }
      const GradSlotID new_slot = this->allocate();

      return new_slot;
   }

   void reset_slot(const GradSlotID slot) {
      validate_slot(slot);
      slots_.at(static_cast<std::size_t>(slot)).reset();
   }

   void release_slot(const GradSlotID slot) {
      validate_slot(slot);
      slots_.at(static_cast<std::size_t>(slot)).release();
   }

   void clear_all() {
      for (const auto &slot : slots_) {
         FUSION_CHECK(!slot.occupied,
                      "Cannot clear GradStore with reserved slots");
      }

      slots_.clear();
   }

   bool empty() const { return slots_.empty(); }

 private:
   std::vector<GradSlot<T>> slots_{};
};

template <typename T> class AutodiffRunTime {
 public:

   AutodiffRunTime() = default;
   AutodiffRunTime(const AutodiffRunTime &) = delete;
   AutodiffRunTime &operator=(const AutodiffRunTime &) = delete;
   AutodiffRunTime(AutodiffRunTime &&) noexcept = delete;
   AutodiffRunTime &operator=(AutodiffRunTime &&) noexcept = delete;
   ~AutodiffRunTime() = default;

   GradStore<T> &grad_store() { return grad_store_; }

   void clear() { grad_store_.clear_all(); }

 private:
   GradStore<T> grad_store_;
};


#endif // FUSION_AUTODIFF_GRAD_STORE_HPP