#ifndef FUSION_AUTODIFF_GRAD_STORE_HPP
#define FUSION_AUTODIFF_GRAD_STORE_HPP

#include <cstddef>
#include <memory>
#include <optional>
#include <vector>

#include "ADTypes.h"

#include "Fusion/core/tensor/Tensor.hpp"

template <typename T> class GradStore {
 public:
   GradStore() = default;
   GradStore(const GradStore &) = delete;
   GradStore &operator=(const GradStore &) = delete;
   GradStore(GradStore &&) noexcept = delete;
   GradStore &operator=(GradStore &&) noexcept = delete;
   ~GradStore() = default;

   GradSlotID allocate() {
      if (!free_.empty()) {
         const GradSlotID slot = free_.back();
         free_.pop_back();
         return slot;
      }
      slots_.emplace_back(std::nullopt);
      free_.reserve(slots_.size()); // so release() never allocates
      return static_cast<GradSlotID>(slots_.size() - 1);
   }

   // Drops the gradient and makes the slot available to allocate() again.
   // `slot` must have come from allocate().
   // noexcept: allocate() reserved room for push_back.
   // NOLINTNEXTLINE(bugprone-exception-escape)
   void release(const GradSlotID slot) noexcept {
      // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
      slots_[static_cast<std::size_t>(slot)].reset();
      free_.push_back(slot);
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

   // Drops every gradient. Slots stay allocated to their current owners.
   void clear_all() {
      for (std::optional<Tensor<T>> &slot : slots_) {
         slot.reset();
      }
   }

   bool empty() const { return slots_.empty(); }

 private:
   std::vector<std::optional<Tensor<T>>> slots_{};
   std::vector<GradSlotID> free_;
};

// Owns one slot in a GradStore and releases it on destruction. Shared between
// the tape that writes the gradient and the tensors that read it, so a gradient
// lives exactly as long as something can still use it. The store must outlive
// it.
template <typename T> class GradSlot {
 public:
   explicit GradSlot(GradStore<T> &store)
       : store_(&store), id_(store.allocate()) {}
   ~GradSlot() { store_->release(id_); }

   GradSlot(const GradSlot &) = delete;
   GradSlot &operator=(const GradSlot &) = delete;
   GradSlot(GradSlot &&) = delete;
   GradSlot &operator=(GradSlot &&) = delete;

   GradSlotID id() const noexcept { return id_; }
   bool has_grad() const noexcept { return store_->has(id_); }
   Tensor<T> grad() const { return store_->get(id_); }
   void set_grad(const Tensor<T> &grad) { store_->set(id_, grad); }

 private:
   GradStore<T> *store_;
   GradSlotID id_;
};

template <typename T> class AutodiffRunTime {
 public:
   GradStore<T> &grad_store() { return grad_store_; }

   void clear() noexcept { grad_store_.clear_all(); }

 private:
   GradStore<T> grad_store_;
};

#endif // FUSION_AUTODIFF_GRAD_STORE_HPP
