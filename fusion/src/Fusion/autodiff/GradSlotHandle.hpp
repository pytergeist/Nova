#ifndef FUSION_AUTODIFF_GRAD_SLOT_HANDLE_HPP
#define FUSION_AUTODIFF_GRAD_SLOT_HANDLE_HPP

#include <memory>

#include "GradStore.hpp"

template <typename T> class GradSlotControlBlock {
 public:
   explicit GradSlotControlBlock(GradStore<T> &store,
                                 const GradSlotID grad_slot_id)
       : store_(&store), grad_slot_id_(grad_slot_id) {};
   GradSlotControlBlock(const GradSlotControlBlock &) = delete;
   GradSlotControlBlock &operator=(const GradSlotControlBlock &) = delete;
   GradSlotControlBlock(GradSlotControlBlock &&) noexcept = delete;
   GradSlotControlBlock &operator=(GradSlotControlBlock &&) noexcept = delete;
   ~GradSlotControlBlock() { store_->release_slot(grad_slot_id_); };

   bool belongs_to(const GradStore<T> &store) const noexcept {
      return store_ == &store;
   }

   GradSlotID grad_slot_id() const { return grad_slot_id_; };
   bool has_grad() const noexcept { return store_->has(grad_slot_id_); }

   Tensor<T> get_grad() const { return store_->get(grad_slot_id_); }
   void set_grad(const Tensor<T> &grad) { store_->set(grad_slot_id_, grad); }

   void reset_grad() { store_->reset_slot(grad_slot_id_); }

 private:
   GradStore<T> *store_;
   GradSlotID grad_slot_id_;
};

template <typename T> class GradSlotHandle {
 public:
   GradSlotHandle() = default;
   GradSlotHandle(const GradSlotHandle &) = default;
   GradSlotHandle &operator=(const GradSlotHandle &) = default;
   GradSlotHandle(GradSlotHandle &&) noexcept = default;
   GradSlotHandle &operator=(GradSlotHandle &&) noexcept = default;
   ~GradSlotHandle() = default;

   bool belongs_to(const GradStore<T> &store) const noexcept {
      return valid_slot() && slot_->belongs_to(store);
   }

   static GradSlotHandle allocate(GradStore<T> &store) {
      const GradSlotID slot = store.find_slot();

      try {
         return GradSlotHandle{store, slot};
      } catch (...) {
         store.release_slot(slot);
         throw;
      }
   }

   bool valid_slot() const noexcept { return static_cast<bool>(slot_); }
   bool has_grad() const noexcept { return valid_slot() && slot_->has_grad(); }

   Tensor<T> get_grad() const {
      FUSION_CHECK(valid_slot(), "Invalid gradient slot handle");
      return slot_->get_grad();
   }

   void set_grad(const Tensor<T> &grad) {
      FUSION_CHECK(valid_slot(), "Invalid gradient slot handle");
      slot_->set_grad(grad);
   }

   void reset_grad() {
      if (valid_slot()) {
         slot_->reset_grad();
      }
   }

   GradSlotID id() const {
      return slot_ ? slot_->grad_slot_id() : GradSlotID{-1};
   }

   bool operator==(const GradSlotHandle<T> &other) const noexcept {
      return slot_ == other.slot_;
   }

 private:
   explicit GradSlotHandle(GradStore<T> &store, GradSlotID grad_slot_id)
    : slot_(std::make_shared<GradSlotControlBlock<T>>(store, grad_slot_id)) {
   };

   std::shared_ptr<GradSlotControlBlock<T>> slot_;
};

template <typename T> struct LeafGradBinding {
   ValueID vid{};
   GradSlotHandle<T> handle;

   bool operator==(const LeafGradBinding<T> &other) const noexcept {
      return vid == other.vid && handle == other.handle;
   }
};

#endif // FUSION_AUTODIFF_GRAD_SLOT_HANDLE_HPP