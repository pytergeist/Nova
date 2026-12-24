#ifndef FUSION_AUTODIFF_GRAD_SLOT_HANDLE_HPP
#define FUSION_AUTODIFF_GRAD_SLOT_HANDLE_HPP

#include "AutodiffContext.hpp"
#include "GradStore.hpp"

template <typename T> class GradSlotControlBlock {
 public:
   explicit GradSlotControlBlock(const AutodiffRunTime<T> &runtime,
                                 const GradSlotID grad_slot_id)
       : runtime_(&runtime), grad_slot_id_(grad_slot_id) {};
   GradSlotControlBlock(const GradSlotControlBlock &) = delete;
   GradSlotControlBlock &operator=(const GradSlotControlBlock &) = delete;
   GradSlotControlBlock(GradSlotControlBlock &&) noexcept = default;
   GradSlotControlBlock &operator=(GradSlotControlBlock &&) noexcept = default;
   ~GradSlotControlBlock() {
      GradStore<T> &store = AutodiffContext<T>::runtime().grad_store();
      store.release_slot(grad_slot_id_);
   };

   GradSlotID grad_slot_id() const { return grad_slot_id_; };

 private:
   const AutodiffRunTime<T> *runtime_;
   GradSlotID grad_slot_id_;
};

template <typename T> class GradSlotHandle {
 public:
   explicit GradSlotHandle(const AutodiffRunTime<T> &runtime,
                           GradSlotID grad_slot_id)
       : slot_(std::make_shared<GradSlotControlBlock<T>>(runtime,
                                                         grad_slot_id)) {};
   GradSlotHandle() = default;
   GradSlotHandle(const GradSlotHandle &) = default;
   GradSlotHandle &operator=(const GradSlotHandle &) = default;
   GradSlotHandle(GradSlotHandle &&) noexcept = default;
   GradSlotHandle &operator=(GradSlotHandle &&) noexcept = default;
   ~GradSlotHandle() = default;

   bool valid_slot() { return static_cast<bool>(slot_); }

   GradSlotID id() const {
      return slot_
          ? slot_->grad_slot_id()
          : GradSlotID{-1};
   }

 private:
   std::shared_ptr<GradSlotControlBlock<T>> slot_;
};

#endif // FUSION_AUTODIFF_GRAD_SLOT_HANDLE_HPP