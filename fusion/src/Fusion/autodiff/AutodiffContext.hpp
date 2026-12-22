#ifndef FUSION_AUTODIFF_AUTODIFF_CONTEXT_HPP
#define FUSION_AUTODIFF_AUTODIFF_CONTEXT_HPP

#include <vector>

#include "Fusion/common/Checks.hpp"
#include "Fusion/common/NoDestructor.hpp"
#include "Fusion/core/memory/alloc/ArenaAllocator.h"

#include "GradStore.hpp"

template <typename T> class Engine;
template <typename T> struct EngineScope;

template <typename T> class AutodiffContext {
 public:
   static AutodiffRunTime<T> &runtime() {
      // Intentionally immortal: tensors need to query gradients after
      // EngineScope exits. Do not destroy during python/cpp static teardown.
      // Previous version was stored in static memory but suffered from
      // static destruction order fiasco. Now constructed in static storage
      // via NoDestructor and never destroyed, so it is intentionally cleaned
      // up by the OS on programme shutdown. Current design allows for a single
      // type homogenous runtime, this design will need to be expanded in the
      // future to be an immortal runtime register, that manages multiple
      // runtimes (could then use dtype promotion for mixed types). Another
      // random thought on mixed dtypes would be type erased runtimes - food for
      // thought.
      static fusion::NoDestructor<AutodiffRunTime<T>> rt;
      return rt.get();
   }

   static Engine<T> &get() {
      FUSION_CHECK(!instance_.empty(), "No Engine instance set in context");
      return *instance_.back();
   }

   static bool has() { return !instance_.empty(); }

   static void set(Engine<T> *engine) {
      FUSION_CHECK(engine, "Trying to set nullptr as engine");
      instance_.push_back(engine);
   }

   static void pop_noexcept() noexcept {
      if (!instance_.empty()) {
         instance_.pop_back();
      }
   }

   static void clear_runtime() noexcept { runtime().clear(); }

   // Per-thread arena backing tape memory for every EngineScope on this
   // thread. Intentionally immortal (like runtime()): a tape object that is
   // still alive during static/interpreter teardown would otherwise free into
   // a destroyed arena. Blocks of a finished worker thread are leaked.
   static ArenaAllocator &tape_arena() {
      thread_local fusion::NoDestructor<ArenaAllocator> arena;
      return arena.get();
   }

   // Number of EngineScopes currently entered on this thread. The tape arena
   // is reset only when this drops to zero, so nested tapes never wipe an
   // outer tape's memory.
   static std::size_t active_tapes() noexcept { return active_tapes_; }

   static void clear() noexcept { instance_.clear(); }

 private:
   inline static thread_local std::vector<Engine<T> *> instance_;
   inline static thread_local std::size_t active_tapes_ = 0;

   friend struct EngineScope<T>;
};

template <typename T> struct EngineScope {

   EngineScope() : eng_(AutodiffContext<T>::runtime().grad_store()) {};

   EngineScope(const EngineScope &) = delete;
   EngineScope &operator=(const EngineScope &) = delete;

   EngineScope(EngineScope &&) = delete;
   EngineScope &operator=(EngineScope &&) = delete;

   ~EngineScope() noexcept {
      if (active_) {
         try {
            exit();
         } catch (...) {
            std::terminate();
         }
      }
   }

   // Installs this tape's engine and routes its tape memory through the
   // thread's autodiff arena.
   void enter() {
      FUSION_CHECK(!active_, "EngineScope::enter: scope is already active");
      eng_.set_tape_allocator(&AutodiffContext<T>::tape_arena());
      AutodiffContext<T>::set(&eng_);
      ++AutodiffContext<T>::active_tapes_;
      active_ = true;
   }

   // Pops the engine and drops all tape state (the tape is spent; entering
   // again starts an empty tape). Leaf grads remain readable via the
   // GradStore. When the last active tape on this thread exits, the arena is
   // reset, which fails loudly if any tape tensor is still referenced.
   void exit() {
      if (!active_) {
         return;
      }
      AutodiffContext<T>::pop_noexcept();
      eng_.clear();
      eng_.set_tape_allocator(nullptr);
      active_ = false;
      if (--AutodiffContext<T>::active_tapes_ == 0) {
         AutodiffContext<T>::tape_arena().reset();
      }
   }

   Engine<T> &eng() { return eng_; }
   bool active() const { return active_; }

 private:
   Engine<T> eng_;
   bool active_{false};
};

#endif // FUSION_AUTODIFF_AUTODIFF_CONTEXT_HPP
