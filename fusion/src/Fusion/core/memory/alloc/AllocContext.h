#ifndef FUSION_ALLOC_ALLOC_CONTEXT_H
#define FUSION_ALLOC_ALLOC_CONTEXT_H

// Context-based allocation.
//
// Tensors and storage do not take an allocator as a constructor dependency.
// Instead, every buffer allocation asks the *current* allocator, which is
// selected by the innermost live AllocScope on the calling thread (falling back
// to default_allocator() when no scope is active):
//
//    {
//       fusion::alloc::AllocScope scope(arena);
//       auto y = relu(x @ w + b);   // y and every intermediate use `arena`
//    }                              // previous allocator restored here
//
// or, equivalently, for a single expression:
//
//    auto t = fusion::alloc::with_allocator(arena, [&] { return zeros(...); });
//
// Notes / rules:
// - The scope only decides where memory comes from. Each TensorBuffer records
//   the allocator it was allocated with and always returns memory there, so a
//   tensor may safely outlive the scope it was created in, as long as the
//   allocator itself outlives the tensor.
// - The current allocator is thread-local. Allocation must happen on the
//   thread that opened the scope.
// - Scopes must nest strictly (LIFO). AllocScope is non-copyable and
//   non-movable to make that the natural usage.

#include <cassert>
#include <utility>

#include "AllocatorInterface.h"
#include "DefaultAllocator.h"

namespace fusion::alloc {

namespace detail {
inline IAllocator *&current_slot() noexcept {
   thread_local IAllocator *slot = nullptr;
   return slot;
}
} // namespace detail

// The allocator new buffers on this thread are drawn from
inline IAllocator &current_allocator() {
   IAllocator *scoped = detail::current_slot();
   return scoped != nullptr ? *scoped : default_allocator();
}

// RAII: makes `alloc` the current allocator for the lifetime of the scope and
// restores the previous one on destruction.
class AllocScope {
 public:
   explicit AllocScope(IAllocator &alloc) noexcept
       : alloc_(&alloc), prev_(std::exchange(detail::current_slot(), &alloc)) {}

   ~AllocScope() {
      assert(detail::current_slot() == alloc_ &&
             "AllocScope destroyed out of order (scopes must nest)");
      detail::current_slot() = prev_;
   }

   AllocScope(const AllocScope &) = delete;
   AllocScope &operator=(const AllocScope &) = delete;
   AllocScope(AllocScope &&) = delete;
   AllocScope &operator=(AllocScope &&) = delete;

 private:
   IAllocator *alloc_;
   IAllocator *prev_;
};

// Runs fn with given alloc obj as the current allocator and returns its result
// Useful for on the fly allocation for the factory methods (core-/AD-factory).
// However, I would recommend using AllocScope where ever possible.
template <typename F> auto with_allocator(IAllocator &alloc, F &&fn) {
   const AllocScope scope(alloc);
   return std::forward<F>(fn)();
}

} // namespace fusion::alloc

#endif // FUSION_ALLOC_ALLOC_CONTEXT_H
