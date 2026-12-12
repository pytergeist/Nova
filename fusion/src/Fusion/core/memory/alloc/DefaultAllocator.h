#ifndef FUSION_ALLOC_DEFAULT_ALLOCATOR_H
#define FUSION_ALLOC_DEFAULT_ALLOCATOR_H

#include "Fusion/common/NoDestructor.hpp"

#include "AllocatorInterface.h"
#include "FUAllocator.h"

// The concrete pool behind default_allocator(), for inspecting its stats and
// layout. Allocate through current_allocator(), not through this.
inline FUAllocator &default_pool() {
   // Never destroyed: tensors with static lifetime may still use its memory
   // during teardown. The OS reclaims it at exit.
   static fusion::NoDestructor<FUAllocator> pool;
   return pool.get();
}

// Process-wide fallback allocator. Code should not call this directly to pick
// where tensors live; use fusion::alloc::current_allocator() / AllocScope
// (AllocContext.h), which falls back to this when no scope is active.

inline IAllocator &default_allocator() { return default_pool(); }

#endif // FUSION_ALLOC_DEFAULT_ALLOCATOR_H
