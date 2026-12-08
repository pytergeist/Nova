#ifndef FUSION_ALLOC_DEFAULT_ALLOCATOR_H
#define FUSION_ALLOC_DEFAULT_ALLOCATOR_H

#include "AllocatorInterface.h"
#include "FUAllocator.h"

// Process-wide fallback allocator. Code should not call this directly to pick
// where tensors live; use fusion::alloc::current_allocator() / AllocScope
// (AllocContext.h), which falls back to this when no scope is active.

inline IAllocator &default_allocator() {
   static FUAllocator pool;
   return pool;
};

#endif // FUSION_ALLOC_DEFAULT_ALLOCATOR_H
