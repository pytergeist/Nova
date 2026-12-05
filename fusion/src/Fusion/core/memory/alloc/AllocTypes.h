#ifndef FUSION_ALLOC_ALLOC_TYPES_H
#define FUSION_ALLOC_ALLOC_TYPES_H

#include <cstddef>

struct Alignment {
   std::size_t value;
   operator std::size_t() const noexcept { return value; }
};

// Default buffer alignment: one cache line (also satisfies 512-bit SIMD).
inline constexpr Alignment kDefaultAlignment{64};

#endif // ALLOC_TYPES_H
