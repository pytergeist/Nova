#ifndef LAYOUT_HPP
#define LAYOUT_HPP

#include <vector>

namespace fusion::core {

enum class LayoutKind : std::int8_t { Dense, Strided, SoA, AoSoA };

inline bool calc_contiguous(const std::vector<std::size_t> &shape,
                            const std::vector<std::int64_t> &strides) noexcept {
   // Mismatched rank: not a valid contiguous layout.
   if (strides.size() != shape.size()) {
      return false;
   }
   const std::size_t nd = shape.size();
   if (nd == 0) {
      return true;
   }

   std::int64_t expected = 1;
   // noexcept: i < nd == shape.size() == strides.size().
   // NOLINTBEGIN(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
   for (std::size_t i = nd; i-- > 0;) {
      if (shape[i] == 1) {
         continue;
      }
      if (strides[i] != expected) {
         return false;
      }
      expected *= static_cast<std::int64_t>(shape[i]);
   }
   // NOLINTEND(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
   return true;
}
} // namespace fusion::core
#endif // LAYOUT_HPP
