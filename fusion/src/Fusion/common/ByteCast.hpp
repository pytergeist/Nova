#ifndef FUSION_COMMON_BYTE_CAST_HPP
#define FUSION_COMMON_BYTE_CAST_HPP

#include <cstddef>

namespace fusion {

// The single place where Fusion converts between typed element pointers and
// the byte pointers used by TensorBuffer and the byte-strided dense
// iterator. Callers must only round-trip pointers that really point at T.
//
// NOLINTBEGIN(cppcoreguidelines-pro-type-reinterpret-cast)
template <typename T> std::byte *as_bytes(T *ptr) noexcept {
   return reinterpret_cast<std::byte *>(ptr);
}

template <typename T> const std::byte *as_bytes(const T *ptr) noexcept {
   return reinterpret_cast<const std::byte *>(ptr);
}

template <typename T> T *from_bytes(std::byte *ptr) noexcept {
   return reinterpret_cast<T *>(ptr);
}

template <typename T> const T *from_bytes(const std::byte *ptr) noexcept {
   return reinterpret_cast<const T *>(ptr);
}
// NOLINTEND(cppcoreguidelines-pro-type-reinterpret-cast)

} // namespace fusion

#endif // FUSION_COMMON_BYTE_CAST_HPP
