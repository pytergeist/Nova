#ifndef FUSION_COMMON_STREAM_ARG_HPP
#define FUSION_COMMON_STREAM_ARG_HPP

#include <iterator>
#include <string_view>
#include <type_traits>
#include <utility>

namespace fusion::detail {

// Adapts an argument for `os << ...` without implicit array-to-pointer
// decay: character arrays (e.g. string literals) become a string_view up to
// the first NUL (same output as streaming the decayed const char*), other
// arrays become an explicit element pointer, everything else is forwarded.
template <typename Arg> decltype(auto) streamable(Arg &&arg) {
   using Raw = std::remove_reference_t<Arg>;
   if constexpr (std::is_array_v<Raw>) {
      using Elem = std::remove_cv_t<std::remove_extent_t<Raw>>;
      if constexpr (std::is_same_v<Elem, char>) {
         return std::string_view(std::data(arg));
      } else {
         return std::data(arg);
      }
   } else {
      return std::forward<Arg>(arg);
   }
}

} // namespace fusion::detail

#endif // FUSION_COMMON_STREAM_ARG_HPP
