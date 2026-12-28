#ifndef CHECKS_HPP
#define CHECKS_HPP

#include <source_location>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace fusion::detail {

// Emit a uniform error message.
struct MsgParts {
   std::string_view head;
   std::string_view body;
};

inline std::string
make_msg(const MsgParts parts,
         std::source_location loc = std::source_location::current()) {
   std::ostringstream oss;
   oss << parts.head << " @ " << loc.file_name() << ':' << loc.line();
   if (!parts.body.empty()) {
      oss << ": " << parts.body;
   }
   return std::move(oss).str();
}

inline void check(bool cond, std::string_view msg = {},
                  std::source_location loc = std::source_location::current()) {
   if (!cond) {
      throw std::runtime_error(
          make_msg({.head = "FUSION_CHECK failed", .body = msg}, loc));
   }
}

// Accepts anything the former macro accepted: types explicitly convertible
// to long long (integers and the strong ID types).
template <typename Index, typename Size>
   requires(std::is_constructible_v<long long, Index> &&
            std::is_constructible_v<long long, Size>)
inline void
bounds_check(const Index index, const Size extent,
             std::source_location loc = std::source_location::current()) {
   const auto idx = static_cast<long long>(index);
   const auto size = static_cast<long long>(extent);
   if (idx < 0 || idx >= size) {
      std::ostringstream oss;
      oss << "Index " << idx << " out of bounds for size " << size;
      throw std::out_of_range(make_msg(
          {.head = "FUSION_BOUNDS_CHECK failed", .body = oss.str()}, loc));
   }
}

// SFINAE: requires size() and ndims() members.
template <class T>
using has_size_and_ndims_t = std::conjunction<
    std::is_same<decltype(std::declval<const T &>().size()), std::size_t>,
    std::is_same<decltype(std::declval<const T &>().ndims()), std::size_t>>;

template <class T1, class T2>
   requires(has_size_and_ndims_t<T1>::value && has_size_and_ndims_t<T2>::value)
inline void allow_scalar_binary(
    const T1 &t1, const T2 &t2,
    std::source_location loc = std::source_location::current()) {
   const auto sz1 = static_cast<long long>(t1.size());
   const auto sz2 = static_cast<long long>(t2.size());
   const bool is_scalar1 = (t1.ndims() == 0) || (sz1 == 1);
   const bool is_scalar2 = (t2.ndims() == 0) || (sz2 == 1);
   if (!is_scalar1 && !is_scalar2 && (sz1 != sz2)) {
      std::ostringstream oss;
      oss << "Elementwise op requires scalars or equal element counts; got "
             "size("
          << sz1 << ") vs size(" << sz2 << ")";
      throw std::runtime_error(make_msg(
          {.head = "FUSION_ALLOW_SCALAR_BINARY failed", .body = oss.str()},
          loc));
   }
}

} // namespace fusion::detail

namespace fusion {
// Public entry points (formerly the FUSION_BOUNDS_CHECK and
// FUSION_ALLOW_SCALAR_BINARY macros); call-site location is captured via
// the defaulted std::source_location parameter.
using detail::allow_scalar_binary;
using detail::bounds_check;
} // namespace fusion

#endif // CHECKS_HPP
