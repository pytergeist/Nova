#ifndef FUSION_COMMON_NO_DESTRUCTOR_HPP
#define FUSION_COMMON_NO_DESTRUCTOR_HPP

#include <array>
#include <cstddef>
#include <new>
#include <utility>

namespace fusion {

// Holds a T that is constructed in place and intentionally never destroyed.
// Use for function-local statics that must outlive static destruction
// (avoids the static destruction order fiasco without a heap allocation).
// NoDestructor itself is trivially destructible, so no exit-time destructor
// is registered.
template <typename T> class NoDestructor {
 public:
   template <typename... Args>
   explicit NoDestructor(Args &&...args)
       : ptr_(::new(static_cast<void *>(storage_.data()))
                  T(std::forward<Args>(args)...)) {}

   NoDestructor(const NoDestructor &) = delete;
   NoDestructor &operator=(const NoDestructor &) = delete;
   NoDestructor(NoDestructor &&) = delete;
   NoDestructor &operator=(NoDestructor &&) = delete;

   // Deliberately does not destroy *ptr_.
   ~NoDestructor() = default;

   T &get() noexcept { return *ptr_; }
   const T &get() const noexcept { return *ptr_; }

 private:
   alignas(T) std::array<std::byte, sizeof(T)> storage_{};
   T *ptr_;
};

} // namespace fusion

#endif // FUSION_COMMON_NO_DESTRUCTOR_HPP
