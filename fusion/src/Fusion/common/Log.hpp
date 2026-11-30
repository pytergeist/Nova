#ifndef FUSION_LOG_HPP
#define FUSION_LOG_HPP

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <source_location>
#include <sstream>
#include <string>
#include <thread>
#include <utility>

#include "Fusion/common/StreamArg.hpp"

namespace fusionlog {

enum class Level : std::uint8_t {
   kError = 0,
   kWarn = 1,
   kInfo = 2,
   kDebug = 3
};

// Compile-time max level (higher = more logs compiled in)
// Change default to kDebug if you want more by default.
#ifndef FUSION_LOG_COMPILED_LEVEL
// Build-time knob (overridable with -DFUSION_LOG_COMPILED_LEVEL=N).
// NOLINTNEXTLINE(cppcoreguidelines-macro-usage)
#define FUSION_LOG_COMPILED_LEVEL 2 // 0=E,1=W,2=I,3=D
#endif

// Optional: runtime level (default = compiled level)
// Set via env var FUSION_LOG_LEVEL (0..3). We cache after first read.
inline Level runtime_level() {
   static const Level cached = [] {
      // Read once during static init; nothing in Fusion calls setenv.
      const char *e = std::getenv("FUSION_LOG_LEVEL"); // NOLINT(concurrency-mt-unsafe)
      if (!e) {
         return static_cast<Level>(FUSION_LOG_COMPILED_LEVEL);
      }
      // Same parsing as the previous atoi (leading integer, 0 on failure),
      // without atoi's UB on overflow.
      const long v = std::strtol(e, nullptr, 10);
      return static_cast<Level>(std::clamp(v, 0L, 3L));
   }();
   return cached;
}

inline const char *level_tag(Level L) {
   switch (L) {
   case Level::kError:
      return "E";
   case Level::kWarn:
      return "W";
   case Level::kInfo:
      return "I";
   case Level::kDebug:
      return "D";
   }
   return "?";
}

inline std::mutex &log_mutex() {
   static std::mutex m;
   return m;
}

template <typename... Args>
inline void log_line(Level L, const char *file, int line, Args &&...args) {
#if FUSION_LOG_COMPILED_LEVEL >= 0
   // If compiled out below the level, drop at compile time:
   if (static_cast<int>(L) > FUSION_LOG_COMPILED_LEVEL) {
      return;
   }
   // If runtime level is lower, drop at runtime:
   if (static_cast<int>(L) > static_cast<int>(runtime_level())) {
      return;
   }

   std::ostringstream oss;

   // Timestamp
   using clock = std::chrono::system_clock;
   const auto now = clock::now();
   const auto tt = clock::to_time_t(now);
   const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                       now.time_since_epoch()) %
                   1000;

   std::tm tm_buf;
#ifdef _WIN32
   localtime_s(&tm_buf, &tt);
#else
   localtime_r(&tt, &tm_buf);
#endif

   oss << std::put_time(&tm_buf, "%Y-%m-%d %H:%M:%S") << '.'
       << std::setfill('0') << std::setw(3) << ms.count();

   // Thread id (shortened)
   std::ostringstream tid;
   tid << std::this_thread::get_id();

   oss << " [" << level_tag(L) << "] " << file << ":" << line
       << " (tid=" << tid.str() << ") ";

   // Variadic message
   (oss << ... << ::fusion::detail::streamable(std::forward<Args>(args)));

   // Emit
   const std::scoped_lock lk(log_mutex());
   std::cerr << oss.str() << '\n';
#endif
}

} // namespace fusionlog

namespace fusionlog {

// Logging entry points (formerly the FUSION_LOG{E,W,I,D} macros). Class
// templates + deduction guides let a variadic call capture the caller's
// std::source_location: fusionlog::logi("x=", x);
template <typename... Args> struct loge {
   explicit loge(Args &&...args,
                 std::source_location loc = std::source_location::current()) {
      log_line(Level::kError, loc.file_name(), static_cast<int>(loc.line()),
               std::forward<Args>(args)...);
   }
};
template <typename... Args> loge(Args &&...) -> loge<Args...>;

template <typename... Args> struct logw {
   explicit logw(Args &&...args,
                 std::source_location loc = std::source_location::current()) {
      log_line(Level::kWarn, loc.file_name(), static_cast<int>(loc.line()),
               std::forward<Args>(args)...);
   }
};
template <typename... Args> logw(Args &&...) -> logw<Args...>;

template <typename... Args> struct logi {
   explicit logi(Args &&...args,
                 std::source_location loc = std::source_location::current()) {
      log_line(Level::kInfo, loc.file_name(), static_cast<int>(loc.line()),
               std::forward<Args>(args)...);
   }
};
template <typename... Args> logi(Args &&...) -> logi<Args...>;

template <typename... Args> struct logd {
   explicit logd(Args &&...args,
                 std::source_location loc = std::source_location::current()) {
      log_line(Level::kDebug, loc.file_name(), static_cast<int>(loc.line()),
               std::forward<Args>(args)...);
   }
};
template <typename... Args> logd(Args &&...) -> logd<Args...>;

} // namespace fusionlog

#endif // FUSION_LOG_HPP
