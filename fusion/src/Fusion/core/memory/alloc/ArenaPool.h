#ifndef FUSION_ALLOC_ARENA_POOL
#define FUSION_ALLOC_ARENA_POOL

#include <cstddef>
#include <exception>
#include <memory>
#include <stdexcept>
#include <vector>

#include "ArenaAllocator.h"
#include "Fusion/common/error/Check.h"

class ArenaPool {
 public:
   ArenaPool() = default;
   ArenaPool(const ArenaPool &) = delete;
   ArenaPool &operator=(const ArenaPool &) = delete;
   ArenaPool(ArenaPool &&) = delete;
   ArenaPool &operator=(ArenaPool &&) = delete;

   ~ArenaPool() noexcept {
      for (const ArenaMeta &meta : arenas_) {
         if (meta.arena->live_allocations() != 0) {
            std::terminate();
         }
      }
   }

   ArenaAllocator &acquire() {
      reclaim_retired();

      for (ArenaMeta &meta : arenas_) {
         if (meta.state == ArenaState::Available) {
            meta.state = ArenaState::Acquired;
            return *meta.arena;
         }
      }

      arenas_.emplace_back(ArenaMeta{
          .state = ArenaState::Acquired,
          .arena = std::make_unique<ArenaAllocator>()});

      return *arenas_.back().arena;
   }

   void release(ArenaAllocator &arena) {
      for (ArenaMeta &meta : arenas_) {
         if (meta.arena.get() == &arena) {
            FUSION_CHECK(
                meta.state != ArenaState::Available,
                "Arena is not acquired or retired");

            meta.state = ArenaState::Retired;
            meta.arena->rewind();
            meta.state = ArenaState::Available;
            return;
         }
      }

      throw std::runtime_error("Arena does not belong to pool");
   }

   std::size_t active_count() const noexcept {
      return count_state(ArenaState::Acquired);
   }

   std::size_t retired_count() const noexcept {
      return count_state(ArenaState::Retired);
   }

   std::size_t arena_count() const noexcept {
      return arenas_.size();
   }

 private:
   enum class ArenaState {
      Available,
      Acquired,
      Retired
   };

   struct ArenaMeta {
      ArenaState state{ArenaState::Available};
      std::unique_ptr<ArenaAllocator> arena{};
   };

   std::vector<ArenaMeta> arenas_;

   void reclaim_retired() {
      for (ArenaMeta &meta : arenas_) {
         if (meta.state == ArenaState::Retired &&
             meta.arena->live_allocations() == 0) {
            meta.arena->rewind();
            meta.state = ArenaState::Available;
         }
      }
   }

   std::size_t count_state(ArenaState state) const noexcept {
      std::size_t count{0};

      for (const ArenaMeta &meta : arenas_) {
         if (meta.state == state) {
            ++count;
         }
      }

      return count;
   }
};

#endif // FUSION_ALLOC_ARENA_POOL