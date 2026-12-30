#ifndef FUSION_ALLOC_ARENA_POOL
#define FUSION_ALLOC_ARENA_POOL

#include <cstddef>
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
   ~ArenaPool() = default;

   ArenaAllocator &acquire() {
      for (ArenaMeta &meta : arenas_) {
         if (!meta.in_use) {
            meta.in_use = true;
            return *meta.arena;
         }
      }

      arenas_.emplace_back(ArenaMeta{
          .in_use = true,
          .arena = std::make_unique<ArenaAllocator>()});

      return *arenas_.back().arena;
   }

   void release(ArenaAllocator &arena) {
      for (ArenaMeta &meta : arenas_) {
         if (meta.arena.get() == &arena) {
            FUSION_CHECK(meta.in_use, "Arena is not acquired");

            meta.arena->rewind();
            meta.in_use = false;
            return;
         }
      }

      throw std::runtime_error("Arena does not belong to pool");
   }

   std::size_t active_count() const noexcept {
      std::size_t count{0};

      for (const ArenaMeta &meta : arenas_) {
         if (meta.in_use) {
            ++count;
         }
      }

      return count;
   }

   std::size_t arena_count() const noexcept {
      return arenas_.size();
   }

private:
   struct ArenaMeta {
      bool in_use{false};
      std::unique_ptr<ArenaAllocator> arena;
   };

   std::vector<ArenaMeta> arenas_;
};

#endif // FUSION_ALLOC_ARENA_POOL