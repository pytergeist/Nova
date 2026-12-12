#include <gtest/gtest.h>

#include <cstddef>
#include <memory>
#include <utility>

#include "Fusion/core/memory/alloc/CPUSubAllocator.h"
#include "Fusion/core/memory/alloc/FUAllocator.h"
#include "alloc_test_helpers.h"

namespace {
// Counts regions currently held, in a variable that outlives the allocator.
class CountingSubAllocator final : public ISubAllocator {
 public:
   explicit CountingSubAllocator(int &live_regions) : live_(&live_regions) {}

   void *allocate_region(Alignment alignment, std::size_t size) override {
      ++*live_;
      return inner_.allocate_region(alignment, size);
   }
   void deallocate_region(void *ptr) override {
      --*live_;
      inner_.deallocate_region(ptr);
   }

 private:
   CPUSubAllocator inner_;
   int *live_;
};
} // namespace

TEST(FUAllocatorLifetimeTest, destructor_returns_every_region) {
   int live_regions = 0;
   {
      FUAllocator alloc(std::make_unique<CountingSubAllocator>(live_regions));
      alloc.deallocate(
          alloc.allocate(alloc_test::kSmallBlock, kDefaultAlignment));
      alloc.allocate(alloc_test::kLargeBlock, kDefaultAlignment);
      EXPECT_EQ(live_regions, 2);
   }
   EXPECT_EQ(live_regions, 0);
}
