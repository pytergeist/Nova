#include <gtest/gtest.h>

#include "fixtures.h"

#include "Fusion/autodiff/GradSlotHandle.hpp"


TEST(GradStoreTest, clear_all_on_empty_store_succeeds) {
   GradStore<float> store;

   EXPECT_NO_THROW(store.clear_all());
   EXPECT_TRUE(store.empty());
}

TEST(GradStoreTest, clear_all_throws_when_slot_is_reserved) {
   GradStore<float> store;

   const GradSlotID slot = store.allocate();

   EXPECT_THROW(store.clear_all(), std::runtime_error);

   store.release_slot(slot);
   EXPECT_NO_THROW(store.clear_all());
   EXPECT_TRUE(store.empty());
}

TEST(GradStoreTest, clear_all_throws_when_slot_contains_grad) {
   GradStore<float> store;

   const auto t = make_test_tensor(false);
   const GradSlotID slot = store.allocate();

   store.set(slot, t.base());

   EXPECT_THROW(store.clear_all(), std::runtime_error);
   EXPECT_TRUE(store.has(slot));
   EXPECT_TENSOR_EQ(store.get(slot), t.base());
}

TEST(GradStoreTest, clear_all_succeeds_when_all_slots_released) {
   GradStore<float> store;

   const GradSlotID slot1 = store.allocate();
   const GradSlotID slot2 = store.allocate();

   store.release_slot(slot1);
   store.release_slot(slot2);

   EXPECT_NO_THROW(store.clear_all());
   EXPECT_TRUE(store.empty());
}

TEST(GradStoreTest, set_throws_when_slot_is_released) {
   GradStore<float> store;

   const auto t = make_test_tensor(false);
   const GradSlotID slot = store.allocate();

   store.release_slot(slot);

   EXPECT_THROW(store.set(slot, t.base()), std::runtime_error);
   EXPECT_FALSE(store.has(slot));
}

TEST(GradStoreTest, set_throws_when_slot_is_out_of_bounds) {
   GradStore<float> store;

   const auto t = make_test_tensor(false);

   EXPECT_THROW(
       store.set(GradSlotID{7}, t.base()),
       std::out_of_range);
}

TEST(GradStoreTest, set_succeeds_after_slot_reset) {
   GradStore<float> store;

   const auto t = make_test_tensor(false);
   const GradSlotID slot = store.allocate();

   store.set(slot, t.base());
   store.reset_slot(slot);

   EXPECT_FALSE(store.has(slot));

   EXPECT_NO_THROW(store.set(slot, t.base()));
   EXPECT_TRUE(store.has(slot));
   EXPECT_TENSOR_EQ(store.get(slot), t.base());
}

TEST(GradStoreTest, set_succeeds_when_released_slot_is_reacquired) {
   GradStore<float> store;

   const auto t = make_test_tensor(false);
   const GradSlotID slot = store.allocate();

   store.release_slot(slot);

   const GradSlotID reused_slot = store.find_slot();

   EXPECT_EQ(slot, reused_slot);
   EXPECT_NO_THROW(store.set(reused_slot, t.base()));
   EXPECT_TRUE(store.has(reused_slot));
}

