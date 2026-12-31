#include <gtest/gtest.h>

#include "Fusion/autodiff/AutodiffContext.h"
#include "Fusion/autodiff/Engine.h"

#include "fixtures.h"

TEST(AutodiffContextTest, set_and_get_returns_engine_instance) {
   const AutodiffContextReset reset;
   Engine<float> engine(AutodiffContext<float>::runtime().grad_store());
   AutodiffContext<float>::set(&engine);
   EXPECT_EQ(&AutodiffContext<float>::get(), &engine);
}

TEST(AutodiffContextTest, clear_results_in_empty_context) {
   const AutodiffContextReset reset;
   Engine<float> engine1(AutodiffContext<float>::runtime().grad_store());
   Engine<float> engine2(AutodiffContext<float>::runtime().grad_store());
   AutodiffContext<float>::set(&engine1);
   AutodiffContext<float>::set(&engine2);
   AutodiffContext<float>::clear();
   EXPECT_FALSE(AutodiffContext<float>::has());
}

TEST(AutodiffContextTest,
     sets_multiple_and_get_returns_latest_engine_instance) {
   const AutodiffContextReset reset;
   Engine<float> engine1(AutodiffContext<float>::runtime().grad_store());
   Engine<float> engine2(AutodiffContext<float>::runtime().grad_store());
   AutodiffContext<float>::set(&engine1);
   AutodiffContext<float>::set(&engine2);
   EXPECT_EQ(&AutodiffContext<float>::get(), &engine2);
}

TEST(AutodiffContextTest, returns_correct_engine_after_multiple_set_and_pop) {
   const AutodiffContextReset reset;
   Engine<float> engine1(AutodiffContext<float>::runtime().grad_store());
   Engine<float> engine2(AutodiffContext<float>::runtime().grad_store());
   AutodiffContext<float>::set(&engine1);
   AutodiffContext<float>::set(&engine2);
   AutodiffContext<float>::pop_noexcept();
   EXPECT_EQ(&AutodiffContext<float>::get(), &engine1);
}

TEST(AutodiffContextTest, empty_throws_runtime_error) {
   const AutodiffContextReset reset;
   const Engine<float> engine(AutodiffContext<float>::runtime().grad_store());
   EXPECT_THROW(AutodiffContext<float>::get(), std::runtime_error);
}

TEST(AutodiffContextTest, has_returns_true_when_set) {
   const AutodiffContextReset reset;
   Engine<float> engine(AutodiffContext<float>::runtime().grad_store());
   AutodiffContext<float>::set(&engine);
   EXPECT_TRUE(AutodiffContext<float>::has());
}

TEST(AutodiffContextTest, has_returns_false_when_not_set) {
   const AutodiffContextReset reset;
   const Engine<float> engine(AutodiffContext<float>::runtime().grad_store());
   EXPECT_FALSE(AutodiffContext<float>::has());
}

TEST(EngineScopeTest, engine_scope_enter_sets_engine) {
   const AutodiffContextReset reset;
   EngineScope<float> scope{};
   scope.enter();

   EXPECT_TRUE(scope.active());
   EXPECT_TRUE(AutodiffContext<float>::has());
   EXPECT_EQ(&AutodiffContext<float>::get(), &scope.eng());
}

TEST(EngineScopeTest, engine_scope_exit_after_enter_clears_engine_state) {
   const AutodiffContextReset reset;

   EngineScope<float> scope{};
   scope.enter();

   ASSERT_TRUE(scope.active());
   ASSERT_TRUE(AutodiffContext<float>::has());

   scope.exit();

   EXPECT_FALSE(scope.active());
   EXPECT_FALSE(AutodiffContext<float>::has());
   EXPECT_THROW(AutodiffContext<float>::get(), std::runtime_error);
}

TEST(EngineScopeTest, engine_scope_destructor_clears_engine_state_after_enter) {
   const AutodiffContextReset reset;

   {
      EngineScope<float> scope{};
      scope.enter();

      EXPECT_TRUE(scope.active());
      EXPECT_TRUE(AutodiffContext<float>::has());
   }

   EXPECT_FALSE(AutodiffContext<float>::has());
   EXPECT_THROW(AutodiffContext<float>::get(), std::runtime_error);
}

TEST(EngineScopeTest,
     multiple_engine_scope_exit_after_enter_clears_engine_state) {
   const AutodiffContextReset reset;

   EngineScope<float> scope1{};
   scope1.enter();
   EngineScope<float> scope2{};
   scope2.enter();

   EXPECT_TRUE(scope1.active());
   EXPECT_TRUE(AutodiffContext<float>::has());

   const Engine<float> &engine2 = AutodiffContext<float>::get();

   scope2.exit();

   const Engine<float> &engine1 = AutodiffContext<float>::get();

   EXPECT_TRUE(scope1.active());
   EXPECT_NE(&engine1, &engine2);
   scope1.exit();
   EXPECT_FALSE(AutodiffContext<float>::has());
   EXPECT_THROW(AutodiffContext<float>::get(), std::runtime_error);
}

TEST(EngineScopeTest,
     multiple_engine_scope_throws_when_exited_in_non_lifo_order) {
   const AutodiffContextReset reset;

   EngineScope<float> scope1{};
   scope1.enter();
   EngineScope<float> scope2{};
   scope2.enter();

   EXPECT_TRUE(scope1.active());
   EXPECT_TRUE(scope2.active());
   EXPECT_TRUE(AutodiffContext<float>::has());

   EXPECT_THROW(scope1.exit(), std::runtime_error);
}