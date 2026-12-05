#include <gtest/gtest.h>

#include "Fusion/autodiff/ADTensor.hpp"
#include "Fusion/autodiff/AutodiffContext.hpp"
#include "Fusion/autodiff/AutodiffMode.hpp"
#include "Fusion/autodiff/Engine.hpp"

#include "fixtures.h"

TEST(AutodiffModeTest, no_grad_guard_disables_grad) {
   EXPECT_TRUE(autodiff::grad_enabled());
   const autodiff::NoGradGuard _;
   EXPECT_FALSE(autodiff::grad_enabled());
}

TEST(AutodiffModeTest, no_grad_guard_enables_grad_after_disable_out_of_scope) {
   {
      EXPECT_TRUE(autodiff::grad_enabled());
      const autodiff::NoGradGuard _;
      EXPECT_FALSE(autodiff::grad_enabled());
   }
   EXPECT_TRUE(autodiff::grad_enabled());
}

TEST(AutodiffModeTest, nested_no_grad_guards_restore_previous_state) {
   EXPECT_TRUE(autodiff::grad_enabled());

   {
      const autodiff::NoGradGuard g1;
      EXPECT_FALSE(autodiff::grad_enabled());

      {
         const autodiff::NoGradGuard g2;
         EXPECT_FALSE(autodiff::grad_enabled());
      }

      EXPECT_FALSE(autodiff::grad_enabled());
   }

   EXPECT_TRUE(autodiff::grad_enabled());
}

TEST(AutodiffModeTest,
     should_trace_unary_returns_true_when_engine_set_and_not_guarded) {
   const AutodiffContextReset reset;
   const ADTensor<float> t = make_test_tensor(true);

   Engine<float> enginet(AutodiffContext<float>::runtime().grad_store());
   AutodiffContext<float>::set(&enginet);

   EXPECT_TRUE(autodiff::should_trace(t));
}

TEST(AutodiffModeTest, should_trace_unary_returns_false_when_engine_not_set) {
   const ADTensor<float> t = make_test_tensor(true);

   const Engine<float> enginet(AutodiffContext<float>::runtime().grad_store());
   EXPECT_FALSE(autodiff::should_trace(t));
}

TEST(AutodiffModeTest,
     should_trace_unary_returns_false_when_no_engine_set_in_context) {
   const AutodiffContextReset reset;
   const ADTensor<float> t = make_test_tensor(true);

   Engine<float> enginet(AutodiffContext<float>::runtime().grad_store());
   AutodiffContext<float>::set(&enginet);
   AutodiffContext<float>::pop_noexcept();
   EXPECT_FALSE(autodiff::should_trace(t));
}

TEST(AutodiffModeTest,
     should_trace_unary_returns_false_when_requires_grad_false) {
   const AutodiffContextReset reset;
   const ADTensor<float> t = make_test_tensor(false);

   Engine<float> enginet(AutodiffContext<float>::runtime().grad_store());
   AutodiffContext<float>::set(&enginet);
   EXPECT_FALSE(autodiff::should_trace(t));
}

TEST(AutodiffModeTest, should_trace_unary_returns_false_when_no_grad_guard) {
   const AutodiffContextReset reset;
   const ADTensor<float> t = make_test_tensor(true);

   const autodiff::NoGradGuard _;

   Engine<float> enginet(AutodiffContext<float>::runtime().grad_store());
   AutodiffContext<float>::set(&enginet);
   EXPECT_FALSE(autodiff::should_trace(t));
}

TEST(
    AutodiffModeTest,
    should_trace_binary_returns_true_when_engine_set_and_not_guarded_lhs_req_grad) {
   const AutodiffContextReset reset;
   const ADTensor<float> t1 = make_test_tensor(false);
   const ADTensor<float> t2 = make_test_tensor(true);

   Engine<float> enginet(AutodiffContext<float>::runtime().grad_store());
   AutodiffContext<float>::set(&enginet);
   EXPECT_TRUE(autodiff::should_trace(t1, t2));
}

TEST(
    AutodiffModeTest,
    should_trace_binary_returns_true_when_engine_set_and_not_guarded_rhs_req_grad) {
   const AutodiffContextReset reset;
   const ADTensor<float> t1 = make_test_tensor(true);
   const ADTensor<float> t2 = make_test_tensor(false);

   Engine<float> enginet(AutodiffContext<float>::runtime().grad_store());
   AutodiffContext<float>::set(&enginet);
   EXPECT_TRUE(autodiff::should_trace(t1, t2));
}

TEST(AutodiffModeTest, should_trace_binary_returns_false_when_engine_not_set) {
   const ADTensor<float> t1 = make_test_tensor(true);
   const ADTensor<float> t2 = make_test_tensor(true);

   const Engine<float> enginet(AutodiffContext<float>::runtime().grad_store());
   EXPECT_FALSE(autodiff::should_trace(t1, t2));
}

TEST(AutodiffModeTest,
     should_trace_binary_returns_false_when_both_requires_grad_false) {
   const AutodiffContextReset reset;
   const ADTensor<float> t1 = make_test_tensor(false);
   const ADTensor<float> t2 = make_test_tensor(false);

   Engine<float> enginet(AutodiffContext<float>::runtime().grad_store());
   AutodiffContext<float>::set(&enginet);
   EXPECT_FALSE(autodiff::should_trace(t1, t2));
}

TEST(AutodiffModeTest, should_trace_binary_returns_false_when_no_grad_guard) {
   const AutodiffContextReset reset;
   const ADTensor<float> t1 = make_test_tensor(true);
   const ADTensor<float> t2 = make_test_tensor(true);

   const autodiff::NoGradGuard _;

   Engine<float> enginet(AutodiffContext<float>::runtime().grad_store());
   AutodiffContext<float>::set(&enginet);
   EXPECT_FALSE(autodiff::should_trace(t1, t2));
}

TEST(AutodiffModeTest,
     should_trace_binary_returns_false_when_no_engine_set_in_context) {
   const AutodiffContextReset reset;
   const ADTensor<float> t1 = make_test_tensor(true);
   const ADTensor<float> t2 = make_test_tensor(true);

   Engine<float> enginet(AutodiffContext<float>::runtime().grad_store());
   AutodiffContext<float>::set(&enginet);
   AutodiffContext<float>::pop_noexcept();
   EXPECT_FALSE(autodiff::should_trace(t1, t2));
}
