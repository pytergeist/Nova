#include <gtest/gtest.h>

#include "Fusion/autodiff/ADTensor.h"

#include "fixtures.h"
#include "test_builders.h"

// TODO: Abstract tensor creation into helper

TEST(ADTensorTraceTest, ensure_vid_without_active_context_throws) {
   const AutodiffContextReset reset;
   const ADTensor<float> x = test_builders::ad_square_inputs(true);

   EXPECT_FALSE(AutodiffContext<float>::has());
   EXPECT_THROW(x.ensure_vid(), std::runtime_error);
}

TEST(ADTensorTraceTest, ensure_vid_inside_active_context_registers_value) {
   const AutodiffContextReset reset;
   EngineScope<float> scope{};
   scope.enter();
   ADTensor<float> x = test_builders::ad_square_inputs(true);
   EXPECT_TRUE(AutodiffContext<float>::has());
   EXPECT_EQ(x.vid(), ValueID{-1});
   x.ensure_vid();
   EXPECT_TRUE(x.has_vid());
}

TEST(ADTensorTraceTest,
     ensure_vid_called_twice_in_same_context_returns_same_vid) {
   const AutodiffContextReset reset;
   EngineScope<float> scope{};
   scope.enter();
   ADTensor<float> x = test_builders::ad_square_inputs(true);
   EXPECT_TRUE(AutodiffContext<float>::has());
   EXPECT_EQ(x.vid(), ValueID{-1});
   x.ensure_vid();
   EXPECT_EQ(x.vid(), ValueID{0});
   x.ensure_vid();
   EXPECT_EQ(x.vid(), ValueID{0});
}

TEST(ADTensorTraceTest, ensure_vid_inside_active_context_sets_has_vid_true) {
   const AutodiffContextReset reset;
   EngineScope<float> scope{};
   scope.enter();
   ADTensor<float> x = test_builders::ad_square_inputs(true);
   EXPECT_TRUE(AutodiffContext<float>::has());
   EXPECT_EQ(x.vid(), ValueID{-1});
   x.ensure_vid();
   EXPECT_TRUE(x.has_vid());
}

TEST(ADTensorTraceTest, backward_on_leaf_tensor_exposes_seed_gradient) {
   const AutodiffContextReset reset;
   EngineScope<float> scope{};
   scope.enter();
   ADTensor<float> x = test_builders::ad_square_inputs(true);
   EXPECT_TRUE(AutodiffContext<float>::has());
   EXPECT_EQ(x.vid(), ValueID{-1});
   x.ensure_vid();
   x.backward();
   EXPECT_TRUE(x.grad().has_value());
}

TEST(
    ADTensorTraceTest,
    unary_op_on_grad_tensor_inside_active_context_produces_grad_requiring_result) {
   const AutodiffContextReset reset;
   EngineScope<float> scope{};
   scope.enter();
   const ADTensor<float> x = test_builders::ad_square_inputs(true);

   const ADTensor<float> y = x.sqrt();
   EXPECT_TRUE(AutodiffContext<float>::has());
   EXPECT_TRUE(x.has_vid());
   EXPECT_TRUE(y.has_vid());
   EXPECT_TRUE(y.requires_grad());
}

TEST(ADTensorTraceTest, traced_unary_result_can_be_backwarded_to_leaf) {
   const AutodiffContextReset reset;
   EngineScope<float> scope{};
   scope.enter();
   const ADTensor<float> x = test_builders::ad_square_inputs(true);

   ADTensor<float> y = x.sqrt();
   y.backward();
   EXPECT_TRUE(AutodiffContext<float>::has());
   EXPECT_TRUE(y.has_vid());
   EXPECT_TRUE(x.grad().has_value());
}

TEST(
    ADTensorTraceTest,
    reduction_op_on_grad_tensor_inside_active_context_produces_grad_requiring_result) {
   const AutodiffContextReset reset;
   EngineScope<float> scope{};
   scope.enter();
   const ADTensor<float> x = test_builders::ad_square_inputs(true);

   const ADTensor<float> y = x.sum(1, false);
   EXPECT_TRUE(AutodiffContext<float>::has());
   EXPECT_TRUE(x.has_vid());
   EXPECT_TRUE(y.has_vid());
   EXPECT_TRUE(y.requires_grad());
}

TEST(ADTensorTraceTest, traced_reduction_result_can_be_backwarded_to_leaf) {
   const AutodiffContextReset reset;
   EngineScope<float> scope{};
   scope.enter();
   const ADTensor<float> x = test_builders::ad_square_inputs(true);

   ADTensor<float> y = x.sum(1, false);
   y.backward();
   EXPECT_TRUE(AutodiffContext<float>::has());
   EXPECT_TRUE(y.has_vid());
   EXPECT_TRUE(x.grad().has_value());
}

TEST(
    ADTensorTraceTest,
    binary_op_when_both_inputs_require_grad_inside_active_context_produces_grad_requiring_result) {
   const AutodiffContextReset reset;
   EngineScope<float> scope{};
   scope.enter();
   const ADTensor<float> x = test_builders::ad_square_inputs(true);
   const ADTensor<float> y = test_builders::ad_square_inputs(true);

   const ADTensor<float> z = x + y;
   EXPECT_TRUE(AutodiffContext<float>::has());
   EXPECT_TRUE(x.has_vid());
   EXPECT_TRUE(y.has_vid());
   EXPECT_TRUE(z.has_vid());
   EXPECT_TRUE(z.requires_grad());
}

TEST(
    ADTensorTraceTest,
    binary_op_when_lhs_input_requires_grad_inside_active_context_produces_grad_requiring_result) {
   const AutodiffContextReset reset;
   EngineScope<float> scope{};
   scope.enter();
   const ADTensor<float> x = test_builders::ad_square_inputs(true);
   const ADTensor<float> y = test_builders::ad_square_inputs(false);

   const ADTensor<float> z = x + y;
   EXPECT_TRUE(AutodiffContext<float>::has());
   EXPECT_TRUE(x.has_vid());
   EXPECT_TRUE(y.has_vid());
   EXPECT_TRUE(z.has_vid());
   EXPECT_TRUE(z.requires_grad());
}

TEST(
    ADTensorTraceTest,
    binary_op_when_rhs_input_requires_grad_inside_active_context_produces_grad_requiring_result) {
   const AutodiffContextReset reset;
   EngineScope<float> scope{};
   scope.enter();
   const ADTensor<float> x = test_builders::ad_square_inputs(false);
   const ADTensor<float> y = test_builders::ad_square_inputs(true);

   const ADTensor<float> z = x + y;
   EXPECT_TRUE(AutodiffContext<float>::has());
   EXPECT_TRUE(x.has_vid());
   EXPECT_TRUE(y.has_vid());
   EXPECT_TRUE(z.has_vid());
   EXPECT_TRUE(z.requires_grad());
}

TEST(ADTensorTraceTest,
     backward_on_untracked_tensor_without_active_context_throws) {
   const AutodiffContextReset reset;
   const ADTensor<float> x = test_builders::ad_square_inputs(false);
   const ADTensor<float> y = test_builders::ad_square_inputs(false);

   ADTensor<float> z = x + y;
   EXPECT_THROW(z.backward(), std::runtime_error);
}

TEST(ADTensorTraceTest, backward_on_traced_unary_result_populates_leaf_grad) {
   const AutodiffContextReset reset;
   EngineScope<float> scope{};
   scope.enter();
   const ADTensor<float> x = test_builders::ad_square_inputs(true);

   ADTensor<float> y = x.sqrt();
   y.backward();
   EXPECT_TRUE(y.has_vid());
   EXPECT_TRUE(x.has_vid());
   EXPECT_TRUE(x.grad().has_value());
}

TEST(ADTensorTraceTest,
     backward_on_traced_binary_result_populates_all_leaf_grads) {
   const AutodiffContextReset reset;
   EngineScope<float> scope{};
   scope.enter();
   const ADTensor<float> x = test_builders::ad_square_inputs(true);
   const ADTensor<float> y = test_builders::ad_square_inputs(true);

   ADTensor<float> z = x + y;
   z.backward();
   EXPECT_TRUE(y.has_vid());
   EXPECT_TRUE(x.has_vid());
   EXPECT_TRUE(z.has_vid());
   EXPECT_TRUE(x.grad().has_value());
   EXPECT_TRUE(y.grad().has_value());
}

TEST(ADTensorTraceTest, grad_returns_nullopt_before_backward) {
   const AutodiffContextReset reset;
   EngineScope<float> scope{};
   scope.enter();
   const ADTensor<float> x = test_builders::ad_square_inputs(true);
   const ADTensor<float> y = test_builders::ad_square_inputs(true);

   const ADTensor<float> z = x + y;
   EXPECT_FALSE(x.grad().has_value());
   EXPECT_FALSE(y.grad().has_value());
}

TEST(ADTensorTraceTest, returned_grad_tensor_does_not_require_grad) {
   const AutodiffContextReset reset;
   EngineScope<float> scope{};
   scope.enter();
   const ADTensor<float> x = test_builders::ad_square_inputs(true);
   const ADTensor<float> y = test_builders::ad_square_inputs(true);

   ADTensor<float> z = x + y;
   z.backward();
   const std::optional<ADTensor<float>> x_grad_opt = x.grad();
   const std::optional<ADTensor<float>> y_grad_opt = y.grad();
   if (!x_grad_opt.has_value() || !y_grad_opt.has_value()) {
      FAIL() << "expected gradients for x and y";
   }
   const ADTensor<float> &x_grad = *x_grad_opt;
   const ADTensor<float> &y_grad = *y_grad_opt;
   EXPECT_FALSE(x_grad.requires_grad());
   EXPECT_FALSE(y_grad.requires_grad());
}

TEST(ADTensorTraceTest, grad_persists_after_engine_scope_exit) {
   const AutodiffContextReset reset;
   EngineScope<float> scope{};
   scope.enter();
   const ADTensor<float> x = test_builders::ad_square_inputs(true);
   const ADTensor<float> y = test_builders::ad_square_inputs(true);

   ADTensor<float> z = x + y;
   z.backward();
   EXPECT_TRUE(x.grad().has_value());
   EXPECT_TRUE(y.grad().has_value());
   scope.exit();
   EXPECT_TRUE(x.grad().has_value());
   EXPECT_TRUE(y.grad().has_value());
}

TEST(ADTensorTraceTest,
     backward_on_mixed_grad_binary_result_populates_only_grad_requiring_leaf) {
   const AutodiffContextReset reset;
   EngineScope<float> scope{};
   scope.enter();
   const ADTensor<float> x = test_builders::ad_square_inputs(true);
   const ADTensor<float> y = test_builders::ad_square_inputs(false);

   ADTensor<float> z = x + y;
   z.backward();
   EXPECT_TRUE(x.grad().has_value());
   EXPECT_FALSE(y.grad().has_value());
}

TEST(
    ADTensorTraceTest,
    intermediate_tensor_grad_is_not_exposed_when_only_leaf_export_is_supported) {
   const AutodiffContextReset reset;
   EngineScope<float> scope{};
   scope.enter();
   const ADTensor<float> x = test_builders::ad_square_inputs(true);
   const ADTensor<float> y = test_builders::ad_square_inputs(true);

   ADTensor<float> z = x + y;
   z.backward();
   EXPECT_TRUE(x.grad().has_value());
   EXPECT_TRUE(y.grad().has_value());
   EXPECT_FALSE(z.grad().has_value());
}

TEST(ADTensorTraceTest,
     tensor_can_be_retracked_in_new_context_after_old_context_exits) {
   const AutodiffContextReset reset;

   const ADTensor<float> x = test_builders::ad_square_inputs(true);

   ValueID first_vid{-1};
   {
      EngineScope<float> scope{};
      scope.enter();

      first_vid = x.ensure_vid();
      EXPECT_TRUE(x.has_vid());
      EXPECT_EQ(first_vid, ValueID{0});

      scope.exit();
   }
   EXPECT_FALSE(AutodiffContext<float>::has());
   {
      EngineScope<float> scope{};
      scope.enter();

      const ValueID second_vid = x.ensure_vid();
      EXPECT_TRUE(x.has_vid());
      EXPECT_EQ(second_vid, ValueID{0});
      EXPECT_NE(&scope.eng(), nullptr);

      scope.exit();
   }
}
