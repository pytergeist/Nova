#include <gtest/gtest.h>

#include <optional>
#include <utility>

#include "Fusion/autodiff/ADTensor.h"

#include "fixtures.h"
#include "test_builders.h"

// TODO: Abstract tensor creation into helper

TEST(ADTensorTraceTest, ensure_vid_without_active_context_throws) {
   const AutodiffContextReset reset;
   const ADTensor<float> x = test_builders::ad_square_inputs(true);

   EXPECT_FALSE(AutodiffContext<float>::has());
   EXPECT_FALSE(x.has_vid());
   EXPECT_THROW(x.ensure_vid(), std::runtime_error);
}

TEST(ADTensorTraceTest, ensure_vid_inside_active_context_registers_value) {
   const AutodiffContextReset reset;
   EngineScope<float> scope{};
   scope.enter();
   ADTensor<float> x = test_builders::ad_square_inputs(true);
   EXPECT_TRUE(AutodiffContext<float>::has());
   EXPECT_FALSE(x.has_vid());
   EXPECT_FALSE(scope.eng().find_value_id(x.tensor_id()).has_value());

   const ValueID vid = x.ensure_vid();

   EXPECT_TRUE(x.has_vid());
   EXPECT_TRUE(scope.eng().has_tensor(x.tensor_id()));
   EXPECT_EQ(scope.eng().find_value_id(x.tensor_id()),
             std::optional<ValueID>{vid});
   EXPECT_TRUE(scope.eng().has_value(vid));
}

TEST(ADTensorTraceTest,
     ensure_vid_called_twice_in_same_context_returns_same_vid) {
   const AutodiffContextReset reset;
   EngineScope<float> scope{};
   scope.enter();
   ADTensor<float> x = test_builders::ad_square_inputs(true);
   EXPECT_TRUE(AutodiffContext<float>::has());
   EXPECT_FALSE(x.has_vid());
   const ValueID first = x.ensure_vid();
   const ValueID second = x.ensure_vid();

   EXPECT_EQ(first, ValueID{0});
   EXPECT_EQ(first, second);
   EXPECT_EQ(scope.eng().find_value_id(x.tensor_id()),
             std::optional<ValueID>{first});

   // Repeated resolution must not allocate additional graph values.
   const ADTensor<float> y = test_builders::ad_linear_inputs(true);
   EXPECT_EQ(y.ensure_vid(), ValueID{1});
}

TEST(ADTensorTraceTest, ensure_vid_inside_active_context_sets_has_vid_true) {
   const AutodiffContextReset reset;
   EngineScope<float> scope{};
   scope.enter();
   ADTensor<float> x = test_builders::ad_square_inputs(true);
   EXPECT_TRUE(AutodiffContext<float>::has());
   EXPECT_FALSE(x.has_vid());
   const TensorID tid = x.tensor_id();
   const ValueID vid = x.ensure_vid();
   EXPECT_TRUE(x.has_vid());
   EXPECT_EQ(x.tensor_id(), tid);
   EXPECT_EQ(scope.eng().find_value_id(tid), std::optional<ValueID>{vid});
}

TEST(ADTensorTraceTest, backward_on_leaf_tensor_exposes_seed_gradient) {
   const AutodiffContextReset reset;
   EngineScope<float> scope{};
   scope.enter();
   ADTensor<float> x = test_builders::ad_square_inputs(true);
   EXPECT_TRUE(AutodiffContext<float>::has());
   EXPECT_FALSE(x.has_vid());
   x.backward();
   EXPECT_TRUE(x.has_vid());
   const auto grad = x.grad();
   ASSERT_TRUE(grad.has_value());
   EXPECT_TENSOR_EQ(grad->base(),
                    test_builders::raw_2x3(test_builders::data_ones_2x3()));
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
   const TensorID x_tid = x.tensor_id();
   const TensorID y_tid = y.tensor_id();
   const TensorID z_tid = z.tensor_id();
   scope.exit();
   EXPECT_FALSE(x.has_vid());
   EXPECT_FALSE(y.has_vid());
   EXPECT_FALSE(z.has_vid());
   EXPECT_FALSE(scope.eng().has_tensor(x_tid));
   EXPECT_FALSE(scope.eng().has_tensor(y_tid));
   EXPECT_FALSE(scope.eng().has_tensor(z_tid));
   EXPECT_EQ(x.tensor_id(), x_tid);
   EXPECT_EQ(y.tensor_id(), y_tid);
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

   const TensorID tid = x.tensor_id();
   ValueID first_vid{-1};
   {
      EngineScope<float> scope{};
      scope.enter();

      first_vid = x.ensure_vid();
      EXPECT_TRUE(x.has_vid());
      EXPECT_EQ(first_vid, ValueID{0});

      scope.exit();
      EXPECT_FALSE(scope.eng().find_value_id(tid).has_value());
   }
   EXPECT_FALSE(AutodiffContext<float>::has());
   EXPECT_FALSE(x.has_vid());
   EXPECT_EQ(x.tensor_id(), tid);
   {
      EngineScope<float> scope{};
      scope.enter();

      const ValueID second_vid = x.ensure_vid();
      EXPECT_TRUE(x.has_vid());
      EXPECT_EQ(second_vid, ValueID{0});
      EXPECT_EQ(x.tensor_id(), tid);
      EXPECT_EQ(scope.eng().find_value_id(tid),
                std::optional<ValueID>{second_vid});

      scope.exit();
   }
}

// TensorID / graph-local ValueID regression tests.

TEST(ADTensorTraceTest, tensor_ids_distinguish_tensors_with_identical_values) {
   const AutodiffContextReset reset;
   const ADTensor<float> x = test_builders::ad_square_inputs(true);
   const ADTensor<float> y(x.base(), true);

   // Even tensors wrapping the same numerical storage are distinct AD tensors.
   EXPECT_NE(x.tensor_id(), y.tensor_id());
   EXPECT_FALSE(x.has_vid());
   EXPECT_FALSE(y.has_vid());

   EngineScope<float> scope{};
   scope.enter();

   const ValueID x_vid = x.ensure_vid();
   const ValueID y_vid = y.ensure_vid();

   EXPECT_NE(x_vid, y_vid);
   EXPECT_EQ(scope.eng().find_value_id(x.tensor_id()),
             std::optional<ValueID>{x_vid});
   EXPECT_EQ(scope.eng().find_value_id(y.tensor_id()),
             std::optional<ValueID>{y_vid});
}

TEST(ADTensorTraceTest, move_construction_preserves_tensor_identity_and_binding) {
   const AutodiffContextReset reset;
   EngineScope<float> scope{};
   scope.enter();

   ADTensor<float> x = test_builders::ad_linear_inputs(true);
   const TensorID tid = x.tensor_id();
   const ValueID vid = x.ensure_vid();

   ADTensor<float> moved(std::move(x));

   EXPECT_EQ(moved.tensor_id(), tid);
   EXPECT_TRUE(moved.has_vid());
   EXPECT_EQ(moved.ensure_vid(), vid);
   EXPECT_EQ(scope.eng().find_value_id(tid), std::optional<ValueID>{vid});
}

TEST(ADTensorTraceTest, move_assignment_preserves_source_identity_and_binding) {
   const AutodiffContextReset reset;
   EngineScope<float> scope{};
   scope.enter();

   ADTensor<float> source = test_builders::ad_linear_inputs(true);
   ADTensor<float> target = test_builders::ad_square_inputs(true);
   const TensorID source_tid = source.tensor_id();
   const TensorID target_tid = target.tensor_id();
   const ValueID source_vid = source.ensure_vid();
   const ValueID target_vid = target.ensure_vid();
   ASSERT_NE(source_vid, target_vid);

   target = std::move(source);

   EXPECT_EQ(target.tensor_id(), source_tid);
   EXPECT_NE(target.tensor_id(), target_tid);
   EXPECT_EQ(target.ensure_vid(), source_vid);
   EXPECT_EQ(scope.eng().find_value_id(source_tid),
             std::optional<ValueID>{source_vid});
   // The original target's graph value still belongs to the graph.
   EXPECT_EQ(scope.eng().find_value_id(target_tid),
             std::optional<ValueID>{target_vid});
}

TEST(ADTensorTraceTest, sequential_tapes_do_not_alias_reused_value_ids) {
   const AutodiffContextReset reset;
   const ADTensor<float> x = test_builders::ad_linear_inputs(true);
   const ADTensor<float> y = test_builders::ad_square_inputs(true);
   const TensorID x_tid = x.tensor_id();
   const TensorID y_tid = y.tensor_id();

   {
      EngineScope<float> scope{};
      scope.enter();

      ASSERT_EQ(x.ensure_vid(), ValueID{0});
      ASSERT_EQ(y.ensure_vid(), ValueID{1});

      ADTensor<float> result = x + y;
      result.backward();

      scope.exit();
      EXPECT_FALSE(scope.eng().find_value_id(x_tid).has_value());
      EXPECT_FALSE(scope.eng().find_value_id(y_tid).has_value());
   }

   EXPECT_FALSE(x.has_vid());
   EXPECT_FALSE(y.has_vid());

   {
      EngineScope<float> scope{};
      scope.enter();

      // Register the same tensors in reverse order in the new graph.
      ASSERT_EQ(y.ensure_vid(), ValueID{0});
      ASSERT_EQ(x.ensure_vid(), ValueID{1});
      EXPECT_EQ(x.tensor_id(), x_tid);
      EXPECT_EQ(y.tensor_id(), y_tid);

      ADTensor<float> result = y * x;
      EXPECT_TENSOR_EQ(result.base(), y.base() * x.base());
      result.backward();

      // The previous tape's gradients were ones. This tape must overwrite
      // them with the correct, distinct derivatives, not just expose a grad.
      const auto x_grad = x.grad();
      const auto y_grad = y.grad();
      ASSERT_TRUE(x_grad.has_value());
      ASSERT_TRUE(y_grad.has_value());
      EXPECT_TENSOR_EQ(x_grad->base(), y.base());
      EXPECT_TENSOR_EQ(y_grad->base(), x.base());
   }
}

TEST(ADTensorTraceTest, reentering_same_scope_starts_with_empty_associations) {
   const AutodiffContextReset reset;
   const ADTensor<float> x = test_builders::ad_linear_inputs(true);
   const ADTensor<float> y = test_builders::ad_square_inputs(true);

   EngineScope<float> scope{};
   scope.enter();

   const ValueID x_vid = x.ensure_vid();
   ASSERT_EQ(x_vid, ValueID{0});

   scope.exit();
   EXPECT_FALSE(scope.eng().has_tensor(x.tensor_id()));

   scope.enter();

   EXPECT_FALSE(x.has_vid());
   ASSERT_EQ(y.ensure_vid(), x_vid);
   EXPECT_FALSE(x.has_vid());
   EXPECT_EQ(x.ensure_vid(), ValueID{1});
}

TEST(ADTensorTraceTest, nested_tapes_preserve_outer_associations_and_gradients) {
   const AutodiffContextReset reset;
   const ADTensor<float> x = test_builders::ad_linear_inputs(true);
   const ADTensor<float> y = test_builders::ad_square_inputs(true);

   EngineScope<float> outer{};
   outer.enter();

   const ValueID outer_x = x.ensure_vid();
   const ValueID outer_y = y.ensure_vid();
   ASSERT_EQ(outer_x, ValueID{0});
   ASSERT_EQ(outer_y, ValueID{1});

   const ADTensor<float> product = x * y;
   const ValueID outer_product = product.ensure_vid();
   EXPECT_NE(outer_product, outer_x);
   EXPECT_NE(outer_product, outer_y);

   {
      EngineScope<float> inner{};
      inner.enter();

      // The outer graph's intermediate is not registered in this graph.
      EXPECT_FALSE(product.has_vid());
      ASSERT_EQ(y.ensure_vid(), outer_x);
      ASSERT_EQ(x.ensure_vid(), outer_y);

      EXPECT_EQ(outer.eng().find_value_id(x.tensor_id()),
                std::optional<ValueID>{outer_x});
      EXPECT_EQ(outer.eng().find_value_id(y.tensor_id()),
                std::optional<ValueID>{outer_y});

      ADTensor<float> inner_result = y + x;
      inner_result.backward();

      const auto x_grad = x.grad();
      const auto y_grad = y.grad();
      ASSERT_TRUE(x_grad.has_value());
      ASSERT_TRUE(y_grad.has_value());
      EXPECT_TENSOR_EQ(x_grad->base(),
                       test_builders::raw_2x3(test_builders::data_ones_2x3()));
      EXPECT_TENSOR_EQ(y_grad->base(),
                       test_builders::raw_2x3(test_builders::data_ones_2x3()));

      inner.exit();
      EXPECT_FALSE(inner.eng().has_tensor(x.tensor_id()));
      EXPECT_FALSE(inner.eng().has_tensor(y.tensor_id()));
   }

   ASSERT_TRUE(product.has_vid());
   EXPECT_EQ(x.ensure_vid(), outer_x);
   EXPECT_EQ(y.ensure_vid(), outer_y);
   EXPECT_EQ(product.ensure_vid(), outer_product);

   // Extend the original graph after the inner tape has been destroyed.
   // f(x,y) = x*y + x; df/dx = y+1, df/dy = x.
   ADTensor<float> outer_result = product + x;
   outer_result.backward();

   const auto x_grad = x.grad();
   const auto y_grad = y.grad();
   ASSERT_TRUE(x_grad.has_value());
   ASSERT_TRUE(y_grad.has_value());
   EXPECT_TENSOR_EQ(x_grad->base(),
                    test_builders::raw_square_plus_ones_expected());
   EXPECT_TENSOR_EQ(y_grad->base(), x.base());
}

TEST(ADTensorTraceTest, operation_output_retains_producer_when_reused) {
   const AutodiffContextReset reset;
   const ADTensor<float> x = test_builders::ad_linear_inputs(true);
   const ADTensor<float> y = test_builders::ad_square_inputs(true);

   EngineScope<float> scope{};
   scope.enter();

   const ADTensor<float> product = x * y;
   const auto product_vid = scope.eng().find_value_id(product.tensor_id());
   ASSERT_TRUE(product_vid.has_value());
   EXPECT_EQ(product.ensure_vid(), *product_vid);
   EXPECT_NE(product.tensor_id(), x.tensor_id());
   EXPECT_NE(product.tensor_id(), y.tensor_id());

   // Reuse the same intermediate twice; no new leaf should be created.
   ADTensor<float> result = product + product;
   EXPECT_EQ(product.ensure_vid(), *product_vid);
   EXPECT_NE(result.tensor_id(), product.tensor_id());
   EXPECT_NE(result.ensure_vid(), *product_vid);

   result.backward();

   const auto x_grad = x.grad();
   const auto y_grad = y.grad();
   ASSERT_TRUE(x_grad.has_value());
   ASSERT_TRUE(y_grad.has_value());
   EXPECT_TENSOR_EQ(x_grad->base(),
                    test_builders::raw_2x3({2, 8, 18, 32, 50, 72}));
   EXPECT_TENSOR_EQ(y_grad->base(),
                    test_builders::raw_linear_times_two_expected());
   EXPECT_FALSE(product.grad().has_value());
}

TEST(ADTensorTraceTest, non_grad_tensor_is_resolved_in_each_graph) {
   const AutodiffContextReset reset;
   const ADTensor<float> x = test_builders::ad_linear_inputs(true);
   const ADTensor<float> coefficient = test_builders::ad_square_inputs(false);

   {
      EngineScope<float> scope{};
      scope.enter();

      ASSERT_EQ(coefficient.ensure_vid(), ValueID{0});
      ASSERT_EQ(x.ensure_vid(), ValueID{1});
   }

   EXPECT_FALSE(coefficient.has_vid());

   EngineScope<float> scope{};
   scope.enter();

   ASSERT_EQ(x.ensure_vid(), ValueID{0});
   ASSERT_EQ(coefficient.ensure_vid(), ValueID{1});

   ADTensor<float> result = x * coefficient;
   result.backward();

   const auto x_grad = x.grad();
   ASSERT_TRUE(x_grad.has_value());
   EXPECT_TENSOR_EQ(x_grad->base(), coefficient.base());
   EXPECT_FALSE(coefficient.grad().has_value());
}
