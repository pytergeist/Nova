#include <gtest/gtest.h>

#include <optional>
#include <vector>

#include "Fusion/autodiff/ADTensor.h"
#include "Fusion/core/memory/alloc/DefaultAllocator.h"

#include "fixtures.h"
#include "test_builders.h"

namespace {
ArenaAllocator &arena() { return AutodiffContext<float>::tape_arena(); }

const IAllocator *alloc_of(const Tensor<float> &t) {
   return t.dense().get_storage()->data().allocator();
}

const IAllocator *alloc_of(const ADTensor<float> &t) {
   return alloc_of(t.base());
}

// One "training step": z = x * y, backward. Leaves x and y in the pool.
void run_step(const ADTensor<float> &x, const ADTensor<float> &y) {
   EngineScope<float> scope{};
   scope.enter();
   ADTensor<float> z = x * y;
   z.backward();
   scope.exit();
}
} // namespace

TEST(TapeArenaTest, enter_routes_engine_through_thread_arena) {
   const AutodiffContextReset reset;
   EngineScope<float> scope{};
   EXPECT_EQ(scope.eng().tape_allocator(), nullptr);

   scope.enter();
   EXPECT_EQ(scope.eng().tape_allocator(), &arena());
   EXPECT_EQ(AutodiffContext<float>::active_tapes(), 1);

   scope.exit();
   EXPECT_EQ(scope.eng().tape_allocator(), nullptr);
   EXPECT_EQ(AutodiffContext<float>::active_tapes(), 0);
}

TEST(TapeArenaTest, bare_engine_has_no_tape_allocator) {
   const Engine<float> engine(AutodiffContext<float>::runtime().grad_store());
   EXPECT_EQ(engine.tape_allocator(), nullptr);
}

TEST(TapeArenaTest, tape_intermediates_use_arena_and_outputs_use_pool) {
   const AutodiffContextReset reset;
   const ADTensor<float> x = test_builders::ad_square_inputs(true);
   const ADTensor<float> y = test_builders::ad_linear_inputs(true);
   EXPECT_EQ(alloc_of(x), &default_allocator());

   EngineScope<float> scope{};
   scope.enter();
   EXPECT_EQ(arena().live_allocations(), 0);

   ADTensor<float> z = x * y;
   // Forward result lives on the tape; the user-facing copy is in the pool.
   EXPECT_GT(arena().live_allocations(), 0);
   EXPECT_EQ(alloc_of(z), &default_allocator());

   z.backward();
   ASSERT_TRUE(x.grad().has_value());
   EXPECT_EQ(alloc_of(*x.grad()), &default_allocator());

   scope.exit();
   EXPECT_EQ(arena().live_allocations(), 0);
   EXPECT_EQ(arena().used_bytes(), 0);
}

TEST(TapeArenaTest, grads_are_correct_and_survive_reset) {
   const AutodiffContextReset reset;
   const ADTensor<float> x = test_builders::ad_square_inputs(true);
   const ADTensor<float> y = test_builders::ad_linear_inputs(true);

   run_step(x, y);

   // d(x*y)/dx = y, d(x*y)/dy = x; both read after the arena was reset.
   ASSERT_TRUE(x.grad().has_value());
   ASSERT_TRUE(y.grad().has_value());
   EXPECT_TENSOR_EQ(x.grad()->base(), y.base());
   EXPECT_TENSOR_EQ(y.grad()->base(), x.base());
}

TEST(TapeArenaTest, escaped_tape_tensor_makes_exit_fail) {
   const AutodiffContextReset reset;
   const ADTensor<float> x = test_builders::ad_square_inputs(true);
   const ADTensor<float> y = test_builders::ad_linear_inputs(true);

   std::optional<Tensor<float>> escaped;
   {
      EngineScope<float> scope{};
      scope.enter();
      ADTensor<float> z = x * y;
      z.backward();
      // Engine-internal grad buffer: tape memory, must not outlive the tape.
      ValueID vid = scope.eng().find_value_id(x.tensor_id()).value();
      escaped = scope.eng().get_grad(vid);
      EXPECT_EQ(alloc_of(*escaped), &arena());

      EXPECT_THROW(scope.exit(), std::exception);
      EXPECT_FALSE(scope.active());
   }

   // Release the escaped tensor and leave the thread arena clean.
   escaped.reset();
   EXPECT_EQ(arena().live_allocations(), 0);
   arena().reset();
}

TEST(TapeArenaTest, nested_tapes_reset_only_when_outermost_exits) {
   const AutodiffContextReset reset;
   const ADTensor<float> x = test_builders::ad_square_inputs(true);
   const ADTensor<float> y = test_builders::ad_linear_inputs(true);

   EngineScope<float> outer{};
   outer.enter();
   const ADTensor<float> z_outer = x * y;
   const std::size_t outer_live = arena().live_allocations();
   ASSERT_GT(outer_live, 0);

   {
      EngineScope<float> inner{};
      inner.enter();
      EXPECT_EQ(AutodiffContext<float>::active_tapes(), 2);
      ADTensor<float> z_inner = x + y;
      z_inner.backward();
      inner.exit();
   }

   // Inner tape dropped its own memory, outer tape memory is untouched.
   EXPECT_EQ(AutodiffContext<float>::active_tapes(), 1);
   EXPECT_EQ(arena().live_allocations(), outer_live);
   EXPECT_GT(arena().used_bytes(), 0);

   outer.exit();
   EXPECT_EQ(arena().live_allocations(), 0);
   EXPECT_EQ(arena().used_bytes(), 0);
}

TEST(TapeArenaTest, blocks_are_reused_across_steps) {
   const AutodiffContextReset reset;
   const ADTensor<float> x = test_builders::ad_square_inputs(true);
   const ADTensor<float> y = test_builders::ad_linear_inputs(true);

   run_step(x, y); // warm-up
   const std::size_t blocks = arena().block_count();
   const std::size_t capacity = arena().capacity_bytes();
   ASSERT_GT(blocks, 0);

   constexpr int kSteps = 5;
   for (int i = 0; i < kSteps; ++i) {
      run_step(x, y);
   }
   EXPECT_EQ(arena().block_count(), blocks);
   EXPECT_EQ(arena().capacity_bytes(), capacity);
}

TEST(TapeArenaTest, exit_clears_engine_state) {
   const AutodiffContextReset reset;
   const ADTensor<float> x = test_builders::ad_square_inputs(true);

   EngineScope<float> scope{};
   scope.enter();
   const ADTensor<float> z = x * x;
   EXPECT_FALSE(scope.eng().val_buffer_is_empty());
   scope.exit();

   EXPECT_TRUE(scope.eng().val_buffer_is_empty());
   EXPECT_TRUE(scope.eng().grad_buffer_is_empty());
}

TEST(TapeArenaTest, exit_without_enter_is_a_no_op) {
   const AutodiffContextReset reset;
   EngineScope<float> scope{};
   EXPECT_NO_THROW(scope.exit());
   EXPECT_EQ(AutodiffContext<float>::active_tapes(), 0);
}

TEST(TapeArenaTest, double_enter_throws) {
   const AutodiffContextReset reset;
   EngineScope<float> scope{};
   scope.enter();
   EXPECT_THROW(scope.enter(), std::exception);
   scope.exit();
}
