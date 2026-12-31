#include <gtest/gtest.h>

#include <cstddef>
#include <exception>
#include <optional>

#include "Fusion/autodiff/ADTensor.h"
#include "Fusion/core/memory/alloc/DefaultAllocator.h"

#include "fixtures.h"
#include "test_builders.h"

namespace {
ArenaPool &pool() { return AutodiffContext<float>::tape_pool(); }

ArenaAllocator *arena_of(EngineScope<float> &scope) {
   return dynamic_cast<ArenaAllocator *>(scope.eng().tape_allocator());
}

const IAllocator *alloc_of(const Tensor<float> &t) {
   return t.dense().get_storage()->data().allocator();
}

const IAllocator *alloc_of(const ADTensor<float> &t) {
   return alloc_of(t.base());
}

// training step, the returned pointer is non-owning and the pool retains
// the allocator after the scope exits.
ArenaAllocator *run_step(const ADTensor<float> &x, const ADTensor<float> &y) {
   EngineScope<float> scope{};
   scope.enter();
   ArenaAllocator *arena = arena_of(scope);
   ADTensor<float> z = x * y;
   z.backward();
   scope.exit();
   return arena;
}
} // namespace

TEST(TapeArenaTest, enter_routes_engine_through_thread_arena) {
   const AutodiffContextReset reset;
   const std::size_t active_before = pool().active_count();
   EngineScope<float> scope{};
   EXPECT_EQ(scope.eng().tape_allocator(), nullptr);

   scope.enter();
   ArenaAllocator *arena = arena_of(scope);
   ASSERT_NE(arena, nullptr);
   EXPECT_TRUE(scope.active());
   EXPECT_EQ(pool().active_count(), active_before + 1);
   EXPECT_EQ(arena->used_bytes(), 0U);

   scope.exit();
   EXPECT_FALSE(scope.active());
   EXPECT_EQ(scope.eng().tape_allocator(), nullptr);
   EXPECT_EQ(pool().active_count(), active_before);
   EXPECT_EQ(arena->used_bytes(), 0U);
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
   ArenaAllocator *arena = arena_of(scope);
   ASSERT_NE(arena, nullptr);
   EXPECT_EQ(arena->live_allocations(), 0U);

   ADTensor<float> z = x * y;
   EXPECT_GT(arena->live_allocations(), 0U);
   EXPECT_EQ(alloc_of(z), &default_allocator());

   z.backward();
   const auto grad = x.grad();
   ASSERT_TRUE(grad.has_value());
   EXPECT_EQ(alloc_of(*grad), &default_allocator());

   scope.exit();
   EXPECT_EQ(arena->live_allocations(), 0U);
   EXPECT_EQ(arena->used_bytes(), 0U);
}

TEST(TapeArenaTest, grads_are_correct_and_survive_rewind) {
   const AutodiffContextReset reset;
   const ADTensor<float> x = test_builders::ad_square_inputs(true);
   const ADTensor<float> y = test_builders::ad_linear_inputs(true);

   ASSERT_NE(run_step(x, y), nullptr);

   const auto x_grad = x.grad();
   const auto y_grad = y.grad();
   ASSERT_TRUE(x_grad.has_value());
   ASSERT_TRUE(y_grad.has_value());
   EXPECT_TENSOR_EQ(x_grad->base(), y.base());
   EXPECT_TENSOR_EQ(y_grad->base(), x.base());
}

TEST(TapeArenaTest, escaped_tape_tensor_makes_exit_fail) {
   const AutodiffContextReset reset;
   const ADTensor<float> x = test_builders::ad_square_inputs(true);
   const ADTensor<float> y = test_builders::ad_linear_inputs(true);

   const std::size_t active_before = pool().active_count();
   const std::size_t retired_before = pool().retired_count();

   std::optional<Tensor<float>> escaped;
   ArenaAllocator *arena = nullptr;

   {
      EngineScope<float> scope{};
      scope.enter();

      arena = arena_of(scope);
      ASSERT_NE(arena, nullptr);

      ADTensor<float> z = x * y;
      z.backward();

      const auto vid = scope.eng().find_value_id(x.tensor_id());
      ASSERT_TRUE(vid.has_value());

      escaped = scope.eng().get_grad(*vid);
      EXPECT_EQ(alloc_of(*escaped), arena);

      EXPECT_THROW(scope.exit(), std::exception);

      EXPECT_FALSE(scope.active());
      EXPECT_FALSE(AutodiffContext<float>::has());
      EXPECT_EQ(scope.eng().tape_allocator(), nullptr);

      EXPECT_EQ(pool().active_count(), active_before);
      EXPECT_EQ(pool().retired_count(), retired_before + 1);
      EXPECT_GT(arena->live_allocations(), 0U);
   }

   {
      EngineScope<float> other{};
      other.enter();

      EXPECT_NE(arena_of(other), arena);
      EXPECT_EQ(pool().retired_count(), retired_before + 1);

      other.exit();
   }

   escaped.reset();
   EXPECT_EQ(arena->live_allocations(), 0U);

   // The next acquisition automatically reclaims the retired arena.
   const std::size_t arena_count = pool().arena_count();

   {
      EngineScope<float> recovered{};
      recovered.enter();

      EXPECT_EQ(pool().retired_count(), retired_before);
      EXPECT_EQ(pool().arena_count(), arena_count);
      EXPECT_EQ(arena->used_bytes(), 0U);

      recovered.exit();
   }

   EXPECT_EQ(pool().active_count(), active_before);
   EXPECT_EQ(pool().retired_count(), retired_before);
}

TEST(TapeArenaTest, nested_tapes_rewind_independently) {
   const AutodiffContextReset reset;
   const ADTensor<float> x = test_builders::ad_square_inputs(true);
   const ADTensor<float> y = test_builders::ad_linear_inputs(true);
   const std::size_t active_before = pool().active_count();

   EngineScope<float> outer{};
   outer.enter();
   ArenaAllocator *outer_arena = arena_of(outer);
   ASSERT_NE(outer_arena, nullptr);

   ADTensor<float> outer_result = x * y;
   const std::size_t outer_live = outer_arena->live_allocations();
   const std::size_t outer_used = outer_arena->used_bytes();
   ASSERT_GT(outer_live, 0U);

   ArenaAllocator *inner_arena = nullptr;
   {
      EngineScope<float> inner{};
      inner.enter();
      inner_arena = arena_of(inner);
      ASSERT_NE(inner_arena, nullptr);
      ASSERT_NE(inner_arena, outer_arena);
      EXPECT_EQ(pool().active_count(), active_before + 2);

      ADTensor<float> inner_result = x + y;
      inner_result.backward();
      EXPECT_GT(inner_arena->used_bytes(), 0U);

      const std::size_t inner_capacity = inner_arena->capacity_bytes();
      inner.exit();
      EXPECT_EQ(inner_arena->live_allocations(), 0U);
      EXPECT_EQ(inner_arena->used_bytes(), 0U);
      EXPECT_EQ(inner_arena->capacity_bytes(), inner_capacity);
      EXPECT_EQ(pool().active_count(), active_before + 1);
   }

   EXPECT_EQ(outer_arena->live_allocations(), outer_live);
   EXPECT_EQ(outer_arena->used_bytes(), outer_used);
   EXPECT_EQ(&AutodiffContext<float>::get(), &outer.eng());

   // The outer graph must still be differentiable after inner reclamation.
   outer_result.backward();
   const auto x_grad = x.grad();
   const auto y_grad = y.grad();
   ASSERT_TRUE(x_grad.has_value());
   ASSERT_TRUE(y_grad.has_value());
   EXPECT_TENSOR_EQ(x_grad->base(), y.base());
   EXPECT_TENSOR_EQ(y_grad->base(), x.base());

   outer.exit();
   EXPECT_EQ(outer_arena->used_bytes(), 0U);
   EXPECT_EQ(outer_arena->live_allocations(), 0U);
   EXPECT_EQ(pool().active_count(), active_before);
}

TEST(TapeArenaTest, blocks_are_reused_across_steps) {
   const AutodiffContextReset reset;
   const ADTensor<float> x = test_builders::ad_square_inputs(true);
   const ADTensor<float> y = test_builders::ad_linear_inputs(true);

   ArenaAllocator *arena = run_step(x, y);
   ASSERT_NE(arena, nullptr);
   const std::size_t blocks = arena->block_count();
   const std::size_t capacity = arena->capacity_bytes();
   const std::size_t arenas = pool().arena_count();
   ASSERT_GT(blocks, 0U);

   constexpr int kSteps = 5;
   for (int i = 0; i < kSteps; ++i) {
      EXPECT_EQ(run_step(x, y), arena);
   }
   EXPECT_EQ(arena->block_count(), blocks);
   EXPECT_EQ(arena->capacity_bytes(), capacity);
   EXPECT_EQ(pool().arena_count(), arenas);
   EXPECT_EQ(arena->used_bytes(), 0U);
}

TEST(TapeArenaTest, repeated_inner_scopes_reuse_the_same_arena) {
   const AutodiffContextReset reset;
   const ADTensor<float> x = test_builders::ad_square_inputs(true);
   const ADTensor<float> y = test_builders::ad_linear_inputs(true);
   const std::size_t active_before = pool().active_count();

   EngineScope<float> outer{};
   outer.enter();
   ArenaAllocator *outer_arena = arena_of(outer);
   ASSERT_NE(outer_arena, nullptr);
   ADTensor<float> outer_result = x * y;
   const std::size_t outer_used = outer_arena->used_bytes();
   const std::size_t outer_live = outer_arena->live_allocations();

   // Establish the high-water mark for this workload.
   ArenaAllocator *inner_arena = run_step(x, y);
   ASSERT_NE(inner_arena, nullptr);
   ASSERT_NE(inner_arena, outer_arena);
   const std::size_t capacity = inner_arena->capacity_bytes();
   const std::size_t blocks = inner_arena->block_count();
   const std::size_t arena_count = pool().arena_count();
   ASSERT_GT(capacity, 0U);

   constexpr int kIterations = 100;
   for (int i = 0; i < kIterations; ++i) {
      SCOPED_TRACE(i);
      EXPECT_EQ(run_step(x, y), inner_arena);
      EXPECT_EQ(pool().arena_count(), arena_count);
      EXPECT_EQ(pool().active_count(), active_before + 1);
      EXPECT_EQ(inner_arena->capacity_bytes(), capacity);
      EXPECT_EQ(inner_arena->block_count(), blocks);
      EXPECT_EQ(inner_arena->used_bytes(), 0U);
      EXPECT_EQ(inner_arena->live_allocations(), 0U);
      EXPECT_EQ(outer_arena->used_bytes(), outer_used);
      EXPECT_EQ(outer_arena->live_allocations(), outer_live);
   }

   outer_result.backward();
   const auto x_grad = x.grad();
   ASSERT_TRUE(x_grad.has_value());
   EXPECT_TENSOR_EQ(x_grad->base(), y.base());
   outer.exit();
   EXPECT_EQ(pool().active_count(), active_before);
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
   const std::size_t active_before = pool().active_count();
   EngineScope<float> scope{};
   EXPECT_NO_THROW(scope.exit());
   EXPECT_EQ(pool().active_count(), active_before);
}

TEST(TapeArenaTest, double_enter_throws) {
   const AutodiffContextReset reset;
   const std::size_t active_before = pool().active_count();
   EngineScope<float> scope{};
   scope.enter();
   const std::size_t arena_count = pool().arena_count();

   EXPECT_THROW(scope.enter(), std::exception);
   EXPECT_EQ(pool().active_count(), active_before + 1);
   EXPECT_EQ(pool().arena_count(), arena_count);
   scope.exit();
   EXPECT_EQ(pool().active_count(), active_before);
}

TEST(TapeArenaTest, out_of_order_exit_throws_without_releasing_either_arena) {
   const AutodiffContextReset reset;
   const std::size_t active_before = pool().active_count();
   EngineScope<float> outer{};
   EngineScope<float> inner{};
   outer.enter();
   inner.enter();

   EXPECT_THROW(outer.exit(), std::exception);
   EXPECT_TRUE(outer.active());
   EXPECT_TRUE(inner.active());
   EXPECT_EQ(&AutodiffContext<float>::get(), &inner.eng());
   EXPECT_EQ(pool().active_count(), active_before + 2);

   inner.exit();
   EXPECT_EQ(&AutodiffContext<float>::get(), &outer.eng());
   outer.exit();
   EXPECT_FALSE(AutodiffContext<float>::has());
   EXPECT_EQ(pool().active_count(), active_before);
}

TEST(TapeArenaTest, scope_destructor_returns_arena_to_pool) {
   const AutodiffContextReset reset;
   const ADTensor<float> x = test_builders::ad_square_inputs(true);
   const std::size_t active_before = pool().active_count();
   ArenaAllocator *arena = nullptr;

   {
      EngineScope<float> scope{};
      scope.enter();
      arena = arena_of(scope);
      ASSERT_NE(arena, nullptr);
      const ADTensor<float> y = x * x;
      EXPECT_GT(arena->live_allocations(), 0U);
      // Intentionally do not exit(), cleaned up by scope
   }

   EXPECT_FALSE(AutodiffContext<float>::has());
   EXPECT_EQ(pool().active_count(), active_before);
   EXPECT_EQ(arena->used_bytes(), 0U);
   EXPECT_EQ(arena->live_allocations(), 0U);
}
