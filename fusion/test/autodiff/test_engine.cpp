#include <gtest/gtest.h>

#include "fixtures.h"

#include "Fusion/autodiff/Engine.h"

TEST(AutodiffEngineTest,
     default_constructed_engine_has_empty_grad_and_val_buffers) {
   const Engine<float> engine(AutodiffContext<float>::runtime().grad_store());
   EXPECT_TRUE(engine.val_buffer_is_empty());
   EXPECT_TRUE(engine.grad_buffer_is_empty());
}

TEST(AutodiffEngineTest,
     apply_single_binary_op_returns_single_forward_result_vid) {
   const ADTensor<float> t1 = make_test_tensor(true);
   const ADTensor<float> t2 = make_test_tensor(true);

   Engine<float> engine(AutodiffContext<float>::runtime().grad_store());

   AutodiffMeta<float> meta;
   meta.push_back(t1.base());
   meta.push_back(t2.base());
   const ValueID vid1 = engine.track_input(t1.base(), t1.tensor_id(), true, GradSlotHandle<float>{});
   const ValueID vid2 = engine.track_input(t2.base(), t2.tensor_id(), true, GradSlotHandle<float>{});

   ASSERT_EQ(vid1, ValueID{0});
   ASSERT_EQ(vid2, ValueID{1});

   std::vector<ValueID> vids{vid1, vid2};

   using Op = Operation<float, PopTestBinaryOp<float>>;
   const ValueID out_vid = engine.apply_single<Op>(meta, vids);
   EXPECT_EQ(out_vid, ValueID{2});
   const Tensor<float> forward_result = engine.materialise(out_vid);
   EXPECT_TENSOR_EQ(forward_result, make_test_tensor(false).base());
}

TEST(AutodiffEngineTest,
     apply_single_unary_op_returns_single_forward_result_vid) {
   const ADTensor<float> t1 = make_test_tensor(true);

   Engine<float> engine(AutodiffContext<float>::runtime().grad_store());

   AutodiffMeta<float> meta;
   meta.push_back(t1.base());

   const ValueID vid1 = engine.track_input(t1.base(), t1.tensor_id(), true, GradSlotHandle<float>{});

   ASSERT_EQ(vid1, ValueID{0});

   std::vector<ValueID> vids{vid1};

   using Op = Operation<float, PopTestUnaryOp<float>>;
   const ValueID out_vid = engine.apply_single<Op>(meta, vids);
   EXPECT_EQ(out_vid, ValueID{1});
   const Tensor<float> forward_result = engine.materialise(out_vid);
   EXPECT_TENSOR_EQ(forward_result, make_test_tensor(false).base());
}

TEST(AutodiffEngineTest, apply_multi_split_op_returns_all_output_vids) {
   const ADTensor<float> t1 = make_test_tensor(true);
   const ADTensor<float> t2 = make_test_tensor(true);

   Engine<float> engine(AutodiffContext<float>::runtime().grad_store());

   AutodiffMeta<float> meta;
   meta.push_back(t1.base());
   meta.push_back(t2.base());

   const ValueID vid1 = engine.track_input(t1.base(), t1.tensor_id(), true, GradSlotHandle<float>{});
   const ValueID vid2 = engine.track_input(t2.base(), t2.tensor_id(), true, GradSlotHandle<float>{});

   ASSERT_EQ(vid1, ValueID{0});
   ASSERT_EQ(vid2, ValueID{1});

   std::vector<ValueID> vids{vid1, vid2};
   constexpr std::uint32_t seed = 77;
   using Op = Operation<float, PopTestSplitOp<float, seed>>;
   std::vector<ValueID> out_vids = engine.apply_multi<Op>(meta, vids);
   EXPECT_EQ(out_vids.size(), 2);
   EXPECT_EQ(out_vids.at(0), ValueID{2});
   EXPECT_EQ(out_vids.at(1), ValueID{3});
   const Tensor<float> forward_result1 = engine.materialise(out_vids.at(0));
   const Tensor<float> forward_result2 = engine.materialise(out_vids.at(1));
   EXPECT_TENSOR_EQ(forward_result1, make_test_tensor(false, seed).base());
   EXPECT_TENSOR_EQ(forward_result2, make_test_tensor(false, seed + 1).base());
}

TEST(AutodiffEngineTest, apply_single_throws_when_forward_result_empty) {
   const ADTensor<float> t1 = make_test_tensor(true);
   const ADTensor<float> t2 = make_test_tensor(true);

   Engine<float> engine(AutodiffContext<float>::runtime().grad_store());

   AutodiffMeta<float> meta;
   meta.push_back(t1.base());
   meta.push_back(t2.base());

   const ValueID vid1 = engine.track_input(t1.base(), t1.tensor_id(), true, GradSlotHandle<float>{});
   const ValueID vid2 = engine.track_input(t2.base(), t2.tensor_id(), true, GradSlotHandle<float>{});

   std::vector<ValueID> vids{vid1, vid2};

   using Op = Operation<float, TestBinaryOp<float>>;
   EXPECT_THROW(engine.apply_single<Op>(meta, vids), std::runtime_error);
}

TEST(AutodiffEngineTest, apply_multi_throws_when_forward_result_empty) {
   const ADTensor<float> t = make_test_tensor(true);

   Engine<float> engine(AutodiffContext<float>::runtime().grad_store());

   AutodiffMeta<float> meta;
   meta.push_back(t.base());

   const ValueID vid1 = engine.track_input(t.base(), t.tensor_id(), true, GradSlotHandle<float>{});

   std::vector<ValueID> vids{vid1};

   using Op = Operation<float, TestSplitOp<float>>;
   EXPECT_THROW(engine.apply_multi<Op>(meta, vids), std::runtime_error);
}

TEST(AutodiffEngineTest, apply_single_throws_when_op_returns_multiple_outputs) {
   const ADTensor<float> t = make_test_tensor(true);

   Engine<float> engine(AutodiffContext<float>::runtime().grad_store());

   AutodiffMeta<float> meta;
   meta.push_back(t.base());

   const ValueID vid1 = engine.track_input(t.base(), t.tensor_id(), true, GradSlotHandle<float>{});

   std::vector<ValueID> vids{vid1};

   using Op = Operation<float, TestSplitOp<float>>;
   EXPECT_THROW(engine.apply_single<Op>(meta, vids), std::runtime_error);
}

TEST(AutodiffEngineTest, track_input_with_requires_grad_true_marks_leaf) {
   const AutodiffContextReset reset;
   Engine<float> engine(AutodiffContext<float>::runtime().grad_store());

   const ADTensor<float> t = make_test_tensor(true);
   const ValueID vid = engine.track_input(t.base(), t.tensor_id(), true, GradSlotHandle<float>{});

   engine.backward(vid);

   const GradSlotHandle<float> handle = engine.get_grad_slot_handle(vid);
   const GradStore<float> &store =
       AutodiffContext<float>::runtime().grad_store();
   EXPECT_TRUE(handle.belongs_to(store));
   EXPECT_TRUE(handle.has_grad());
}

TEST(AutodiffEngineTest,
     track_input_with_requires_grad_false_does_not_mark_leaf) {
   Engine<float> engine(AutodiffContext<float>::runtime().grad_store());

   const ADTensor<float> t = make_test_tensor(false);
   const ValueID vid = engine.track_input(t.base(), t.tensor_id(),  false, GradSlotHandle<float>{});

   EXPECT_THROW(engine.backward(vid), std::runtime_error);
}

TEST(AutodiffEngineTest,
     maybe_mark_leaf_on_intermediate_value_does_not_mark_leaf) {
   Engine<float> engine(AutodiffContext<float>::runtime().grad_store());

   const ADTensor<float> t1 = make_test_tensor(true);
   const ADTensor<float> t2 = make_test_tensor(true);

   const ValueID v1 = engine.track_input(t1.base(),t1.tensor_id(), false, GradSlotHandle<float>{});
   const ValueID v2 = engine.track_input(t2.base(),t2.tensor_id(), false, GradSlotHandle<float>{});

   AutodiffMeta<float> meta;
   meta.push_back(t1.base());
   meta.push_back(t2.base());

   std::vector<ValueID> vids{v1, v2};

   using Op = Operation<float, PopTestBinaryOp<float>>;
   const ValueID out = engine.apply_single<Op>(meta, vids);

   engine.maybe_mark_leaf(out, true, GradSlotHandle<float>{});

   EXPECT_THROW(engine.backward(out), std::runtime_error);
}

TEST(AutodiffEngineTest,
     maybe_mark_leaf_marks_unproduced_value_when_requires_grad_true) {
   const AutodiffContextReset reset;
   Engine<float> engine(AutodiffContext<float>::runtime().grad_store());

   const ADTensor<float> t = make_test_tensor(false);
   const ValueID vid = engine.track_input(t.base(),t.tensor_id(), false, GradSlotHandle<float>{});

   engine.maybe_mark_leaf(vid, true, GradSlotHandle<float>{});

   engine.backward(vid);
   const GradSlotHandle<float> handle = engine.get_grad_slot_handle(vid);
   const GradStore<float> &store =
       AutodiffContext<float>::runtime().grad_store();
   EXPECT_TRUE(handle.has_grad());
   EXPECT_TRUE(handle.belongs_to(store));
}

TEST(AutodiffEngineTest, maybe_mark_leaf_rejects_foreign_grad_handle) {
   GradStore<float> store;
   GradStore<float> other_store;

   Engine<float> engine(store);

   const ADTensor<float> t = make_test_tensor(true);

   const ValueID vid = engine.track_input(
       t.base(), t.tensor_id(), false, GradSlotHandle<float>{});

   const auto handle = GradSlotHandle<float>::allocate(other_store);

   EXPECT_THROW(
       engine.maybe_mark_leaf(vid, true, handle),
       std::runtime_error);
}

TEST(AutodiffEngineTest, track_input_create_new_vid_and_adds_tensor_to_buffer) {
   Engine<float> engine(AutodiffContext<float>::runtime().grad_store());
   const ADTensor<float> t = make_test_tensor(true);
   const ValueID vid = engine.track_input(t.base(), t.tensor_id(), true, GradSlotHandle<float>{});
   const Tensor<float> result = engine.materialise(vid);
   EXPECT_EQ(vid, ValueID{0});
   EXPECT_TENSOR_EQ(result, t.base());
}

TEST(AutodiffEngineTest, track_input_creates_and_stores_tensors_in_order) {
   Engine<float> engine(AutodiffContext<float>::runtime().grad_store());
   const ADTensor<float> t1 = make_test_tensor(true, 42);
   const ADTensor<float> t2 = make_test_tensor(true, 43);
   const ValueID vid1 = engine.track_input(t1.base(), t1.tensor_id(), true, GradSlotHandle<float>{});
   const ValueID vid2 = engine.track_input(t2.base(), t2.tensor_id(), true, GradSlotHandle<float>{});
   const Tensor<float> result1 = engine.materialise(vid1);
   const Tensor<float> result2 = engine.materialise(vid2);
   EXPECT_EQ(vid1, ValueID{0});
   EXPECT_EQ(vid2, ValueID{1});
   EXPECT_TENSOR_EQ(result1, t1.base());
   EXPECT_TENSOR_EQ(result2, t2.base());
}

TEST(AutodiffEngineTest, track_input_reuses_existing_grad_slot) {
   GradStore<float> store;
   Engine<float> engine(store);

   const ADTensor<float> t = make_test_tensor(true);
   const GradSlotHandle<float> handle = GradSlotHandle<float>::allocate(store);;
   const ValueID vid = engine.track_input(t.base(), t.tensor_id(), true, handle);

   // EXPECT_EQ(engine.get_grad_slot_handle(vid), handle);

   EXPECT_EQ(store.allocate(), GradSlotID{1});
}

TEST(AutodiffEngineTest, multiple_engines_share_existing_grad_slot) {
   GradStore<float> store;
   Engine<float> engine1(store);
   Engine<float> engine2(store);

   const ADTensor<float> t = make_test_tensor(true);

   const ValueID vid1 =
       engine1.track_input(t.base(), t.tensor_id(), true, GradSlotHandle<float>{});

   const GradSlotHandle<float> handle = engine1.get_grad_slot_handle(vid1);

   const ValueID vid2 = engine2.track_input(t.base(), t.tensor_id(), true, handle);

   EXPECT_EQ(engine1.get_grad_slot_handle(vid1), handle);
   EXPECT_EQ(engine2.get_grad_slot_handle(vid2), handle);

   EXPECT_EQ(store.allocate(), GradSlotID{1});
}
TEST(AutodiffEngineTest, materialise_returns_tensor_by_vid) {
   Engine<float> engine(AutodiffContext<float>::runtime().grad_store());
   const ADTensor<float> t1 = make_test_tensor(true, 42);
   const ADTensor<float> t2 = make_test_tensor(true, 43);
   const ValueID vid1 = engine.track_input(t1.base(), t1.tensor_id(), true, GradSlotHandle<float>{});
   const ValueID vid2 = engine.track_input(t2.base(), t2.tensor_id(), true, GradSlotHandle<float>{});
   const Tensor<float> result1 = engine.materialise(vid1);
   const Tensor<float> result2 = engine.materialise(vid2);
   EXPECT_TENSOR_EQ(result1, t1.base());
   EXPECT_TENSOR_EQ(result2, t2.base());
}

TEST(AutodiffEngineTest,
     backward_single_unary_op_returns_unary_backward_result) {
   const ADTensor<float> t1 = make_test_tensor(true);

   Engine<float> engine(AutodiffContext<float>::runtime().grad_store());

   AutodiffMeta<float> meta;
   meta.push_back(t1.base());

   const ValueID leaf_vid = engine.track_input(t1.base(), t1.tensor_id(), true, GradSlotHandle<float>{});

   ASSERT_EQ(leaf_vid, ValueID{0});

   std::vector<ValueID> vids{leaf_vid};
   constexpr std::uint32_t seed = 77;
   using Op = Operation<float, PopTestUnaryOp<float, seed>>;
   const ValueID out_vid = engine.apply_single<Op>(meta, vids);
   EXPECT_TRUE(engine.has_value(out_vid));
   engine.backward(out_vid);
   const GradSlotHandle<float> handle = engine.get_grad_slot_handle(leaf_vid);

   EXPECT_TRUE(handle.has_grad());
   const Tensor<float> grad = handle.get_grad();
   EXPECT_TENSOR_EQ(grad, make_test_tensor(false, seed).base());
}

TEST(AutodiffEngineTest,
     backward_single_binary_op_returns_binary_backward_result) {
   const ADTensor<float> t1 = make_test_tensor(true);
   const ADTensor<float> t2 = make_test_tensor(true);

   Engine<float> engine(AutodiffContext<float>::runtime().grad_store());

   AutodiffMeta<float> meta;
   meta.push_back(t1.base());
   meta.push_back(t2.base());

   const ValueID leaf_vid1 = engine.track_input(t1.base(), t1.tensor_id(), true, GradSlotHandle<float>{});
   const ValueID leaf_vid2 = engine.track_input(t2.base(), t2.tensor_id(), true, GradSlotHandle<float>{});

   ASSERT_EQ(leaf_vid1, ValueID{0});
   ASSERT_EQ(leaf_vid2, ValueID{1});

   std::vector<ValueID> vids{leaf_vid1, leaf_vid2};
   constexpr std::uint32_t seed = 77;
   using Op = Operation<float, PopTestBinaryOp<float, seed>>;
   const ValueID out_vid = engine.apply_single<Op>(meta, vids);
   EXPECT_TRUE(engine.has_value(out_vid));
   engine.backward(out_vid);
   const GradSlotHandle<float> handle1 = engine.get_grad_slot_handle(leaf_vid1);
   const GradSlotHandle<float> handle2 = engine.get_grad_slot_handle(leaf_vid2);
   GradStore<float> &store = AutodiffContext<float>::runtime().grad_store();

   EXPECT_TRUE(handle1.has_grad());
   EXPECT_TRUE(handle2.has_grad());

   const Tensor<float> grad1 = handle1.get_grad();
   const Tensor<float> grad2 = handle2.get_grad();

   EXPECT_TENSOR_EQ(grad1, make_test_tensor(false, seed).base());
   EXPECT_TENSOR_EQ(grad2, make_test_tensor(false, seed + 1).base());
}

TEST(AutodiffEngineTest,
     backward_multi_split_op_returns_split_backward_result) {
   const ADTensor<float> t1 = make_test_tensor(true);
   const ADTensor<float> t2 = make_test_tensor(true);

   Engine<float> engine(AutodiffContext<float>::runtime().grad_store());

   AutodiffMeta<float> meta;
   meta.push_back(t1.base());
   meta.push_back(t2.base());

   const ValueID leaf_vid1 = engine.track_input(t1.base(), t1.tensor_id(), true, GradSlotHandle<float>{});
   const ValueID leaf_vid2 = engine.track_input(t2.base(), t2.tensor_id(), true, GradSlotHandle<float>{});

   ASSERT_EQ(leaf_vid1, ValueID{0});
   ASSERT_EQ(leaf_vid2, ValueID{1});

   std::vector<ValueID> vids{leaf_vid1, leaf_vid2};
   constexpr std::uint32_t seed = 77;
   using Op = Operation<float, PopTestSplitOp<float, seed>>;
   std::vector<ValueID> out_vids = engine.apply_multi<Op>(meta, vids);
   ASSERT_EQ(out_vids.at(0), ValueID{2});
   ASSERT_EQ(out_vids.at(1), ValueID{3});
   engine.backward(out_vids.at(1));
   const GradSlotHandle<float> handle1 = engine.get_grad_slot_handle(leaf_vid1);
   const GradSlotHandle<float> handle2 = engine.get_grad_slot_handle(leaf_vid2);
   GradStore<float> &store = AutodiffContext<float>::runtime().grad_store();

   EXPECT_TRUE(handle1.has_grad());
   EXPECT_TRUE(handle1.has_grad());

   const Tensor<float> grad1 = handle1.get_grad();
   const Tensor<float> grad2 = handle2.get_grad();
   EXPECT_TENSOR_EQ(grad1, make_test_tensor(false, seed).base());
   EXPECT_TENSOR_EQ(grad2, make_test_tensor(false, seed + 1).base());
}

TEST(AutodiffEngineTest, get_grad_throws_when_no_grad_exists) {
   const ADTensor<float> t = make_test_tensor(true);

   Engine<float> engine(AutodiffContext<float>::runtime().grad_store());

   AutodiffMeta<float> meta;
   meta.push_back(t.base());

   const ValueID leaf_vid = engine.track_input(t.base(), t.tensor_id(), true, GradSlotHandle<float>{});

   ASSERT_EQ(leaf_vid, ValueID{0});

   std::vector<ValueID> vids{leaf_vid};

   using Op = Operation<float, PopTestUnaryOp<float>>;
   const ValueID out_vid = engine.apply_single<Op>(meta, vids);
   EXPECT_TRUE(engine.has_value(out_vid));
   EXPECT_THROW(engine.get_grad(leaf_vid), std::out_of_range);
}

TEST(AutodiffEngineTest, has_value_returns_true_when_val_in_buffer) {
   const ADTensor<float> t = make_test_tensor(true);

   Engine<float> engine(AutodiffContext<float>::runtime().grad_store());

   AutodiffMeta<float> meta;
   meta.push_back(t.base());

   const ValueID leaf_vid = engine.track_input(t.base(), t.tensor_id(), true, GradSlotHandle<float>{});
   EXPECT_TRUE(engine.has_value(leaf_vid));
}

TEST(AutodiffEngineTest, has_value_returns_false_when_val_not_in_buffer) {
   const Engine<float> engine(AutodiffContext<float>::runtime().grad_store());
   EXPECT_FALSE(engine.has_value(ValueID{0}));
}

TEST(AutodiffEngineTest,
     backward_accumulates_gradients_when_same_leaf_feeds_two_branches) {
   const ADTensor<float> x = make_test_tensor(true);
   Engine<float> engine(AutodiffContext<float>::runtime().grad_store());

   const ValueID x_vid = engine.track_input(x.base(), x.tensor_id(), true, GradSlotHandle<float>{});
   ASSERT_EQ(x_vid, ValueID{0});
   constexpr std::uint32_t seed1 = 77;
   constexpr std::uint32_t seed2 = 123;
   using BranchOp = Operation<float, PopTestUnaryOp<float, seed1>>;
   using MergeOp = Operation<float, PopTestBinaryOp<float, seed2>>;

   AutodiffMeta<float> meta_u1;
   meta_u1.push_back(x.base());
   std::vector<ValueID> in1{x_vid};
   const ValueID u1_vid = engine.apply_single<BranchOp>(meta_u1, in1);
   EXPECT_TRUE(engine.has_value(u1_vid));

   AutodiffMeta<float> meta_u2;
   meta_u2.push_back(x.base());
   std::vector<ValueID> in2{x_vid};
   const ValueID u2_vid = engine.apply_single<BranchOp>(meta_u2, in2);
   EXPECT_TRUE(engine.has_value(u2_vid));

   AutodiffMeta<float> meta_z;
   meta_z.emplace_back(engine.materialise(u1_vid));
   meta_z.emplace_back(engine.materialise(u2_vid));
   std::vector<ValueID> merge_inputs{u1_vid, u2_vid};
   const ValueID z_vid = engine.apply_single<MergeOp>(meta_z, merge_inputs);
   EXPECT_TRUE(engine.has_value(z_vid));

   engine.backward(z_vid);

   const Tensor<float> grad_x = engine.get_grad(x_vid);

   const Tensor<float> expected_branch = make_test_tensor(false, seed1).base();
   const Tensor<float> expected = expected_branch + expected_branch;

   EXPECT_TENSOR_EQ(grad_x, expected);
}

TEST(AutodiffEngineTest, has_value_returns_false_for_negative_vid) {
   const ADTensor<float> t = make_test_tensor(true);
   Engine<float> engine(AutodiffContext<float>::runtime().grad_store());
   engine.track_input(t.base(), t.tensor_id(), true,  GradSlotHandle<float>{});
   EXPECT_FALSE(engine.has_value(ValueID{-1}));
}

TEST(AutodiffEngineTest, materialise_called_with_negative_vid_throws) {
   const ADTensor<float> t = make_test_tensor(true);
   Engine<float> engine(AutodiffContext<float>::runtime().grad_store());
   engine.track_input(t.base(), t.tensor_id(), true,  GradSlotHandle<float>{});
   EXPECT_THROW(engine.materialise(ValueID{-1}), std::out_of_range);
}

TEST(AutodiffEngineTest, materialise_called_with_out_of_range_vid_throws) {
   const ADTensor<float> t = make_test_tensor(true);
   Engine<float> engine(AutodiffContext<float>::runtime().grad_store());
   engine.track_input(t.base(), t.tensor_id(), true, GradSlotHandle<float>{});
   EXPECT_THROW(engine.materialise(ValueID{5}), std::out_of_range);
}

TEST(AutodiffEngineTest,
     get_grad_on_intermediate_tensor_returns_intermediate_grad) {
   const ADTensor<float> x = make_test_tensor(true);

   Engine<float> engine(AutodiffContext<float>::runtime().grad_store());

   const ValueID x_vid = engine.track_input(x.base(), x.tensor_id(), true, GradSlotHandle<float>{});
   ASSERT_EQ(x_vid, ValueID{0});

   AutodiffMeta<float> meta_u1;
   meta_u1.push_back(x.base());
   std::vector<ValueID> x_inputs_1{x_vid};

   using UnaryOp = Operation<float, PopTestUnaryOp<float>>;
   const ValueID u1_vid = engine.apply_single<UnaryOp>(meta_u1, x_inputs_1);
   EXPECT_TRUE(engine.has_value(u1_vid));

   AutodiffMeta<float> meta_u2;
   meta_u2.push_back(x.base());
   std::vector<ValueID> x_inputs_2{x_vid};

   const ValueID u2_vid = engine.apply_single<UnaryOp>(meta_u2, x_inputs_2);
   EXPECT_TRUE(engine.has_value(u2_vid));

   AutodiffMeta<float> meta_z;
   meta_z.emplace_back(engine.materialise(u1_vid));
   meta_z.emplace_back(engine.materialise(u2_vid));
   std::vector<ValueID> merge_inputs{u1_vid, u2_vid};
   constexpr std::uint32_t seed = 77;
   using BinaryOp = Operation<float, PopTestBinaryOp<float, seed>>;
   const ValueID z_vid = engine.apply_single<BinaryOp>(meta_z, merge_inputs);
   EXPECT_TRUE(engine.has_value(z_vid));

   engine.backward(z_vid);

   const Tensor<float> grad = engine.get_grad(u1_vid);
   EXPECT_TENSOR_EQ(grad, make_test_tensor(false, seed).base());
}

TEST(AutodiffEngineTest,
     export_leaf_does_not_add_intermediate_grads_to_grad_store) {
   const ADTensor<float> x = make_test_tensor(true);

   Engine<float> engine(AutodiffContext<float>::runtime().grad_store());

   const ValueID x_vid = engine.track_input(x.base(), x.tensor_id(), true, GradSlotHandle<float>{});
   ASSERT_EQ(x_vid, ValueID{0});

   AutodiffMeta<float> meta_u1;
   meta_u1.push_back(x.base());
   std::vector<ValueID> x_inputs_1{x_vid};

   using UnaryOp = Operation<float, PopTestUnaryOp<float>>;
   const ValueID u1_vid = engine.apply_single<UnaryOp>(meta_u1, x_inputs_1);
   EXPECT_TRUE(engine.has_value(u1_vid));

   AutodiffMeta<float> meta_u2;
   meta_u2.push_back(x.base());
   std::vector<ValueID> x_inputs_2{x_vid};

   const ValueID u2_vid = engine.apply_single<UnaryOp>(meta_u2, x_inputs_2);
   EXPECT_TRUE(engine.has_value(u2_vid));

   AutodiffMeta<float> meta_z;
   meta_z.emplace_back(engine.materialise(u1_vid));
   meta_z.emplace_back(engine.materialise(u2_vid));
   std::vector<ValueID> merge_inputs{u1_vid, u2_vid};
   constexpr std::uint32_t seed = 77;
   using BinaryOp = Operation<float, PopTestBinaryOp<float, seed>>;
   const ValueID z_vid = engine.apply_single<BinaryOp>(meta_z, merge_inputs);
   EXPECT_TRUE(engine.has_value(z_vid));

   engine.backward(z_vid);

   EXPECT_THROW(engine.get_grad_slot_handle(u1_vid), std::runtime_error);
}