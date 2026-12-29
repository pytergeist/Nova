#include <gtest/gtest.h>

#include "fixtures.h"

#include "Fusion/autodiff/Graph.h"

TEST_F(GraphTest, default_constructed_graph_is_empty) {
   EXPECT_TRUE(h.graph.empty_nodes());
   EXPECT_TRUE(h.graph.node_ids().empty());
   EXPECT_TRUE(h.graph.produced_by().empty());
   EXPECT_TRUE(h.graph.consumed_by().empty());
   EXPECT_TRUE(h.edges().empty());
}

TEST_F(GraphTest, make_node_id_returns_sequential_ids) {
   const NodeID id0 = h.make_node_id();
   const NodeID id1 = h.make_node_id();
   const NodeID id2 = h.make_node_id();

   EXPECT_EQ(id0, NodeID{0});
   EXPECT_EQ(id1, NodeID{1});
   EXPECT_EQ(id2, NodeID{2});
}

TEST_F(GraphTest, make_node_id_appends_to_node_ids_table) {
   const NodeID id0 = h.make_node_id();
   const NodeID id1 = h.make_node_id();

   const std::vector<NodeID> ids = h.graph.node_ids();
   ASSERT_EQ(ids.size(), 2);
   EXPECT_EQ(ids.at(0), id0);
   EXPECT_EQ(ids.at(1), id1);
}

TEST_F(GraphTest, new_input_value_creates_producer_entry_with_no_node) {
   const ValueID vid = h.new_input_value();

   const ProducerInfo producer = h.graph.get_produced_by(vid);
   EXPECT_EQ(producer.nid, kNoNode);
   EXPECT_EQ(producer.out_slot, 0);
}

TEST_F(GraphTest, new_input_value_resizes_produced_by_table) {
   const ValueID vid0 = h.new_input_value();
   const ValueID vid1 = h.new_input_value();

   const IDTable<ValueID, ProducerInfo> produced_by = h.graph.produced_by();
   ASSERT_GE(produced_by.size(), 2);

   EXPECT_LT(static_cast<size_t>(vid0.idx), produced_by.size());
   EXPECT_LT(static_cast<size_t>(vid1.idx), produced_by.size());
}

TEST_F(GraphTest,
       new_intermediate_value_resizes_produced_by_and_consumed_by_tables) {
   const ValueID vid = h.new_intermediate_value();

   EXPECT_LT(static_cast<size_t>(vid.idx), h.graph.produced_by().size());
   EXPECT_LT(static_cast<size_t>(vid.idx), h.graph.consumed_by().size());
}

TEST_F(GraphTest,
       new_values_are_sequential_across_input_and_intermediate_allocations) {
   const ValueID v0 = h.new_input_value();
   const ValueID v1 = h.new_intermediate_value();
   const ValueID v2 = h.new_input_value();

   EXPECT_EQ(v0, ValueID{0});
   EXPECT_EQ(v1, ValueID{1});
   EXPECT_EQ(v2, ValueID{2});
}

TEST_F(GraphTest, append_consumer_table_adds_single_consumer) {
   const ValueID vid = h.new_intermediate_value();
   const NodeID dst = NodeID{7};

   h.append_consumer_table(dst, vid, 2);

   const std::vector<ConsumerInfo> consumers = h.graph.get_consumed_by(vid);
   ASSERT_EQ(consumers.size(), 1);
   EXPECT_EQ(consumers.at(0).nid, dst);
   EXPECT_EQ(consumers.at(0).in_slot, 2);
}

TEST_F(GraphTest,
       append_consumer_table_appends_multiple_consumers_for_same_value) {
   const ValueID vid = h.new_intermediate_value();

   const NodeID first_consumer{3};
   const NodeID second_consumer{5};
   h.append_consumer_table(first_consumer, vid, 0);
   h.append_consumer_table(second_consumer, vid, 1);

   const std::vector<ConsumerInfo> consumers = h.graph.get_consumed_by(vid);
   ASSERT_EQ(consumers.size(), 2);

   EXPECT_EQ(consumers.at(0).nid, NodeID{3});
   EXPECT_EQ(consumers.at(0).in_slot, 0);

   EXPECT_EQ(consumers.at(1).nid, NodeID{5});
   EXPECT_EQ(consumers.at(1).in_slot, 1);
}

TEST_F(GraphTest, append_consumer_table_resizes_consumed_by_if_needed) {
   const ValueID vid = ValueID{4};

   h.append_consumer_table(NodeID{1}, vid, 0);

   ASSERT_GT(h.graph.consumed_by().size(), static_cast<size_t>(vid.idx));
   ASSERT_EQ(h.graph.get_consumed_by(vid).size(), 1);
}

TEST_F(GraphTest, set_produced_by_stores_producer_info) {
   const ValueID vid = ValueID{4};

   h.set_produced_by(vid, NodeID{2}, 1);

   const ProducerInfo producer = h.graph.get_produced_by(vid);
   EXPECT_EQ(producer.nid, NodeID{2});
   EXPECT_EQ(producer.out_slot, 1);
}

TEST_F(GraphTest, set_produced_by_resizes_produced_by_if_needed) {
   const ValueID vid = ValueID{6};

   const NodeID producer_nid{9};
   h.set_produced_by(vid, producer_nid, 0);

   ASSERT_GT(h.graph.produced_by().size(), static_cast<size_t>(vid.idx));

   const ProducerInfo producer = h.graph.get_produced_by(vid);
   EXPECT_EQ(producer.nid, NodeID{9});
   EXPECT_EQ(producer.out_slot, 0);
}

TEST_F(GraphTest, add_edge_ignores_no_node_source) {
   h.add_edge(kNoNode, NodeID{1});
   EXPECT_TRUE(h.edges().empty());
}

TEST_F(GraphTest, add_edge_ignores_no_node_destination) {
   h.add_edge(NodeID{1}, kNoNode);
   EXPECT_TRUE(h.edges().empty());
}

TEST_F(GraphTest, add_edge_stores_valid_edge) {
   h.add_edge(NodeID{1}, NodeID{2});
   ASSERT_EQ(h.edges().size(), 1);
   EXPECT_EQ(h.edges().at(0).src, NodeID{1});
   EXPECT_EQ(h.edges().at(0).dst, NodeID{2});
}

TEST_F(GraphTest, build_node_adds_node_to_storage) {
   const NodeID nid = h.build_node<Operation<float, TestUnaryOp<float>>>();

   ASSERT_EQ(h.graph.node_count(), 1);
   ASSERT_EQ(h.graph.node_ids().size(), 1);
   EXPECT_EQ(h.graph.node_ids().at(0), nid);
}

TEST_F(GraphTest, build_node_allocates_sequential_node_ids) {
   const NodeID n0 = h.build_node<Operation<float, TestUnaryOp<float>>>();
   const NodeID n1 = h.build_node<Operation<float, TestBinaryOp<float>>>();

   EXPECT_EQ(n0, NodeID{0});
   EXPECT_EQ(n1, NodeID{1});
}

TEST_F(GraphTest, set_node_input_adds_input_to_node) {
   const NodeID nid = h.build_node<Operation<float, TestUnaryOp<float>>>();
   INode<float> &node = h.graph.get_node(nid);

   const ValueID vid = h.new_input_value();
   h.set_node_input(node, vid);

   ASSERT_EQ(node.inputs().size(), 1);
   EXPECT_EQ(node.inputs().at(0), vid);
}

TEST_F(GraphTest, set_node_output_adds_output_to_node) {
   const NodeID nid = h.build_node<Operation<float, TestUnaryOp<float>>>();
   INode<float> &node = h.graph.get_node(nid);

   const ValueID vid = ValueID{42};
   h.set_node_output(node, vid);

   ASSERT_FALSE(node.outputs().empty());
   EXPECT_EQ(node.outputs().back(), vid);
}

TEST_F(GraphTest,
       produced_and_consumer_book_keeping_can_be_connected_manually) {
   const ValueID input = h.new_input_value();
   const NodeID node = h.build_node<Operation<float, TestUnaryOp<float>>>();

   h.append_consumer_table(node, input, 0);

   const std::vector<ConsumerInfo> consumers = h.graph.get_consumed_by(input);
   ASSERT_EQ(consumers.size(), 1);
   EXPECT_EQ(consumers.at(0).nid, node);
   EXPECT_EQ(consumers.at(0).in_slot, 0);

   const ProducerInfo producer = h.graph.get_produced_by(input);
   EXPECT_EQ(producer.nid, kNoNode);
   EXPECT_EQ(producer.out_slot, 0);
}

// TODO: Evaluate whether you need the below test,
// currently using compile time schema but this will not work for variadic
// functions - may need to an this back into graph for non-static aritys

// TEST_F(GraphTest, build_unary_node_registers_one_produced_output) {
//    NodeID nid = h.build_node<Operation<float, TestUnaryOp<float>>>();
//
//    INode<float> &node = h.graph.get_node(nid);
//
//    ASSERT_EQ(node.outputs().size(), 1);
//
//    ValueID out0 = node.outputs()[0];
//    ProducerInfo producer = h.graph.get_produced_by(out0);
//
//    EXPECT_EQ(producer.nid, nid);
//    EXPECT_EQ(producer.out_slot, 0);
// }
// TEST_F(GraphTest, build_split_node_registers_all_produced_outputs) {
//    NodeID nid = h.build_node<Operation<float, TestSplitOp<float>>>();
//
//    INode<float> &node = h.graph.get_node(nid);
//
//    ASSERT_EQ(node.outputs().size(), 2);
//
//    ValueID out0 = node.outputs()[0];
//    ValueID out1 = node.outputs()[1];
//
//    ProducerInfo p0 = h.graph.get_produced_by(out0);
//    ProducerInfo p1 = h.graph.get_produced_by(out1);
//
//    EXPECT_EQ(p0.nid, nid);
//    EXPECT_EQ(p0.out_slot, 0);
//
//    EXPECT_EQ(p1.nid, nid);
//    EXPECT_EQ(p1.out_slot, 1);
// }
//
// TEST_F(GraphTest, build_node_grows_produced_by_table) {
//    h.build_node<Operation<float, TestUnaryOp<float>>>();
//    const std::size_t size_after_first = h.graph.produced_by().size();
//
//    h.build_node<Operation<float, TestSplitOp<float>>>();
//    const std::size_t size_after_second = h.graph.produced_by().size();
//
//    EXPECT_GT(size_after_first, 0);
//    EXPECT_GT(size_after_second, size_after_first);
// }