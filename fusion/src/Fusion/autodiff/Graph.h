#ifndef GRAPH_H
#define GRAPH_H

#include <memory>

#include "ADTypes.h"
#include "AutodiffMeta.h"
#include "NodeInterface.h"

static constexpr NodeID kNoNode = NodeID{-1};

template <typename T> class Engine;
template <typename T> class GraphHarness;

template <typename T> class Graph {
 public:
   Graph() = default;

   Graph(const Graph &) = delete;
   Graph &operator=(const Graph &) = delete;

   Graph(Graph &&) = delete;
   Graph &operator=(Graph &&) = delete;

   ~Graph() = default;

   // IDTable<NodeID, INode<T>> &nodes() { return nodes_; }
   // const IDTable<NodeID, INode<T>> &nodes() const { return nodes_; }

   std::vector<NodeID> &node_ids() { return node_ids_; }
   const std::vector<NodeID> &node_ids() const { return node_ids_; }

   std::size_t node_count() const noexcept { return nodes_.size(); }

   IDTable<ValueID, ProducerInfo> &produced_by() { return produced_by_; }
   const IDTable<ValueID, ProducerInfo> &produced_by() const {
      return produced_by_;
   }

   IDTable<ValueID, std::vector<ConsumerInfo>> &consumed_by() {
      return consumed_by_;
   }
   const IDTable<ValueID, std::vector<ConsumerInfo>> &consumed_by() const {
      return consumed_by_;
   }

   INode<T> &get_node(NodeID id) { return nodes_.at(id); }
   const INode<T> &get_node(NodeID id) const { return nodes_.at(id); }

   ProducerInfo get_produced_by(ValueID vid) const {
      return produced_by_.at(vid);
   }

   std::vector<ConsumerInfo> get_consumed_by(ValueID vid) const {
      return consumed_by_.at(vid);
   }
   std::vector<ConsumerInfo> &get_consumed_by(ValueID vid) {
      return consumed_by_.at(vid);
   }

   bool contains_value(const ValueID vid) const noexcept {
      return static_cast<size_t>(vid.idx) < produced_by_.size();
   }

   bool contains_node(NodeID nid) const noexcept {
      return nodes_.contains(nid);
   }

   bool empty_nodes() const noexcept {
      return nodes_.empty();
   }

   // Drops every node (and the tensors saved in their contexts) and resets
   // id counters, leaving an empty graph.
   void clear() noexcept {
      consumed_by_.clear();
      nodes_.clear();
      node_ids_.clear();
      edges_.clear();
      produced_by_.clear();
      node_counter_ = 0;
      value_counter_ = 0;
   }

 private:
   friend class Engine<T>;
   friend class GraphHarness<T>;

   IDTable<ValueID, std::vector<ConsumerInfo>> consumed_by_;
   IDTable<NodeID, INode<T>> nodes_;
   IDTable<ValueID, ProducerInfo> produced_by_;
   std::vector<NodeID> node_ids_;
   std::vector<Edge> edges_;
   std::int32_t node_counter_ = 0;
   std::int32_t value_counter_ = 0;

   NodeID make_node_id() {
      NodeID nid = NodeID{node_counter_};
      node_ids_.push_back(nid);
      node_counter_++;
      return nid;
   }

   void set_node_input(INode<T> &node, ValueID vid) { node.add_input(vid); }

   void set_node_output(INode<T> &node, ValueID vid) { node.add_output(vid); }

   ValueID new_input_value() {
      const ValueID vid{value_counter_++};

      produced_by_.ensure_size_for(vid);
      produced_by_.at(vid) = ProducerInfo{.nid = kNoNode, .out_slot = 0};

      return vid;
   }

   ValueID new_intermediate_value() {
      const ValueID vid{value_counter_++};

      produced_by_.ensure_size_for(vid);
      consumed_by_.ensure_size_for(vid);

      return vid;
   }

   void add_edge(const NodeID src_nid, const NodeID dst_nid) {
      if (src_nid == kNoNode || dst_nid == kNoNode) {
         return;
      }
      edges_.emplace_back(src_nid, dst_nid);
   }

   template <typename ConcreteOp> NodeID build_node() {
      auto op = ConcreteOp{};
      INode<T> node(op);
      nodes_.emplace_back(std::move(node));
      auto &stored = nodes_.back();
      NodeID nid = make_node_id();
      return nid;
   }

   void append_consumer_table(NodeID dst_nid, ValueID vid, size_t slot) {
      consumed_by_.ensure_size_for(vid);

      consumed_by_.at(vid).push_back(
          ConsumerInfo{.nid = dst_nid, .in_slot = slot});
   }

   void set_produced_by(ValueID vid, NodeID nid, size_t out_slot) {
      produced_by_.ensure_size_for(vid);

      produced_by_.at(vid) = ProducerInfo{.nid = nid, .out_slot = out_slot};
   }
};

#endif // GRAPH_H
