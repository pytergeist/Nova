#ifndef ENGINE_H
#define ENGINE_H

#include <algorithm>
#include <iostream>
#include <memory>
#include <ranges>
#include <stdexcept>
#include <unordered_map>

#include "Fusion/common/Checks.h"
#include "Fusion/core/memory/alloc/AllocContext.h"
#include "Fusion/core/tensor/CoreFactory.h"

#include "ADTypes.h"
#include "AutodiffMeta.h"
#include "GradSlotHandle.h"
#include "GradStore.h"
#include "Graph.h"
#include "Sort.h"

// Tape memory: when a tape allocator is set (EngineScope sets it to the
// thread's autodiff arena), everything the tape owns is allocated from it:
// node forward results, saved context tensors and backward intermediates.
// Values that leave the tape (materialise() outputs and leaf grads exported
// to the GradStore) are allocated outside that scope, i.e. from the caller's
// current allocator. Without a tape allocator, the Engine allocates from the
// current allocator throughout.
template <typename T> class Engine {
 public:
   explicit Engine(GradStore<T> &grad_store) : grad_store_(grad_store) {};

   Engine(const Engine &) = delete;
   Engine &operator=(const Engine &) = delete;

   Engine(Engine &&) = delete;
   Engine &operator=(Engine &&) = delete;
   ~Engine() = default;

   bool val_buffer_is_empty() const noexcept { return val_buff_.empty(); }

   bool grad_buffer_is_empty() const noexcept { return grad_buff_.empty(); }

   bool has_tensor(const TensorID tid) const {
      return tensor_value_map_.contains(tid);
   }

   std::optional<ValueID> find_value_id(const TensorID tid) const {
      const auto it = tensor_value_map_.find(tid);

      if (it == tensor_value_map_.end()) {
         return std::nullopt;
      }

      return it->second;
   }

   void bind_output(const TensorID tid, const ValueID vid) {
      FUSION_CHECK(has_value(vid), "Invalid output ValueID");
      associate_tensor_value_ids(tid, vid);
   }

   void set_tape_allocator(IAllocator *alloc) noexcept { tape_alloc_ = alloc; }
   IAllocator *tape_allocator() const noexcept { return tape_alloc_; }

   // Drops the graph and every tape buffer. Tensors tracked by this engine
   // must be re-tracked (ensure_vid does this lazily) before reuse.
   void clear() noexcept {
      graph_.clear();
      val_buff_.clear();
      grad_buff_.clear();
      requires_grad_buff_.clear();
      tensor_value_map_.clear();
      leaf_grad_map_.clear();
   }

   template <class Op>
   std::vector<ValueID> apply_multi(AutodiffMeta<T> &payload,
                                    std::vector<ValueID> &vids) {
      const NodeID nid = create_node_and_bind_inputs<Op>(payload, vids);

      INode<T> &node = graph_.get_node(nid);
      const AutodiffMeta<T> out =
          on_tape([&] { return run_forward(node, payload); });

      FUSION_CHECK(!out.empty(),
                   "Engine::apply: forward produced empty outputs");

      const bool output_requires_grad = any_input_requires_grad(vids);

      ensure_node_outputs_allocated(nid, out.size(), output_requires_grad);
      write_forward_results(nid, out);

      return node.outputs();
   }

   template <typename Op>
   ValueID apply_single(AutodiffMeta<T> &payload, std::vector<ValueID> &vids) {
      const std::vector<ValueID> out = apply_multi<Op>(payload, vids);
      constexpr std::size_t allowed_outputs = 1;
      if (op_num_outputs_v<typename Op::tag> == allowed_outputs &&
          out.size() == allowed_outputs) {
         return out.front();
      }
      throw std::runtime_error(
          "Engine::apply_single: invalid number of operation outputs produced");
   }

   void backward(const ValueID seed_vid, const bool materialise = true,
                 const bool retain_graph = false) {
      FUSION_CHECK(has_value(seed_vid),
                   "backward() seed ValueID does not refer to a valid value");
      FUSION_CHECK(
          requires_grad_buff_.at(seed_vid),
          "backward() Invalid call on tensor marked as requires_grad = False");
      on_tape([&] { run_backward_pass(seed_vid); });

      // Outside the tape scope: exported grads outlive the tape.
      if (materialise) {
         export_leaf_grads();
      }

      if (retain_graph) {
         throw std::logic_error("retain_graph not implemented");
      }
   }

   // Copies leaf grads into the GradStore (allocated from the current
   // allocator), so they do not share storage with tape memory.
   void export_leaf_grads() {
      for (auto &[vid, binding] : leaf_grad_map_) {
         const Tensor<T> &grad = grad_buff_.at(vid);
         binding.handle.set_grad(clone(grad));
      }
   }

   void maybe_mark_leaf(ValueID vid, const bool requires_grad,
                        const GradSlotHandle<T> &existing_grad_handle) {
      if (graph_.get_produced_by(vid).nid.is_sentinel() && requires_grad) {
         const GradSlotHandle<T> handle =
             !existing_grad_handle.valid_slot()
                 ? GradSlotHandle<T>::allocate(grad_store_)
                 : existing_grad_handle;

         FUSION_CHECK(handle.belongs_to(grad_store_),
                      "Gradient handle belongs to a different store");

         const LeafGradBinding<T> binding{.vid = vid, .handle = handle};
         leaf_grad_map_.insert({vid, binding});
         requires_grad_buff_.at(vid) = requires_grad;
      }
   }

   GradSlotHandle<T> get_grad_slot_handle(const ValueID vid) const {
      auto it = leaf_grad_map_.find(vid);
      if (it != leaf_grad_map_.end()) {
         const LeafGradBinding<T> &binding = it->second;
         FUSION_CHECK(vid == binding.vid,
                      "ValueID out of sync with GradBindings");
         return binding.handle;
      }
      throw std::runtime_error("Gradient not found in persistent grad storage");
   }

   ValueID track_input(const Tensor<T> &raw, const TensorID tid,
                       const bool requires_grad,
                       GradSlotHandle<T> existing_grad_handle) {
      FUSION_CHECK(!has_tensor(tid), "Tensor already registered");
      const ValueID vid = graph_.new_input_value();
      ensure_value_capacity(vid);
      val_buff_.at(vid) = raw;
      requires_grad_buff_.at(vid) = requires_grad;
      maybe_mark_leaf(vid, requires_grad, existing_grad_handle);
      associate_tensor_value_ids(tid, vid);
      return vid;
   }

   // TODO: replace below
   // Tensor<T> materialise(ValueID vid) {
   //    return val_buff_.at(vid);
   // }
   Tensor<T> materialise(ValueID vid) {
      const Tensor<T> &src = val_buff_.at(vid);

      std::vector<T> data(src.begin(), src.end());

      return Tensor<T>::from_dense(DenseTensor<T>(src.shape(), std::move(data),
                                                  src.dtype(), src.device()));
   }

   Tensor<T> get_grad(ValueID vid) { return grad_buff_.at(vid); }

   bool has_value(const ValueID vid) const {
      return val_buff_.contains(vid) && graph_.contains_value(vid) &&
             val_buff_.at(vid).is_initialised();
   }

   void dump_graph(std::ostream &os) const {
      for (const NodeID nid : graph_.node_ids()) {
         const INode<T> &node = graph_.get_node(nid);
         os << "Node " << nid.idx << " [" << node.name() << "]\n";
      }

      const auto n = graph_.produced_by().size();

      for (std::size_t i = 0; i < n; ++i) {
         const ValueID vid{static_cast<std::int64_t>(i)};
         const NodeID nid = graph_.get_produced_by(vid).nid;

         if (!graph_.contains_node(nid)) {
            continue;
         }

         os << "Node idx: " << nid.idx
            << " Node Op: " << graph_.get_node(nid).name() << "\n";

         if (val_buff_.contains(vid) && val_buff_.at(vid).is_initialised()) {
            os << "Node Val: ";

            for (const auto &v : val_buff_.at(vid)) {
               os << v << " ";
            }
            os << "\n";
         }

         if (grad_buff_.contains(vid) && grad_buff_.at(vid).is_initialised()) {
            os << "Node Grad: ";

            for (const auto &g : grad_buff_.at(vid)) {
               os << g << " ";
            }
            os << "\n";
         }
      }
   }

 private:
   Graph<T> graph_{};
   IDTable<ValueID, Tensor<T>> val_buff_{};
   IDTable<ValueID, Tensor<T>> grad_buff_{};
   IDTable<ValueID, bool> requires_grad_buff_;
   GradStore<T> &grad_store_{};
   IAllocator *tape_alloc_{nullptr};
   std::unordered_map<TensorID, ValueID> tensor_value_map_;
   std::unordered_map<ValueID, LeafGradBinding<T>> leaf_grad_map_{};

   void ensure_value_capacity(const ValueID vid) {
      val_buff_.ensure_size_for(vid);
      requires_grad_buff_.ensure_size_for(vid);
   }

   void associate_tensor_value_ids(TensorID tid, ValueID vid) {
      const auto [it, inserted] = tensor_value_map_.emplace(tid, vid);

      FUSION_INTERNAL_ASSERT(
          inserted || it->second == vid,
          "TensorID already associated with a different ValueID");
   }

   // Runs fn with the tape allocator as the current allocator (if one is set).
   template <class F> auto on_tape(F &&fn) {
      if (tape_alloc_ == nullptr) {
         return std::forward<F>(fn)();
      }
      return fusion::alloc::with_allocator(*tape_alloc_, std::forward<F>(fn));
   }

   static Tensor<T> clone(const Tensor<T> &src) {
      Tensor<T> out = zeros_like(src);
      std::copy(src.begin(), src.end(), out.begin());
      return out;
   }

   void run_backward_pass(const ValueID seed_vid) {
      prepare_grad_buffers();

      std::vector<NodeID> order = topo_sort_for_backward();
      const AutodiffMeta<T> seed = init_seed_grad(seed_vid);

      static_cast<void>(seed);

      for (auto &nid : std::views::reverse(order)) {
         INode<T> &n = graph_.get_node(nid);
         FUSION_CHECK(n.has_outputs(), "node has no outputs in backward()");
         AutodiffMeta<T> grad_in;
         for (size_t i = 0; i < n.num_outputs(); ++i) {
            const ValueID out_vid = n.get_output(i);
            validate_forward_value_exists(n, out_vid);
            ensure_output_grad_slot(out_vid);
            grad_in.push_back(grad_buff_.at(out_vid));
         }

         const AutodiffMeta<T> grad_out = safe_apply_backward(n, grad_in);

         FUSION_CHECK(grad_out.size() == n.num_inputs(),
                      "backward arity mismatch");
         accum_input_grads(n, grad_out);
      }
   }

   bool value_requires_grad(ValueID vid) const noexcept {
      return requires_grad_buff_.contains(vid) && requires_grad_buff_.at(vid);
   }

   bool
   any_input_requires_grad(const std::vector<ValueID> &vids) const noexcept {
      return std::ranges::any_of(
          vids, [this](const ValueID vid) { return value_requires_grad(vid); });
   }

   const Tensor<T> &grad(ValueID vid) const { return grad_buff_.at(vid); }

   void set_grad_buff_size() { grad_buff_.resize(val_buff_.size()); }

   AutodiffMeta<T> run_forward(INode<T> &node, AutodiffMeta<T> &vec) {
      return node.apply_forward(vec);
   }

   template <class Op>
   NodeID create_node_and_bind_inputs(AutodiffMeta<T> &payload,
                                      std::vector<ValueID> &input_vids) {
      FUSION_CHECK(input_vids.size() == payload.size(),
                   "Engine::apply: input_vids size must match payload size");
      NodeID dst = graph_.template build_node<Op>();
      INode<T> &node = graph_.get_node(dst);

      for (size_t i = 0; i < payload.size(); ++i) {
         const ValueID vid = input_vids.at(i);
         graph_.set_node_input(node, vid);
         graph_.append_consumer_table(dst, vid, i);

         const NodeID src = graph_.get_produced_by(vid).nid;
         if (src.is_valid()) {
            graph_.add_edge(src, dst);
         }
      }
      return dst;
   }

   void ensure_node_outputs_allocated(NodeID nid, const std::size_t arity,
                                      const bool output_requires_grad) {
      INode<T> &node = graph_.get_node(nid);
      if (node.has_outputs()) {
         FUSION_CHECK(node.num_outputs() == arity, "node output size mismatch");
         for (size_t i = 0; i < arity; ++i) {
            const ValueID out_vid = node.get_output(i);
            ensure_value_capacity(out_vid);
            requires_grad_buff_.at(out_vid) = output_requires_grad;
         }
         return;
      }
      for (size_t i = 0; i < arity; ++i) {
         const ValueID vid = graph_.new_intermediate_value();
         graph_.set_produced_by(vid, nid, i);
         graph_.set_node_output(node, vid);
         ensure_value_capacity(vid);
         requires_grad_buff_.at(vid) = output_requires_grad;
      }
   }

   void write_forward_results(NodeID nid, const AutodiffMeta<T> &out) {
      const INode<T> &node = graph_.get_node(nid);
      ::fusion::bounds_check(0, node.num_outputs());
      FUSION_CHECK(node.num_outputs() == out.size(),
                   "node output size mismatch");

      for (size_t i = 0; i < out.size(); ++i) {
         const ValueID vid_i = node.get_output(i);
         ensure_value_capacity(vid_i);
         val_buff_.at(vid_i) = out.at(i);
      }
   }

   void prepare_grad_buffers() {
      set_grad_buff_size();
      for (auto &g : grad_buff_) {
         if (g.is_initialised()) {
            g.clear();
         }
      }
   }

   std::vector<NodeID> topo_sort_for_backward() {
      return Sort<T>::topological_sort(graph_);
   }

   AutodiffMeta<T> init_seed_grad(ValueID vid) {
      grad_buff_.at(vid) = ones_like(val_buff_.at(vid));
      AutodiffMeta<T> v;
      v.push_back(grad_buff_.at(vid));
      return v;
   }

   void validate_forward_value_exists(const INode<T> &n,
                                      ValueID out_vid) const {

      FUSION_CHECK(val_buff_.contains(out_vid),
                   std::string("val index OOB in backward: ") +
                       std::string(n.name()));

      FUSION_CHECK(val_buff_.at(out_vid).is_initialised(),
                   std::string("val missing for node output: ") +
                       std::string(n.name()));
   }

   void ensure_output_grad_slot(ValueID out_vid) {
      if (!grad_buff_.at(out_vid).is_initialised()) {
         grad_buff_.at(out_vid) = zeros_like(val_buff_.at(out_vid));
      }
   }

   AutodiffMeta<T> safe_apply_backward(INode<T> &n, AutodiffMeta<T> &gin) {
      try {
         return n.apply_backward(gin);
      } catch (const std::exception &e) {
         throw std::runtime_error(std::string("apply_backward threw in op ") +
                                  std::string(n.name()) + ": " +
                                  std::string(e.what()));
      }
   }

   void accum_input_grads(const INode<T> &n, const AutodiffMeta<T> &gout) {
      for (size_t j = 0; j < n.num_inputs(); ++j) {
         const ValueID in_vid = n.get_input(j);
         Tensor<T> &dst = grad_buff_.at(in_vid);
         const Tensor<T> &src = gout.at(j);

         if (!dst.is_initialised()) {
            dst = src;
         } else {
            dst = dst + src;
         }
      }
   }
};

#endif // ENGINE_H
