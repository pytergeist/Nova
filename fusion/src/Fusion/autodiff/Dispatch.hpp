#ifndef DISPATCH_HPP
#define DISPATCH_HPP

#include <memory>

#include "Fusion/core/memory/profile/MemoryTag.h"

#include "AutodiffContext.hpp"
#include "AutodiffMeta.hpp"
#include "Engine.hpp"

// TODO: find a way around using const_cast to remove cv qualifier

namespace autodiff {

template <class Op> static constexpr bool require_ewise_binary_op() {
   return op_category_v<typename Op::tag> == OpCategory::EwiseBinary;
}

template <class Op> static constexpr bool require_ewise_unary_op() {
   return op_category_v<typename Op::tag> == OpCategory::EwiseUnary;
}

template <class Op> static constexpr bool require_reduction_op() {
   return op_category_v<typename Op::tag> == OpCategory::Reduction;
}

template <class Op> static constexpr bool require_contraction_op() {
   return op_category_v<typename Op::tag> == OpCategory::Contraction;
}

template <class Op> static constexpr bool require_movement_op() {
   return op_category_v<typename Op::tag> == OpCategory::Movement;
}

template <class Op> consteval void assert_op_valid_for_unary_dispatch() {
   static_assert(require_ewise_unary_op<Op>() || require_reduction_op<Op>() ||
                     require_movement_op<Op>(),
                 "Invalid operation in binary dispatch path");
}

template <class Op> consteval void assert_op_valid_for_binary_dispatch() {
   static_assert(require_ewise_binary_op<Op>() || require_contraction_op<Op>(),
                 "Invalid operation in binary dispatch path");
}

template <typename T>
AutodiffMeta<T> construct_meta(
    const ADTensor<T> &x,   // NOLINT(bugprone-easily-swappable-parameters)
    const ADTensor<T> &y) { // NOLINT(bugprone-easily-swappable-parameters)
   AutodiffMeta<T> meta;
   meta.push_back(x.base());
   meta.push_back(y.base());
   return meta;
}

template <typename T> AutodiffMeta<T> construct_meta(const ADTensor<T> &x) {
   AutodiffMeta<T> meta;
   meta.push_back(x.base());
   return meta;
}

template <typename T, typename Param>
AutodiffMeta<T> construct_meta(const ADTensor<T> &x, const Param &param) {
   AutodiffMeta<T> meta;
   meta.push_back(x.base());
   meta.op_param = param;
   return meta;
}

template <typename T, class Op, typename Param, class EagerFn>
ADTensor<T> unary(const ADTensor<T> &x, const Param &params, EagerFn &&eager) {
   assert_op_valid_for_unary_dispatch<Op>();

   const fusion::memory::TagScope tag(OpTraits<typename Op::tag>::name);

   EagerFn feager = std::forward<EagerFn>(eager);
   const bool needs_grad = grad_enabled() && x.requires_grad();
   if (!needs_grad || !should_trace(x)) {
      return feager(x, params);
   }
   Engine<T> &eng = AutodiffContext<T>::get();
   const ValueID vx = x.ensure_vid();
   AutodiffMeta<T> meta = construct_meta<T>(x, params);
   std::vector<ValueID> vids{vx};
   const ValueID out = eng.template apply_single<Op>(meta, vids);
   const Tensor<T> raw = eng.materialise(out);
   ADTensor<T> result(std::move(raw), x.requires_grad());
   result.set_vid(out, eng.id());
   return result;
}

template <typename T, class Op, typename Meta, typename Param, class EagerFn>
inline ADTensor<T> unary_meta(const ADTensor<T> &x, Meta &m,
                              const Param &params, EagerFn &&eager) {
   const fusion::memory::TagScope tag(OpTraits<typename Op::tag>::name);

   EagerFn feager = std::forward<EagerFn>(eager);
   const bool needs_grad = grad_enabled() && x.requires_grad();
   if (!needs_grad || !should_trace(x)) {
      return feager(x, m, params);
   }
   Engine<T> &eng = AutodiffContext<T>::get();
   ValueID vx = x.ensure_vid();
   AutodiffMeta<T> meta = construct_meta<T>(x, params);
   std::vector<ValueID> vids{vx};
   ValueID out = eng.template apply_single<Op>(meta, vids);
   Tensor<T> raw = eng.materialise(out);
   ADTensor<T> result(std::move(raw), x.requires_grad());
   result.set_vid(out, eng.id());
   return result;
}

template <typename T, class Op, class EagerFn>
ADTensor<T> unary(const ADTensor<T> &x, EagerFn &&eager) {
   assert_op_valid_for_unary_dispatch<Op>();

   const fusion::memory::TagScope tag(OpTraits<typename Op::tag>::name);

   EagerFn feager = std::forward<EagerFn>(eager);
   const bool needs_grad = grad_enabled() && x.requires_grad();
   if (!needs_grad || !should_trace(x)) {
      return feager(x);
   }
   Engine<T> &eng = AutodiffContext<T>::get();
   const ValueID vx = x.ensure_vid();
   AutodiffMeta<T> meta = construct_meta<T>(x);
   std::vector<ValueID> vids{vx};
   const ValueID out = eng.template apply_single<Op>(meta, vids);
   const Tensor<T> raw = eng.materialise(out);
   ADTensor<T> result(std::move(raw), needs_grad);
   result.set_vid(out, eng.id());
   return result;
}

template <typename T, class Op, class EagerFn>
ADTensor<T> binary(const ADTensor<T> &x, const ADTensor<T> &y,
                   EagerFn &&eager) {
   assert_op_valid_for_binary_dispatch<Op>();

   const fusion::memory::TagScope tag(OpTraits<typename Op::tag>::name);

   EagerFn feager = std::forward<EagerFn>(eager);
   const bool needs_grad =
       grad_enabled() && (x.requires_grad() || y.requires_grad());
   if (!needs_grad || !should_trace(x, y)) {
      return feager(x, y);
   }
   Engine<T> &eng = AutodiffContext<T>::get();
   const ValueID vx = x.ensure_vid();
   const ValueID vy = y.ensure_vid();
   AutodiffMeta<T> meta = construct_meta<T>(x, y);
   std::vector<ValueID> vids{vx, vy};
   const ValueID out = eng.template apply_single<Op>(meta, vids);
   const Tensor<T> raw = eng.materialise(out);
   ADTensor<T> result(std::move(raw), needs_grad);
   result.set_vid(out, eng.id());
   return result;
}

} // namespace autodiff

#endif // DISPATCH_HPP
