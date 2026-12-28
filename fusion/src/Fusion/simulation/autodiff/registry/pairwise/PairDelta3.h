#ifndef FUSION_PHYSICS_AUTODIFF_REGISTRY_PAIRWISE_PAIR_DELTA3_HPP
#define FUSION_PHYSICS_AUTODIFF_REGISTRY_PAIRWISE_PAIR_DELTA3_HPP

#include <string_view>
#include <vector>

#include "Fusion/autodiff/AutodiffMeta.h"
#include "Fusion/autodiff/AutodiffMode.h"
#include "Fusion/autodiff/registry/Operation.h"
#include "Fusion/common/Checks.h"
#include "Fusion/core/tensor/Tensor.h"

#include "Fusion/simulation/autodiff/SimParamPlan.h"
#include "Fusion/simulation/cpu/pairwise/PairwiseParams.h"

#include "Fusion/simulation/ops/GatherIndex.h"

#include "Fusion/core/opschema/OpTags.h"

template <typename T, class ParticlesT> struct PairDelta3 {
   using tag = PairDelta3Tag;
   using In = AutodiffMeta<T>;
   using Out = AutodiffMeta<T>;
   using GradIn = AutodiffMeta<T>;
   using GradOut = AutodiffMeta<T>;

   using ParamPlan = GINoParamPlan<T, ParticlesT>;

   Out forward(Context<T> &context, In &input) {
      const autodiff::NoGradGuard _;
      const Tensor<T> &x = input.at(0);
      const ParamPlan &p = std::any_cast<const ParamPlan &>(input.op_param);
      GatherIndexMeta<T, ParticlesT> meta = p.meta;
      context.save("x", x);
      Tensor<T> e = pair_delta3_from_meta(x, *p.particles, meta, p.params);
      Out out;
      out.push_back(e);
      return out;
   };

   GradIn backward(Context<T> &context, GradOut &grad_out) {
      ////      if (grad_out.empty()) {
      ////         return {};
      ////      }
      ////      const Tensor<T> &x = context.template
      /// load<Tensor<T>>("x"); /      const Tensor<T> &g0 =
      /// grad_out.at(0); /      FUSION_CHECK(!g0.empty(), "MatMul::backward:
      /// upstream grad is empty"); /      FUSION_CHECK(x.rank() >= 2 &&
      /// y.rank()
      ///>= 2, "MatMul: rank must be >= 2"); /      Tensor<T> yT =
      /// transpose_last2<T>(y); /      Tensor<T> xT = transpose_last2<T>(x);
      ////      Tensor<T> gx = g0.matmul(yT);
      ////      Tensor<T> gy = xT.matmul(g0);
      GradIn g;
      ////      g.push_back(gx);
      ////      g.push_back(gy);
      return g;
   }
};

#endif // FUSION_PHYSICS_AUTODIFF_REGISTRY_PAIRWISE_PAIR_DELTA3_HPP
