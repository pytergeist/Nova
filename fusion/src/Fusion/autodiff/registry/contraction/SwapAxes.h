#ifndef SWAPAXES_POLICY_HPP
#define SWAPAXES_POLICY_HPP

#include <string_view>

#include "Fusion/autodiff/AutodiffMeta.h"
#include "Fusion/autodiff/AutodiffMode.h"
#include "Fusion/autodiff/registry/Operation.h"
#include "Fusion/common/Checks.h"
#include "Fusion/common/Log.h"
#include "Fusion/core/tensor/Tensor.h"
#include "Fusion/ops/OpParams.h"

template <typename T> struct SwapAxes {
   using tag = SwapAxesTag;
   using In = AutodiffMeta<T>;
   using Out = AutodiffMeta<T>;
   using GradIn = AutodiffMeta<T>;
   using GradOut = AutodiffMeta<T>;

   Out forward(Context<T> &context, In &input) {
      FUSION_CHECK(input.size() == 1, "SwapAxes requires exactly one input");
      const autodiff::NoGradGuard _;
      const Tensor<T> &x = input.at(0);
      const SwapAxesParam &p =
          std::any_cast<const SwapAxesParam &>(input.op_param);
      FUSION_CHECK(p.axis1 != p.axis2, "SwapAxes: axes must be different");
      context.save("axis1", p.axis1);
      context.save("axis2", p.axis2);
      const Tensor<T> y = x.swapaxes(p.axis1, p.axis2);
      Out out;
      out.push_back(y);
      return out;
   }

   GradIn backward(Context<T> &context, GradOut &grad_out) {
      if (grad_out.empty()) {
         return {};
      }
      FUSION_CHECK(grad_out.size() == 1,
                   "SwapAxes::backward expects 1 upstream grad");
      const int a1 = context.template load<int>("axis1");
      const int a2 = context.template load<int>("axis2");
      const autodiff::NoGradGuard _;
      const Tensor<T> &g0 = grad_out.at(0);
      FUSION_CHECK(!g0.empty(), "SwapAxes::backward: upstream grad is empty");
      const Tensor<T> gx = g0.swapaxes(a1, a2);
      GradIn g;
      g.push_back(gx);
      return g;
   }
};

#endif // SWAPAXES_POLICY_HPP
