#ifndef SUM_HPP
#define SUM_HPP

#include <string_view>
#include <vector>

#include "Fusion/autodiff/AutodiffMeta.hpp"
#include "Fusion/autodiff/AutodiffMode.hpp"
#include "Fusion/autodiff/GradShape.hpp"
#include "Fusion/autodiff/registry/Operation.hpp"
#include "Fusion/core/tensor/Tensor.hpp"

template <typename T> struct Sum {
   using tag = SumTag;
   using In = AutodiffMeta<T>;
   using Out = AutodiffMeta<T>;
   using GradIn = AutodiffMeta<T>;
   using GradOut = AutodiffMeta<T>;

   Out forward(Context<T> &context, const In &input) {
      FUSION_CHECK(!input.empty(), "Sum requires one inputs");
      const autodiff::NoGradGuard _;
      const Tensor<T> &x = input.at(0);
      const ReductionParam &p =
          std::any_cast<const ReductionParam &>(input.op_param);
      context.save("x", x);
      param_ = p;
      const Tensor<T> y = x.sum(p.reduction_axis, p.keepdim);
      Out out;
      out.push_back(y);
      return out;
   };

   GradIn backward(Context<T> &context, GradOut &grad_out) {
      if (grad_out.empty()) {
         return {};
      }
      FUSION_CHECK(grad_out.size() == 1,
                   "Sum::backward expects exactly 1 upstream grad tensor");
      const autodiff::NoGradGuard _;
      const Tensor<T> &g0 = grad_out.at(0);
      FUSION_CHECK(!g0.empty(), "Sum::backward: upstream grad is empty");
      const Tensor<T> &x = context.template load<Tensor<T>>("x");
      const Tensor<T> gx = autodiff::expand_reduced(g0, x, param_);
      GradIn g;
      g.push_back(gx);
      return g;
   }

 private:
   ReductionParam param_{};
};

#endif // SUM_HPP
