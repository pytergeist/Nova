#ifndef RECIPROCAL_HPP
#define RECIPROCAL_HPP

#include <string_view>
#include <vector>

#include "Fusion/autodiff/AutodiffMeta.hpp"
#include "Fusion/autodiff/AutodiffMode.hpp"
#include "Fusion/autodiff/registry/Operation.hpp"
#include "Fusion/common/Checks.hpp"

template <typename T> struct Reciprocal {
   using tag = ReciprocalTag;
   using In = AutodiffMeta<T>;
   using Out = AutodiffMeta<T>;
   using GradIn = AutodiffMeta<T>;
   using GradOut = AutodiffMeta<T>;

   Out forward(Context<T> &context, const In &input) { // NOLINT
      const autodiff::NoGradGuard _;
      FUSION_CHECK(input.size() == 1, "Reciprocal requires one input");
      const Tensor<T> &x = input.at(0);
      const Tensor<T> z = x.reciprocal();
      Out out;
      out.push_back(z);
      return out;
   };

   GradIn backward(Context<T> &context, GradOut &grad_out) { // NOLINT
      if (grad_out.empty()) {
         return {};
      }
      FUSION_CHECK(grad_out.size() == 1,
                   "Add::backward expects exactly 1 upstream grad tensor");
      const Tensor<T> &g0 = grad_out.at(0);
      FUSION_CHECK(!g0.empty(), "Reciprocal::backward: upstream grad is empty");
      const autodiff::NoGradGuard _;
      const Tensor<T> gx = g0.pow(2) * -1;
      GradIn g;
      g.push_back(gx);
      return g;
   }
};

#endif // RECIPROCAL_HPP
