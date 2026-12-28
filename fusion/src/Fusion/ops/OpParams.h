#ifndef OP_PARAMS_H
#define OP_PARAMS_H

#include <cstddef>

struct SwapAxesParam {
   int axis1;
   int axis2;
};

struct ReductionParam {
   std::size_t reduction_axis{};
   bool keepdim{};
};

#endif // OP_PARAMS_H
