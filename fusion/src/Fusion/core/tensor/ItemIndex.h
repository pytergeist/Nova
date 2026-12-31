#ifndef FUSION_CORE_TENSOR_ITEM_INDEX_H
#define FUSION_CORE_TENSOR_ITEM_INDEX_H

#include <cstddef>
#include <cstdint>

// (component, item) coordinate for SoATensor / AoSoATensor element access.
struct ItemIndex {
   std::size_t component;
   std::uint64_t item;
};

#endif // FUSION_CORE_TENSOR_ITEM_INDEX_H
