#ifndef FUSION_CORE_TENSOR_ITEM_INDEX_HPP
#define FUSION_CORE_TENSOR_ITEM_INDEX_HPP

#include <cstddef>
#include <cstdint>

// (component, item) coordinate for SoATensor / AoSoATensor element access.
struct ItemIndex {
   std::size_t component;
   std::uint64_t item;
};

#endif // FUSION_CORE_TENSOR_ITEM_INDEX_HPP
