#ifndef FUSION_MEMORY_PROFILE_MEMORY_TAG_H
#define FUSION_MEMORY_PROFILE_MEMORY_TAG_H

// Memory attribution.
//
// A TagScope names the work happening on this thread, so allocations made
// inside it can be attributed to it. Scopes nest into a path:
//
//    const TagScope outer("backward");
//    const TagScope inner("MatMul");   // allocations tagged backward/MatMul
//
// Scopes only do work while the MemoryRecorder is recording. A scope that was
// opened before recording started is therefore not part of any path.

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace fusion::memory {

// Identifies a whole tag path, not just its last component.
using TagID = std::uint32_t;
inline constexpr TagID kNoTag = 0;

struct TagNode {
   TagID parent = kNoTag;
   std::string name;
};

// Every tag path seen by this process, indexed by TagID. Ids stay valid for the
// life of the process, so they can be stored in chunks and events. Index 0 is
// the unnamed root (kNoTag).
const std::vector<TagNode> &tag_nodes();

// Id for `name` nested under `parent`, created on first use.
TagID intern_tag(TagID parent, std::string_view name);

TagID current_tag() noexcept;

class TagScope {
 public:
   explicit TagScope(std::string_view name);
   ~TagScope();

   TagScope(const TagScope &) = delete;
   TagScope &operator=(const TagScope &) = delete;
   TagScope(TagScope &&) = delete;
   TagScope &operator=(TagScope &&) = delete;

 private:
   TagID prev_ = kNoTag;
   bool active_ = false;
};

} // namespace fusion::memory

#endif // FUSION_MEMORY_PROFILE_MEMORY_TAG_H
