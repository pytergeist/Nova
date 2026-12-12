#include "MemoryTag.h"

#include <map>
#include <utility>

#include "MemoryRecorder.h"

namespace fusion::memory {

namespace {
struct TagRegistry {
   std::vector<TagNode> nodes{TagNode{}};
   std::map<std::pair<TagID, std::string>, TagID> ids;
};

TagRegistry &registry() {
   static TagRegistry instance;
   return instance;
}

TagID &current_slot() noexcept {
   thread_local TagID slot = kNoTag;
   return slot;
}
} // namespace

const std::vector<TagNode> &tag_nodes() { return registry().nodes; }

TagID intern_tag(TagID parent, std::string_view name) {
   TagRegistry &reg = registry();
   const auto [it, inserted] = reg.ids.try_emplace(
       {parent, std::string(name)}, static_cast<TagID>(reg.nodes.size()));
   if (inserted) {
      reg.nodes.push_back({.parent = parent, .name = std::string(name)});
   }
   return it->second;
}

TagID current_tag() noexcept { return current_slot(); }

TagScope::TagScope(std::string_view name) {
   if (!is_recording()) {
      return;
   }
   const TagID tag = intern_tag(current_slot(), name);
   prev_ = std::exchange(current_slot(), tag);
   active_ = true;
   recorder().record_tag(EventKind::kTagBegin, tag);
}

TagScope::~TagScope() {
   if (!active_) {
      return;
   }
   recorder().record_tag(EventKind::kTagEnd, current_slot());
   current_slot() = prev_;
}

} // namespace fusion::memory
