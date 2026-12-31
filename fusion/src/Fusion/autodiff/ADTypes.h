#ifndef AD_TYPES_H_
#define AD_TYPES_H_

#include <coroutine>
#include <cstddef>
#include <cstdint>
#include <vector>

class TensorID {
public:
   TensorID() = default;

   bool operator==(const TensorID &) const noexcept = default;

   bool is_valid() const noexcept { return idx_ >= 0; }

   std::int64_t idx() const noexcept { return idx_; }

private:
   explicit TensorID(const std::int64_t idx) noexcept : idx_(idx) {}

   std::int64_t idx_{-1};

   friend class TensorIDGenerator;
};

template <> struct std::hash<TensorID> {
   std::size_t operator()(const TensorID &id) const noexcept {
      return std::hash<std::int64_t>{}(id.idx());
   }
};

struct NodeID {
   std::int64_t idx{-1};
   bool operator==(const NodeID&) const noexcept = default;
   bool is_valid() const noexcept { return idx >= 0; }
   bool is_sentinel() const noexcept { return idx == -1; }
};

struct ValueID {
   std::int64_t idx{-1};

   bool operator==(const ValueID&) const noexcept = default;
   bool is_valid() const noexcept { return idx >= 0; }
   bool is_sentinel() const noexcept { return idx == -1; }
};

template <> struct std::hash<ValueID> {
   std::size_t operator()(const ValueID &s) const noexcept {
      return std::hash<std::int64_t>{}(s.idx);
   }
};

struct GradSlotID {
   std::int64_t idx{-1};

   operator std::int64_t() const noexcept { return idx; }

   bool operator==(const GradSlotID &other) const noexcept {
      return idx == other.idx;
   }
};

template <> struct std::hash<GradSlotID> {
   std::size_t operator()(const GradSlotID &s) const noexcept {
      return std::hash<std::int64_t>{}(s.idx);
   }
};

// NOLINTBEGIN(misc-non-private-member-variables-in-classes,
// bugprone-easily-swappable-parameters)
struct Edge {
   NodeID src;
   NodeID dst;
   Edge(NodeID src = NodeID{-1}, NodeID dst = NodeID{-1})
       : src(src), dst(dst) {};
};
// NOLINTEND(misc-non-private-member-variables-in-classes,
// bugprone-easily-swappable-parameters)

struct ProducerInfo {
   NodeID nid;
   std::size_t out_slot{};
};

struct ConsumerInfo {
   NodeID nid;
   std::size_t in_slot{};
};

template <typename ID, typename T>
class IDTable {
public:
   using reference = std::vector<T>::reference;
   using const_reference = std::vector<T>::const_reference;

   reference at(ID id) {
      return storage_.at(id.idx);
   }

   const_reference at(ID id) const {
      return storage_.at(id.idx);
   }

   void resize(std::size_t size) {
      storage_.resize(size);
   }

   bool contains(ID id) const noexcept {
      return id.idx >= 0 &&
             static_cast<std::size_t>(id.idx) < storage_.size();
   }

   std::size_t size() const noexcept {
      return storage_.size();
   }

   bool empty() const noexcept {
      return storage_.empty();
   }

   void clear() noexcept {
      storage_.clear();
   }

   void ensure_size_for(ID id) {
      if (id.idx < 0) {
         throw std::out_of_range("Invalid ID");
      }

      const auto idx = static_cast<std::size_t>(id.idx);

      if (idx >= storage_.max_size()) {
         throw std::length_error("ID exceeds table limits");
      }

      if (idx >= storage_.size()) {
         storage_.resize(idx + 1);
      }
   }

   template <typename... Args>
   reference emplace_back(Args&&... args) {
      return storage_.emplace_back(std::forward<Args>(args)...);
   }

   reference back() {return storage_.back();}
   const_reference back() const {return storage_.back();}

   auto begin() noexcept { return storage_.begin(); }
   auto end() noexcept { return storage_.end(); }

   auto begin() const noexcept { return storage_.begin(); }
   auto end() const noexcept { return storage_.end(); }

private:
   std::vector<T> storage_{};
};

#endif // AD_TYPES_H_
