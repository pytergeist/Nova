#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "Fusion/autodiff/ADTypes.h"

// Compile-time type safety checks.

template <typename Table, typename ID>
concept SupportsAccess = requires(Table &table, ID id) {
   table.at(id);
};

static_assert(SupportsAccess<IDTable<NodeID, int>, NodeID>);
static_assert(SupportsAccess<IDTable<ValueID, int>, ValueID>);

static_assert(!SupportsAccess<IDTable<NodeID, int>, ValueID>);
static_assert(!SupportsAccess<IDTable<ValueID, int>, NodeID>);

static_assert(!SupportsAccess<IDTable<NodeID, int>, int>);
static_assert(!SupportsAccess<IDTable<ValueID, int>, int>);

static_assert(!std::is_convertible_v<NodeID, std::int64_t>);
static_assert(!std::is_convertible_v<ValueID, std::int64_t>);

static_assert(std::is_same_v<
    decltype(std::declval<const IDTable<ValueID, int>&>()
                 .at(ValueID{0})),
    const int&>);


TEST(IDTableTest, default_constructed_table_is_empty) {
   const IDTable<ValueID, int> table;

   EXPECT_TRUE(table.empty());
   EXPECT_EQ(table.size(), 0);
   EXPECT_FALSE(table.contains(ValueID{0}));
}


TEST(IDTableTest, ensure_size_for_grows_table) {
   IDTable<ValueID, int> table;

   table.ensure_size_for(ValueID{4});

   EXPECT_EQ(table.size(), 5);
   EXPECT_FALSE(table.empty());
   EXPECT_TRUE(table.contains(ValueID{4}));
}


TEST(IDTableTest, ensure_size_for_preserves_existing_values) {
   IDTable<ValueID, int> table;

   table.ensure_size_for(ValueID{0});
   table.at(ValueID{0}) = 42;

   table.ensure_size_for(ValueID{10});

   EXPECT_EQ(table.size(), 11);
   EXPECT_EQ(table.at(ValueID{0}), 42);
}


TEST(IDTableTest, ensure_size_for_does_not_shrink_table) {
   IDTable<ValueID, int> table;

   table.ensure_size_for(ValueID{10});
   table.ensure_size_for(ValueID{2});

   EXPECT_EQ(table.size(), 11);
}


TEST(IDTableTest, ensure_size_for_rejects_negative_id) {
   IDTable<ValueID, int> table;

   EXPECT_THROW(
       table.ensure_size_for(ValueID{-1}),
       std::out_of_range);

   EXPECT_TRUE(table.empty());
}


TEST(IDTableTest, ensure_size_for_rejects_excessive_id) {
   IDTable<ValueID, int> table;

   const ValueID vid{
       std::numeric_limits<std::int64_t>::max()};

   EXPECT_THROW(
       table.ensure_size_for(vid),
       std::length_error);

   EXPECT_TRUE(table.empty());
}


TEST(IDTableTest, at_returns_mutable_reference) {
   IDTable<ValueID, int> table;

   table.ensure_size_for(ValueID{0});

   int &value = table.at(ValueID{0});
   value = 42;

   EXPECT_EQ(table.at(ValueID{0}), 42);
}


TEST(IDTableTest, at_supports_const_access) {
   IDTable<ValueID, int> table;

   table.ensure_size_for(ValueID{0});
   table.at(ValueID{0}) = 42;

   const auto &const_table = table;

   EXPECT_EQ(const_table.at(ValueID{0}), 42);
}


TEST(IDTableTest, at_throws_for_out_of_bounds_id) {
   IDTable<ValueID, int> table;

   table.ensure_size_for(ValueID{2});

   EXPECT_THROW(table.at(ValueID{3}), std::out_of_range);
   EXPECT_THROW(table.at(ValueID{-1}), std::out_of_range);
}


TEST(IDTableTest, contains_validates_id_bounds) {
   IDTable<NodeID, int> table;

   table.resize(3);

   EXPECT_TRUE(table.contains(NodeID{0}));
   EXPECT_TRUE(table.contains(NodeID{2}));

   EXPECT_FALSE(table.contains(NodeID{-1}));
   EXPECT_FALSE(table.contains(NodeID{-2}));
   EXPECT_FALSE(table.contains(NodeID{3}));
}


TEST(IDTableTest, supports_boolean_storage) {
   IDTable<ValueID, bool> table;

   table.ensure_size_for(ValueID{2});

   const auto &const_table = table;

   EXPECT_FALSE(const_table.at(ValueID{0}));

   table.at(ValueID{0}) = true;

   EXPECT_TRUE(const_table.at(ValueID{0}));
   EXPECT_FALSE(const_table.at(ValueID{1}));

   table.at(ValueID{0}) = false;

   EXPECT_FALSE(const_table.at(ValueID{0}));
}


TEST(IDTableTest, resize_updates_table_size) {
   IDTable<ValueID, int> table;

   table.resize(5);
   table.at(ValueID{0}) = 42;

   table.resize(2);

   EXPECT_EQ(table.size(), 2);
   EXPECT_EQ(table.at(ValueID{0}), 42);
   EXPECT_FALSE(table.contains(ValueID{2}));
}


TEST(IDTableTest, emplace_back_appends_value) {
   IDTable<NodeID, int> table;

   table.emplace_back(10);
   table.emplace_back(20);

   EXPECT_EQ(table.size(), 2);

   EXPECT_EQ(table.at(NodeID{0}), 10);
   EXPECT_EQ(table.at(NodeID{1}), 20);
   EXPECT_EQ(table.back(), 20);
}


TEST(IDTableTest, supports_range_based_iteration) {
   IDTable<ValueID, int> table;

   table.resize(3);

   for (auto &value : table) {
      value = 5;
   }

   const auto &const_table = table;

   for (const auto &value : const_table) {
      EXPECT_EQ(value, 5);
   }
}


TEST(IDTableTest, clear_removes_all_entries) {
   IDTable<ValueID, int> table;

   table.ensure_size_for(ValueID{4});
   table.clear();

   EXPECT_TRUE(table.empty());
   EXPECT_EQ(table.size(), 0);
   EXPECT_FALSE(table.contains(ValueID{0}));
}


TEST(IDTableTest, table_can_be_reused_after_clear) {
   IDTable<ValueID, int> table;

   table.ensure_size_for(ValueID{0});
   table.at(ValueID{0}) = 42;

   table.clear();
   table.ensure_size_for(ValueID{0});

   EXPECT_EQ(table.size(), 1);
   EXPECT_EQ(table.at(ValueID{0}), 0);
}

TEST(IDTypesTest, default_constructed_node_id_is_sentinel) {
   const NodeID nid{};

   EXPECT_TRUE(nid.is_sentinel());
   EXPECT_FALSE(nid.is_valid());
}


TEST(IDTypesTest, default_constructed_value_id_is_sentinel) {
   const ValueID vid{};

   EXPECT_TRUE(vid.is_sentinel());
   EXPECT_FALSE(vid.is_valid());
}