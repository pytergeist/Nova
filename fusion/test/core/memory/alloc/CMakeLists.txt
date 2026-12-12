add_executable(fusion_alloc_tests
        test_alloc_context.cpp
        test_region_manager.cpp
        test_pool_allocator_api.cpp
        test_pool_allocator_alignment.cpp
        test_pool_allocator_buckets.cpp
        test_pool_allocator_lifetime.cpp
        test_pool_allocator_split_merge.cpp
        test_pool_allocator_fuzz.cpp
        test_pool_allocator_fragmentation.cpp
)

target_include_directories(fusion_alloc_tests PRIVATE
        ${FUSION_INCLUDE_ROOT}
)

target_link_libraries(fusion_alloc_tests PRIVATE
        fusion_core
        GTest::gtest
        GTest::gtest_main
)

gtest_discover_tests(fusion_alloc_tests)