add_executable(fusion_memory_profile_tests
        test_memory_recorder.cpp
        test_memory_tag.cpp
)

target_include_directories(fusion_memory_profile_tests PRIVATE
        ${FUSION_INCLUDE_ROOT}
)

target_link_libraries(fusion_memory_profile_tests PRIVATE
        fusion_core
        GTest::gtest
        GTest::gtest_main
)

gtest_discover_tests(fusion_memory_profile_tests)