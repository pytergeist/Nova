add_executable(fusion_compiler_lowering_tests
        test_lowering.cpp
        test_lowering_validation.cpp
)

target_include_directories(fusion_compiler_lowering_tests PRIVATE
        ${FUSION_INCLUDE_ROOT}
)

target_link_libraries(fusion_compiler_lowering_tests PRIVATE fusion_compiler
        fusion_core
        GTest::gtest
        GTest::gtest_main
)

gtest_discover_tests(fusion_compiler_lowering_tests)