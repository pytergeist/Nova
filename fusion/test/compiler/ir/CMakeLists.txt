add_executable(fusion_compiler_ir_tests
        test_ir_builders_contraction.cpp
        test_ir_builders_elementwise.cpp
        test_ir_builders_reduction.cpp
        test_ir_validation.cpp
        test_shape_rules.cpp
)

target_include_directories(fusion_compiler_ir_tests PRIVATE
        ${FUSION_INCLUDE_ROOT}
)

target_link_libraries(fusion_compiler_ir_tests PRIVATE fusion_compiler
        fusion_core
        GTest::gtest
        GTest::gtest_main
)

gtest_discover_tests(fusion_compiler_ir_tests)