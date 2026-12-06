add_executable(fusion_core_tests
        test_dtype.cpp
        test_layout.cpp
        test_dense_tensor.cpp
        ../compiler/planning/test_op_context.cpp
        test_dense_iter.cpp
        ../compiler/planning/test_plan_builders_elementwise.cpp
        ../compiler/planning/test_plan_builders_contraction.cpp
        ../compiler/planning/test_plan_builders_reduction.cpp
)

target_include_directories(fusion_core_tests PRIVATE
        ${FUSION_INCLUDE_ROOT}
)

target_link_libraries(fusion_core_tests PRIVATE fusion_compiler
        fusion_core
        GTest::gtest
        GTest::gtest_main
)

gtest_discover_tests(fusion_core_tests)