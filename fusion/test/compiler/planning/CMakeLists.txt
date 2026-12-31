add_executable(fusion_compiler_planning_tests
        test_op_context.cpp
        test_plan_builders_elementwise.cpp
        test_plan_builders_contraction.cpp
        test_plan_builders_reduction.cpp
)

target_include_directories(fusion_compiler_planning_tests PRIVATE
        ${FUSION_INCLUDE_ROOT}
)

target_link_libraries(fusion_compiler_planning_tests PRIVATE fusion_compiler
        fusion_core
        GTest::gtest
        GTest::gtest_main
)

gtest_discover_tests(fusion_compiler_planning_tests)