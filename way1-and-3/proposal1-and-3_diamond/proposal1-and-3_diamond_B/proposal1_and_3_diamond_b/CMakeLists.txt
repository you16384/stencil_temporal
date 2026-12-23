cmake_minimum_required(VERSION 3.22...4.2)
project(proposal1_and_3_diamond_b)

add_executable(proposal1_and_3_diamond_b)
target_sources(proposal1_and_3_diamond_b PRIVATE proposal1_and_3_diamond_b.cpp)

# 実行ファイルは ../builds/ にまとめる
set_target_properties(proposal1_and_3_diamond_b PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../builds)

# カーネルのソースは絶対パスで渡す（programming_examples に登録しなくても見つかるように）
target_compile_definitions(proposal1_and_3_diamond_b PRIVATE
    KERNEL_DIR="${CMAKE_CURRENT_SOURCE_DIR}/kernels/")

if(NOT TARGET TT::Metalium)
    find_package(TT-Metalium REQUIRED)
endif()
target_link_libraries(proposal1_and_3_diamond_b PUBLIC TT::Metalium)
if(TARGET TT::CommonPCH)
    tt_reuse_precompile_headers(proposal1_and_3_diamond_b TT::CommonPCH)
endif()
