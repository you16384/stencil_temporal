cmake_minimum_required(VERSION 3.22...4.2)
project(proposal2_diamond_a)

add_executable(proposal2_diamond_a)
target_sources(proposal2_diamond_a PRIVATE proposal2_diamond_a.cpp)

# 実行ファイルは ../builds/ にまとめる
set_target_properties(proposal2_diamond_a PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../builds)

# カーネルのソースは絶対パスで渡す（programming_examples に登録しなくても見つかるように）
target_compile_definitions(proposal2_diamond_a PRIVATE
    KERNEL_DIR="${CMAKE_CURRENT_SOURCE_DIR}/kernels/")

if(NOT TARGET TT::Metalium)
    find_package(TT-Metalium REQUIRED)
endif()
target_link_libraries(proposal2_diamond_a PUBLIC TT::Metalium)
if(TARGET TT::CommonPCH)
    tt_reuse_precompile_headers(proposal2_diamond_a TT::CommonPCH)
endif()
