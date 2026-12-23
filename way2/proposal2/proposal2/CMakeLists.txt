cmake_minimum_required(VERSION 3.22...4.2)
project(proposal2)

add_executable(proposal2)
target_sources(proposal2 PRIVATE proposal2.cpp)

# 実行ファイルは ../builds/ にまとめる
set_target_properties(proposal2 PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../builds)

# カーネルのソースは絶対パスで渡す（programming_examples に登録しなくても見つかるように）
target_compile_definitions(proposal2 PRIVATE
    KERNEL_DIR="${CMAKE_CURRENT_SOURCE_DIR}/kernels/")

if(NOT TARGET TT::Metalium)
    find_package(TT-Metalium REQUIRED)
endif()
target_link_libraries(proposal2 PUBLIC TT::Metalium)
if(TARGET TT::CommonPCH)
    tt_reuse_precompile_headers(proposal2 TT::CommonPCH)
endif()
