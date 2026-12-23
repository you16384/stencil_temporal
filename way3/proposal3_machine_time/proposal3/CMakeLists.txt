cmake_minimum_required(VERSION 3.22...4.2)
project(proposal3)

add_executable(proposal3)
target_sources(proposal3 PRIVATE proposal3.cpp)

# 実行ファイルは ../builds/ にまとめる
set_target_properties(proposal3 PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../builds)

# カーネルのソースは絶対パスで渡す（programming_examples に登録しなくても見つかるように）
target_compile_definitions(proposal3 PRIVATE
    KERNEL_DIR="${CMAKE_CURRENT_SOURCE_DIR}/kernels/")

if(NOT TARGET TT::Metalium)
    find_package(TT-Metalium REQUIRED)
endif()
target_link_libraries(proposal3 PUBLIC TT::Metalium)
if(TARGET TT::CommonPCH)
    tt_reuse_precompile_headers(proposal3 TT::CommonPCH)
endif()
