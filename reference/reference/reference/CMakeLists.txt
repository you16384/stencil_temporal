cmake_minimum_required(VERSION 3.22...4.2)
project(reference)

add_executable(reference)
target_sources(reference PRIVATE reference.cpp)

# 実行ファイルは ../builds/ にまとめる
set_target_properties(reference PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../builds)

# カーネルのソースは絶対パスで渡す(programming_examples に登録しなくても見つかるように)
target_compile_definitions(reference PRIVATE
    KERNEL_DIR="${CMAKE_CURRENT_SOURCE_DIR}/kernels/")

if(NOT TARGET TT::Metalium)
    find_package(TT-Metalium REQUIRED)
endif()
target_link_libraries(reference PUBLIC TT::Metalium)
if(TARGET TT::CommonPCH)
    tt_reuse_precompile_headers(reference TT::CommonPCH)
endif()
