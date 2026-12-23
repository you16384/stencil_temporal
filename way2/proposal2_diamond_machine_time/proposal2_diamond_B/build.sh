#!/usr/bin/env bash
# <名前>/ のプログラムをビルドするスクリプト(実機用のコンテナの中で、このフォルダ /workspace で実行する)
#
# 使い方: ./build.sh <名前> [--clean]
#   --clean  CMake の構成(builds/cmake-<名前>)を消してから作り直す
#
# 流れ:
#   コンテナに入っていなければ(ホストで動かしたら)、何もせずに止まる。コンテナには docker compose run --rm runtime で入る。
#   CMakeLists.txt が無い・空なら作り、CMake + Ninja(clang-20)でビルドする(../proposal3_sim/build.sh と同じ手順)。
#   実行ファイルは builds/<名前> にできる。カーネルは実行時に JIT コンパイルされるので、カーネルだけ変えたときはビルドし直さなくてよい。
#   動かすのは run_params.sh(これも最初に 1 回このスクリプトでビルドする)。
#
# 前提:コンテナ(イメージ tt-metal:runtime。リポジトリの一番上で docker buildx bake machine)の中で動かす
set -euo pipefail

usage() {
    sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
    exit "${1:-0}"
}

[ $# -ge 1 ] || usage 1
case "$1" in -h|--help) usage 0 ;; esac
NAME="${1%/}"   # タブ補完で付く末尾の / を取り除く
CLEAN=0
[ "${2:-}" = "--clean" ] && CLEAN=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"  # このフォルダ(コンテナの中では /workspace)
TT_METAL_HOME="${TT_METAL_HOME:-/opt/tt-metal}"

[ -f "$ROOT/$NAME/$NAME.cpp" ] || { echo "エラー: $NAME/$NAME.cpp がありません(このフォルダの $NAME/ に置いてください)" >&2; exit 1; }

# ---- コンテナに入っていなければ止まる(コンテナの中には tt-metal が /opt/tt-metal にある) ----
if [ ! -d "$TT_METAL_HOME/build" ]; then
    echo "エラー: コンテナの中で実行してください(このフォルダで docker compose run --rm runtime と打つと入れます)" >&2
    exit 1
fi

# ================================================================ ビルドする
SRC_DIR="$ROOT/$NAME"
BUILD_DIR="$ROOT/builds/cmake-$NAME"

# ---- CMakeLists.txt が無い・空なら作る(../proposal3_sim/build.sh と同じ内容) ----
if [ ! -s "$SRC_DIR/CMakeLists.txt" ]; then
    echo "==> $NAME/CMakeLists.txt を生成します"
    cat > "$SRC_DIR/CMakeLists.txt" <<EOF
cmake_minimum_required(VERSION 3.22...4.2)
project($NAME)

add_executable($NAME)
target_sources($NAME PRIVATE $NAME.cpp)

# 実行ファイルは ../builds/ にまとめる
set_target_properties($NAME PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY \${CMAKE_CURRENT_SOURCE_DIR}/../builds)

# カーネルのソースは絶対パスで渡す(programming_examples に登録しなくても見つかるように)
target_compile_definitions($NAME PRIVATE
    KERNEL_DIR="\${CMAKE_CURRENT_SOURCE_DIR}/kernels/")

if(NOT TARGET TT::Metalium)
    find_package(TT-Metalium REQUIRED)
endif()
target_link_libraries($NAME PUBLIC TT::Metalium)
if(TARGET TT::CommonPCH)
    tt_reuse_precompile_headers($NAME TT::CommonPCH)
endif()
EOF
fi

# ---- 構成(初回と --clean のとき) ----
if [ "$CLEAN" -eq 1 ]; then
    echo "==> $BUILD_DIR を削除します"
    rm -rf "$BUILD_DIR"
fi
if [ ! -f "$BUILD_DIR/build.ninja" ]; then
    echo "==> CMake で構成します"
    cmake -S "$SRC_DIR" -B "$BUILD_DIR" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_COMPILER=clang-20 \
        -DCMAKE_CXX_COMPILER=clang++-20 \
        -DCMAKE_PREFIX_PATH="$TT_METAL_HOME/build" \
        -DTT-Metalium_DIR="$TT_METAL_HOME/build/lib/cmake/tt-metalium"
fi

# ---- ビルド ----
echo "==> ビルドします"
cmake --build "$BUILD_DIR"
echo "==> 完了: builds/$NAME(動かすのは ./run_params.sh $NAME)"
