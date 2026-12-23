# syntax=docker/dockerfile:1
#
# (tt-sim-test から写したもの。このリポジトリで使うのは runtime・runtime-profiler・sim の 3 つで、パッチは使わない。
#   下の説明の reference1・reference2・.archives/・performance/ は tt-sim-test にあるもの)
#
# 6 つの環境(simulator、machine、reference1・reference2 のそれぞれ simulator と machine)のイメージの作り方。
# どのイメージを作るか(パッチ、最後の段階、名前)は、リポジトリの一番上の docker-bake.hcl で決める。
#
#   ビルド:リポジトリの一番上で docker buildx bake <ターゲット>(例:docker buildx bake reference1-simulator)
#
# 段階(ステージ):
#
#   base     共通の土台(apt、tt-metal の clone、依存関係)。6 つのイメージで共有される
#     │
#   build    パッチを当てて tt-metal をビルドする。どのパッチのフォルダを使うかは、ビルド引数 PATCH_DIR で選ぶ
#     │      (docker-bake.hcl が渡す。渡さなければ空のフォルダ docker/no-patches が使われ、パッチは当たらない)
#     ├── runtime        実機用。ttsim は入れない
#     │     └── runtime-profiler  実機用 + デバイスのプロファイラを使う設定(環境変数だけ。2026-12-15)
#     ├── runtime-bench  実機用 + tt-metal の計測プログラム(perf_microbenchmark)をビルドしたもの(.archives/benchmark/ で使う)
#     └── sim            シミュレータ用。ttsim と、シミュレータ用の環境変数を足す
#
# 実機で動かすには、ホスト側にドライバ (tt-kmd) やファームウェアが入っていて、
# コンテナに /dev/tenstorrent を渡す必要がある(performance/compose.yaml などで設定済み)。

# ================================================================ base:共通の土台
FROM ubuntu:22.04 AS base

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && \
    apt-get install -y git wget sudo ca-certificates ccache && \
    rm -rf /var/lib/apt/lists/*

# ---- tt-metal の取得(浅い clone で履歴を取らず高速化) ----
# 2026-10-13 時点で最新の安定版。環境ごとに変えたいときは docker-bake.hcl の args で上書きする
ARG TT_METAL_VERSION=v0.79.0
WORKDIR /opt
RUN git clone --depth 1 --branch ${TT_METAL_VERSION} \
      --recurse-submodules --shallow-submodules \
      https://github.com/tenstorrent/tt-metal.git
WORKDIR /opt/tt-metal
RUN ./install_dependencies.sh

# ================================================================ build:パッチを当てて tt-metal をビルド
FROM base AS build

# ---- tt-metal へのパッチ(reference1、reference2 だけ。ファイル名の順に当てる) ----
# 何を変えたかは .archives/referenceN_simulator/TT_METAL_CHANGES.md に記録する。
# PATCH_DIR はビルドコンテキスト(リポジトリの一番上)からのパス。docker-bake.hcl が環境ごとに渡す。
# 以前は「名前付きコンテキストで空の段階 patches を差し替える」形だったが、それではパッチのフォルダが区別されず、
# 3 つのイメージがどれも reference2 のパッチ入りになった(2026-11-15。NOTES.md)。ふつうのコンテキストからの COPY なら、
# フォルダの中身がキャッシュの判定に使われるので、環境ごとに正しく区別される
ARG PATCH_DIR=docker/no-patches
COPY ${PATCH_DIR}/ /tmp/tt-metal-patches/
RUN set -e; \
    for p in /tmp/tt-metal-patches/*.patch; do \
      [ -e "$p" ] || continue; \
      echo "==> パッチを当てます: $p"; \
      git apply --verbose "$p"; \
    done

# ---- ビルド ----
# ccache の結果を BuildKit のキャッシュ(置き場所 /ccache)に保存し、再ビルド時に再利用する。
# キャッシュの名前は置き場所と同じ(/ccache)になるので、6 つのイメージのビルドで同じキャッシュを共有する
# (パッチで変わっていないファイルは、コンパイルし直さずに済む)。
# C++ のみ使うので Python バインディングは無効化(Tracy プロファイラは残す)。
# CCACHE_DIR はこの RUN の中だけで指定し、イメージには残さない
RUN --mount=type=cache,target=/ccache \
    CCACHE_DIR=/ccache CCACHE_MAXSIZE=20G \
    ./build_metal.sh \
      --build-programming-examples \
      --enable-ccache \
      --without-python-bindings

# 実機でもシミュレータでも使う環境変数。カーネルの JIT キャッシュは $HOME/.cache/tt-metal-cache に作られる
ENV TT_METAL_HOME=/opt/tt-metal \
    TT_METAL_RUNTIME_ROOT=/opt/tt-metal

# ================================================================ runtime:実機用
FROM build AS runtime
# 実機ではファストディスパッチ(既定)で動く
WORKDIR /workspace
CMD ["bash"]

# ================================================================ runtime-profiler:実機用 + デバイスのプロファイラを使う設定(2026-12-15)
# tt-metal v0.79.0 は、プロファイラ(Tracy とデバイスのプロファイラ)を入れた形が既定のビルド(build_metal.sh の --disable-profiler を付けていないので、
# 上の build の段階で ENABLE_TRACY=ON。tracy-capture・tracy-csvexport も /opt/tt-metal/build/tools/profiler/bin にある)。
# デバイスのプロファイラは、動かすときに環境変数 TT_METAL_DEVICE_PROFILER=1 を付けたときだけ働く(付けないと、測るコードはカーネルに入らない)。
# そこで、このイメージは runtime に環境変数を足しただけ(tt-metal をビルドし直さないので、数秒で作れる)。各 compose.yaml の profiler サービスが使う。
#   TT_METAL_DEVICE_PROFILER=1   デバイスのプロファイラを使う(全コアの各 RISC-V のカーネルの始めと終わり、DeviceZoneScopedN の区間を記録する)。
#                                DPRINT(TT_METAL_DPRINT_CORES)・Watcher(TT_METAL_WATCHER)とは同時に使えない(L1 を取り合う)
#   TT_METAL_PROFILER_DIR        結果の置き場所。既定は $TT_METAL_HOME/generated/profiler/(コンテナの中なので、抜けると消える)。
#                                マウントしたフォルダ(/workspace/profiler)にして、ホストに残す。結果は .logs/profile_log_device.csv
#                                (デバイスを閉じるとき(mesh_device->close())に書き出される。プログラムを動かすたびに上書きされる)
FROM runtime AS runtime-profiler
ENV TT_METAL_DEVICE_PROFILER=1 \
    TT_METAL_PROFILER_DIR=/workspace/profiler
WORKDIR /workspace
CMD ["bash"]

# ================================================================ runtime-bench:実機用 + tt-metal の計測プログラム(.archives/benchmark/ で使う)
# tt-metal に入っている計測プログラム(tests/tt_metal/tt_metal/perf_microbenchmark/。行列積、DRAM、PCIe、NoC など)を
# ビルドしたイメージ(2026-11-24)。tt-metal のソースは変えず、build の段階のビルドの続きで、テストの設定を有効にして
# 計測プログラムのターゲット(metal_perf_microbenchmark_tests)だけをビルドする。
# (build_metal.sh --build-tests は TTNN を含むすべてのテストをビルドして重いので使わない)
# 実行ファイルは /opt/tt-metal/build/test/tt_metal/perf_microbenchmark/<フォルダ>/<名前> にできる
FROM build AS runtime-bench
RUN --mount=type=cache,target=/ccache \
    CCACHE_DIR=/ccache CCACHE_MAXSIZE=20G \
    cmake -B build -DTT_METAL_BUILD_TESTS=ON && \
    cmake --build build --target metal_perf_microbenchmark_tests
WORKDIR /workspace
CMD ["bash"]

# ================================================================ sim:シミュレータ用
FROM build AS sim

# ---- ttsim 本体と SOC ディスクリプタ(wh = Wormhole, bh = Blackhole) ----
# 2026-10-13 時点で最新の安定版
ARG TTSIM_VERSION=v1.11.3
ARG TTSIM_ARCH=bh
RUN mkdir -p /opt/sim && \
    wget -O /opt/sim/libttsim.so \
      https://github.com/tenstorrent/ttsim/releases/download/${TTSIM_VERSION}/libttsim_${TTSIM_ARCH}.so && \
    if [ "$TTSIM_ARCH" = "bh" ]; then \
      cp tt_metal/soc_descriptors/blackhole_140_arch.yaml /opt/sim/soc_descriptor.yaml; \
    else \
      cp tt_metal/soc_descriptors/wormhole_b0_80_arch.yaml /opt/sim/soc_descriptor.yaml; \
    fi

# ---- ttsim を実機と同じ大きさにする(2026-11-17 に p100a の形、2026-11-24 に実機の p150a の形にした) ----
# 実機は Blackhole p150a。2026 年 1 月からの p150a は Tensix を 2 列止めて(ハーベスト)出荷されていて、プログラムが使えるのは
# 11 × 10 = 110 コア(12 × 10 = 120 のうち 1 列は dispatch 用)、DRAM は 8 チャネル(実機の device_info で確かめた。NOTES.md)。
# /opt/sim のままだと 13 × 10 = 130 コアで、ttsim で動いた設定が実機では動かないことがある。
# UMD は libttsim.so と同じフォルダに cluster_descriptor.yaml があれば、そこに書かれたハーベストを使う
# (tt_metal/third_party/umd/device/cluster.cpp)。/opt/sim は変えずに、別のフォルダに libttsim.so と soc_descriptor.yaml への
# リンクと、tt-metal にあるボードの例を置く:
#   /opt/sim-p150a:P150 の例(blackhole_P150.yaml。Tensix 2 列ハーベスト、DRAM 8 チャネル)= 実機と同じ。これを使う(下の ENV)
#   /opt/sim-p100a:P100 の例(blackhole_P100.yaml。Tensix 2 列ハーベスト、DRAM 7 チャネル)。2026-11-23 までの設定
# ほかの形で動かしたいときは、TT_METAL_SIMULATOR を /opt/sim-p100a/libttsim.so や /opt/sim/libttsim.so(13 × 10)にする
RUN for board in p150a p100a; do \
      mkdir -p /opt/sim-$board && \
      ln -s /opt/sim/libttsim.so /opt/sim-$board/libttsim.so && \
      ln -s /opt/sim/soc_descriptor.yaml /opt/sim-$board/soc_descriptor.yaml; \
    done && \
    if [ "$TTSIM_ARCH" = "bh" ]; then \
      cp tt_metal/third_party/umd/tests/cluster_descriptor_examples/blackhole_P150.yaml /opt/sim-p150a/cluster_descriptor.yaml && \
      cp tt_metal/third_party/umd/tests/cluster_descriptor_examples/blackhole_P100.yaml /opt/sim-p100a/cluster_descriptor.yaml; \
    fi

# ---- シミュレータ用の環境変数(最後に置き、変更してもビルド済みの段階はキャッシュを使う) ----
ENV TT_METAL_SIMULATOR=/opt/sim-p150a/libttsim.so \
    TT_METAL_SLOW_DISPATCH_MODE=1 \
    TT_METAL_DISABLE_SFPLOADMACRO=1

CMD ["bash"]
