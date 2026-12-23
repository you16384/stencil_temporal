# 実行環境(ポスター用)

ポスター発表に載せる程度の、実行環境のまとめです(2026-12-04)。

| 項目 | 値 |
|---|---|
| アクセラレータ | Tenstorrent Blackhole p150a(Tensix 110 コアを使用、1.35 GHz、L1 1.5 MiB / コア、GDDR6 32 GB)、PCIe Gen4 で接続 |
| ホスト | Intel Core i5-14400、メモリ 32 GB、マザーボード B660 Pro RS、Ubuntu 24.04.5 LTS |
| ソフトウェア | TT-Metalium v0.79.0、clang 20.1.8(ホスト)・GCC 15.1.0(カーネル)、Ubuntu 22.04(Docker のコンテナ) |
| 測定の条件 | 2D 5 点の Jacobi 法、bf16、反復 1024 回、seed 1〜100 の平均、カーネルの実行時間で評価 |

- ソフトウェアの値は、同じ Dockerfile から作ったイメージ(WSL の PC)で確かめた値。実機のコンテナで `cd /opt/tt-metal && git rev-parse --short HEAD`
  (`de546d3b` なら同じ)を打って確かめておくと確実。
