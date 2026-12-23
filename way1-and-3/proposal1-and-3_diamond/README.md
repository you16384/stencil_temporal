# proposal1-and-3_diamond(塊から上向きに計算し、計算しない領域を 2 通りで処理する。_A・_B)

ブランチ `proposal1-and-3`(2026-12-18。利用者の指示で、それまでの `proposal1-and-3_diamond` を 2 つに分けて作り直した)。考え方は [DESIGN.md](DESIGN.md) にあります。
1 タイルの計算は proposal3_fix_buffered と同じです(北・南は reader が NoC で行を写し、西・東は compute が行列積で作る)。
2026-12-20 に、どちらも作り直した `../proposal1-and-3/proposal1_and_3/` を写して作り直しました。proposal1-and-3 との違いは、ダイヤモンドの部分(計算するタイルの決め方、書く点、値の受け渡しと同期)だけです(DESIGN.md の冒頭の表)。

| サブディレクトリ | プログラム | のりしろ | 上限 L(h > L は終了コード 3) | 計算しない領域の処理 |
|---|---|---|---|---|
| `proposal1-and-3_diamond_A/` | `proposal1_and_3_diamond_a` | なし | 16k 段(塊の幅の半分) | **ダイヤモンドのように 1 回だけ**計算。区切りはフェーズごとに半分ずらす |
| `proposal1-and-3_diamond_B/` | `proposal1_and_3_diamond_b` | 1 タイル(32 点)まで | 32 + 16k 段 | **台形のように重ねて**計算(境目の両側のコアが計算する)。h ≤ 32 では proposal1-and-3 とまったく同じ動き |

(k は 1 コアのタイルの数。格子の端の塊は、隣がない向きには縮まないので、上限はもっと大きくなることがあります。)

- 時間の内訳(タイル作成の FPU とステンシル計算の FPU を分けたもの)は `../proposal1-and-3_diamond_machine_time/` の同じ名前のサブディレクトリで測ります。
- 使い方:各サブディレクトリで `docker compose run --rm runtime` でコンテナに入り、`./run_params.sh <プログラム>` で動かします(少しずつなら `-n 件数`)。
  `python3 make_params.py` で計測用の組を作れます。
- 答え合わせは `../../../answers/`(コンテナの中では /answers)の正解で行います。`result.json` は git では管理しません。
- tt-metal は改変しません(イメージ `tt-metal:runtime`)。
