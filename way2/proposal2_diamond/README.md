# proposal2_diamond(塊から上向きに計算し、計算しない領域を 2 通りで処理する。_A・_B)

ブランチ `proposal2`(2026-12-18。利用者の指示で、それまでの `proposal2_diamond` を 2 つに分けて作り直した)。考え方は [DESIGN.md](DESIGN.md) にあります。
全コアの同期はとらず、隣とだけ待ち合わせます(proposal2 と同じ)。1 タイルの計算は proposal3_fix_buffered と同じです(北・南は reader が NoC で行を写し、西・東は compute が行列積で作る)。
2026-12-21 に、作り直した `../proposal2/proposal2/` を土台にして、`../proposal1-and-3_diamond/` と同じダイヤモンドの部分を足す形で作り直しました。
proposal2 との違いはダイヤモンドの部分だけ、proposal1-and-3_diamond との違いは待ち合わせ(全コアの同期をなくしたところ)だけです(DESIGN.md の冒頭の表と「待ち合わせ」の章)。

| サブディレクトリ | プログラム | のりしろ | 上限 L(h > L は終了コード 3) | 計算しない領域の処理 |
|---|---|---|---|---|
| `proposal2_diamond_A/` | `proposal2_diamond_a` | なし | 16k 段(塊の幅の半分) | **ダイヤモンドのように 1 回だけ**計算。区切りはフェーズごとに半分ずらす |
| `proposal2_diamond_B/` | `proposal2_diamond_b` | 1 タイル(32 点)まで | 32 + 16k 段 | **台形のように重ねて**計算(境目の両側のコアが計算する)。h ≤ 32 では proposal2 とまったく同じ動き |

(k は 1 コアのタイルの数。格子の端の塊は、隣がない向きには縮まないので、上限はもっと大きくなることがあります。)

- 時間の内訳(タイル作成の FPU とステンシル計算の FPU を分けたもの)は `../proposal2_diamond_machine_time/` の同じ名前のサブディレクトリで測ります。
- 使い方:各サブディレクトリで `docker compose run --rm runtime` でコンテナに入り、`./run_params.sh <プログラム>` で動かします(少しずつなら `-n 件数`)。
  `python3 make_params.py` で計測用の組を作れます。
- 答え合わせは `../../../answers/`(コンテナの中では /answers)の正解で行います。`result.json` は git では管理しません。
- tt-metal は改変しません(イメージ `tt-metal:runtime`)。
