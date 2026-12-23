# proposal2_diamond_machine_time(proposal2_diamond の _A・_B の時間の内訳を、実機で測る)

`../proposal2_diamond/` の 2 つのプログラムを写して、タイル作成の FPU とステンシル計算の FPU を別々に測れるようにしたものです(`../proposal2_machine_time/README.md` と同じ測り方)。
計算は `../proposal2_diamond/` とまったく同じです。そちらを直したときは、こちらにも同じ直しを手で入れてください。
2026-12-21 に、作り直した `../proposal2_diamond/` から作り直しました(compute は MATH の測り方、ホスト・reader・writer は測った値の番号と名前だけが違う。番号は reader 0〜11、compute 12〜27(MATH 15〜20)、writer 28〜37)。

| サブディレクトリ | プログラム |
|---|---|
| `proposal2_diamond_A/` | `proposal2_diamond_a`(のりしろなし。計算しない領域はダイヤモンドのように 1 回だけ) |
| `proposal2_diamond_B/` | `proposal2_diamond_b`(のりしろ 1 タイル。計算しない領域は重ねて計算) |

- params.json には組が直接書いてあります(2026-12-21 から。make_params.py は利用者の指示で消した。k = 1〜16 × seed 1 だけ × h = 2、4、…、512 と上限 L(h = 1 は 2026-12-22 に外した)(_A は 16k、_B は 32 + 16k)× 65536 回。_A は 155 組、_B は 157 組。正解も seed 1 だけ)。組を変えるときは、params.json を直接書き換えます。
- 上限を越える h は終了コード 3、L1 に入らなければ終了コード 4 です(承知の上で、記録して次の組に進む)。
- 使い方:各サブディレクトリで `docker compose run --rm runtime` に入り、`./run_params.sh <プログラム>`。
- _A では、writer の「相手の書き終えたの待ち(かけらの種類ごと)」が計算する場所の重なるコアとの待ち合わせ、「相手の書き終えたを +1」がその知らせ、「ほかのコアのかけらを写す」が持ち主の L1 から読んで写す時間です(2026-12-21 から)。
  _B では、writer の「隣へ送り、相手の届いたを +1」に逆向きの前の端の帯の受け渡しも入り、「逆向きの前の待ち合わせ(_B)」が端の帯の相手との待ち合わせの待ちです。reader の「のりしろが届くのを待つ」は proposal2 と同じです。
