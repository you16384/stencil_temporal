# 作業メモ(Claude との引き継ぎ用)

別の PC や新しい会話で作業を続けるときに、最初に読むメモ。ルールは `CLAUDE.md`、実機での手順は `CHEATSHEET_MACHINE.md`、解く問題とファイルの形は `SPEC_COMMON.md`。

2026-12-23 に、`tt-sim-test`(コミット 7ad38b0)から reference・way1-and-3・way2・way3 を写して作った。それより前の履歴、実機の結果(result.json)、DRAM 系、proposal1 だけの版、分析の図は tt-sim-test にある。
2 つのリポジトリは別の目的で使うので、片方で直した内容は、もう片方には自動では入らない。

## 環境

- tt-metal v0.79.0(改変しない)、ttsim v1.11.3。ビルドと実行は Docker コンテナの中で行う
- 実機は Blackhole p150a。使えるコアは 11 × 10 = 110、L1 は 1 コア 1.5 MiB(プログラムが使えるのは 1,460,928 バイト)、DRAM 8 チャネル、約 1.35 GHz
- 1 コアの中の役割:BRISC = reader、NCRISC = writer、TRISC 0・1・2 = compute の UNPACK・MATH・PACK

## フォルダ構成

| フォルダ | プログラム(`run_params.sh` に渡す名前) | 内容 | 図での名前 |
|---|---|---|---|
| `reference/reference` | `reference` | 先行研究(Taylor ら)の手法。西・東のタイルを「転置 → 1 行ずらす → 転置」で作る | 先行研究 |
| `way3/proposal3` | `proposal3` | 西・東のタイルを FPU の行列積で作る(北・南は reader が行をずらして写す)。タイムステップごとに全コアで同期 | FPU によるタイル作成 |
| `way1-and-3/proposal1-and-3` | `proposal1_and_3` | proposal3 + 台形タイリング。h タイムステップをまとめて計算し、ブロックごとに 1 回だけ通信・同期する | + 台形タイリング |
| `way2/proposal2` | `proposal2` | proposal1-and-3 から全コアの同期をなくし(相手とだけ待ち合わせる)、通信・reader・compute を重ねる | パイプライン並列 |
| `way1-and-3/proposal1-and-3_diamond/…_A`、`…_B` | `proposal1_and_3_diamond_a`、`_b` | 計算する範囲を塊から上向きに決める版(`DESIGN.md`) | |
| `way2/proposal2_diamond/…_A`、`…_B` | `proposal2_diamond_a`、`_b` | 同じことを proposal2 でしたもの | |

- どれも、名前に `_machine_time` が付いたフォルダが**時間の内訳を測る版**。付かないほうは測らない版(`measure_device_time = false`)
- ほかに:`make_answer/`(正解を CPU で作る)、`docker/`・`docker-bake.hcl`(イメージ)、`docs/`(設計の説明)、`answers/`(正解。git の外)、`results/`(分析。git の外)
- **深さを変えない**:compose.yaml が `../../answers`(_diamond は `../../../answers`)を `/answers` にマウントする
- プログラムのコメントにある `proposal3_sim/proposal3.md` は `docs/proposal3.md`、`diamond.md` は `docs/diamond.md`。
  コメントや README にある `archive2/`・`reference_sim/`・`proposal3_sim/`・`proposal1_sim/` のほかのファイルは tt-sim-test にある
- `docker/no-patches/` の中身は変えない(Docker のキャッシュが外れて、tt-metal のビルドが最初からやり直しになる)

## パラメータ

- 格子は nx = 352k、ny = 320k(1 コアに k × k タイル)。h はまとめるタイムステップの数で、`params.json` での名前は `diamond_levels`
- 測らない版と _diamond は、k = 1〜16・65536 回・seed 1(h を取るものは 2 のべきと 16k)
- **`proposal3_machine_time`・`proposal1-and-3_machine_time`・`proposal2_machine_time` は k = 4 だけ**(h = 2・4・16)。全部の組は、tt-sim-test のコミット 7f1833a の params.json にある
- `run_params.sh` は、終わった組を `params.json` から消す。もう一度使うときは git で戻す

## 実機の結果(tt-sim-test で測ったもの。65536 回・seed 1)

| k | reference | proposal3 | proposal1-and-3 | proposal2 |
|---|---|---|---|---|
| 4 | 18.42 秒 | 1.63 秒 | 2.64・2.92・3.14 秒(h = 2・4・16) | 1.55・1.66・1.75 秒(h = 2・4・16) |
| 11 | 137.36 秒 | 10.70 秒 | 13.37 秒(h = 2) | 7.63 秒(h = 2)、8.09 秒(h = 16) |

- **台形タイリングだけでは速くならない**。proposal1-and-3 はどの k でも h = 2 がいちばん速く、それでも proposal3 より遅い。のりしろがタイル単位(32 点)なので、重ねて計算する分が、同期の減る分より大きい
- proposal2 は k = 4 以上で proposal3 より速い。いまの律速は reader(タイルを写す・北と南のタイルを作る)
- 北・南のタイル作成(reader)の割合(k = 4):proposal3 21.1 %、proposal1-and-3 23.0・24.5・25.5 %、proposal2 の reader の中で 39.6・43.1・45.4 %(h = 2・4・16)
- 内訳を測る版は、測る手間で 1〜3 % 遅くなる。速さの比べには測らない版を使う

## 計算の順番と重なり

- proposal3・proposal1-and-3 は「タイル t を行列積で作る → タイル t のステンシル計算」の順。入力の CB は 1 ページで、reader と compute は重ならない
- proposal2 は「タイル t を作る → タイル t − 1 のステンシル計算」の順。行列積の結果が L1 を往復して届くまでの待ちを、別のタイルの計算で隠すため。入力の CB は 2 ページ、北・南は 3 ページ(2 ページだと reader が先に進めない)
- proposal2 の reader は、前のタイムステップが全部終わるのを待たず、使うタイル(自分と上下左右)が書かれたら次を作り始める。_diamond の proposal2 には、この直しがまだ入っていない
- コア間の通信(隣へ送る・隣から読む)とコア間の同期の待ちは別のもの。図でも分けて書き、どちらにも NoC という言葉を使わない(利用者の決め方)

## 分かったこと・ハマった点

- **正しさは、正解とのビット一致で確かめる**。足す順番は ((西 + 東) + 北) + 南、最後に × 0.25。順番を変えると一致しない
- FPU の bf16 の足し算は、ふつうの「最も近い偶数への丸め」と違う(小さい方を大きい方の 11 ビット目の単位に丸め、足した結果は、ちょうど中間なら 0 から遠い方へ丸める)。make_answer はこれをまねている
- **ttsim は正しさの確認だけに使う**。サイクル数は実機と合わない
- TRISC の区間の時間は、計算の重さではなく、上流を待っている時間のことがある。入力の待ちは UNPACK の `cb_wait_front` にはっきり出る
- CB のページ数を増やすと L1 を使う。L1 に入らない組は終了コード 4 になり、`run_params.sh` は次の組に進む
- 終了コード:0 = 合格(または正解なし)、2 = 不合格、3 = パラメータが正しくない、4 = L1 に入らない
- `builds/` の CMake のキャッシュにはコンテナの中のパスが入る。別のパスでマウントしてビルドが止まったら、`builds/cmake-<名前>` を消す
- コンテナの中で作ったファイルは root の所有になる。git の push・pull はホストで行う
- 新しい .sh は `chmod +x` してから `git add` する。改行は LF
- 実機で `/dev/tenstorrent` が消えたことがある(2026-11-27)。電源を切ってケーブルを抜き差ししたら直った。先に `lspci | grep -i tenstorrent` などで切り分ける
