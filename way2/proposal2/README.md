# proposal2

2026-12-22 に、利用者の指示で、それまでのフォルダを `archive2/`(tt-sim-test) に移して作り直したものです(プログラムは `proposal2`)。

2026-12-22 の直し(利用者の指示):reader で、隣のタイルの種類を段ごとに端の 4 方向だけ判定する形にした(1 タイルごとに neighbor_kind を 4 回呼ばない。proposal1-and-3 の直し ② と同じ。ttsim でビット一致)。

- **中身**:パイプライン並列:proposal1-and-3 から全コアの同期をなくし(相手とだけ待ち合わせる)、段の境目の通信と計算、reader と compute(CB 2 ページ)、compute の中の行列積と足し算(math_fix)を重ねたもの。
- **もと**:tt-sim-test の archive2/proposal2_math_fix_machine_time。
- **測らない版**:時間の内訳を測りません(`measure_device_time = false`。時間を測るコードはコンパイルされない)。測る版は `../proposal2_machine_time/` で、それ以外は同じコードです。
- 入力の CB(u・西隣・東隣)と西・東の CB は 2 ページ、北・南の CB は 3 ページ(2026-12-23 に 2 → 3。足し算を次のタイルの行列積のあとに回すので、北・南は 1 タイル分長く使う。2 ページだと reader が先のタイルを作れず、compute と重ならなかった)。
- 段の境目(2026-12-23):reader は、前の段が全部書き終わるのを待たず、使うタイル(自分と上下左右)が書かれたら、すぐ次の段のタイルを作り始める(writer がタイルごとに印を付ける)。フェーズの最後の段は、隣へ送るタイルを先に計算し、できたらすぐ送る。
- `proposal2/params.json`:155 組(352k × 320k、k = 1〜16 × seed 1 × 65536 回 × h = 2、4、…、512 と 16k。h = 1 は時間方向にまとめないのと同じなので、2026-12-22 に利用者の指示で外した)。正解は seed 1 だけ(make_answer の既定値)。

## 使い方(実機の PC。このフォルダで)

```bash
docker compose run --rm runtime
```

コンテナの中で:

```bash
./run_params.sh proposal2
```

結果は `proposal2/result.json` の後ろに書き足されます(終了コード 0・2・3・4 を記録して次の組に進む)。
