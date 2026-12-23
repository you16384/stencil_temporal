# proposal3

2026-12-22 に、利用者の指示で、それまでのフォルダを `archive2/`(tt-sim-test) に移して作り直したものです(プログラムは `proposal3`)。

- **中身**:FPU を利用したタイル作成(西・東を行列積、北・南を NoC の行のコピーで作る)。reader と compute は重ねない。
- **もと**:tt-sim-test の archive2/proposal3_fix_buffered_machine_time(入力の CB を 1 ページに戻した。= proposal3_fix に、FPU の役割ごとの測り方を足したもの)。
- **測らない版**:時間の内訳を測りません(`measure_device_time = false`。時間を測るコードはコンパイルされない)。測る版は `../proposal3_machine_time/` で、それ以外は同じコードです。
- 北・南・u・西隣・東隣の CB は 1 ページ。
- `proposal3/params.json`:16 組(352k × 320k、k = 1〜16 × seed 1 × 65536 回)。正解は seed 1 だけ(make_answer の既定値)。

## 使い方(実機の PC。このフォルダで)

```bash
docker compose run --rm runtime
```

コンテナの中で:

```bash
./run_params.sh proposal3
```

結果は `proposal3/result.json` の後ろに書き足されます(終了コード 0・2・3・4 を記録して次の組に進む)。
