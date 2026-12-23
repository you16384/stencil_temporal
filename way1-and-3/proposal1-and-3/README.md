# proposal1-and-3

2026-12-22 に、利用者の指示で、それまでのフォルダを `archive2/`(tt-sim-test) に移して作り直したものです(プログラムは `proposal1_and_3`)。

- **中身**:proposal1(台形タイリング)に、proposal3 のタイル作成を入れたもの。
- **もと**:tt-sim-test の archive2/proposal1-and-3_machine_time(入力の CB を 1 ページに戻した)。
- **測らない版**:時間の内訳を測りません(`measure_device_time = false`。時間を測るコードはコンパイルされない)。測る版は `../proposal1-and-3_machine_time/` で、それ以外は同じコードです。
- 北・南・u・西隣・東隣の CB は 1 ページ。
- `proposal1_and_3/params.json`:155 組(352k × 320k、k = 1〜16 × seed 1 × 65536 回 × h = 2、4、…、512 と 16k。h = 1 は時間方向にまとめないのと同じなので、2026-12-22 に利用者の指示で外した)。正解は seed 1 だけ(make_answer の既定値)。

## 使い方(実機の PC。このフォルダで)

```bash
docker compose run --rm runtime
```

コンテナの中で:

```bash
./run_params.sh proposal1_and_3
```

結果は `proposal1_and_3/result.json` の後ろに書き足されます(終了コード 0・2・3・4 を記録して次の組に進む)。
