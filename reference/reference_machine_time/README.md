# reference_machine_time

2026-12-22 に、利用者の指示で、それまでのフォルダを `archive2/`(tt-sim-test) に移して作り直したものです(プログラムは `reference`)。

- **中身**:先行研究(Numerical Kernels、Taylor ら)の手法。西・東を「転置(FPU)→ 1 行ずらす → 転置」で作る。
- **もと**:tt-sim-test の archive2/reference_fix_machine_time(プログラム reference_fix)。
- **測る版**:時間の内訳(reader・compute の UNPACK・MATH・PACK・writer)を測ります(`measure_device_time = true`)。測らない版は `../reference/` で、それ以外は同じコードです。
- 入力の CB(北・南・西・東・u)は 1 ページ(reference_fix は 2 ページだったのを、2026-12-22 に利用者の指示で 1 ページにそろえた。reader と compute を重ねない)。
- `reference/params.json`:16 組(352k × 320k、k = 1〜16 × seed 1 × 65536 回)。正解は seed 1 だけ(make_answer の既定値)。

## 使い方(実機の PC。このフォルダで)

```bash
docker compose run --rm runtime
```

コンテナの中で:

```bash
./run_params.sh reference
```

結果は `reference/result.json` の後ろに書き足されます(終了コード 0・2・3・4 を記録して次の組に進む)。
