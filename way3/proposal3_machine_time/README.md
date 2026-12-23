# proposal3_machine_time

2026-12-22 に、利用者の指示で、それまでのフォルダを `archive2/`(tt-sim-test) に移して作り直したものです(プログラムは `proposal3`)。

- **中身**:FPU を利用したタイル作成(西・東を行列積、北・南を NoC の行のコピーで作る)。reader と compute は重ねない。
- **もと**:tt-sim-test の archive2/proposal3_fix_buffered_machine_time(入力の CB を 1 ページに戻した。= proposal3_fix に、FPU の役割ごとの測り方を足したもの)。
- **測る版**:時間の内訳(reader・compute の UNPACK・MATH・PACK・writer)を測ります(`measure_device_time = true`)。測らない版は `../proposal3/` で、それ以外は同じコードです。
- 北・南・u・西隣・東隣の CB は 1 ページ。
- `proposal3/params.json`:1 組(1408 × 1280 = k 4、seed 1、65536 回)。2026-12-23 に、reader の測り方を分けて測り直すため、図に要る分だけにした(利用者の依頼)。前の全部の組は git の履歴(7f1833a)にある。
- **reader の測り方(2026-12-23 に分けた)**:前は「NoC の読み込みを出す(タイル 3 枚と、北・南の行 16 回)」の 1 つだった。いまは「タイルを写す(自分・西隣・東隣の 3 枚)」と「北・南のタイルを作る(行をずらして写す 16 回)」に分けて測る。「隣のコアから読む(コア間の通信)」も別に測る。計算と結果は同じ。測らない版はそのまま。

## 使い方(実機の PC。このフォルダで)

```bash
docker compose run --rm runtime
```

コンテナの中で:

```bash
./run_params.sh proposal3
```

結果は `proposal3/result.json` の後ろに書き足されます(終了コード 0・2・3・4 を記録して次の組に進む)。
