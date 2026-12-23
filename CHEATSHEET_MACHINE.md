# 使い方のチートシート(実機:Tenstorrent のカードが挿さった Linux の PC)

コマンドはすべて、実機の PC の端末(ホスト)で実行する。「一番上」はリポジトリの一番上のフォルダ。
tt-sim-test から、このリポジトリで使う所だけを写したもの。

---

## 1. 最初の 1 回だけ:PC の準備

**1-1. ドライバとファームウェア**。公式の tt-installer で入れる(https://github.com/tenstorrent/tt-installer)。
入ったら、カードが見えることを確かめる:

```bash
ls /dev/tenstorrent
```

- 何も見えなければ、ドライバ(tt-kmd)が入っていないか、カードが認識されていない
- ファームウェアやドライバは、使う tt-metal(v0.79.0)に対応したものにする

**1-1b. 1 GB の hugepage**。実機の tt-metal(ファストディスパッチ)は、ホストとカードのやり取りに、ホストの 1 GB の hugepage を使う
(IOMMU が無効の PC では必須)。マウントされていることと、ページが確保されていることを確かめる:

```bash
grep hugepages-1G /proc/mounts
```

```bash
cat /sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages
```

- 1 つ目に `/dev/hugepages-1G` の行が出て、2 つ目が 1 以上(カード 1 枚につき 1)なら準備できている
- `/proc/meminfo` の `HugePages_Total` は既定の大きさ(2 MB)のページの数で、1 GB のページは数えないので、こちらでは確かめられない
- 2 つ目が 0 なら確保する(再起動すると元に戻る):`echo 1 | sudo tee /sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages`。
  それでも 0 のままなら、起動時に確保する設定(カーネルの起動パラメータ `hugepagesz=1G hugepages=1`)にして再起動する
- コンテナには `compose.yaml` の `volumes` で `/dev/hugepages-1G` を渡してある

**1-2. Docker**。Docker Engine と、buildx・compose のプラグインが要る。確かめる:

```bash
docker buildx version
```

```bash
docker compose version
```

- `sudo` なしで `docker` を使えるようにするには、自分を docker グループに入れて、ログインし直す:`sudo usermod -aG docker $USER`

**1-3. リポジトリを取ってくる**:

```bash
git clone git@github.com:you16384/stencil_temporal.git
```

**1-4. 実機用のイメージを作る**(一番上で)。**`docker images` に `tt-metal:runtime` と `tt-metal:runtime-profiler` があれば不要**
(tt-sim-test で作ったものをそのまま使える)。ないときは作る(1 時間前後。イメージは約 20 GB):

```bash
docker buildx bake machines
```

**1-5. 正解のファイルを置く**。`answers/` は git に入っていない。tt-sim-test の `answers/` の中身を、一番上の `answers/` に写すか、
`make_answer/README.md` のとおりに作る。正解がないと、結果の `check` は `no-file` になる(計算と時間の計測はできる)。

---

## 2. いつもの流れ

一番上で取り込む:

```bash
git pull
```

動かすフォルダでコンテナに入る(例:proposal2。フォルダとプログラムの名前は `NOTES.md` の表):

```bash
cd way2/proposal2 && docker compose run --rm runtime
```

コンテナの中で動かす(ビルドも行う):

```bash
./run_params.sh proposal2
```

- `params.json` の先頭の組から順に動かし、終わった組を消して、結果を `result.json` に足す。途中で止めても、もう一度動かせば続きから始まる
- 決まった数だけ動かすときは `-n 件数`。コンテナから抜けるときは `exit`
- 同時に 2 つ以上を動かさない(カードは 1 枚)

---

## 3. 性能を測るとき

- 性能は実機で測る(ttsim の時間やサイクル数は当てにならない)
- 1 回目の実行には、カーネルのコンパイル(JIT)の時間が入る。JIT のキャッシュは名前付きボリューム(`tt-metal-cache`)に残るので、
  2 回目以降の方が実際の性能に近い
- 同じ条件で何回か測って、ばらつきを見る
- DPRINT を有効にすると遅くなるので、測るときは `-d` を付けない
- **デバイスのプロファイラを使うとき**(2026-12-15):入るコンテナを変えるだけ。compose.yaml のあるフォルダで:

  | 入るコンテナ | イメージ | 使い道 |
  |---|---|---|
  | `docker compose run --rm runtime` | `tt-metal:runtime` | ふつうに動かす。時間を測るのはこちら |
  | `docker compose run --rm profiler` | `tt-metal:runtime-profiler` | デバイスのプロファイラを使う(`TT_METAL_DEVICE_PROFILER=1`) |

  - 中ではいつもどおり `./run_params.sh <名前>` などで動かす。プログラムを変える必要はない(デバイスを閉じるときに、tt-metal が結果を書き出す)。
  - 結果:そのフォルダの `profiler/.logs/profile_log_device.csv`(全コア・各 RISC-V の、カーネルの始めと終わりのサイクル数。カーネルに `DeviceZoneScopedN("名前")` を書くと、その区間も入る)。
    **プログラムを動かすたびに上書きされる**ので、残したいものは別の名前に写す。
  - プロファイラを使うとカーネルに測るコードが入るので、少し遅くなる。時間の比べには `runtime` の結果を使う。DPRINT(`-d`)・Watcher とは同時に使えない。
  - tt-metal v0.79.0 は、プロファイラ入りが既定のビルド(`tt-metal:runtime` も同じ)。`runtime-profiler` は環境変数 `TT_METAL_DEVICE_PROFILER=1` と
    `TT_METAL_PROFILER_DIR=/workspace/profiler` を足しただけ(`docker/Dockerfile`)。Tracy の記録用のプログラム(`tracy-capture` など)は `/opt/tt-metal/build/tools/profiler/bin/` にある。
  - ttsim でも結果の CSV はできるが、デバイスを閉じるときに ttsim が「UnsupportedFunctionality: noc_cmd_ctrl」で終了コード 1 になる(2026-12-15 に試した。プログラムの計算と結果は正しい)。実機ではまだ試していない

---

## 4. git

| やること | コマンド |
|---|---|
| 状態を見る | `git status` |
| 取り込む | `git pull` |
| 送る(実機での結果やメモを残すとき) | `git push` |

- push / pull はホストで行う(コンテナには SSH の鍵がない)

---

## 5. コンテナの中で作ったファイル

- コンテナの中は root で動くので、`builds/`、`generated/` などはホスト上で root の所有になる
- 消せないときは `sudo rm -rf <フォルダ>`、または所有者を戻す:`sudo chown -R $USER:$USER <フォルダ>`

---

## 6. ディスクの片付け

| やること | コマンド |
|---|---|
| 空きを見る | `df -h` |
| Docker の使用量を見る | `docker system df` |
| イメージの一覧 | `docker images` |
| 止まったコンテナの一覧 / 消す | `docker ps -a` / `docker rm <ID>` |
| ビルドキャッシュの一覧(ID 付き) | `docker buildx du --verbose` |
| ビルドキャッシュを 1 つ消す | `docker buildx prune -f --filter id=<ID>` |
| ビルドキャッシュをすべて消す | `docker builder prune -a`(ccache まで消えるので、次のビルドは遅くなる) |
| JIT のキャッシュを消す(カーネルの変更が反映されないとき) | `docker volume ls` で名前を確かめて `docker volume rm <名前>` |

- 実行に失敗すると、フォルダに `core.<数字>` ができることがある(大きい)。見つけたら消す(一番上で):

  ```bash
  find . -maxdepth 3 -name 'core.*' -size +100M
  ```

---

## 7. 困ったとき

| 症状 | 原因と対処 |
|---|---|
| `Querying size for a host channel that does not exist`(直前に `no huge page mount found` の警告) | 1 GB の hugepage がない、またはコンテナから見えていない。1-1b |
| `hwloc_set_area_membind(): failed … Operation not permitted` の警告 | コンテナに SYS_NICE の権限がない。`compose.yaml` の `cap_add: [SYS_NICE]` で対応済み(古い compose.yaml なら `git pull`) |
| `permission denied ... docker.sock` | docker グループに入っていない。1-2 |
| 実機を開けない・ファームウェアのエラー | ファームウェアやドライバが tt-metal v0.79.0 に合っていない。tt-installer で入れ直す |
| 前の実行が異常終了してから動かない | カードの状態が残っていることがある。tt-installer で入る `tt-smi` でカードの状態を見て、必要ならリセットする(使い方は `tt-smi --help`) |
