# パッチなし(空のフォルダ)

tt-metal を改変しない環境(`.archives/simulator/`、`.archives/machine/`、`performance/`)のイメージを作るときに、`docker/Dockerfile` がパッチのフォルダとして使う場所です
(ビルド引数 `PATCH_DIR` を渡さないときの既定値)。`*.patch` を置かないでください。

git は空のフォルダを記録しないので、この説明を置いています(`*.patch` 以外のファイルは当てられません)。
