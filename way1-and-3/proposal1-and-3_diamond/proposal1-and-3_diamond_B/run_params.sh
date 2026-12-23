#!/usr/bin/env bash
# <名前>/params.json のパラメータの組を、先頭から 1 組ずつ実機で動かすスクリプト(実機用のコンテナの中で、このフォルダ /workspace で実行する)
# ../reference_machine_time/run_params.sh と同じ流れ。違うのは次の 3 つ(proposal1_machine_time から写した。組が 25600 組あるため):
#   - -n 件数 で、動かす組の数を決められる(少しずつ動かすのに使う)
#   - 結果は result.json の最後の「]」の前に 1 組ずつ書き足す(まるごと書き直さない。書いたあとも正しい JSON の配列)。
#     params.json も、終わった組を消すときに 1 行 1 組の形で書く(読み書きを速くするため)
#   - 終了コード 3(パラメータが正しくない。h が H より大きい組など)も、結果として残して次の組に進む
#
# 使い方: ./run_params.sh [オプション] <名前>
#   -n, --count 件数     動かす組の数(省くと、残りの組をすべて)
#   -d, --dprint [コア]  DPRINT を有効にする(コアの既定値は 0,0。all ですべてのコア)
#   -h, --help           この説明を表示する
#
# params.json の形(SPEC_COMMON.md の 3 章。make_params.py で作る):
#   [ {"nx": 352, "ny": 320, ...}, {"nx": 704, ...}, ... ]   配列:先頭から順に動かす
#
# 流れ:
#   0. 最初に 1 回 ./build.sh <名前> でビルドする(変わっていなければすぐ終わる)
#   1. プログラム(builds/<名前>)を動かす。プログラムは params.json の先頭の組だけを使う
#   2. 終わったら(終了コード 0 = 合格・確かめない、2 = 不合格、3 = パラメータが正しくない、4 = L1 に入りきらない)、表示の「[result] {...}」の行に、
#      終了コード(exit_code)・動かした組(params)・日時(finished_at)を足して、<名前>/result.json(配列)の後ろに足す
#      (終了コード 3 のときは [result] の行がないので、「エラー:」の行を入れた結果を作って足す)
#   3. その組を params.json から消して 1 に戻る。空(残りなし)になるか、-n の件数だけ動かしたら終わる
#
# 途中で止めたとき:終わった組は params.json から消えているので、もう一度このスクリプトを動かせば、残りの組から続きを行う
#   (動かしている途中の組は消えていないので、最初からやり直しになる)。
# 終了コードが 0・2・3・4 以外(異常終了)なら、その組を残したまま止まる。
#
# 前提:コンテナ(docker compose run --rm runtime で入る)の中で動かす。コンテナに入っていなければ止まる。
#   python3(JSON の処理に使う。コンテナに入っている)
set -euo pipefail

usage() {
    sed -n '2,32p' "$0" | sed 's/^# \{0,1\}//'
    exit "${1:-0}"
}

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"  # このフォルダ(コンテナの中では /workspace)

# ---- オプションの読み取り ----
DPRINT=""
COUNT=-1  # 動かす組の数(-1 なら残りをすべて)
while [ $# -gt 0 ]; do
    case "$1" in
        -n|--count)
            [[ "${2:-}" =~ ^[0-9]+$ ]] || { echo "エラー: -n の後ろに件数(0 以上の整数)を書いてください" >&2; usage 1; }
            COUNT="$2"; shift ;;
        -d|--dprint)
            # 次の引数がコアの指定(数字か all)なら取り込む
            if [[ "${2:-}" =~ ^([0-9]|all) ]]; then DPRINT="$2"; shift; else DPRINT="0,0"; fi ;;
        -h|--help) usage 0 ;;
        -*) echo "エラー: 不明なオプション $1" >&2; usage 1 ;;
        *) break ;;
    esac
    shift
done
[ $# -eq 1 ] || usage 1
NAME="${1%/}"   # タブ補完で付く末尾の / を取り除く
PARAMS="$ROOT/$NAME/params.json"
RESULT="$ROOT/$NAME/result.json"
# ---- コンテナに入っていなければ止まる(コンテナの中には tt-metal が /opt/tt-metal にある) ----
if [ ! -d "${TT_METAL_HOME:-/opt/tt-metal}/build" ]; then
    echo "エラー: コンテナの中で実行してください(このフォルダで docker compose run --rm runtime と打つと入れます)" >&2
    exit 1
fi
[ -e /dev/tenstorrent ] || { echo "エラー: /dev/tenstorrent がありません(compose.yaml の devices でカードを渡していますか?)" >&2; exit 1; }
[ -f "$PARAMS" ] || { echo "エラー: $PARAMS がありません(python3 make_params.py で作ってください)" >&2; exit 1; }
command -v python3 >/dev/null || { echo "エラー: python3 がありません(JSON の処理に使う)" >&2; exit 1; }

# ---- 0. ビルドする ----
"$ROOT/build.sh" "$NAME"

# DPRINT を使うときだけ、環境変数を設定する
[ -n "$DPRINT" ] && export TT_METAL_DPRINT_CORES="$DPRINT"

LOG="$(mktemp)"
trap 'rm -f "$LOG"' EXIT
cd "$ROOT"
RUN=0  # このスクリプトで動かした組の数

while [ "$COUNT" -lt 0 ] || [ "$RUN" -lt "$COUNT" ]; do
    # 残りの組の数
    REMAINING=$(python3 -c 'import json,sys; p=json.load(open(sys.argv[1])); print(len(p) if isinstance(p, list) else 1)' "$PARAMS")
    if [ "$REMAINING" -eq 0 ]; then
        echo "==> $NAME の params.json の組をすべて動かしました(結果:$NAME/result.json)"
        exit 0
    fi
    echo "==> $NAME:残り $REMAINING 組。先頭の組を動かします"

    # ---- 1. プログラムを動かす(表示をそのまま見せながら、LOG にも取っておく。generated/ などのログはこのフォルダにできる) ----
    set +e
    "$ROOT/builds/$NAME" 2>&1 | tee "$LOG"
    STATUS=${PIPESTATUS[0]}
    set -e
    if [ "$STATUS" -ne 0 ] && [ "$STATUS" -ne 2 ] && [ "$STATUS" -ne 3 ] && [ "$STATUS" -ne 4 ]; then
        echo "==> 終了コード $STATUS で止まりました。この組は params.json に残したまま、終わります" >&2
        exit "$STATUS"
    fi

    # ---- 2・3. 結果を result.json に足し、終わった組を params.json から消す ----
    python3 - "$PARAMS" "$RESULT" "$LOG" "$STATUS" <<'PYEOF'
import json, os, sys, datetime
params_path, result_path, log_path, status = sys.argv[1:5]
result_line = None
error_lines = []
for line in open(log_path, encoding="utf-8", errors="replace"):
    if line.startswith("[result] "):
        result_line = json.loads(line[len("[result] "):])
    elif line.startswith("エラー:"):
        error_lines.append(line.strip())
if result_line is None:
    if status != "3":
        sys.exit("エラー: プログラムの表示に [result] の行がありません。この組は params.json に残します")
    # 終了コード 3(パラメータが正しくない。h が H より大きいなど):プログラムは [result] を表示しないので、ここで作る
    result_line = {"passed": None, "checked": False, "error": "パラメータが正しくない(終了コード 3)", "message": " / ".join(error_lines)}
params = json.load(open(params_path, encoding="utf-8"))
result_line["exit_code"] = int(status)
result_line["params"] = params[0] if isinstance(params, list) else params  # 動かした組そのもの
result_line["finished_at"] = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
# result.json(JSON の配列)の最後の「]」の前に、1 組を書き足す(まるごと書き直さない。書いたあとも正しい JSON の配列)
entry = json.dumps(result_line, ensure_ascii=False, indent=2).replace("\n", "\n  ")  # 配列の中なので 2 文字下げる
if not os.path.exists(result_path) or os.path.getsize(result_path) == 0:
    with open(result_path, "w", encoding="utf-8") as f:
        f.write("[\n  " + entry + "\n]\n")
else:
    with open(result_path, "r+b") as f:
        f.seek(0, os.SEEK_END)
        position = f.tell()
        while position > 0:  # 後ろから「]」を探す
            position -= 1
            f.seek(position)
            if f.read(1) == b"]":
                break
        else:
            sys.exit("エラー: result.json の最後に「]」がありません(JSON の配列になっていません)")
        f.seek(position)
        f.truncate()
        f.write((",\n  " + entry + "\n]\n").encode("utf-8"))
# 終わった組を params.json から消す(1 行 1 組の形で、別の名前に書いてから置き換える。途中で止まっても、壊れたファイルが残らないように)
rest = params[1:] if isinstance(params, list) else []
with open(params_path + ".tmp", "w", encoding="utf-8") as f:
    f.write(("[\n  " + ",\n  ".join(json.dumps(p, ensure_ascii=False) for p in rest) + "\n]\n") if rest else "[]\n")
os.replace(params_path + ".tmp", params_path)
PYEOF
    RUN=$((RUN + 1))
done
