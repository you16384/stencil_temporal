// ==== proposal2_diamond_a のホストプログラム(2026-12-21 に、作り直した proposal1-and-3_diamond_a と proposal2 から作り直した) ====
//   ==== proposal2_diamond_machine_time の計測用:../../../proposal2_diamond/proposal2_diamond_A/proposal2_diamond_a/ と同じ。compute の MATH の測り方(番号 15〜20)と、測った値の名前・番号だけが違う(proposal2_machine_time と同じ変え方) ====
//   ../../../proposal1-and-3_diamond/proposal1-and-3_diamond_A/proposal1_and_3_diamond_a/proposal1_and_3_diamond_a.cpp(proposal1-and-3 に _A のところを足したもの)を写して、
//   ../../../proposal2/proposal2/proposal2.cpp と同じ考え方の直し(全コアの同期をなくし、相手とだけ待ち合わせる)を入れたもの:
//     【3b-3】セマフォ(「着いた」「進め」の代わりに、かけらの種類の偶奇ごとの「書き終えた」2 つ。proposal2 の「届いた」2 つの場所)
//     【3b-5】reader・writer の実行時引数(セマフォの ID と、待ち合わせる相手の数。相手は、計算する場所(塊のまわり M タイル)どうしが重なるコア)、時間の内訳の名前、表示とファイルの名前
//   カーネルの流れは、かけらの種類ごとの全コアの同期の代わりに、計算する場所が重なるコアとだけ「この種類を書き終えた」を知らせ合う(../../DESIGN.md の _A の章)
//
// ---- ここから下は、写し元の proposal1_and_3_diamond_a の説明 ----
// proposal1_and_3_diamond_a のホストプログラム(2026-12-20 に、作り直した proposal1-and-3 から作り直した)
//   ../../../proposal1-and-3/proposal1_and_3/proposal1_and_3.cpp を写して、_A だけのところ(../../DESIGN.md の _A の章:のりしろなしのダイヤモンドタイリング)を足したもの:
//     【1-4】h の上限 L(region.h の diamond_valid。塊が k × k タイルなら 16k 段)を越えたら終了コード 3
//     【1-5】のりしろの幅は HT ではなく M(region.h の diamond_margin_tiles)。受け取る場所はなくし、作業場所 c_7(1 ページ)を足す(ほかの CB が 23 ページ)
//     【3b-3】CB、【3b-4】【3b-5】compute の引数(かけらを数えるのに、TX・TY・TXall・TYall と、コアの列・行を足した)、表示とファイルの名前、時間の内訳の名前
//   カーネルの流れは、フェーズごとに、かけら UU → DU → UD → DD の順に段 1〜h_p を計算し、種類ごとに全コアで同期して、ほかのコアのかけらを持ち主の L1 から読んで写す
//
// ---- ここから下は、写し元の proposal1-and-3 の説明 ----
// proposal1_and_3(台形タイリング + FPU を利用したタイル作成)のホストプログラム(2026-12-20 に proposal1_A から作り直した)
//   ../../proposal1_machine_time/proposal1_A/proposal1_A.cpp(proposal1_A に時間の内訳を測るコードを足したもの)を写したもの。台形タイリングの処理は proposal1_A とまったく同じ。
//   proposal1_A と違うのは、FPU を利用したタイル作成(proposal3_fix_buffered と同じ)のためのところだけ:
//     【1-4】halo_unit・corner_route は、書いてなければ "tile"・"direct" とする(このフォルダの params.json には書いていないため)
//     【1-5】【3b-1】L1 の使う量(ほかの CB が 9 → 22 ページ)、【3b-2】定数のタイル(行列 P・Pᵀ・Q・Qᵀ と境界のタイル)、
//     【3b-3】CB(u・西隣・東隣・北・南を 2 ページ、行列・境界のタイルを足し、作業場所をなくす)、【3b-4】【3b-5】reader の引数、時間の内訳の名前と番号、表示とファイルの名前
//   SPEC.md は ../../proposal1_sim/SPEC.md、DESIGN.md は ../DESIGN.md
//
// proposal1 のホストプログラム(提案手法 1:時空間タイリング。発表のスライドの「方法 1:テンポラルブロッキング」)
//
// 5 点の Jacobi 法を bf16 で、格子を 11 × 10 のコアに分けて解く。h 段(1 フェーズ)ずつまとめて計算する。全コアの同期はとらず、計算する場所が重なる相手とだけ待ち合わせる(proposal2)。
// h(ブロッキングの段数)は params.json の diamond_levels で決める("0" → 1 段、"k" → k 段、"-k" → H − k 段。SPEC.md の 3 章)。
// 仕様:../../SPEC_COMMON.md(共通)、../SPEC.md(proposal1 だけのこと。設計は 8 章)。説明:../README.md の「proposal1」と DESIGN.md(このフォルダ)
// reference(../../reference_sim/reference/reference.cpp)と同じところは、そのまま写してある。違うのは【手順 1】の項目と【1-5】、【3b-3〜3b-5】、ファイルの名前と [result]
//
// いま作ってあるのは段階 1(SPEC.md の 8.3):diamond_levels の "0"・"k"・"-k"(台形)、halo_unit "tile"、corner_route "direct"。
// ほか("-0"、"face"、"relay")を指定すると、「まだ作っていない」と表示して終了コード 3。
//
// ==== 言葉(reference.cpp の言葉に足すもの) ====
//   段・h       :1 段 = 1 反復。h はフェーズの段の数(ブロッキングの段数)
//   H           :いちばん小さい塊の短い辺の点の数の半分(h の上限)
//   HT          :のりしろの幅をタイルの数にしたもの(⌈h ÷ 32⌉)
//   フェーズ    :h 段のまとまり。数は P = ⌈反復回数 ÷ h⌉。最後のフェーズだけ段が少ないことがある
//   計算する場所 A・B:塊のまわりに HT タイルずつ広げた場所 2 つ。段ごとに、読む場所と書く場所を入れ替える(reference の u・u′ の代わり)
//   受け取る場所 0・1:隣から送られてくる帯と角を置く場所 2 つ。フェーズの偶奇で使い分ける
//   のりしろ    :計算する場所の、塊のまわりの部分
//   合図        :writer が段を書き終えたことを reader に知らせる CB(同じコアの中)
//   書き終えた  :かけらの種類の偶奇ごとのセマフォ 2 つ。相手の writer が、その種類のかけらを書き終えたら +1 する(proposal2_diamond_a。proposal2 の「届いた」の代わり。全コアの同期の「着いた」「進め」・まとめ役はない)
//
// ==== 処理の流れ(SPEC_COMMON.md の 1 章。main の中に同じ【手順 N】の印を付ける) ====
//   ホスト:
//     【手順 1】  パラメータのファイルを読んで確かめ、分け方と h を決める         計測しない
//     【手順 2】  初期値を作り、タイル形式に並べ替える(reference と同じ)          計測しない
//     【手順 3a】 デバイスを開く                                                   ← 3a〜3c が「準備の時間」(別に測る)
//     【手順 3b】 コアの格子と L1 を確かめ、プログラム(バッファ・CB・セマフォ・カーネル・引数)を用意する
//     【手順 3c】 反復 0 回で 1 回起動して、JIT コンパイルを済ませる
//     【手順 4〜8】計測を始め、初期値を DRAM に書き、カーネルを動かし、結果を読み、計測を終える
//     【手順 9】  結果を行優先に戻し、正解と比べる(不合格なら結果を保存する)     計測しない
//     【手順 10】 表示して、終了コードを返す
//   デバイス(各コアで 3 つのカーネルが同時に動く。SPEC.md の 8.5):
//     reader (kernels/proposal1_reader.cpp):初期値を A(塊とのりしろ)に読む。フェーズ 1 からは「進め」を待って受け取る場所をのりしろに写す。段ごとに、計算する範囲のずらしたタイルを作る
//     compute(kernels/proposal1_kernel.cpp):タイルごとに ((西 + 東) + 北) + 南 を足して 0.25 を掛ける(reference と同じ)
//     writer (kernels/proposal1_writer.cpp):結果を書く場所に書き、段の終わりに合図を出す。フェーズの終わりに隣へ送り、「着いた」を +1。最後に塊を DRAM に書く
//
// ==== 実行例(このフォルダの一つ上で) ====
//   ./run.sh -b proposal1      (引数は取らない。パラメータはこのフォルダの params.json。例は params/ の中)
//
// ==== 終了コード ====
//   0 = 合格、1 = デバイスのコアの格子が足りない、2 = 不合格、3 = パラメータが正しくない(まだ作っていない形を指定したときも)、4 = 1 コアの L1 に入りきらない

// ---------------------------------------------------------------- インクルード
// tt-metal:host_api.hpp(CreateProgram など)、distributed.hpp(MeshDevice など)、tensor_accessor_args.hpp、
//           allocator.hpp(L1 の使える場所の始まり)
// JSON    :nlohmann/json.hpp(TT::Metalium と一緒にリンクされている。使えるか最初に確かめる)
// 標準    :chrono(計測)、random(mt19937)、fstream(正解のファイル)、filesystem(ファイルがあるか)など
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/allocator.hpp>
#include <tt-metalium/tt_metal.hpp>  // detail::ReadFromDeviceL1(時間の内訳を L1 から読む)
#include <nlohmann/json.hpp>
#include "kernels/proposal2_diamond_a_region.h"  // proposal2_diamond_a だけの式(使える h の上限 L と M。カーネルと同じ式)

#include <algorithm>  // std::max、std::min、std::count_if(【9-3】でスレッドに行を分ける、非正規化数を数える)
#include <barrier>    // std::barrier(【9-3】で、反復ごとに全スレッドを待ち合わせる)
#include <chrono>
#include <cmath>    // frexp、ldexp、round(device_add)
#include <cstdint>
#include <cstdio>
#include <cstdlib>  // getenv(【9-2】で作った環境を調べる)
#include <cstring>  // memcpy(float_to_bf16)
#include <filesystem>
#include <fstream>
#include <map>      // カーネルに渡す defines(時間の内訳を測るか)
#include <random>
#include <set>      // 知らない項目を見つける(【手順 1】)
#include <sstream>  // ファイルの中身を文字列で読む(【手順 1】)
#include <string>
#include <thread>   // std::thread(【9-3】の CPU の計算を、行ごとに分けて同時に行う)
#include <vector>

using namespace tt;
using namespace tt::tt_metal;

// カーネルのソースのあるディレクトリ(CMakeLists.txt で、このフォルダの kernels/ を定義する。CreateKernel で KERNEL_DIR "proposal2_diamond_a_reader.cpp" のように使う)
#ifndef KERNEL_DIR
#error "KERNEL_DIR は CMakeLists.txt で定義する"
#endif

// ---------------------------------------------------------------- 定数(カーネルと同じ値にする)
// CB の番号(SPEC.md の 8.4):北・南・西・東 c_0〜c_3、0.25 c_4、合図 c_5、結果 c_16、計算する場所 A・B c_24・c_25、受け取る場所 0・1 c_27・c_28(proposal2_diamond_a は受け取る場所を使わず、作業場所 c_7 を足す)
//   proposal1-and-3・proposal2 だけ:u c_6、西隣・東隣 c_8・c_9、行列 c_10、境界のタイル c_11(proposal1_A の作業場所 c_26 はない)
// 境界の値の bf16:西 1.0 = 0x3F80、ほか 0
// 正解のファイルの置き場所:/answers(コンテナの中。sim の環境)

// 正解のファイルと不合格の結果のファイルのヘッダ(SPEC_COMMON.md の 6 章「ファイルの中身の並び」)。【9-2】で確かめ、【9-3】【9-4】で書く
constexpr uint32_t file_magic = 0x4A414342;  // 印(このプロジェクトのファイルだという目印)
constexpr uint32_t spec_version = 1;         // 仕様の版(初期値の作り方・境界・計算の順番を変えたら上げる)

// 分ける数(SPEC.md の 3 章):横 11、縦 10。デバイスが報告する使えるコアの格子によらず、この数で分ける
//   (proposal1・proposal2 と同じ分け方で比べるため。【3b-1】で、デバイスの格子がこれより小さければ止める)
constexpr uint32_t partition_columns = 11;
constexpr uint32_t partition_rows = 10;

// 1 コアの L1 の大きさの上限(p150a の l1_size_per_core() = 1.5 MiB)。使える量は、ここからファームウェアなどの分を引くので必ずこれより小さい。
//   使う量がこれを超えれば、デバイスを開かなくても入らないと分かる(【1-5】で、大きな入れ物を作る前に止める)
constexpr std::size_t l1_upper_bound_bytes = 1536 * 1024;

// CPU の正解で、非正規化数(bf16 で約 1.18e-38 より小さい 0 でない値)を 0 にするか。
//   FPU が非正規化数をどう扱うか(入力・結果を 0 にするか)は、まだ ttsim で確かめていない(NOTES.md の丸め方は、正規化数で調べたもの)。
//   いまは false(CPU はそのまま残す)。正解に非正規化数が出たときは【9-3】で注意を表示する。
//   ttsim で 0 にすると分かったら true にして、spec_version を上げる(保存済みの正解を使わないようにするため)
constexpr bool cpu_flush_subnormals = false;

// 時間の内訳を測るか(reference_machine_time と同じ)。true なら、カーネルが区間ごと(同期・のりしろ・タイル作り・計算など)のサイクル数を数えて L1 に書き、
// 【手順 8】のあとにホストが読んで表示する(result.json にも入る)。false なら、カーネルの測るコードはコンパイルされない(速さは測らないときと同じ)
constexpr bool measure_device_time = false;  // 2026-12-22:測らない版(このフォルダ)。測る版は ../../proposal2_diamond_machine_time/proposal2_diamond_A/(同じコードで true)
constexpr uint32_t timing_slots = 40;  // 1 コアの測った値の数(uint64 で 40 個 = 320 バイト。番号の並びはカーネルと同じ:reader 0〜11、compute 12〜27、writer 28〜37)

// ---------------------------------------------------------------- 関数(2 か所以上から呼ぶもの)
// reference.cpp と同じもの(float_to_bf16、create_circular_buffer、bf16_to_float、flush_subnormal、is_subnormal_bf16、device_add、write_value_file)と、
// L1 に入らないときの [result] の行(proposal1 の項目を足せるようにした)

// float_to_bf16:float を bfloat16(uint16_t のビット列)に直す。最も近い値に丸め、ちょうど中間なら偶数の方にする
// 方法:float のビット列の上 16 ビットを取り、捨てる下 16 ビットの先頭(丸めのビット)と残り(sticky)、残す側の最下位ビットを見て、
//   「半分より大きい」か「ちょうど半分で、残す側が奇数」なら 1 繰り上げる
// 位置づけ:【2-1】で初期値を作るのと、【手順 3b】で 0.25 のタイルを作るのに使う
uint16_t float_to_bf16(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));  // float のビット列を、そのまま uint32_t に写す(ポインタの型を変えて読むのは C++ の決まりに反する)
    uint16_t bf16_bits = static_cast<uint16_t>(bits >> 16);
    uint32_t round_bit = (bits >> 15) & 1;
    uint32_t sticky_bits = bits & 0x7FFF;
    if (round_bit && (sticky_bits || (bf16_bits & 1))) {
        bf16_bits++;
    }
    return bf16_bits;
}

// create_circular_buffer:コアの範囲のそれぞれの L1 に、bf16 のタイルを pages ページ入れる CB を作る(CB はコアごとに別。同じ設定なので、どのコアでも同じ L1 アドレスになる)
// 方法:全体 pages × 2048 バイト、1 ページ 2048 バイトの設定を作り、CreateCircularBuffer に渡す
// 位置づけ:【3b-3】で CB ごとに呼ぶ(北・南・西・東・0.25・合図・u・作業場所・西隣・東隣・行列・境界のタイル・結果・計算する場所 A・B)
void create_circular_buffer(Program& program, const tt::tt_metal::CoreRange& cores, tt::CBIndex index, uint32_t pages) {
    CreateCircularBuffer(program, cores, CircularBufferConfig(pages * 2048, {{index, tt::DataFormat::Float16_b}}).set_page_size(index, 2048));
}

// bf16_to_float:bfloat16(uint16_t のビット列)を float に直す。bf16 は float の上 16 ビットなので、値は変わらない
// 方法:16 ビット左にずらして下 16 ビットを 0 で埋め、そのビット列を float として読む(float_to_bf16 と同じく memcpy で写す)
// 位置づけ:【9-3】の CPU の計算で、隣の 4 つの値を読むのに使う
float bf16_to_float(uint16_t bits) {
    const uint32_t float_bits = static_cast<uint32_t>(bits) << 16;
    float value;
    std::memcpy(&value, &float_bits, sizeof(value));
    return value;
}

// flush_subnormal:cpu_flush_subnormals が true なら、非正規化数を(符号を残して)0 にする。false なら何もしない
// 位置づけ:device_add の入力と結果、【9-3】の × 0.25 の結果に使う(FPU の扱いをまねる。定数 cpu_flush_subnormals の説明を参照)
float flush_subnormal(float value) {
    if (cpu_flush_subnormals && std::fpclassify(value) == FP_SUBNORMAL) {
        return std::copysign(0.0f, value);
    }
    return value;
}

// is_subnormal_bf16:bf16 のビット列が非正規化数か(指数の 8 ビットがすべて 0 で、仮数が 0 でない)
// 位置づけ:【9-3】で、正解に非正規化数がいくつあるかを数える
bool is_subnormal_bf16(uint16_t bits) {
    return (bits & 0x7F80) == 0 && (bits & 0x007F) != 0;
}

// device_add:FPU の bf16 の足し算(DST も bf16)を、CPU でビットまで同じにまねる。答えは bf16 で表せる値(float で返す)
// 方法:NOTES.md の「FPU の bf16 の足し算の丸め方」(2026-11-21 に ttsim で調べた形):
//   1. 指数の大きい方にそろえ、小さい方の値を「大きい方の最上位ビットから数えて 11 ビット目」の単位に丸める(ちょうど中間なら 0 から遠い方)
//   2. 足した結果を bf16(仮数 8 ビット)に丸める。ちょうど中間なら 0 から遠い方(最も近い偶数ではない)
//   frexp(値, &指数) は「値 = 仮数(0.5 以上 1 未満)× 2^指数」に分け、ldexp(仮数, 指数) は戻す。round は、ちょうど中間なら 0 から遠い方に丸める
// 位置づけ:【9-3】の CPU の計算で、1 点に 3 回(西 + 東、+ 北、+ 南)呼ぶ
float device_add(float first, float second) {
    first = flush_subnormal(first);  // cpu_flush_subnormals が false なら何もしない
    second = flush_subnormal(second);
    double sum = static_cast<double>(first) + second;  // どちらかが 0 なら、そろえる必要はない(このままでちょうどの和)
    if (first != 0.0f && second != 0.0f) {
        int first_exponent = 0;
        int second_exponent = 0;
        std::frexp(first, &first_exponent);
        std::frexp(second, &second_exponent);
        const bool first_is_larger = first_exponent >= second_exponent;
        const double unit = std::ldexp(1.0, (first_is_larger ? first_exponent : second_exponent) - 11);  // 小さい方をそろえる単位
        const double larger = first_is_larger ? first : second;
        const double smaller = first_is_larger ? second : first;
        sum = larger + std::round(smaller / unit) * unit;
    }
    if (sum == 0.0) {
        return 0.0f;
    }
    int exponent = 0;
    const double mantissa = std::frexp(sum, &exponent);  // sum = mantissa × 2^exponent(0.5 ≤ |mantissa| < 1)
    return flush_subnormal(static_cast<float>(std::ldexp(std::round(mantissa * 256.0) / 256.0, exponent)));  // 仮数を 8 ビットに、0 から遠い方へ丸める
}

// write_value_file:正解または不合格の結果を、ヘッダ + パラメータのファイルの中身 + 値の形でファイルに書く(同じ名前があれば上書き)
// 方法:SPEC_COMMON.md の 6 章「ファイルの中身の並び」のとおり、uint32_t 9 個のヘッダ、parameter_text のバイト、values の bf16 を順に書く。
//   file.write はバイト(char)の並びしか受け取らないので、reinterpret_cast で「ただのバイトの並び」として渡す
// 位置づけ:【9-3】で正解を保存する(parameter_text は空)のと、【9-4】で不合格の結果を保存する(parameter_text は params.json の中身)のに使う。
//   書けたら true、書けなかったら false を返す
bool write_value_file(const std::string& path, uint32_t grid_x, uint32_t grid_y, uint32_t random_seed, uint32_t iteration_count, uint32_t environment, const std::string& parameter_text, const std::vector<uint16_t>& values) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);  // バイトのまま書く。前の中身は消す(trunc)
    if (!file) {
        return false;
    }
    const uint32_t header[9] = {file_magic, spec_version, grid_x, grid_y, random_seed, iteration_count, environment, static_cast<uint32_t>(values.size()), static_cast<uint32_t>(parameter_text.size())};
    file.write(reinterpret_cast<const char*>(header), sizeof(header));
    file.write(parameter_text.data(), static_cast<std::streamsize>(parameter_text.size()));
    file.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(uint16_t)));
    file.close();  // 残りを書き出して閉じる(閉じる前に確かめると、最後の書き出しの失敗を見落とす)
    return !file.fail();
}

// print_l1_overflow_result:1 コアの L1 に入りきらないときの [result] の行を表示する(終了コード 4 の前に呼ぶ)
// 方法:ふつうの [result] の行(【手順 10】)と同じ項目を並べ、測らなかった値・確かめなかった値は null、checked は false にする。
//   後ろに error・used_l1_bytes・available_l1_bytes を足す。available_l1_bytes は、デバイスを開く前なら null
//   proposal1 の項目(diamond_levels・h など)は extra_fields で受け取り、最後に足す(update は、同じ名前があれば置き換え、なければ足す)
// 位置づけ:【1-5】(デバイスを開く前。上限で判断)と【3b-1】(デバイスを開いた後。本当の使える量で判断)
void print_l1_overflow_result(uint32_t nx, uint32_t ny, uint32_t iterations, uint32_t seed, uint32_t cores_x, uint32_t cores_y, std::size_t used_l1_bytes, const nlohmann::json& available_l1_bytes, const nlohmann::json& extra_fields) {
    const nlohmann::json result_line = {
        {"nx", nx}, {"ny", ny}, {"iterations", iterations}, {"seed", seed},
        {"measured_seconds", nullptr}, {"preparation_seconds", nullptr}, {"updates_per_second", nullptr},
        {"cores_x", cores_x}, {"cores_y", cores_y}, {"cores", cores_x * cores_y},
        {"passed", nullptr}, {"checked", false}, {"mismatches", nullptr}, {"points", static_cast<std::size_t>(nx) * ny},
        {"environment", std::getenv("TT_METAL_SIMULATOR") != nullptr ? "sim" : "machine"},
        {"error", "L1 に入りきらない"}, {"used_l1_bytes", used_l1_bytes}, {"available_l1_bytes", available_l1_bytes}};
    nlohmann::json full_line = result_line;
    full_line.update(extra_fields);  // proposal1 の項目を足す
    std::printf("[result] %s\n", full_line.dump().c_str());
}

// ================================================================ main
// main:パラメータを読み、デバイスで Jacobi 法を時空間タイリング(h 段ずつ)で反復回数だけ行い、結果が正解とビットまで同じか確かめる
// 方法:ファイルの先頭の「処理の流れ」の【手順 1〜10】を、上から順に行う
int main(int argc, char** argv) {

// ================================================================ 【手順 1】パラメータのファイル(JSON)を読んで確かめ、分け方と h を決める
// - 引数がないことを確かめる(パラメータのファイルの名前を引数で求めてはいけない。SPEC_COMMON.md の 1 章。引数があれば使い方を表示して終了コード 3)
// - このフォルダの params.json を読む(場所は KERNEL_DIR "../params.json"。KERNEL_DIR はこのフォルダの kernels/ の絶対パス。SPEC.md の 6.6)
//   開けなければ、読もうとしたパスを表示して終了コード 3。中身(文字列のまま)は、不合格の結果のファイルのヘッダに書くので取っておく
//   別の設定で動かすときは、params/ の中の例を params.json に写す
// - JSON を読み、項目が nx、ny、iterations、seed と proposal1 の 4 つ(diamond_levels、halo_unit、corner_route、diamond_grid。SPEC.md の 2 章)だけかを確かめる
// - nx、ny:32 の倍数で 32 以上(2026-12-08 に決めた。SPEC_COMMON.md の 3 章)。iterations:1 以上。seed:0 以上 2³² 未満。型も確かめる
// - ここで止めるときは、デバイスを開く前に止める(SPEC_COMMON.md の 3 章)
// 後:Nx・Ny は【手順 2】【手順 3b】、iterations は【手順 3b】(実行時引数)、seed は【手順 2】とファイルの名前で使う、ファイルの中身は【手順 9】で使う
    // ---- 【1-1】引数がないことを確かめる
    if (argc != 1) {
        std::printf("使い方: %s(引数は取らない。パラメータは %s を読む)\n", argv[0], KERNEL_DIR "../params.json");
        return 3;
    }
    // ---- 【1-2】params.json を文字列として読む
    const std::string parameter_path = KERNEL_DIR "../params.json";
    std::string parameter_text;  // ファイルの中身(【手順 9】で、不合格の結果のファイルのヘッダに書く)
    {
        std::ifstream file(parameter_path);
        if (!file) {
            std::printf("エラー: パラメータのファイル %s を開けません\n", parameter_path.c_str());
            return 3;
        }
        std::stringstream contents;
        contents << file.rdbuf();  // ファイルの中身を全部読む
        parameter_text = contents.str();
    }
    // ---- 【1-3】JSON として読み、4 つの項目を確かめる
    std::string diamond_levels_text;  // diamond_levels(文字列のまま。ファイルの名前と [result] に使う)
    bool levels_negative = false;     // diamond_levels の先頭に - があるか("-0"・"-k")
    uint32_t levels_number = 0;       // diamond_levels の数字の部分(k)
    std::string halo_unit;            // halo_unit("face" か "tile"。書いてなければ空)
    std::string corner_route;         // corner_route("direct" か "relay"。書いてなければ空)
    std::string diamond_grid;         // diamond_grid("box"・"block"・"block_shifted"。書いてなければ空。いまは使わない)
    uint32_t nx = 0, ny = 0, iterations = 0, seed = 0;  // 格子の内部の横・縦の点の数、反復回数、乱数のシード
    {
        nlohmann::json parameters;
        try {
            parameters = nlohmann::json::parse(parameter_text);
        } catch (const nlohmann::json::parse_error& error) {  // JSON として読めない(書き間違い)
            std::printf("エラー: %s は JSON として読めません(%s)\n", parameter_path.c_str(), error.what());
            return 3;
        }
        // 配列 [ {...}, {...}, ... ] なら、先頭の 1 組だけを使う(残りの組は run_params.sh が 1 組ずつ先頭にして動かす。SPEC_COMMON.md の 3 章)
        if (parameters.is_array()) {
            if (parameters.empty()) {
                std::printf("エラー: パラメータのファイルの配列が空です(動かす組が残っていません)\n");
                return 3;
            }
            parameters = nlohmann::json(parameters[0]);  // 先頭の組(コピーしてから入れ替える)
            parameter_text = parameters.dump();          // 不合格の結果のファイルのヘッダには、動かした組だけを書く
        }
        if (!parameters.is_object()) {
            std::printf("エラー: パラメータのファイルは { ... } か、その配列 [ { ... }, ... ] の形にしてください\n");
            return 3;
        }
        // 知らない名前の項目はエラー(書き間違いに気づくため)
        const std::set<std::string> known_names = {"nx", "ny", "iterations", "seed", "diamond_levels", "halo_unit", "corner_route", "diamond_grid"};
        for (const auto& item : parameters.items()) {
            if (known_names.count(item.key()) == 0) {
                std::printf("エラー: 知らない項目 \"%s\" があります(使えるのは nx、ny、iterations、seed、diamond_levels、halo_unit、corner_route、diamond_grid)\n", item.key().c_str());
                return 3;
            }
        }
        // 4 つの項目を読む:あるか、整数か、0 以上 2^32 未満か(負の数も見分けられるよう、いったん int64_t で受ける)
        const char* names[4] = {"nx", "ny", "iterations", "seed"};
        uint32_t* destinations[4] = {&nx, &ny, &iterations, &seed};
        for (int index = 0; index < 4; index++) {
            if (!parameters.contains(names[index])) {
                std::printf("エラー: 項目 \"%s\" がありません\n", names[index]);
                return 3;
            }
            const nlohmann::json& value = parameters[names[index]];
            if (!value.is_number_integer() || value.get<int64_t>() < 0 || value.get<int64_t>() > 0xffffffffLL) {
                std::printf("エラー: 項目 \"%s\" は 0 以上 2^32 未満の整数にしてください\n", names[index]);
                return 3;
            }
            *destinations[index] = static_cast<uint32_t>(value.get<int64_t>());
        }
        // diamond_levels:必ず要る。文字列で、^-?[0-9]+$ の形(SPEC.md の 2 章。-0 と 0 を区別するため、数ではなく文字列にしてある)
        if (!parameters.contains("diamond_levels") || !parameters["diamond_levels"].is_string()) {
            std::printf("エラー: 項目 \"diamond_levels\" を文字列で書いてください(例:\"0\"、\"16\"、\"-0\"、\"-4\")\n");
            return 3;
        }
        diamond_levels_text = parameters["diamond_levels"].get<std::string>();
        levels_negative = !diamond_levels_text.empty() && diamond_levels_text[0] == '-';
        const std::string digits = levels_negative ? diamond_levels_text.substr(1) : diamond_levels_text;  // 数字の部分
        // 数字が 1〜9 桁で、数字以外を含まないこと(10 桁以上は 32 ビットに入らないことがあるので、ここで止める。H はそれよりずっと小さい)
        bool digits_valid = !digits.empty() && digits.size() <= 9;
        for (const char character : digits) {
            if (character < '0' || character > '9') {
                digits_valid = false;
            }
        }
        if (!digits_valid) {
            std::printf("エラー: 項目 \"diamond_levels\" は、数字か「- と数字」の文字列にしてください(いまは \"%s\")\n", diamond_levels_text.c_str());
            return 3;
        }
        levels_number = static_cast<uint32_t>(std::stoul(digits));  // 文字列を数にする(stoul。上で数字だけと確かめてある)
        // halo_unit・corner_route・diamond_grid:書いてあれば、文字列で、決まった値のどれかであること(要るのに無いかは【1-4】【1-5】で確かめる)
        const char* string_names[3] = {"halo_unit", "corner_route", "diamond_grid"};
        std::string* string_destinations[3] = {&halo_unit, &corner_route, &diamond_grid};
        const std::set<std::string> allowed_values[3] = {{"face", "tile"}, {"direct", "relay"}, {"box", "block", "block_shifted"}};
        for (int index = 0; index < 3; index++) {
            if (!parameters.contains(string_names[index])) {
                continue;  // 書いてない(空のまま)
            }
            const nlohmann::json& value = parameters[string_names[index]];
            if (!value.is_string() || allowed_values[index].count(value.get<std::string>()) == 0) {
                std::printf("エラー: 項目 \"%s\" の値が正しくありません(SPEC.md の 2 章)\n", string_names[index]);
                return 3;
            }
            *string_destinations[index] = value.get<std::string>();
        }
    }
    // ---- 【1-4】値の決まりを確かめて、表示する(nx・ny は 32 の倍数で 32 以上。iterations は 1 以上。seed は上で確かめた)
    if (nx < 32 || ny < 32 || nx % 32 != 0 || ny % 32 != 0) {  // % は割った余り。32 で割り切れないなら 32 の倍数でない
        std::printf("エラー: nx・ny は 32 の倍数(32 以上)にしてください(nx = %u、ny = %u)\n", nx, ny);
        return 3;
    }
    if (iterations < 1) {
        std::printf("エラー: iterations は 1 以上にしてください(iterations = %u)\n", iterations);
        return 3;
    }
    // 段階 1 で作っていないもの(SPEC.md の 8.3)。ダイヤモンド "-0" と、halo_unit "face"、corner_route "relay"
    if (levels_negative && levels_number == 0) {
        std::printf("エラー: diamond_levels \"-0\"(ダイヤモンド)は、まだ作っていません(SPEC.md の 8.3)\n");
        return 3;
    }
    if (halo_unit.empty()) {
        halo_unit = "tile";  // proposal1-and-3・proposal2 だけ:書いてなければ "tile"(作ってあるのは "tile" だけ。このフォルダの params.json には書いていない)
    }
    if (halo_unit == "face" || corner_route == "relay") {
        std::printf("エラー: halo_unit \"face\" と corner_route \"relay\" は、まだ作っていません(SPEC.md の 8.3。いまは \"tile\" と \"direct\")\n");
        return 3;
    }
    std::printf("[proposal2_diamond_a] パラメータ(%s):格子 %u × %u、反復 %u 回、seed %u、diamond_levels \"%s\"、halo_unit \"%s\"、corner_route \"%s\"\n", parameter_path.c_str(), nx, ny, iterations, seed, diamond_levels_text.c_str(), halo_unit.c_str(), corner_route.empty() ? "(なし)" : corner_route.c_str());
    // ---- 【1-5】分け方と h を決め、L1 に入らないことがはっきりしている格子は、ここで止める(どれもデバイスを開く前。SPEC.md の 8.12)
    //      - タイルの数 TXall = Nx ÷ 32、TYall = Ny ÷ 32(このあとずっと使う)
    //      - 横 11・縦 10 に分ける(SPEC.md の 3 章。デバイスの格子によらない):TX = ⌈TXall ÷ 11⌉、CX = ⌈TXall ÷ TX⌉、TY・CY も同じ。
    //        TXall ≤ 11 なら TX = 1、CX = TXall になる(例:32 タイルを 3 ずつなら 11 コア、22 タイルを 3 ずつなら 8 コア。10 行すべては使わない)
    //      - H と h を決める(SPEC.md の 3 章):h の範囲の外や、h ≥ 2 で corner_route が無ければ終了コード 3。HT・フェーズの数 P・最後のフェーズの段の数を求める
    //      - 使う量(SPEC.md の 8.4):計算する場所 A・B と受け取る場所 0・1 と、ほかの CB 9 ページ。1 ページ = 1 タイル = 2048 バイト。全コアで同じ大きさに作るので、どのコアでも同じ量になる
    //      - 使う量が L1 の上限(l1_upper_bound_bytes)を超えれば、デバイスを開かずに [result] の行を表示して終了コード 4
    //        (【手順 2】で格子の大きさの入れ物を作る前に止める。大きすぎる格子で、メモリが足りずに落ちないように)。
    //        本当に使える量(上限より少し小さい)と比べるのは、デバイスを開いた後の【3b-1】
    const uint32_t tiles_x = nx / 32;  // TXall:格子の横のタイルの数(nx は 32 の倍数)
    const uint32_t tiles_y = ny / 32;  // TYall:格子の縦のタイルの数
    const uint32_t tiles_per_core_x = (tiles_x + partition_columns - 1) / partition_columns;  // TX:1 コアが受け持つ横のタイルの数(端の塊はこれより小さいことがある)
    const uint32_t tiles_per_core_y = (tiles_y + partition_rows - 1) / partition_rows;        // TY:1 コアが受け持つ縦のタイルの数
    const uint32_t cores_used_x = (tiles_x + tiles_per_core_x - 1) / tiles_per_core_x;        // CX:使うコアの横の数
    const uint32_t cores_used_y = (tiles_y + tiles_per_core_y - 1) / tiles_per_core_y;        // CY:使うコアの縦の数
    // 端の塊(いちばん東の列・いちばん南の行のコア)の大きさ:前のコアが TX ずつ取った残り(1 以上 TX 以下になる)
    const uint32_t last_block_tiles_x = tiles_x - (cores_used_x - 1) * tiles_per_core_x;
    const uint32_t last_block_tiles_y = tiles_y - (cores_used_y - 1) * tiles_per_core_y;
    // H:いちばん小さい塊の短い辺の点の数の半分(SPEC.md の 3 章)。塊は TX × TY、端の列は端の塊の横 × TY、端の行は TX × 端の塊の縦なので、4 つの小さい方
    const uint32_t smallest_block_tiles = std::min({tiles_per_core_x, tiles_per_core_y, last_block_tiles_x, last_block_tiles_y});
    const uint32_t max_levels = smallest_block_tiles * 32 / 2;  // H
    // h(ブロッキングの段数):"0" → 1、"k" → k(1 ≤ k ≤ max(H, 反復回数))、"-k" → H − k(1 ≤ k ≤ H − 1)
    //   ("k" の上限は、2026-12-14 に H から max(H, 反復回数) にした。h > H ではのりしろが隣の隣のコアまで届くが、送る相手を全コアに広げて扱う。SPEC.md の 3 章。
    //    h を大きくすると L1 を多く使うので、入らなければ下で終了コード 4)
    const uint32_t trapezoid_limit = std::max(max_levels, iterations);  // "k" の上限
    uint32_t levels = 0;  // h
    if (!levels_negative && levels_number == 0) {
        levels = 1;  // "0":時間方向にまとめない(毎反復やり取りする)
    } else if (!levels_negative && levels_number <= trapezoid_limit) {
        levels = levels_number;  // "k":高さ k の台形
    } else if (levels_negative && levels_number <= max_levels - 1) {
        levels = max_levels - levels_number;  // "-k":ダイヤモンドから最後の k 段を除いた台形(高さ H − k)
    } else {
        std::printf("エラー: diamond_levels \"%s\" が範囲の外です(この格子では H = %u。\"k\" は 1〜%u(H と反復回数の大きい方)、\"-k\" は 1〜H − 1)\n", diamond_levels_text.c_str(), max_levels, trapezoid_limit);
        return 3;
    }
    if (levels >= 2 && corner_route.empty()) {
        corner_route = "direct";  // proposal1-and-3・proposal2 だけ:書いてなければ "direct"(作ってあるのは "direct" だけ)
    }
    // proposal2_diamond_a:h の上限 L より大きい h はエラー(終了コード 3)。U の幅が、両側に線があれば 2h 以上、片側(格子の端)なら h 以上でないと、
    //   となりの D どうしが重なる(region.h の diamond_valid。フェーズの偶奇の両方の線で確かめる)。塊が k × k タイルなら L = 16k
    const Axis grid_axis_x = {static_cast<int32_t>(tiles_per_core_x), static_cast<int32_t>(tiles_x), static_cast<int32_t>(cores_used_x)};  // 横の分け方(かけらの式に渡す)
    const Axis grid_axis_y = {static_cast<int32_t>(tiles_per_core_y), static_cast<int32_t>(tiles_y), static_cast<int32_t>(cores_used_y)};  // 縦の分け方
    if (!diamond_valid(grid_axis_x, static_cast<int32_t>(levels)) || !diamond_valid(grid_axis_y, static_cast<int32_t>(levels))) {
        std::printf("エラー: h = %u は上限を越えています(この格子・分け方で使える h は 1〜%d。ダイヤモンドのかけらが重ならない段まで)\n", levels,
                    std::min(diamond_max_levels(grid_axis_x), diamond_max_levels(grid_axis_y)));
        return 3;
    }
    // M:塊のまわりに持つタイルの数(proposal1-and-3 の HT の代わり。自分が計算するかけらと、その 1 点外側が入るだけ。奇数のフェーズの UU は塊の真ん中から隣の塊の真ん中までなので、約 k ÷ 2 + 1)
    const uint32_t halo_tiles = static_cast<uint32_t>(std::max(diamond_margin_tiles(grid_axis_x, static_cast<int32_t>(levels)), diamond_margin_tiles(grid_axis_y, static_cast<int32_t>(levels))));
    const uint32_t phase_count = (iterations + levels - 1) / levels;      // P:フェーズの数
    const uint32_t last_phase_levels = iterations - (phase_count - 1) * levels;  // 最後のフェーズの段の数(ほかは h)
    // 使う量(SPEC.md の 8.4):計算する場所 A・B と、ほかの CB 23 ページ(proposal1_and_3:北・南・u・西隣・東隣が 2 ページずつで 10、
    //   西・東・0.25・合図が 1 ページずつで 4、行列 4 ページ、境界のタイル 2 ページ、結果 2 ページ。proposal2_diamond_a は、受け取る場所 c_7(下の receive_pages ページ)を足し、受け取る場所 0・1 はない)
    const uint32_t area_tiles = (tiles_per_core_x + 2 * halo_tiles) * (tiles_per_core_y + 2 * halo_tiles);  // 計算する場所 1 つのタイルの数
    // 受け取る場所(c_7)のページの数(2026-12-21 に _A を「送信」にしたときに足し、同じ日に小さくした):相手が、一部だけ重なるタイルのうち列が面の途中で切れる面の行を、
    //   A・B の順に書き込む場所。全部のコア・フェーズの偶奇・段の数(h と最後のフェーズの段の数)・かけらの種類で、書き込まれるバイト数(region.h の staged_bytes_before)の
    //   いちばん大きい値を、2048 バイトのページに切り上げた数(1 ページ以上)
    uint32_t receive_pages = 1;
    for (uint32_t cy = 0; cy < cores_used_y; cy++) {
        for (uint32_t cx = 0; cx < cores_used_x; cx++) {
            for (int32_t parity = 0; parity < 2; parity++) {
                for (const uint32_t phase_levels : {levels, last_phase_levels}) {
                    for (int32_t kind = 0; kind < 4; kind++) {
                        const int32_t bytes = staged_bytes_before(grid_axis_x, grid_axis_y, static_cast<int32_t>(cx), static_cast<int32_t>(cy), static_cast<int32_t>(halo_tiles), parity,
                                                                  static_cast<int32_t>(phase_levels), (kind & 1) != 0, (kind & 2) != 0, -1, -1);
                        receive_pages = std::max(receive_pages, static_cast<uint32_t>((bytes + 2047) / 2048));
                    }
                }
            }
        }
    }
    const std::size_t used_l1_bytes = (2 * static_cast<std::size_t>(area_tiles) + 24 + receive_pages) * 2048;  // バイト数は大きくなりうるので std::size_t で数える(ほかの CB 22 ページ + 受け取る場所)
    // [result] の行に足す proposal1 の項目(L1 に入らないときの行にも足す)
    const nlohmann::json proposal_fields = {
        {"diamond_levels", diamond_levels_text}, {"halo_unit", halo_unit}, {"corner_route", corner_route.empty() ? nlohmann::json(nullptr) : nlohmann::json(corner_route)},
        {"levels", levels}, {"max_levels", max_levels}, {"halo_tiles", halo_tiles}, {"phases", phase_count}, {"receive_pages", receive_pages}};
    if (used_l1_bytes > l1_upper_bound_bytes) {
        std::printf("エラー: 1 コアの L1 に入りきりません(使う量 %zu バイト、L1 の上限 %zu バイト。格子か h を小さくしてください)\n", used_l1_bytes,
                    l1_upper_bound_bytes);
        print_l1_overflow_result(nx, ny, iterations, seed, cores_used_x, cores_used_y, used_l1_bytes, nullptr, proposal_fields);  // 使える量は、デバイスを開いていないので null
        return 4;
    }

// ================================================================ 【手順 2】初期値を作り、タイル形式に並べ替える
// 後:行優先の値は【手順 9】の CPU の計算、タイル形式の値は【手順 5】で DRAM に書くのに使う
// ---- 【2-1】初期値を作る(タイルの数 TXall・TYall は【1-5】で求めた)
//      - std::mt19937(seed) と uniform_real_distribution<float>(0, 1) で、Nx × Ny 個の値を行優先の順に作る
//      - 最も近い bf16 に丸めて(ちょうど中間なら偶数の方。関数の節の候補)、uint16_t の入れ物に入れる
    std::mt19937 engine(seed);
    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
    std::vector<uint16_t> initial_values(static_cast<std::size_t>(nx) * ny);  // 行優先(大きな格子でもあふれないよう、size_t で掛ける)
    for (uint32_t y = 0; y < ny; y++) {
        for (uint32_t x = 0; x < nx; x++) {
            float value = uniform(engine);
            // 最も近い bf16 に丸めて、uint16_t の入れ物に入れる
            initial_values[static_cast<std::size_t>(y) * nx + x] = float_to_bf16(value);
        }
    }
// ---- 【2-2】タイル形式に並べ替える(tilize)
//      - 入れ物は TXall × TYall × 1024 個で、0 で埋めておく(はみ出しは 0 のまま残る)
//      - 格子の点 (x, y) ごとに:ページ = (y ÷ 32) × TXall + (x ÷ 32)、タイルの中の行 r = y mod 32・列 c = x mod 32、
//        面 = (r ÷ 16) × 2 + (c ÷ 16)、面の中 = (r mod 16) × 16 + (c mod 16) として、「ページ × 1024 + 面 × 256 + 面の中」に入れる
//      - 【手順 9】の untilize は、同じ式で逆向きに取り出す
    std::vector<uint16_t> tiled_values(static_cast<std::size_t>(tiles_x) * tiles_y * 1024, 0);  // タイル形式(大きな格子でもあふれないよう、size_t で掛ける)。はみ出しは 0 のまま
    for (uint32_t y = 0; y < ny; y++) {
        for (uint32_t x = 0; x < nx; x++) {
            const uint32_t tile_column = x / 32;  // この点が入るタイルの列(格子の左から何番目のタイルか)
            const uint32_t tile_row = y / 32;     // この点が入るタイルの行(格子の上から何番目のタイルか)
            const std::size_t page = static_cast<std::size_t>(tile_row * tiles_x + tile_column);  // この点が入るページの番号(タイルを行優先に数えた番号)
            const uint32_t row_in_tile = y % 32; // タイルの中の行
            const uint32_t col_in_tile = x % 32; // タイルの中の列
            const uint32_t face = (row_in_tile / 16) * 2 + (col_in_tile / 16); // 面の番号
            const uint32_t index_in_page = face * 256 + (row_in_tile % 16) * 16 + (col_in_tile % 16); // ページ(タイル)の中の位置(0〜1023)
            const std::size_t index_in_tile = page * 1024 + index_in_page; // タイル形式の入れ物(tiled_values)の中の位置
            tiled_values[index_in_tile] = initial_values[static_cast<std::size_t>(y) * nx + x];
        }
    }

// ================================================================ 【手順 3a】デバイスを開く(ここから「準備の時間」を測る)
//      - 準備の時間の計測を始める(std::chrono::steady_clock::now())
//      - distributed::MeshDevice::create_unit_mesh(0) で開き、コマンドキュー(mesh_command_queue())を取る
    const auto preparation_start_time = std::chrono::steady_clock::now();

    std::shared_ptr<distributed::MeshDevice> mesh_device = distributed::MeshDevice::create_unit_mesh(0);
    distributed::MeshCommandQueue& command_queue = mesh_device->mesh_command_queue();

// ================================================================ 【手順 3b】コアの格子と L1 を確かめ、プログラムを用意する(分け方は【1-5】で決めた)
// ---- 【3b-1】デバイスのコアの格子と、L1 に入るかを確かめる(分け方は【1-5】で決めた)
//      - 使えるコアの格子(compute_with_storage_grid_size()。p150a は 11 × 10)が 11 × 10 より小さければ、デバイスを閉じて終了コード 1
//      - 使える量:l1_size_per_core() − allocator()->get_base_allocator_addr(HalMemType::L1)。入らなければ、[result] の行を表示し、デバイスを閉じて終了コード 4
    const CoreCoord usable_cores = mesh_device->compute_with_storage_grid_size();     // 使えるコアの格子(論理座標の大きさ)
    if (usable_cores.x < partition_columns || usable_cores.y < partition_rows) {
        std::printf("エラー: デバイスの使えるコアの格子 %zu × %zu が、分け方の %u × %u より小さい\n", usable_cores.x, usable_cores.y, partition_columns,
                    partition_rows);
        mesh_device->close();  // デバイスを開いた後なので、閉じてから終える
        return 1;
    }
    // 使える量:L1 全体から、tt-metal(ファームウェアなど)が使う先頭の部分を除いた量。
    //   allocator() は、デバイスのメモリの割り当てを受け持つもの。get_base_allocator_addr は、割り当てに使える場所の始まりのアドレス
    // 使える量(A と同じ式)。時間の内訳を書く場所(timing_slots × 8 バイト)の分を引いておく(計測用)
    const std::size_t available_l1_bytes = mesh_device->l1_size_per_core() - mesh_device->allocator()->get_base_allocator_addr(HalMemType::L1) - (measure_device_time ? timing_slots * 8 : 0);
    if (used_l1_bytes > available_l1_bytes) {
        std::printf("エラー: 1 コアの L1 に入りきりません(使う量 %zu バイト、使える量 %zu バイト。格子を小さくしてください)\n", used_l1_bytes,
                    available_l1_bytes);
        // 大きすぎたことも結果として残せるよう、[result] の行を表示する(run_params.sh が result.json に足して、次の組に進む。SPEC_COMMON.md の 7 章)
        print_l1_overflow_result(nx, ny, iterations, seed, cores_used_x, cores_used_y, used_l1_bytes, available_l1_bytes, proposal_fields);
        mesh_device->close();  // デバイスを開いた後なので、閉じてから終える
        return 4;
    }
    // 時間の内訳を書く L1 の場所(measure_device_time のとき。reference_machine_time と同じ)。L1 のバッファを「L1 のバンクの数 × timing_slots × 8 バイト」で作ると、
    //   どのバンク(コア)にも timing_slots × 8 バイトずつ、同じ場所が確保される(CB とは重ならない)。カーネルは、測った値を最後にここへ書く
    std::shared_ptr<distributed::MeshBuffer> timing_buffer;  // 確保したままにしておく(消すと、その場所が別のものに使われる)
    uint32_t timing_address = 0;  // 各コアの L1 の中の、書く場所(全コアで同じであることを、下で確かめる)
    if (measure_device_time) {
        const uint32_t l1_bank_count = mesh_device->allocator()->get_num_banks(BufferType::L1);
        distributed::DeviceLocalBufferConfig timing_page_config{.page_size = timing_slots * 8, .buffer_type = BufferType::L1};
        distributed::ReplicatedBufferConfig timing_size_config{.size = static_cast<std::size_t>(l1_bank_count) * timing_slots * 8};
        timing_buffer = distributed::MeshBuffer::create(timing_size_config, timing_page_config, mesh_device.get());
        // コア (i, j) の書く場所 = バッファのアドレス + そのコアのバンクのずれ。全コアで同じなら、共通の実行時引数 1 つで渡せる
        for (uint32_t j = 0; j < cores_used_y; j++) {
            for (uint32_t i = 0; i < cores_used_x; i++) {
                const uint32_t bank = mesh_device->allocator()->get_bank_ids_from_logical_core(BufferType::L1, CoreCoord{i, j})[0];
                const uint32_t address = static_cast<uint32_t>(timing_buffer->address() + mesh_device->allocator()->get_bank_offset(BufferType::L1, bank));
                if (i == 0 && j == 0) {
                    timing_address = address;
                } else if (address != timing_address) {
                    std::printf("エラー: 時間の内訳を書く L1 の場所が、コアによって違います(measure_device_time を false にしてください)\n");
                    mesh_device->close();
                    return 1;
                }
            }
        }
    }
    // カーネルに渡す defines:測るときだけ MEASURE_TIME を定義する(定義しなければ、カーネルの測るコードはコンパイルされない)
    const std::map<std::string, std::string> kernel_defines =
        measure_device_time ? std::map<std::string, std::string>{{"MEASURE_TIME", "1"}} : std::map<std::string, std::string>{};
// ---- 【3b-2】DRAM のバッファを作る(1 ページ = 1 タイル = 2048 バイト。MeshBuffer::create)
//      - 入力(TXall × TYall ページ)、出力(入力と別。同じ大きさ。SPEC.md の 6.1)、0.25 のタイル(1 ページ)
//      - 0.25 のタイルには、ここで 0.25(bf16)を 1024 個書いておく(【手順 3c】の起動で reader が読むので、計測の前に要る)
//      - 定数のタイル(proposal1-and-3・proposal2 だけ。6 ページ):ページ 0〜3 が行列 P・Pᵀ・Q・Qᵀ、ページ 4 が西の境界のタイル(全部 1.0)、ページ 5 がほかの境界のタイル(全部 0)。
//        0.25 のタイルと同じく、ここで書いておく(../../proposal3_sim/proposal3.md の 3 章・4.1)
    distributed::DeviceLocalBufferConfig input_dram_buffer_config{.page_size =2048, .buffer_type = BufferType::DRAM};
    distributed::ReplicatedBufferConfig input_buffer_config{.size = static_cast<std::size_t>(tiles_x) * tiles_y * 2048};

    // バッファは const にしない(EnqueueWriteMeshBuffer・EnqueueReadMeshBuffer が、const の付いていないものしか受け取らない)
    std::shared_ptr<distributed::MeshBuffer> input_buffer = distributed::MeshBuffer::create(input_buffer_config, input_dram_buffer_config, mesh_device.get());   // 入力(初期値)。【手順 5】で書く
    std::shared_ptr<distributed::MeshBuffer> output_buffer = distributed::MeshBuffer::create(input_buffer_config, input_dram_buffer_config, mesh_device.get());  // 出力(結果)。入力と同じ大きさ・同じページの設定。【手順 7】で読む

    // 0.25 のタイル:1 ページ(2048 バイト)だけなので、全体の大きさの設定を別に作る(ページの設定は入力と同じ)
    distributed::ReplicatedBufferConfig quarter_buffer_config{.size = 2048};
    std::shared_ptr<distributed::MeshBuffer> quarter_buffer = distributed::MeshBuffer::create(quarter_buffer_config, input_dram_buffer_config, mesh_device.get());

    std::vector<uint16_t> quater_vector(1024, float_to_bf16(0.25f));  // 0.25 のタイル。bf16 に丸める
    distributed::EnqueueWriteMeshBuffer(command_queue, quarter_buffer, quater_vector, true);  // 書き終わるまで待つ(true)

    // 定数のタイル(proposal1-and-3・proposal2 だけ。proposal3_fix_buffered と同じ):6 ページ。行列の要素 (行 i、列 j) は、ページの中の「面 × 256 + (i mod 16) × 16 + (j mod 16)」番目(面 = (i ÷ 16) × 2 + (j ÷ 16)。【2-2】と同じ式)
    distributed::ReplicatedBufferConfig constant_buffer_config{.size = 6 * 2048};
    std::shared_ptr<distributed::MeshBuffer> constant_buffer = distributed::MeshBuffer::create(constant_buffer_config, input_dram_buffer_config, mesh_device.get());
    const uint16_t one_bf16 = float_to_bf16(1.0f);  // 1.0 の bf16(0x3F80)
    std::vector<uint16_t> constant_values(6 * 1024, 0);  // 6 ページ分。0 で埋めておき、1.0 の位置だけ書く
    // set_one:ページ page の行列の要素 (i, j) を 1.0 にする(ここでしか使わないので、ラムダ(その場で作る名前のない関数)にする)
    auto set_one = [&](uint32_t page, uint32_t i, uint32_t j) {
        const uint32_t face = (i / 16) * 2 + (j / 16);  // 面の番号
        constant_values[page * 1024 + face * 256 + (i % 16) * 16 + (j % 16)] = one_bf16;
    };
    // 東西の行列(u の右から掛ける。列がずれる)
    for (uint32_t i = 0; i < 31; i++) {
        set_one(0, i, i + 1);  // ページ 0:西ずらし = P(対角のすぐ右上)。u × P で列が東へ 1 つずれ、各点に西の値が来る
        set_one(1, i + 1, i);  // ページ 1:東ずらし = Pᵀ(対角のすぐ左下)。u × Pᵀ で列が西へ 1 つずれ、各点に東の値が来る
    }
    set_one(2, 31, 0);  // ページ 2:西の端 = Q(左下の角)。西隣 × Q で、西隣の列 31 が列 0 に来る
    set_one(3, 0, 31);  // ページ 3:東の端 = Qᵀ(右上の角)。東隣 × Qᵀ で、東隣の列 0 が列 31 に来る
    for (uint32_t element = 0; element < 1024; element++) {
        constant_values[4 * 1024 + element] = one_bf16;  // ページ 4:西の境界のタイル(全部 1.0)。ページ 5(全部 0)は 0 のまま
    }
    distributed::EnqueueWriteMeshBuffer(command_queue, constant_buffer, constant_values, true);  // 書き終わるまで待つ(true)
// ---- 【3b-3】プログラムを作り、CB とセマフォを作る(使う CX × CY コアすべてに同じ設定で → どのコアでも同じ L1 アドレスになる)
//      - CreateProgram と、コアの範囲 CoreRange({0, 0}, {CX − 1, CY − 1})
//      - CB(SPEC.md の 8.4 の表):北・南 2 ページずつ、西・東・0.25・合図 1 ページずつ、結果 2 ページ、計算する場所 A・B (TX + 2HT) × (TY + 2HT) ページずつ、受け取る場所 0・1 2HT(TX + TY) + 4HT² ページずつ
//        proposal1-and-3・proposal2 だけ:u・西隣・東隣 2 ページずつ、行列 4 ページ、境界のタイル 2 ページ(proposal3_fix_buffered と同じ)。作業場所はない
//        reader → compute(北・南・u・西隣・東隣)を 2 ページにするのは、compute が今のタイルを計算している間に、reader が次のタイルを作れるようにするため(proposal3_fix_buffered と同じ)
//      - セマフォ(proposal2 だけ):proposal2_diamond_a では、かけらの種類の偶奇ごとの「書き終えた」(CreateSemaphore。初めの値 0。戻り値の ID を実行時引数で渡す)。全コアの同期の「着いた」「進め」は作らない
    Program program = CreateProgram();
    const tt::tt_metal::CoreRange all_cores({0, 0}, {cores_used_x - 1, cores_used_y - 1});  // 使うコアすべて(CX × CY)

    create_circular_buffer(program, all_cores, tt::CBIndex::c_0, 2);  // 北のタイル(reader → compute。reader が NoC で行を写して作る)
    create_circular_buffer(program, all_cores, tt::CBIndex::c_1, 2);  // 南のタイル
    create_circular_buffer(program, all_cores, tt::CBIndex::c_2, 2);  // 西のタイル(compute の中だけ:行列積の結果 → 足し算。2026-12-22 の math_fix で、タイル t − 1 と t の 2 ページ)
    create_circular_buffer(program, all_cores, tt::CBIndex::c_3, 2);  // 東のタイル(2 ページ。math_fix)
    create_circular_buffer(program, all_cores, tt::CBIndex::c_4, 1);  // 0.25 のタイル
    create_circular_buffer(program, all_cores, tt::CBIndex::c_5, 1);  // 段の合図(writer → reader。中身は使わない)
    create_circular_buffer(program, all_cores, tt::CBIndex::c_6, 2);  // u(計算するタイル。reader → compute)
    create_circular_buffer(program, all_cores, tt::CBIndex::c_7, receive_pages);  // 受け取る場所(相手の writer が、列が面の途中で切れる面の行を書き込む。proposal2_diamond_a だけ。2026-12-21 から)
    create_circular_buffer(program, all_cores, tt::CBIndex::c_8, 2);  // 西隣のタイル(reader → compute)
    create_circular_buffer(program, all_cores, tt::CBIndex::c_9, 2);  // 東隣のタイル(reader → compute)
    create_circular_buffer(program, all_cores, tt::CBIndex::c_10, 4);  // 行列 P・Pᵀ・Q・Qᵀ(reader が最初に置き、compute は最後まで pop しない)
    create_circular_buffer(program, all_cores, tt::CBIndex::c_11, 2);  // 境界のタイル(全部 1.0、全部 0。reader だけが写し元に使う)
    create_circular_buffer(program, all_cores, tt::CBIndex::c_16, 2);  // 結果(compute → writer)
    create_circular_buffer(program, all_cores, tt::CBIndex::c_24, area_tiles);  // 計算する場所 A
    create_circular_buffer(program, all_cores, tt::CBIndex::c_25, area_tiles);  // 計算する場所 B

    const uint32_t semaphore_written_0 = CreateSemaphore(program, all_cores, 0);  // 「届いた」(相手の writer が、かけらを送り終えたら +1。自分の writer が待つ)。初めの値 0(2026-12-21 から)
    const uint32_t semaphore_written_1 = CreateSemaphore(program, all_cores, 0);  // 「写し終えた」(相手の writer が、受け取ったかけらを写し終えたら +1。自分の writer が送る前に待つ)。初めの値 0
// ---- 【3b-4】カーネルを作る(コンパイル時引数の並びは SPEC.md の 8.11 の表)
//      - reader:TX、TY、TXall、TYall、h、HT と、入力・0.25・定数のタイルの TensorAccessorArgs(RISCV_0 と NoC 0)
//      - writer:TX、TY、TXall、TYall、CX、CY、h、HT と、出力の TensorAccessorArgs(RISCV_1 と NoC 1)
//      - compute:h、TX、TY、TXall、TYall(各段のタイルの数を、かけらの式で数えるのに使う。TX〜TYall は proposal2_diamond_a だけ)。HiFi4(reference と同じ)
    std::vector<uint32_t> reader_compile_args = {tiles_per_core_x, tiles_per_core_y, tiles_x, tiles_y, levels, halo_tiles};
    TensorAccessorArgs(*input_buffer).append_to(reader_compile_args);  // 入力の TensorAccessorArgs を追加
    TensorAccessorArgs(*quarter_buffer).append_to(reader_compile_args);  // 0.25の TensorAccessorArgs を追加
    TensorAccessorArgs(*constant_buffer).append_to(reader_compile_args);  // 定数のタイルの TensorAccessorArgs を追加(proposal1-and-3・proposal2 だけ)
    KernelHandle reader_kernel = CreateKernel(program, KERNEL_DIR "proposal2_diamond_a_reader.cpp", all_cores, DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = reader_compile_args, .defines = kernel_defines});  // reader:RISCV_0 と NoC 0

    std::vector<uint32_t> writer_compile_args = {tiles_per_core_x, tiles_per_core_y, tiles_x, tiles_y, cores_used_x, cores_used_y, levels, halo_tiles};
    TensorAccessorArgs(*output_buffer).append_to(writer_compile_args);  // 出力の TensorAccessorArgs を追加
    KernelHandle writer_kernel = CreateKernel(program, KERNEL_DIR "proposal2_diamond_a_writer.cpp", all_cores, DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = writer_compile_args, .defines = kernel_defines});  // writer:RISCV_1 と NoC 1(reader と別の NoC にして、取り合わないようにする)

    KernelHandle compute_kernel = CreateKernel(program, KERNEL_DIR "proposal2_diamond_a_kernel.cpp", all_cores, ComputeConfig{.math_fidelity = tt::tt_metal::MathFidelity::HiFi4, .compile_args = {levels, tiles_per_core_x, tiles_per_core_y, tiles_x, tiles_y}, .defines = kernel_defines});  // 掛け算を 4 回に分けて全部の桁を掛ける(いちばん正確。CPU の答えとビットまで合わせるため)
// ---- 【3b-5】実行時引数を設定し、MeshWorkload にまとめる
//      - 全コアの NoC 座標を求める(worker_core_from_logical_core。writer がかけらを読む持ち主と、「書き終えた」を +1 する相手)
//      - コア (i, j) ごとに、塊の実際の大きさ(横 min(TX, TXall − i × TX)、縦も同じ)と、北・南・西・東の隣があるか・隣 8 つの NoC 座標を求め、
//        3 つのカーネルの実行時引数を設定する(SetRuntimeArgs。並びは各カーネルのファイルの先頭の一覧と同じ)
//      - 反復回数は、全コアで同じ値なので共通の実行時引数にする(SetCommonRuntimeArgs。ここでは 0。【手順 3c】の書き換えがカーネルごとに 1 回で済む)
//      - MeshWorkload に add_program する(入れたあとのプログラムは workload.get_programs() で取れる)
    distributed::MeshWorkload workload;
    distributed::MeshCoordinateRange device_range = distributed::MeshCoordinateRange(mesh_device->shape());

    // ---- 全コアの NoC 座標を、行優先(コア (i, j) は j × CX + i 番目)に並べる。隣のコアの座標も、のりしろを送る相手も、ここから取る
    std::vector<CoreCoord> all_core_noc_coords;  // 全コアの NoC 座標を入れる
    for (uint32_t j = 0; j < cores_used_y; j++) {
        for (uint32_t i = 0; i < cores_used_x; i++) {
            CoreCoord logical_core = mesh_device->worker_core_from_logical_core({i, j});  // 論理座標 (i, j)(0, 1, 2… と並んだ番号)から、NoC で相手を指す座標(とびとびの番号)に変換する
            all_core_noc_coords.push_back(logical_core);
        }
    }

    // ---- バッファの DRAM のアドレス(64 ビットで返るが、DRAM のアドレスは 32 ビットに収まるので uint32_t に直して渡す)
    const uint32_t input_address = static_cast<uint32_t>(input_buffer->address());      // 入力(reader が読む)
    const uint32_t quarter_address = static_cast<uint32_t>(quarter_buffer->address());  // 0.25 のタイル(reader が読む)
    const uint32_t output_address = static_cast<uint32_t>(output_buffer->address());    // 出力(writer が書く)

    // ---- 共通の実行時引数(全コアで同じ値):番号 0 = 反復回数。ここでは 0(【手順 3c】の空の起動用)。【手順 3c】で本当の値に書き換える
    //      カーネルでは get_common_arg_val<uint32_t>(0) で読む
    const uint32_t constant_address = static_cast<uint32_t>(constant_buffer->address());  // 定数のタイル(reader が読む。proposal1-and-3・proposal2 だけ)
    SetCommonRuntimeArgs(program, reader_kernel, {0, timing_address, constant_address});  // 0 = 反復回数(ここでは 0)、1 = 時間の内訳を書く L1 の場所(計測用。全コアで同じ)、2 = 定数のタイルのアドレス(proposal1-and-3・proposal2 だけ)
    SetCommonRuntimeArgs(program, writer_kernel, {0, timing_address});  // 0 = 反復回数(ここでは 0)、1 = 時間の内訳を書く L1 の場所(計測用。全コアで同じ)
    SetCommonRuntimeArgs(program, compute_kernel, {0, timing_address});  // 0 = 反復回数(ここでは 0)、1 = 時間の内訳を書く L1 の場所(計測用。全コアで同じ)

    // ---- コアごとの実行時引数。並びは各カーネルのファイルの先頭の「実行時引数」の一覧と同じ(カーネルは get_arg_val<uint32_t>(番号) で、この順に読む)
    //      CoreCoord の x・y は 64 ビット(std::size_t)なので、{ } の中に入れるときは static_cast<uint32_t> で直す({ } の中では、勝手に小さい型に直すとエラーになる)
    for (uint32_t j = 0; j < cores_used_y; j++) {
        for (uint32_t i = 0; i < cores_used_x; i++) {
            const CoreCoord core{i, j};  // このコアの論理座標(塊 (i, j) を受け持つ)
            // 塊の実際の大きさ:最後の列・行のコアだけ端の塊の大きさ。「条件 ? A : B」は、条件が正しければ A、違えば B になる書き方
            const uint32_t block_tiles_x = (i == cores_used_x - 1) ? last_block_tiles_x : tiles_per_core_x;
            const uint32_t block_tiles_y = (j == cores_used_y - 1) ? last_block_tiles_y : tiles_per_core_y;
            // 北・南・西・東の隣があるか(1 = ある、0 = ない = 格子の端なので境界の値を使う)
            const uint32_t has_north = (j > 0) ? 1 : 0;
            const uint32_t has_south = (j < cores_used_y - 1) ? 1 : 0;
            const uint32_t has_west = (i > 0) ? 1 : 0;
            const uint32_t has_east = (i < cores_used_x - 1) ? 1 : 0;
            // 隣 8 つの NoC 座標(北・南・西・東・北西・北東・南西・南東の順)。ない隣は {0, 0}(カーネルは見ない)。斜めの隣は、その 2 つの向きの隣が両方あるときだけある
            const int32_t neighbor_offsets[8][2] = {{0, -1}, {0, 1}, {-1, 0}, {1, 0}, {-1, -1}, {1, -1}, {-1, 1}, {1, 1}};  // (列の差, 行の差)
            std::vector<uint32_t> neighbor_coords;  // x, y の順に 8 組
            for (const auto& offset : neighbor_offsets) {
                const int32_t neighbor_i = static_cast<int32_t>(i) + offset[0];
                const int32_t neighbor_j = static_cast<int32_t>(j) + offset[1];
                const bool exists = neighbor_i >= 0 && neighbor_j >= 0 && neighbor_i < static_cast<int32_t>(cores_used_x) && neighbor_j < static_cast<int32_t>(cores_used_y);
                const CoreCoord noc_core = exists ? all_core_noc_coords[neighbor_j * cores_used_x + neighbor_i] : CoreCoord{0, 0};
                neighbor_coords.push_back(static_cast<uint32_t>(noc_core.x));
                neighbor_coords.push_back(static_cast<uint32_t>(noc_core.y));
            }

            // reader:14 個 + 全コアの NoC 座標(SPEC.md の 8.11)
            //   (2026-12-14 から、11「着いた」の ID、12・13 コア (0, 0) の NoC 座標、14〜 全コアの NoC 座標を足した。reader が、reference と同じく初期値を置き終えたら「着いた」を +1 し、
            //    B・C はその前に初期値の端を送るため。最大 14 + 2 × 110 = 234 個)
            // 待ち合わせる相手の数(proposal2・proposal2_diamond_a):自分以外のコア (ti, tj) のうち、その計算する場所(塊のまわり M タイル)が自分の計算する場所と重なるもの(格子の外も含めてよい)。
            //   ほかのコアのかけらを読むのは、そのかけらの範囲が自分の計算する場所にかかるときだけで、かけらの範囲は持ち主の計算する場所に入るので、読む相手はみなこの中にいる。
            //   この関係は向きを入れ替えても同じなので、「書き終えた」を +1 してくる相手の数 = +1 する相手の数(writer が同じ決まりで +1 する)
            uint32_t partner_count = 0;
            for (uint32_t tj = 0; tj < cores_used_y; tj++) {
                for (uint32_t ti = 0; ti < cores_used_x; ti++) {
                    if (ti == i && tj == j) {
                        continue;  // 自分
                    }
                    const int64_t partner_first_x = static_cast<int64_t>(ti) * tiles_per_core_x - halo_tiles;  // 相手の計算する場所の左上のタイル(格子全体の座標)
                    const int64_t partner_first_y = static_cast<int64_t>(tj) * tiles_per_core_y - halo_tiles;
                    const int64_t partner_end_x = static_cast<int64_t>(ti) * tiles_per_core_x + ((ti == cores_used_x - 1) ? last_block_tiles_x : tiles_per_core_x) + halo_tiles;  // 相手の計算する場所の右下 + 1
                    const int64_t partner_end_y = static_cast<int64_t>(tj) * tiles_per_core_y + ((tj == cores_used_y - 1) ? last_block_tiles_y : tiles_per_core_y) + halo_tiles;
                    const int64_t area_first_x = static_cast<int64_t>(i) * tiles_per_core_x - halo_tiles;  // 自分の計算する場所の左上
                    const int64_t area_first_y = static_cast<int64_t>(j) * tiles_per_core_y - halo_tiles;
                    const int64_t area_end_x = static_cast<int64_t>(i) * tiles_per_core_x + block_tiles_x + halo_tiles;  // 自分の計算する場所の右下 + 1
                    const int64_t area_end_y = static_cast<int64_t>(j) * tiles_per_core_y + block_tiles_y + halo_tiles;
                    if (partner_first_x < area_end_x && partner_end_x > area_first_x && partner_first_y < area_end_y && partner_end_y > area_first_y) {
                        partner_count++;  // 計算する場所どうしが重なる
                    }
                }
            }
            // reader:14 個 + 全コアの NoC 座標(proposal1-and-3 と同じ並び。10〜13 は使わない:proposal2_diamond_a の reader は待ち合わせをしない。proposal2 では「届いた」の ID と相手の数)
            std::vector<uint32_t> reader_args = {input_address, quarter_address, i, j, block_tiles_x, block_tiles_y, has_north, has_south, has_west, has_east, 0, 0, 0, 0};
            for (const CoreCoord& noc_core : all_core_noc_coords) {
                reader_args.push_back(static_cast<uint32_t>(noc_core.x));
                reader_args.push_back(static_cast<uint32_t>(noc_core.y));
            }
            SetRuntimeArgs(program, reader_kernel, core, reader_args);

            // writer:29 個と、後ろに全コアの NoC 座標(x, y の順に CX × CY 組)(最大 29 + 2 × 110 = 249 個。上限 341 個に収まる)。
            //   2026-12-14 から、全コアの座標を、まとめ役だけでなく全コアに渡す(のりしろを送る相手が隣の隣のコアにもなるため)。5〜8・13〜28 はカーネルが使わなくなったが、並びはそのまま
            //   proposal2 では、9・10 が受け取る場所 0・1 の「届いた」の ID(proposal1-and-3 の「着いた」「進め」の場所)、11・12 は使わない(まとめ役がないので)
            //   proposal2_diamond_a では、9・10 が偶数番目・奇数番目の種類の「書き終えた」の ID、11 が待ち合わせる相手の数、12 は使わない
            std::vector<uint32_t> writer_args = {output_address, i, j, block_tiles_x, block_tiles_y, has_north, has_south, has_west, has_east, semaphore_written_0, semaphore_written_1, partner_count, 0};
            writer_args.insert(writer_args.end(), neighbor_coords.begin(), neighbor_coords.end());  // 13〜28:隣 8 つの NoC 座標
            for (const CoreCoord& noc_core : all_core_noc_coords) {
                writer_args.push_back(static_cast<uint32_t>(noc_core.x));
                writer_args.push_back(static_cast<uint32_t>(noc_core.y));
            }
            SetRuntimeArgs(program, writer_kernel, core, writer_args);

            // compute:8 個(塊の大きさと、格子の端までの余白 4 つと、コアの列・行。proposal2_diamond_a は列・行だけを使い、自分が計算するかけらを決める)
            // (2026-12-14 から、横・縦に広げる向きの数ではなく、塊から格子の西・東・北・南の端までのタイルの数(余白)を渡す。compute は範囲を格子の中に切り詰めて数える)
            SetRuntimeArgs(program, compute_kernel, core, {block_tiles_x, block_tiles_y, i * tiles_per_core_x, tiles_x - i * tiles_per_core_x - block_tiles_x, j * tiles_per_core_y, tiles_y - j * tiles_per_core_y - block_tiles_y, i, j});
        }
    }

    // ---- MeshWorkload に入れる。std::move は、program を写さずに workload へ引き渡す書き方。これより後では program を使えない
    //      (【手順 3c】で反復回数を書き換えるときは、workload.get_programs() から取り出す)
    workload.add_program(device_range, std::move(program));

// ================================================================ 【手順 3c】反復 0 回で 1 回起動して、JIT コンパイルを済ませる
//      - 起動して(EnqueueMeshWorkload)終わるまで待つ(Finish)。ここでカーネルがコンパイルされ、コアに書き込まれる
//        (反復 0 回でも reader は DRAM を読み、writer は DRAM に書く。DRAM の中身は【手順 5】で書き直す)
//      - 反復回数を本当の値に書き換える(GetRuntimeArgs または GetCommonRuntimeArgs。コンパイルし直しにはならない)
//      - 準備の時間の計測を終える(3a の始めから、ここまで)
//      - (カーネルを書いたら一度だけ)セマフォが起動のたびに 0 に戻るか確かめる
    distributed::EnqueueMeshWorkload(command_queue, workload, false);  // 起動して終わるまで待たない(false)。次の行の Finish で待つ
    distributed::Finish(command_queue);  // 起動して終わるまで待つ。ここでカーネルがコンパイルされ、コアに書き込まれる

    Program& program_in_workload = workload.get_programs().begin()->second;  // workload に入れた program を取り出す。begin() は、最初の要素のイテレータを返す。pair の second が program
    GetCommonRuntimeArgs(program_in_workload, reader_kernel)[0] = iterations;  // 反復回数を本当の値に書き換える。GetCommonRuntimeArgs は、program の中の kernel の共通の実行時引数の並び(RuntimeArgsData。program の中のものを直接指す)を返す
    GetCommonRuntimeArgs(program_in_workload, writer_kernel)[0] = iterations;  // 反復回数を本当の値に書き換える。GetCommonRuntimeArgs は、program の中の kernel の共通の実行時引数の並び(RuntimeArgsData。program の中のものを直接指す)を返す
    GetCommonRuntimeArgs(program_in_workload, compute_kernel)[0] = iterations;  // 反復回数を本当の値に書き換える。GetCommonRuntimeArgs は、program の中の kernel の共通の実行時引数の並び(RuntimeArgsData。program の中のものを直接指す)を返す

    const double preparation_end_time = std::chrono::duration<double>(std::chrono::steady_clock::now() - preparation_start_time).count();  // 準備の時間の計測を終える(3a の始めから、ここまで)

    // 使うコアの数と分け方を表示する(準備の時間の計測を終えた後、【手順 4】の計測を始める前なので、どちらの時間にも入らない)
    std::printf("[proposal2_diamond_a] 使うコア %u × %u = %u コア(使えるのは %zu × %zu)、1 コアの塊 %u × %u タイル(端の塊 %u × %u)\n", cores_used_x,
                cores_used_y, cores_used_x * cores_used_y, usable_cores.x, usable_cores.y, tiles_per_core_x, tiles_per_core_y, last_block_tiles_x,
                last_block_tiles_y);
    std::printf("[proposal2_diamond_a] H = %u、h = %u 段(塊のまわり M = %u タイル)、フェーズ %u 回(最後のフェーズは %u 段)、L1 の使う量 %zu バイト\n", max_levels, levels, halo_tiles, phase_count, last_phase_levels, used_l1_bytes);

// ================================================================ 【手順 4〜8】計測:初期値を DRAM に書く → カーネルを動かす → 結果を読む
//      - 【手順 4】計測を始める
    const auto start_time = std::chrono::steady_clock::now();

//      - 【手順 5】タイル形式の初期値を入力のバッファに書く(EnqueueWriteMeshBuffer。書き終わるまで待つ)
    distributed::EnqueueWriteMeshBuffer(command_queue, input_buffer, tiled_values, true);  // 書き終わるまで待つ(true)
    const auto write_done_time = std::chrono::steady_clock::now();  // 内訳:ここまでが初期値の書き込み(時刻を取るだけなので、遅くならない)

//      - 【手順 6】起動して(EnqueueMeshWorkload)終わるまで待つ(Finish)。デバイスの中の流れは、3 つのカーネルのファイルの先頭にある
    distributed::EnqueueMeshWorkload(command_queue, workload, false);  // 起動して終わるまで待たない(false)。次の行の Finish で待つ
    distributed::Finish(command_queue);  // 起動して終わるまで待つ
    const auto kernel_done_time = std::chrono::steady_clock::now();  // 内訳:ここまでがカーネルの実行

//      - 【手順 7】出力のバッファを読む(EnqueueReadMeshBuffer。読み終わるまで待つ)
    std::vector<uint16_t> result_tiles;  // 結果(タイル形式)。中身は空でよい(EnqueueReadMeshBuffer が出力のバッファの大きさに合わせる)。【手順 9】で行優先に戻す
    distributed::EnqueueReadMeshBuffer(command_queue, result_tiles, output_buffer, true);  // 読み終わるまで待つ(true)。書き込みと違い、入れ物が先でバッファが後

//      - 【手順 8】計測を終え、秒にする
    const auto measure_end_time = std::chrono::steady_clock::now();
    const double end_time = std::chrono::duration<double>(measure_end_time - start_time).count();  // 計測を終える(4 の始めから、ここまで)
    // 計測した時間の内訳(秒):初期値の書き込み(手順 5)、カーネルの実行(手順 6)、結果の読み出し(手順 7)
    const double write_seconds = std::chrono::duration<double>(write_done_time - start_time).count();
    const double kernel_seconds = std::chrono::duration<double>(kernel_done_time - write_done_time).count();
    const double read_seconds = std::chrono::duration<double>(measure_end_time - kernel_done_time).count();

    // ---- 時間の内訳を各コアの L1 から読む(measure_device_time のとき。計測を終えた後なので、計測した時間には入らない)
    std::vector<std::vector<uint64_t>> core_timings;  // コアごと(行優先)の、測った値(timing_slots 個のサイクル数)
    if (measure_device_time) {
        IDevice* device = mesh_device->get_devices()[0];  // 1×1 のメッシュの、ただ 1 つのデバイス
        for (uint32_t j = 0; j < cores_used_y; j++) {
            for (uint32_t i = 0; i < cores_used_x; i++) {
                std::vector<uint32_t> words;
                tt::tt_metal::detail::ReadFromDeviceL1(device, CoreCoord{i, j}, timing_address, timing_slots * 8, words);  // L1 を直接読む
                std::vector<uint64_t> values(timing_slots);
                for (uint32_t slot = 0; slot < timing_slots; slot++) {
                    values[slot] = static_cast<uint64_t>(words[slot * 2]) | (static_cast<uint64_t>(words[slot * 2 + 1]) << 32);  // 下 32 ビット + 上 32 ビット
                }
                core_timings.push_back(values);
            }
        }
    }
    // ---- 時間の内訳を表示する(ホスト側の 3 つと、measure_device_time のときはデバイス側の区間ごとのサイクル数)
    std::printf("[proposal2_diamond_a] 計測した時間の内訳:初期値の書き込み %.6f 秒、カーネルの実行 %.6f 秒、結果の読み出し %.6f 秒\n", write_seconds, kernel_seconds, read_seconds);
    nlohmann::json device_breakdown = nlohmann::json::array();  // デバイス側の内訳([result] に入れる)
    if (measure_device_time) {
        // 区間の一覧:どのカーネル(スレッド)の、何の区間か、測った値の番号、そのカーネルの「全体」の番号(割合の分母)。A・B・C で同じ番号(その版にない区間は 0)
        struct TimingPart { const char* kernel; const char* part; uint32_t slot; uint32_t total_slot; };
        const TimingPart parts[] = {
            {"reader", "全体", 0, 0}, {"reader", "初期設定(0.25 のタイルと、行列・境界のタイル)", 1, 0}, {"reader", "初期値を DRAM から読む", 2, 0},
            {"reader", "(使わない。proposal1-and-3 の進めの待ち)", 3, 0}, {"reader", "のりしろを写す(_A では使わない)", 4, 0}, {"reader", "段の合図の待ち", 5, 0},
            {"reader", "境界の位置を書き直す(B)", 6, 0}, {"reader", "CB の空きの待ち", 7, 0}, {"reader", "NoC の読み込みを出す(タイル 3 枚と、北・南の行 16 回)", 8, 0},
            {"reader", "NoC の読み込みの完了待ち", 9, 0}, {"reader", "push", 10, 0}, {"reader", "詰めたタイルを作る(C)", 11, 0},
            {"unpack", "全体", 12, 12}, {"unpack", "入力の待ち(reader から u・西隣・東隣)", 13, 12}, {"unpack", "北・南(reader から)と西・東(行列積の結果)の待ち", 14, 12},
            {"math", "全体", 15, 15}, {"math", "入力の待ち(reader から。MATH が自分で確かめた)", 16, 15}, {"math", "DST の待ち(合計)", 17, 15},
            {"math", "タイル作成の FPU(行列積 4 回)", 18, 15}, {"math", "行列積の結果(西・東)の待ち", 19, 15}, {"math", "ステンシル計算の FPU(足し算 3 回と × 0.25)", 20, 15},
            {"pack", "全体", 21, 21}, {"pack", "西・東の CB の空きの待ち", 22, 21}, {"pack", "行列積を待つ", 23, 21}, {"pack", "行列積の結果の pack と push", 24, 21},
            {"pack", "結果の CB の空きの待ち", 25, 21}, {"pack", "4 回の演算を待つ", 26, 21}, {"pack", "pack と push", 27, 21},
            {"writer", "全体", 28, 28}, {"writer", "相手の写し終えたの待ち(送る前。かけらの種類ごと)", 29, 28}, {"writer", "相手にかけらを送る(相手の L1 に書き込む)", 30, 28}, {"writer", "相手の届いたを +1(かけらの種類ごと)", 31, 28},
            {"writer", "受け取ったかけらを写し、写し終えたを +1", 32, 28}, {"writer", "結果の待ち", 33, 28}, {"writer", "書く場所に写す", 34, 28}, {"writer", "相手のかけらが届くのを待つ(かけらの種類ごと)", 35, 28},
            {"writer", "段の書き終わりの待ちと合図", 36, 28}, {"writer", "最後の結果を DRAM に書く", 37, 28}};
        std::printf("[proposal2_diamond_a] デバイス側の時間の内訳(サイクル数。全コアの平均と最大。割合は、そのカーネルの全体の平均に対して):\n");
        for (const TimingPart& part : parts) {
            double sum = 0, total_sum = 0;
            uint64_t maximum = 0;
            for (const std::vector<uint64_t>& values : core_timings) {
                sum += static_cast<double>(values[part.slot]);
                total_sum += static_cast<double>(values[part.total_slot]);
                maximum = std::max(maximum, values[part.slot]);
            }
            const double mean = sum / core_timings.size();
            const double percent = total_sum > 0 ? 100.0 * sum / total_sum : 0.0;
            std::printf("  %-7s %-40s 平均 %16.0f  最大 %16llu  %6.2f %%\n", part.kernel, part.part, mean, static_cast<unsigned long long>(maximum), percent);
            device_breakdown.push_back({{"kernel", part.kernel}, {"part", part.part}, {"mean_cycles", mean}, {"max_cycles", maximum}, {"percent", percent}});
        }
    }

// ================================================================ 【手順 9】結果を行優先に戻し、正解と比べる
// ---- 【9-1】結果を行優先に戻す(untilize。【2-2】と同じ式で、格子の中の点だけを取り出す。はみ出しは捨てる)
    std::vector<uint16_t> result_values(static_cast<std::size_t>(nx) * ny);  // 結果(行優先)。Nx × Ny 個。【9-4】で正解と比べる
    for(uint32_t y = 0; y < ny; y++) {
        for(uint32_t x = 0; x < nx; x++) {
            const uint32_t tile_column = x / 32;  // この点が入るタイルの列(格子の左から何番目のタイルか)
            const uint32_t tile_row = y / 32;     // この点が入るタイルの行(格子の上から何番目のタイルか)
            const std::size_t page = static_cast<std::size_t>(tile_row * tiles_x + tile_column);  // この点が入るページの番号(タイルを行優先に数えた番号)
            const uint32_t row_in_tile = y % 32; // タイルの中の行
            const uint32_t col_in_tile = x % 32; // タイルの中の列
            const uint32_t face = (row_in_tile / 16) * 2 + (col_in_tile / 16); // 面の番号
            const uint32_t index_in_page = face * 256 + (row_in_tile % 16) * 16 + (col_in_tile % 16); // ページ(タイル)の中の位置(0〜1023)
            const std::size_t index_in_tile = page * 1024 + index_in_page; // タイル形式の入れ物(result_tiles)の中の位置
            result_values[static_cast<std::size_t>(y) * nx + x] = result_tiles[index_in_tile];
        }
    }
// ---- 【9-2】正解のファイルを読む(2026-12-15 から:/answers = リポジトリの answers/ の直下。プロジェクトで共通の正解。ヘッダの作った環境は見ない。答えは環境によらない)
//      - /answers/answer_<Nx>x<Ny>_seed<seed>_it<反復回数>.bin があれば、ヘッダ(印、仕様の版、Nx、Ny、seed、反復回数、値の数)が合うか確かめ、合えば Nx × Ny 個の値を読む
//      - 作った環境(環境変数 TT_METAL_SIMULATOR があれば sim)は、表示と、不合格の結果のファイルのヘッダに書くだけ
    const uint32_t environment = (std::getenv("TT_METAL_SIMULATOR") != nullptr) ? 0 : 1;  // 作った環境(sim = 0、machine = 1)。getenv は、環境変数がなければ nullptr を返す
    const bool answers_available = std::filesystem::exists("/answers");  // 正解の置き場所があるか(ないときは、正解を読みも保存もしない)
    const std::string answer_path = "/answers/answer_" + std::to_string(nx) + "x" + std::to_string(ny) + "_seed" + std::to_string(seed) + "_it" + std::to_string(iterations) + ".bin";  // 正解のファイルの名前
    std::vector<uint16_t> answer_values(static_cast<std::size_t>(nx) * ny);  // 正解(行優先)。Nx × Ny 個
    bool answer_loaded = false;  // 正解をファイルから読めたか(読めなければ no-file)
    if (answers_available) {
        std::ifstream file(answer_path, std::ios::binary);  // バイトのまま読む形で開く
        if (file) {  // 開けたら(ファイルがあれば)
            uint32_t header[9];  // ヘッダ(SPEC_COMMON.md の 6 章の 1〜9。4 バイトの整数 9 個)
            file.read(reinterpret_cast<char*>(header), sizeof(header));  // 36 バイトを header に読む(file.read はバイトの置き場所しか受け取らないので、reinterpret_cast でそう扱う)
            const bool header_matches = file && header[0] == file_magic && header[1] == spec_version && header[2] == nx && header[3] == ny && header[4] == seed && header[5] == iterations && header[7] == nx * ny;
            if (header_matches) {
                file.seekg(header[8], std::ios::cur);  // パラメータのファイルの中身の分を飛ばす(正解のファイルでは 0)
                file.read(reinterpret_cast<char*>(answer_values.data()), static_cast<std::streamsize>(answer_values.size() * sizeof(uint16_t)));  // 値を Nx × Ny 個読む
                answer_loaded = static_cast<bool>(file);  // 最後まで読めたら true
            }
            if (!answer_loaded) {
                std::printf("[proposal2_diamond_a] 注意: 正解のファイル %s のヘッダか長さが合わないので、使えません(no-file とします)\n", answer_path.c_str());
            }
        }
    }

// ---- 【9-3】正解のファイルがなければ no-file(2026-12-15 から。それまでは CPU で正解を計算して保存していた。正解は make_answer で作り、answers/ の直下に置く)
    std::string compared_with;  // 何と比べたか(【手順 10】で表示する)
    if (answer_loaded) {
        compared_with = "正解のファイル " + answer_path;
    } else {
        compared_with = "なし(正解のファイル " + answer_path + " がないので no-file。CPU では計算しない。正解は make_answer で作る)";
    }
    // 正解に非正規化数があれば注意を表示する(FPU がこれをどう扱うかは確かめていないので、不合格のときに疑う場所が分かるように。
    //   定数 cpu_flush_subnormals の説明を参照)
    if (answer_loaded) {
        const std::size_t subnormal_count = static_cast<std::size_t>(std::count_if(answer_values.begin(), answer_values.end(), is_subnormal_bf16));
        if (subnormal_count > 0) {
            std::printf("[proposal2_diamond_a] 注意: 正解に非正規化数が %zu 点あります(FPU の非正規化数の扱いは未確認。cpu_flush_subnormals = %s)\n", subnormal_count,
                        cpu_flush_subnormals ? "true" : "false");
        }
    }

// ---- 【9-4】比べて、不合格なら結果を保存する
//      - 内部のすべての点のビット列を比べ、違う点の数を数える
//      - 1 点でも違えば、/answers/failed/result_proposal2_diamond_a_<Nx>x<Ny>_seed<seed>_it<反復回数>_<diamond_levels>_<halo_unit>[_<corner_route>].bin に保存する
//        (failed/ がなければ作る。ヘッダにはパラメータのファイルの中身もすべて書く。同じ名前なら上書き)
    std::size_t mismatch_count = 0;  // ビット列が違う点の数
    std::size_t first_mismatch_index = 0;  // 最初に違った点の行優先の位置(どこからずれたかを表示する)
    for (std::size_t index = 0; index < result_values.size() && answer_loaded; index++) {  // 正解を読めたときだけ比べる(no-file のときは比べない)
        if (result_values[index] != answer_values[index]) {
            if (mismatch_count == 0) {
                first_mismatch_index = index;
            }
            mismatch_count++;
        }
    }
    const bool passed = answer_loaded && (mismatch_count == 0);  // 正解があって、1 点も違わなければ合格
    // 答え合わせの結果(2026-12-15 から):pass = 正解と同じ、failure = 正解と違う、no-file = 正解のファイルがない(answers/ の直下)
    const std::string check_status = !answer_loaded ? "no-file" : (passed ? "pass" : "failure");
    std::string failed_path;  // 不合格の結果を保存したファイルの名前(保存しなかったら空)
    if (check_status == "failure" && answers_available) {
        std::error_code error;  // フォルダを作れなかったときの理由(例外で止めずに、ここに受け取る)
        std::filesystem::create_directories("/answers/failed", error);  // なければ作る(あれば何もしない)
        // proposal1 の項目も名前に入れる(書かなくてよい項目・無視する項目は入れない。SPEC_COMMON.md の 6 章)
        const std::string path = "/answers/failed/result_proposal2_diamond_a_" + std::to_string(nx) + "x" + std::to_string(ny) + "_seed" + std::to_string(seed) + "_it" + std::to_string(iterations) + "_" + diamond_levels_text + "_" + halo_unit + (levels >= 2 ? "_" + corner_route : "") + ".bin";
        if (write_value_file(path, nx, ny, seed, iterations, environment, parameter_text, result_values)) {
            failed_path = path;
        }
    }

// ================================================================ 【手順 10】表示して、終了コードを返す
//      - 計測した時間(秒)と 1 秒あたりの更新点数(Nx × Ny × 反復回数 ÷ 時間)、準備の時間(方法 = 反復 0 回で 1 回起動)、
//        違う点の数 / 全部の点の数、合否、何と比べたか、不合格なら保存したファイルの名前を表示する(パラメータと分け方は表示済み)
//      - デバイスを閉じ(mesh_device->close())、終了コードを返す(合格 0、不合格 2)
    const double updates_per_second = static_cast<double>(nx) * ny * iterations / end_time;  // 1 秒あたりの更新点数
    std::printf("[proposal2_diamond_a] 計測した時間:%.6f 秒(手順 4〜8)、1 秒あたりの更新点数:%.4e\n", end_time, updates_per_second);
    std::printf("[proposal2_diamond_a] 準備の時間:%.3f 秒(手順 3a〜3c。方法:反復 0 回で 1 回起動して JIT コンパイルを済ませる)\n", preparation_end_time);
    if (answer_loaded) {
        std::printf("[proposal2_diamond_a] 正誤チェック:違う点 %zu / %zu 点 → %s\n", mismatch_count, result_values.size(), check_status.c_str());
    } else {
        std::printf("[proposal2_diamond_a] 正誤チェック:no-file(正解のファイルがない)\n");
    }
    if (check_status == "failure") {
        const uint32_t mismatch_x = static_cast<uint32_t>(first_mismatch_index % nx);
        const uint32_t mismatch_y = static_cast<uint32_t>(first_mismatch_index / nx);
        std::printf("[proposal2_diamond_a] 最初に違った点:(x = %u, y = %u) デバイス 0x%04X、正解 0x%04X\n", mismatch_x, mismatch_y, result_values[first_mismatch_index], answer_values[first_mismatch_index]);
    }
    std::printf("[proposal2_diamond_a] 比べた相手:%s\n", compared_with.c_str());
    if (check_status == "failure") {
        std::printf("[proposal2_diamond_a] デバイスの結果の保存:%s\n", failed_path.empty() ? "しなかった(/answers がない、または書けなかった)" : failed_path.c_str());
    }

    // 結果を 1 行の JSON で表示する(run_params.sh がこの行を読んで result.json に足す。SPEC_COMMON.md の 7 章)
    const nlohmann::json result_line = {
        {"nx", nx}, {"ny", ny}, {"iterations", iterations}, {"seed", seed},
        {"measured_seconds", end_time}, {"preparation_seconds", preparation_end_time}, {"updates_per_second", updates_per_second},
        {"cores_x", cores_used_x}, {"cores_y", cores_used_y}, {"cores", cores_used_x * cores_used_y},
        {"check", check_status}, {"passed", answer_loaded ? nlohmann::json(passed) : nlohmann::json(nullptr)}, {"checked", answer_loaded},  // check は pass・failure・no-file。比べなかったときの合否は null
        {"mismatches", answer_loaded ? nlohmann::json(mismatch_count) : nlohmann::json(nullptr)}, {"points", result_values.size()},  // 比べなかったときの違う点の数は null(0 だと、比べて合ったように見える)
        {"environment", environment == 0 ? "sim" : "machine"},
        {"write_seconds", write_seconds}, {"kernel_seconds", kernel_seconds}, {"read_seconds", read_seconds},
        {"device_breakdown", device_breakdown}};
    nlohmann::json full_line = result_line;
    full_line.update(proposal_fields);  // proposal1 の項目(diamond_levels、halo_unit、corner_route、levels = h、max_levels = H、halo_tiles = HT、phases = P)を足す
    std::printf("[result] %s\n", full_line.dump().c_str());

    mesh_device->close();  // デバイスを閉じる
    return (check_status == "failure") ? 2 : 0;  // failure は 2、pass・no-file は 0(2026-12-15 から。no-file でも run_params.sh が次の組に進めるように)
}
