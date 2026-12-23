// proposal3 のホストプログラム(提案手法 3 の改良:南北のずらしたタイルは reader が NoC で行を写して作り、東西だけを FPU の行列積で作る)
//
// 5 点の Jacobi 法を bf16 で、格子を 11 × 10 のコアに分けて解く。1 反復ごとに全コアで同期をとる(reference と同じ)。
// 仕様:../../SPEC_COMMON.md(共通)、../../proposal3_sim/proposal3.md(proposal3 の方法。使う行列と式)。説明:DESIGN.md(このフォルダ)
// ==== このファイルは proposal3_machine_time/ の計測用(2026-12-16) ====
//   proposal3_sim/proposal3/ のプログラムに、時間の内訳を測るコード(proposal3_machine_time と同じ作り)を足したもの(測り方は ../README.md)。
//   計算の中身は proposal3_sim/proposal3/ と同じ。そちらのプログラムを直したときは、こちらにも同じ直しを入れる(自動ではコピーしない)
//
// proposal3(2026-12-16):proposal3_fix を写し、reader → compute の CB(北・南・u・西隣・東隣)を 1 ページ → 2 ページにしただけのもの(【3b-1】の L1 の量と【3b-3】の CB)。
//   カーネルの処理は proposal3_fix と同じ(名前だけ違う)。下の「proposal3 と違うところ」は proposal3_fix の説明のまま
// ../../proposal3_sim/proposal3/proposal3.cpp を写して作った(proposal3 は reference を写したもの)。proposal3 と違うのは次のところだけ:
//   【3b-1】の L1 の量、【3b-2】の定数のタイル(東西の行列 P・Pᵀ・Q・Qᵀ だけと境界のタイル)、【3b-3】の CB(北隣・南隣 c_6・c_7 をなくす)、表示とファイルの名前
//   (デバイスでは、北・南のずらしたタイルを reader が NoC で行を写して作り、西・東だけを compute が行列積で作る。行列積は 1 タイルに 8 回 → 4 回)
//
// ==== 言葉 ====
//   格子      :内部が横 Nx × 縦 Ny 点。x は東向き、y は南向きに増える。外側 1 周が境界(西 1.0、東・北・南 0.0)
//   タイル    :32 × 32 点。tt-metal の標準のタイル形式(16 × 16 の面 4 つ:面 0 = 左上、1 = 右上、2 = 左下、3 = 右下。面の中は行優先)
//   TXall・TYall:格子の横・縦のタイルの数(Nx ÷ 32、Ny ÷ 32。Nx・Ny は 32 の倍数に限る。2026-12-08 に決めた)
//   はみ出し  :端のタイルの中で格子の外にある点(x ≥ Nx または y ≥ Ny)。32 の倍数に限ったので、起きない
//   塊        :1 コアが受け持つタイルのまとまり。横 TX = ⌈TXall ÷ 11⌉ タイル、縦 TY = ⌈TYall ÷ 10⌉ タイル(端の塊は小さいことがある)
//   CX・CY    :使うコアの横・縦の数(CX = ⌈TXall ÷ TX⌉、CY = ⌈TYall ÷ TY⌉)。塊 (i, j) は論理座標 (i, j) のコアに置く
//   u・u′     :L1 の中の、塊のタイルを並べた場所 2 つ。反復ごとに役を入れ替える(u を読んで u′ に書く)
//   北・南・西・東のタイル:計算するタイルの各点の、北・南・西・東の隣の値を並べたタイル(北・南は reader が行を写して、西・東は compute が行列積で作る)
//   隣のタイル:計算するタイルのすぐ北・南・西・東のタイル(自分の u か、隣のコアの u。格子の端なら境界のタイル)。西・東は reader が写して compute に渡す。北・南は reader が端の行を読む
//   行列 P・Pᵀ・Q・Qᵀ:ずらすのに掛ける 0/1 の行列(../../proposal3_sim/proposal3.md の 3 章)。P は (i, i + 1)、Pᵀ は (i + 1, i)、Q は (31, 0)、Qᵀ は (0, 31) だけが 1.0
//   境界のタイル:格子の端で隣のタイルの代わりに使うタイル。西は全部 1.0、ほか(東・北・南)は全部 0
//   着いた・進め:全コアの同期に使うセマフォ。「着いた」はコア (0, 0) のものだけを使い、「進め」は全コアのものを使う
//   まとめ役  :コア (0, 0) の writer。「着いた」を数え、そろったら全コアの「進め」を書く
//
// ==== 処理の流れ(SPEC_COMMON.md の 1 章。main の中に同じ【手順 N】の印を付ける。大きい手順は、main の中でさらに【N-1】… に分けてある) ====
//   ホスト:
//     【手順 1】  パラメータのファイル(このフォルダの params.json)を読んで確かめる 計測しない
//     【手順 2】  初期値を作り、タイル形式に並べ替える                             計測しない
//     【手順 3a】 デバイスを開く                                                   ← 3a〜3c が「準備の時間」(別に測る)
//     【手順 3b】 分け方を決め、L1 に入るか確かめ、プログラム(バッファ・CB・セマフォ・カーネル・引数)を用意する
//     【手順 3c】 反復 0 回で 1 回起動して、JIT コンパイルを済ませる
//     【手順 4】  時間の計測を始める
//     【手順 5】  初期値を DRAM に書く                                             計測する
//     【手順 6】  カーネルを動かす(反復回数だけ)                                 計測する
//     【手順 7】  結果を DRAM から読む                                             計測する
//     【手順 8】  時間の計測を終える
//     【手順 9】  結果を行優先に戻し、正解と比べる(不合格なら結果を保存する)     計測しない
//     【手順 10】 表示して、終了コードを返す
//   デバイス(【手順 3c】と【手順 6】の間。各コアで 3 つのカーネルが同時に動く):
//     reader (kernels/proposal3_reader.cpp):初期値を u に読む。毎反復、「進め」を待ち、タイルごとに u と西・東の隣のタイルを NoC でタイル丸ごと写し、北・南のずらしたタイルを NoC で行を写して作る
//     compute(kernels/proposal3_kernel.cpp):タイルごとに、行列積で西・東のタイルを作り(4 回)、((西 + 東) + 北) + 南 を足して 0.25 を掛ける
//     writer (kernels/proposal3_writer.cpp):結果を u′ に書き、反復の終わりに「着いた」を +1。最後に塊を DRAM に書く(reference と同じ)
//
// ==== 実行例(このフォルダの一つ上で) ====
//   ./run.sh -b proposal3      (引数は取らない。パラメータはこのフォルダの params.json。例は params/ の中)
//
// ==== 終了コード ====
//   0 = 合格、2 = 不合格、3 = パラメータが正しくない、4 = 1 コアの L1 に入りきらない(reference と同じ)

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

#include <algorithm>  // std::max、std::min(【9-3】でスレッドに行を分ける)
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

// カーネルのソースのあるディレクトリ(CMakeLists.txt で、このフォルダの kernels/ を定義する。CreateKernel で KERNEL_DIR "proposal3_reader.cpp" のように使う)
#ifndef KERNEL_DIR
#error "KERNEL_DIR は CMakeLists.txt で定義する"
#endif

// ---------------------------------------------------------------- 定数(カーネルと同じ値にする)
// タイルの要素の数 1024、バイト数 2048
// 分ける数:横 11、縦 10
// CB の番号:北・南のタイル(reader → compute)、西・東のタイル(compute の中で、行列積の結果 → 足し算)、0.25 のタイル、u と西隣・東隣のタイル(reader → compute)、行列 P・Pᵀ・Q・Qᵀ、
//             境界のタイル(reader だけが使う)、結果(compute → writer)、u と u′(塊全体の大きさ。ただのメモリとして使う)
// 境界の値の bf16:西 1.0 = 0x3F80、ほか 0
// 正解のファイルの置き場所:/answers(コンテナの中。sim の環境)

// 正解のファイルと不合格の結果のファイルのヘッダ(SPEC_COMMON.md の 6 章「ファイルの中身の並び」)。【9-2】で確かめ、【9-3】【9-4】で書く
constexpr uint32_t file_magic = 0x4A414342;  // 印(このプロジェクトのファイルだという目印)
constexpr uint32_t spec_version = 1;         // 仕様の版(初期値の作り方・境界・計算の順番を変えたら上げる)

// 時間の内訳を測るか(2026-12-03)。true なら、カーネルが区間ごと(待ち・コピー・計算・同期など)のサイクル数を数えて L1 に書き、
// 【手順 8】のあとにホストが読んで表示する(result.json にも入る)。false なら、カーネルの測るコードはコンパイルされない(速さは測らないときと同じ)。
// true でも、区間の始めと終わりにレジスタを 1 回ずつ読んで足すだけなので、遅くなるのはごくわずか
constexpr bool measure_device_time = true;
constexpr uint32_t timing_slots = 40;  // 1 コアの測った値の数(uint64 で 40 個 = 320 バイト。番号の並びはカーネルと同じ:reader 0〜6 と 30〜32、compute の UNPACK 7〜9・MATH 10〜15・PACK 16〜22、writer 23〜29)

// ---------------------------------------------------------------- 関数(2 か所以上から呼ぶもの)
// 候補:
//   float → bf16 の変換(最も近い偶数への丸め):初期値を作る【手順 2】と、0.25 のタイルを作る【手順 3b】
//   bf16 → float の変換:CPU の計算【手順 9】と表示
//   デバイスの足し算のまね:CPU の計算【手順 9】で 3 回ずつ使う。
//     FPU の bf16 の足し算は、ふつうの「最も近い偶数への丸め」と違う(NOTES.md の「FPU の bf16 の足し算の丸め方」)。
//     (1) 指数の大きい方にそろえ、小さい方を「大きい方の最上位ビットから 11 ビット目」の単位に丸める、
//     (2) 足した結果を bf16 に、ちょうど中間なら 0 から遠い方へ丸める
//   CB を作る:【手順 3b】で CB ごとに呼ぶ
//   ファイルのヘッダを書く・確かめる:正解のファイルの保存と、不合格のときの結果の保存【手順 9】
//   行優先 ↔ タイル形式の並べ替え:【手順 2】(tilize)と【手順 9】(untilize)。
//     1 回ずつなら関数にしない(tt-metal の変換の関数が使えるなら、それを使ってもよい)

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
// 位置づけ:【3b-3】で CB ごとに呼ぶ(北・南・西・東・0.25・u と隣のタイル・行列・境界のタイル・結果・u・u′)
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

// device_add:FPU の bf16 の足し算(DST も bf16)を、CPU でビットまで同じにまねる。答えは bf16 で表せる値(float で返す)
// 方法:NOTES.md の「FPU の bf16 の足し算の丸め方」(2026-11-21 に ttsim で調べた形):
//   1. 指数の大きい方にそろえ、小さい方の値を「大きい方の最上位ビットから数えて 11 ビット目」の単位に丸める(ちょうど中間なら 0 から遠い方)
//   2. 足した結果を bf16(仮数 8 ビット)に丸める。ちょうど中間なら 0 から遠い方(最も近い偶数ではない)
//   frexp(値, &指数) は「値 = 仮数(0.5 以上 1 未満)× 2^指数」に分け、ldexp(仮数, 指数) は戻す。round は、ちょうど中間なら 0 から遠い方に丸める
// 位置づけ:【9-3】の CPU の計算で、1 点に 3 回(西 + 東、+ 北、+ 南)呼ぶ
float device_add(float first, float second) {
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
    return static_cast<float>(std::ldexp(std::round(mantissa * 256.0) / 256.0, exponent));  // 仮数を 8 ビットに、0 から遠い方へ丸める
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
    return static_cast<bool>(file);
}

// ================================================================ main
// main:パラメータを読み、デバイスで Jacobi 法を反復回数だけ行い、結果が正解とビットまで同じか確かめる
// 方法:ファイルの先頭の「処理の流れ」の【手順 1〜10】を、上から順に行う
int main(int argc, char** argv) {

// ================================================================ 【手順 1】パラメータのファイル(JSON)を読んで確かめる
// - 引数がないことを確かめる(パラメータのファイルの名前を引数で求めてはいけない。SPEC_COMMON.md の 1 章。引数があれば使い方を表示して終了コード 3)
// - このフォルダの params.json を読む(場所は KERNEL_DIR "../params.json"。KERNEL_DIR はこのフォルダの kernels/ の絶対パス。SPEC.md の 6.6)
//   開けなければ、読もうとしたパスを表示して終了コード 3。中身(文字列のまま)は、不合格の結果のファイルのヘッダに書くので取っておく
//   別の設定で動かすときは、params/ の中の例を params.json に写す
// - JSON を読み、項目が nx、ny、iterations、seed の 4 つだけかを確かめる(知らない項目・足りない項目があれば終了コード 3)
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
        const std::set<std::string> known_names = {"nx", "ny", "iterations", "seed"};
        for (const auto& item : parameters.items()) {
            if (known_names.count(item.key()) == 0) {
                std::printf("エラー: 知らない項目 \"%s\" があります(使えるのは nx、ny、iterations、seed)\n", item.key().c_str());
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
    std::printf("[proposal3] パラメータ(%s):格子 %u × %u、反復 %u 回、seed %u\n", parameter_path.c_str(), nx, ny, iterations, seed);

// ================================================================ 【手順 2】初期値を作り、タイル形式に並べ替える
// 後:行優先の値は【手順 9】の CPU の計算、タイル形式の値は【手順 5】で DRAM に書くのに使う
// ---- 【2-1】初期値を作る
//      - タイルの数 TXall = ⌈Nx ÷ 32⌉、TYall = ⌈Ny ÷ 32⌉ を求める(このあとずっと使う)
//      - std::mt19937(seed) と uniform_real_distribution<float>(0, 1) で、Nx × Ny 個の値を行優先の順に作る
//      - 最も近い bf16 に丸めて(ちょうど中間なら偶数の方。関数の節の候補)、uint16_t の入れ物に入れる
    std::mt19937 engine(seed);
    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
    const uint32_t tiles_x = (nx + 31) / 32;  // TXall:格子の横のタイルの数(切り上げの式。nx は 32 の倍数なので nx ÷ 32 と同じ)
    const uint32_t tiles_y = (ny + 31) / 32;  // TYall:格子の縦のタイルの数(同上)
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

// ================================================================ 【手順 3b】分け方を決め、プログラムを用意する
// ---- 【3b-1】分け方を決めて、L1 に入るか確かめる
//      - 使えるコアの格子(compute_with_storage_grid_size()。p150a は 11 × 10)から、TX = ⌈TXall ÷ 横の数⌉、TY も同じ、
//        CX = ⌈TXall ÷ TX⌉、CY も同じ。端の塊の大きさも求め、分け方を表示する
//      - 使う量:u と u′(2 × TX × TY × 2048 バイト)+ CB(北・南・u・西隣・東隣 各 2 ページ(proposal3 だけ)、西・東・0.25 各 1 ページ、行列 4 ページ、境界のタイル 2 ページ、結果 2 ページ)
//      - 使える量:l1_size_per_core() − allocator()->get_base_allocator_addr(HalMemType::L1)。入らなければ、[result] の行を表示し、デバイスを閉じて終了コード 4
    const CoreCoord usable_cores = mesh_device->compute_with_storage_grid_size();     // 使えるコアの格子(論理座標の大きさ)
    // 下の if で値を入れるので const にしない(const は、作る行で値を決めて、あとから変えない変数にしか付けられない)
    uint32_t tiles_per_core_x;  // TX:1 コアが受け持つ横のタイルの数(端の塊はこれより小さいことがある)
    uint32_t tiles_per_core_y;  // TY:1 コアが受け持つ縦のタイルの数
    uint32_t cores_used_x;      // CX:使うコアの横の数
    uint32_t cores_used_y;      // CY:使うコアの縦の数
    if(tiles_x <= usable_cores.x) {
        tiles_per_core_x = 1;
        cores_used_x = tiles_x;
    } else {
        tiles_per_core_x = (tiles_x + usable_cores.x - 1) / usable_cores.x;  // ⌈TXall ÷ 横の数⌉
        cores_used_x = (tiles_x + tiles_per_core_x - 1) / tiles_per_core_x;  // ⌈TXall ÷ TX⌉(例:32 タイルを 3 ずつなら 11 コア)
    }
    if(tiles_y <= usable_cores.y) {
        tiles_per_core_y = 1;
        cores_used_y = tiles_y;
    } else {
        tiles_per_core_y = (tiles_y + usable_cores.y - 1) / usable_cores.y;  // ⌈TYall ÷ 縦の数⌉
        cores_used_y = (tiles_y + tiles_per_core_y - 1) / tiles_per_core_y;  // ⌈TYall ÷ TY⌉(例:22 タイルを 3 ずつなら 8 コア。10 行すべては使わない)
    }
    // 端の塊(いちばん東の列・いちばん南の行のコア)の大きさ:前のコアが TX ずつ取った残り(1 以上 TX 以下になる)
    const uint32_t last_block_tiles_x = tiles_x - (cores_used_x - 1) * tiles_per_core_x;
    const uint32_t last_block_tiles_y = tiles_y - (cores_used_y - 1) * tiles_per_core_y;

    // L1 に入るか確かめる(バイト数は大きくなりうるので std::size_t で数える)
    // 使う量:u と u′ が TX × TY ページずつ、ほかの CB が 21 ページ(北・南・u・西隣・東隣が 2 ページずつで 10、西・東・0.25 が 1 ページずつで 3、行列 4 ページ、境界のタイル 2 ページ、結果 2 ページ)。
    //         1 ページ = 1 タイル = 2048 バイト。全コアで同じ大きさに作るので、どのコアでも同じ量になる(reference の作業場所は使わない)
    const std::size_t used_l1_bytes = (2 * static_cast<std::size_t>(tiles_per_core_x) * tiles_per_core_y + 16) * 2048;
    // 使える量:L1 全体から、tt-metal(ファームウェアなど)が使う先頭の部分を除いた量。
    //   allocator() は、デバイスのメモリの割り当てを受け持つもの。get_base_allocator_addr は、割り当てに使える場所の始まりのアドレス
    const std::size_t available_l1_bytes = mesh_device->l1_size_per_core() - mesh_device->allocator()->get_base_allocator_addr(HalMemType::L1);
    if (used_l1_bytes > available_l1_bytes) {
        std::printf("エラー: 1 コアの L1 に入りきりません(使う量 %zu バイト、使える量 %zu バイト。格子を小さくしてください)\n", used_l1_bytes,
                    available_l1_bytes);
        // 大きすぎたことも結果として残せるよう、[result] の行を表示する(run_params.sh が result.json に足して、次の組に進む。SPEC_COMMON.md の 7 章)
        const nlohmann::json result_line = {
            {"nx", nx}, {"ny", ny}, {"iterations", iterations}, {"seed", seed},
            {"cores_x", cores_used_x}, {"cores_y", cores_used_y}, {"cores", cores_used_x * cores_used_y},
            {"passed", nullptr}, {"error", "L1 に入りきらない"}, {"used_l1_bytes", used_l1_bytes}, {"available_l1_bytes", available_l1_bytes},
            {"environment", std::getenv("TT_METAL_SIMULATOR") != nullptr ? "sim" : "machine"}};
        std::printf("[result] %s\n", result_line.dump().c_str());
        mesh_device->close();  // デバイスを開いた後なので、閉じてから終える
        return 4;
    }
// ---- 【3b-2】DRAM のバッファを作る(1 ページ = 1 タイル = 2048 バイト。MeshBuffer::create)
//      - 入力(TXall × TYall ページ)、出力(入力と別。同じ大きさ。SPEC.md の 6.1)、0.25 のタイル(1 ページ)
//      - 0.25 のタイルには、ここで 0.25(bf16)を 1024 個書いておく(【手順 3c】の起動で reader が読むので、計測の前に要る)
//      - 定数のタイル(proposal3 だけ。6 ページ):ページ 0〜3 が東西の行列 P・Pᵀ・Q・Qᵀ、ページ 4 が西の境界のタイル(全部 1.0)、ページ 5 がほかの境界のタイル(全部 0)。
//        南北の行列は使わない(北・南は reader が作る)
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

    // 定数のタイル(proposal3 だけ):6 ページ。行列の要素 (行 i、列 j) は、ページの中の「面 × 256 + (i mod 16) × 16 + (j mod 16)」番目(面 = (i ÷ 16) × 2 + (j ÷ 16)。【2-2】と同じ式)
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

    // 時間の内訳を書く L1 の場所(measure_device_time のとき)。L1 のバッファを「L1 のバンクの数 × 256 バイト」で作ると、
    //   どのバンク(コア)にも 256 バイトずつ、同じ場所が確保される(CB とは重ならない)。カーネルは、測った値を最後にここへ書く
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
// ---- 【3b-3】プログラムを作り、CB とセマフォを作る(使う CX × CY コアすべてに同じ設定で → どのコアでも同じ L1 アドレスになる)
//      - CreateProgram と、コアの範囲 CoreRange({0, 0}, {CX − 1, CY − 1})
//      - CB:北・南・u・西隣・東隣 2 ページずつ、西・東・0.25 1 ページずつ、行列 4 ページ、境界のタイル 2 ページ、結果 2 ページ、u・u′ TX × TY ページずつ(端のコアも同じ大きさ)
//        proposal3 だけ(2026-12-16):reader → compute の CB(北・南・u・西隣・東隣)を 2 ページにする。compute が今のタイルを計算している間に、
//        reader が次のタイルを作れるようにする(proposal3_fix の 1 ページでは、reader と compute の仕事が交互になり、重ならなかった。実機の proposal3_fix_machine_time の内訳)。
//        西・東(c_2・c_3)は compute の中だけで使うので 1 ページのまま
//        北・南(c_0・c_1)は reader が作って置く(proposal3 では compute の中だけで使っていた)。proposal3 の北隣・南隣(c_6・c_7)は作らない
//        reference の作業場所(c_26)は、隣のタイルの面を読む場所だったので、proposal3 では作らない
//      - セマフォ:「着いた」と「進め」(CreateSemaphore。初めの値 0。戻り値の ID を実行時引数で渡す)
    Program program = CreateProgram();
    const tt::tt_metal::CoreRange all_cores({0, 0}, {cores_used_x - 1, cores_used_y - 1});  // 使うコアすべて(CX × CY)

    constexpr tt::CBIndex north_cb_tile = tt::CBIndex::c_0;  // 北のタイルの CB の番号
    create_circular_buffer(program, all_cores, north_cb_tile, 1);  // 1 ページ(2026-12-22 の proposal3:reader と compute を重ねない。重ねるのは proposal2)
    constexpr tt::CBIndex south_cb_tile = tt::CBIndex::c_1;  // 南のタイルの CB の番号
    create_circular_buffer(program, all_cores, south_cb_tile, 1);  // 1 ページ(2026-12-22 の proposal3:reader と compute を重ねない。重ねるのは proposal2)
    constexpr tt::CBIndex west_cb_tile = tt::CBIndex::c_2;   // 西のタイルの CB の番号
    create_circular_buffer(program, all_cores, west_cb_tile, 1);   // 西のタイルの CB:1 ページ
    constexpr tt::CBIndex east_cb_tile = tt::CBIndex::c_3;   // 東のタイルの CB の番号
    create_circular_buffer(program, all_cores, east_cb_tile, 1);   // 東のタイルの CB:1 ページ
    constexpr tt::CBIndex quarter_cb_tile = tt::CBIndex::c_4;  // 0.25 のタイルの CB の番号
    create_circular_buffer(program, all_cores, quarter_cb_tile, 1);  // 0.25 のタイルの CB:1 ページ
    // ここから proposal3 だけ:u と隣のタイル(reader → compute)、行列(reader が 1 回だけ置き、compute が最後まで使う)、境界のタイル(reader だけが使う)
    constexpr tt::CBIndex center_cb_tile = tt::CBIndex::c_5;  // u(計算するタイル)の CB の番号
    create_circular_buffer(program, all_cores, center_cb_tile, 1);  // 1 ページ(2026-12-22 の proposal3:reader と compute を重ねない。重ねるのは proposal2)
    constexpr tt::CBIndex west_neighbor_cb = tt::CBIndex::c_8;  // 西隣のタイルの CB の番号
    create_circular_buffer(program, all_cores, west_neighbor_cb, 1);  // 1 ページ(2026-12-22 の proposal3:reader と compute を重ねない。重ねるのは proposal2)
    constexpr tt::CBIndex east_neighbor_cb = tt::CBIndex::c_9;  // 東隣のタイルの CB の番号
    create_circular_buffer(program, all_cores, east_neighbor_cb, 1);  // 1 ページ(2026-12-22 の proposal3:reader と compute を重ねない。重ねるのは proposal2)
    constexpr tt::CBIndex matrix_cb = tt::CBIndex::c_10;  // 行列 P・Pᵀ・Q・Qᵀ の CB の番号
    create_circular_buffer(program, all_cores, matrix_cb, 4);  // 行列の CB:4 ページ(定数のタイルのページ 0〜3 と同じ順)
    constexpr tt::CBIndex boundary_cb = tt::CBIndex::c_11;  // 境界のタイルの CB の番号
    create_circular_buffer(program, all_cores, boundary_cb, 2);  // 境界のタイルの CB:2 ページ(西 1.0、ほか 0)

    constexpr tt::CBIndex result_cb = tt::CBIndex::c_16; // 結果の CB の番号
    create_circular_buffer(program, all_cores, result_cb, 2); // 結果の CB:2 ページ

    constexpr tt::CBIndex u_cb = tt::CBIndex::c_24;      // u の CB の番号
    create_circular_buffer(program, all_cores, u_cb, tiles_per_core_x * tiles_per_core_y);  // u の CB:TX × TY ページ
    constexpr tt::CBIndex u_prime_cb = tt::CBIndex::c_25;  // u′ の CB の番号
    create_circular_buffer(program, all_cores, u_prime_cb, tiles_per_core_x * tiles_per_core_y);  // u′ の CB:TX × TY ページ

    const uint32_t semaphore_arrive = CreateSemaphore(program, all_cores, 0);  // 初めの値 0
    const uint32_t semaphore_proceed = CreateSemaphore(program, all_cores, 0);  // 初めの値 0
// ---- 【3b-4】カーネルを作る
//      - reader:コンパイル時引数 TX、TY、TXall、TYall、CX、CY、Nx、Ny と、入力・0.25・定数のタイル(proposal3 だけ)の TensorAccessorArgs
//        (RISCV_0 と NoC 0。writer は RISCV_1 と NoC 1。SPEC.md の 6.5)
//      - writer:コンパイル時引数 TX、TY、TXall、TYall、CX、CY と、出力の TensorAccessorArgs
//      - compute:ComputeConfig(bf16 のまま = fp32_dest_acc_en は false)。HiFi4(行列積でも仮数を全部掛けるので、1.0 との積が元の値のままになる。../../proposal3_sim/proposal3.md の 5.3・6 章)
    std::vector<uint32_t> reader_compile_args = {tiles_per_core_x, tiles_per_core_y, tiles_x, tiles_y, cores_used_x, cores_used_y, nx, ny};
    TensorAccessorArgs(*input_buffer).append_to(reader_compile_args);  // 入力の TensorAccessorArgs を追加
    TensorAccessorArgs(*quarter_buffer).append_to(reader_compile_args);  // 0.25の TensorAccessorArgs を追加
    TensorAccessorArgs(*constant_buffer).append_to(reader_compile_args);  // 定数のタイルの TensorAccessorArgs を追加(proposal3 だけ)
    KernelHandle reader_kernel = CreateKernel(program, KERNEL_DIR "proposal3_reader.cpp", all_cores, DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = reader_compile_args, .defines = kernel_defines});  // reader:RISCV_0 と NoC 0

    std::vector<uint32_t> writer_compile_args = {tiles_per_core_x, tiles_per_core_y, tiles_x, tiles_y, cores_used_x, cores_used_y};
    TensorAccessorArgs(*output_buffer).append_to(writer_compile_args);  // 出力の TensorAccessorArgs を追加
    KernelHandle writer_kernel = CreateKernel(program, KERNEL_DIR "proposal3_writer.cpp", all_cores, DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = writer_compile_args, .defines = kernel_defines});  // writer:RISCV_1 と NoC 1(reader と別の NoC にして、取り合わないようにする)

    KernelHandle compute_kernel = CreateKernel(program, KERNEL_DIR "proposal3_kernel.cpp", all_cores, ComputeConfig{.math_fidelity = tt::tt_metal::MathFidelity::HiFi4, .defines = kernel_defines});  // 掛け算を 4 回に分けて全部の桁を掛ける(いちばん正確。CPU の答えとビットまで合わせるため)
// ---- 【3b-5】実行時引数を設定し、MeshWorkload にまとめる
//      - コア (0, 0) と全コアの NoC 座標を求める(worker_core_from_logical_core。全コアの分は、まとめ役が「進め」を配る先)
//      - コア (i, j) ごとに、塊の実際の大きさ(横 min(TX, TXall − i × TX)、縦も同じ)と、北・南・西・東の隣があるか・NoC 座標を求め、
//        3 つのカーネルの実行時引数を設定する(SetRuntimeArgs。並びは各カーネルのファイルの先頭の一覧と同じ)
//      - 反復回数は、全コアで同じ値なので共通の実行時引数にする(SetCommonRuntimeArgs。ここでは 0。【手順 3c】の書き換えがカーネルごとに 1 回で済む)
//      - MeshWorkload に add_program する(入れたあとのプログラムは workload.get_programs() で取れる)
    distributed::MeshWorkload workload;
    distributed::MeshCoordinateRange device_range = distributed::MeshCoordinateRange(mesh_device->shape());

    // ---- 全コアの NoC 座標を、行優先(コア (i, j) は j × CX + i 番目)に並べる。隣のコアの座標も、まとめ役が「進め」を配る先も、ここから取る
    std::vector<CoreCoord> all_core_noc_coords;  // 全コアの NoC 座標を入れる
    for (uint32_t j = 0; j < cores_used_y; j++) {
        for (uint32_t i = 0; i < cores_used_x; i++) {
            CoreCoord logical_core = mesh_device->worker_core_from_logical_core({i, j});  // 論理座標 (i, j)(0, 1, 2… と並んだ番号)から、NoC で相手を指す座標(とびとびの番号)に変換する
            all_core_noc_coords.push_back(logical_core);
        }
    }
    const CoreCoord coordinator_noc_core = all_core_noc_coords[0];  // コア (0, 0)(まとめ役)の NoC 座標。全コアが「着いた」を +1 しに行く先

    // ---- バッファの DRAM のアドレス(64 ビットで返るが、DRAM のアドレスは 32 ビットに収まるので uint32_t に直して渡す)
    const uint32_t input_address = static_cast<uint32_t>(input_buffer->address());      // 入力(reader が読む)
    const uint32_t quarter_address = static_cast<uint32_t>(quarter_buffer->address());  // 0.25 のタイル(reader が読む)
    const uint32_t output_address = static_cast<uint32_t>(output_buffer->address());    // 出力(writer が書く)
    const uint32_t constant_address = static_cast<uint32_t>(constant_buffer->address());  // 定数のタイル(reader が読む。proposal3 だけ)

    // ---- 共通の実行時引数(全コアで同じ値):番号 0 = 反復回数。ここでは 0(【手順 3c】の空の起動用)。【手順 3c】で本当の値に書き換える
    //      カーネルでは get_common_arg_val<uint32_t>(0) で読む
    //      番号 1 = 時間の内訳を書く L1 の場所(measure_device_time のときだけ使う。全コアで同じ)
    SetCommonRuntimeArgs(program, reader_kernel, {0, timing_address});
    SetCommonRuntimeArgs(program, writer_kernel, {0, timing_address});
    SetCommonRuntimeArgs(program, compute_kernel, {0, timing_address});

    // ---- コアごとの実行時引数。並びは各カーネルのファイルの先頭の「実行時引数」の一覧と同じ(カーネルは get_arg_val<uint32_t>(番号) で、この順に読む)
    //      CoreCoord の x・y は 64 ビット(std::size_t)なので、{ } の中に入れるときは static_cast<uint32_t> で直す({ } の中では、勝手に小さい型に直すとエラーになる)
    for (uint32_t j = 0; j < cores_used_y; j++) {
        for (uint32_t i = 0; i < cores_used_x; i++) {
            const CoreCoord core{i, j};  // このコアの論理座標(塊 (i, j) を受け持つ)
            // 塊の実際の大きさ:最後の列・行のコアだけ端の塊の大きさ。「条件 ? A : B」は、条件が正しければ A、違えば B になる書き方
            const uint32_t block_tiles_x = (i == cores_used_x - 1) ? last_block_tiles_x : tiles_per_core_x;
            const uint32_t block_tiles_y = (j == cores_used_y - 1) ? last_block_tiles_y : tiles_per_core_y;
            // 北・南・西・東の隣があるか(1 = ある、0 = ない = 格子の端なので境界の値を使う)と、その NoC 座標(ないときは {0, 0}。カーネルは見ない)
            const uint32_t has_north = (j > 0) ? 1 : 0;
            const uint32_t has_south = (j < cores_used_y - 1) ? 1 : 0;
            const uint32_t has_west = (i > 0) ? 1 : 0;
            const uint32_t has_east = (i < cores_used_x - 1) ? 1 : 0;
            const CoreCoord north_noc_core = has_north ? all_core_noc_coords[(j - 1) * cores_used_x + i] : CoreCoord{0, 0};
            const CoreCoord south_noc_core = has_south ? all_core_noc_coords[(j + 1) * cores_used_x + i] : CoreCoord{0, 0};
            const CoreCoord west_noc_core = has_west ? all_core_noc_coords[j * cores_used_x + (i - 1)] : CoreCoord{0, 0};
            const CoreCoord east_noc_core = has_east ? all_core_noc_coords[j * cores_used_x + (i + 1)] : CoreCoord{0, 0};

            // reader:23 個(reference の 22 個と、proposal3 だけの定数のタイルのアドレス)
            const std::vector<uint32_t> reader_args = {input_address, quarter_address, i, j, block_tiles_x, block_tiles_y, semaphore_proceed, semaphore_arrive, static_cast<uint32_t>(coordinator_noc_core.x), static_cast<uint32_t>(coordinator_noc_core.y), has_north, static_cast<uint32_t>(north_noc_core.x), static_cast<uint32_t>(north_noc_core.y), has_south, static_cast<uint32_t>(south_noc_core.x), static_cast<uint32_t>(south_noc_core.y), has_west, static_cast<uint32_t>(west_noc_core.x), static_cast<uint32_t>(west_noc_core.y), has_east, static_cast<uint32_t>(east_noc_core.x), static_cast<uint32_t>(east_noc_core.y), constant_address};
            SetRuntimeArgs(program, reader_kernel, core, reader_args);

            // writer:9 個。まとめ役(コア (0, 0))だけ、後ろに全コアの NoC 座標(x, y の順に CX × CY 組)を足す(最大 9 + 2 × 110 = 229 個。上限 341 個に収まる)
            std::vector<uint32_t> writer_args = {output_address, i, j, block_tiles_x, block_tiles_y, semaphore_arrive, semaphore_proceed, static_cast<uint32_t>(coordinator_noc_core.x), static_cast<uint32_t>(coordinator_noc_core.y)};
            if (i == 0 && j == 0) {  // && は「かつ」
                for (const CoreCoord& noc_core : all_core_noc_coords) {  // 入れ物の中身を 1 つずつ取り出して回す書き方(【1-3】の parameters.items() と同じ)
                    writer_args.push_back(static_cast<uint32_t>(noc_core.x));
                    writer_args.push_back(static_cast<uint32_t>(noc_core.y));
                }
            }
            SetRuntimeArgs(program, writer_kernel, core, writer_args);

            // compute:1 個(塊のタイルの数)
            SetRuntimeArgs(program, compute_kernel, core, {block_tiles_x * block_tiles_y});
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
    std::printf("[proposal3] 使うコア %u × %u = %u コア(使えるのは %zu × %zu)、1 コアの塊 %u × %u タイル(端の塊 %u × %u)\n", cores_used_x,
                cores_used_y, cores_used_x * cores_used_y, usable_cores.x, usable_cores.y, tiles_per_core_x, tiles_per_core_y, last_block_tiles_x,
                last_block_tiles_y);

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
                std::printf("[proposal3] 注意: 正解のファイル %s のヘッダか長さが合わないので、使えません(no-file とします)\n", answer_path.c_str());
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

// ---- 【9-4】比べて、不合格なら結果を保存する
//      - 内部のすべての点のビット列を比べ、違う点の数を数える
//      - 1 点でも違えば、/answers/failed/result_proposal3_<Nx>x<Ny>_seed<seed>_it<反復回数>.bin に保存する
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
        const std::string path = "/answers/failed/result_proposal3_" + std::to_string(nx) + "x" + std::to_string(ny) + "_seed" + std::to_string(seed) + "_it" + std::to_string(iterations) + ".bin";
        if (write_value_file(path, nx, ny, seed, iterations, environment, parameter_text, result_values)) {
            failed_path = path;
        }
    }

// ================================================================ 【手順 10】表示して、終了コードを返す
//      - 計測した時間(秒)と 1 秒あたりの更新点数(Nx × Ny × 反復回数 ÷ 時間)、準備の時間(方法 = 反復 0 回で 1 回起動)、
//        違う点の数 / 全部の点の数、合否、何と比べたか、不合格なら保存したファイルの名前を表示する(パラメータと分け方は表示済み)
//      - デバイスを閉じ(mesh_device->close())、終了コードを返す(合格 0、不合格 2)
    const double updates_per_second = static_cast<double>(nx) * ny * iterations / end_time;  // 1 秒あたりの更新点数
    std::printf("[proposal3] 計測した時間:%.6f 秒(手順 4〜8)、1 秒あたりの更新点数:%.4e\n", end_time, updates_per_second);
    std::printf("[proposal3] 準備の時間:%.3f 秒(手順 3a〜3c。方法:反復 0 回で 1 回起動して JIT コンパイルを済ませる)\n", preparation_end_time);
    if (answer_loaded) {
        std::printf("[proposal3] 正誤チェック:違う点 %zu / %zu 点 → %s\n", mismatch_count, result_values.size(), check_status.c_str());
    } else {
        std::printf("[proposal3] 正誤チェック:no-file(正解のファイルがない)\n");
    }
    if (check_status == "failure") {
        const uint32_t mismatch_x = static_cast<uint32_t>(first_mismatch_index % nx);
        const uint32_t mismatch_y = static_cast<uint32_t>(first_mismatch_index / nx);
        std::printf("[proposal3] 最初に違った点:(x = %u, y = %u) デバイス 0x%04X、正解 0x%04X\n", mismatch_x, mismatch_y, result_values[first_mismatch_index], answer_values[first_mismatch_index]);
    }
    std::printf("[proposal3] 比べた相手:%s\n", compared_with.c_str());
    if (check_status == "failure") {
        std::printf("[proposal3] デバイスの結果の保存:%s\n", failed_path.empty() ? "しなかった(/answers がない、または書けなかった)" : failed_path.c_str());
    }

    // ---- 時間の内訳を表示する(ホスト側の 3 つと、measure_device_time のときはデバイス側の区間ごとのサイクル数)
    std::printf("[proposal3] 計測した時間の内訳:初期値の書き込み %.6f 秒、カーネルの実行 %.6f 秒、結果の読み出し %.6f 秒\n", write_seconds, kernel_seconds,
                read_seconds);
    nlohmann::json device_breakdown = nlohmann::json::array();  // デバイス側の内訳([result] に入れる)
    if (measure_device_time) {
        // 区間の一覧:どのカーネル(スレッド)の、何の区間か、測った値の番号、そのカーネルの「全体」の番号(割合の分母)
        struct TimingPart { const char* kernel; const char* part; uint32_t slot; uint32_t total_slot; };
        // 番号の並び:reader 0〜6、UNPACK 7〜9、MATH 10〜15、PACK 16〜22、writer 23〜29(カーネルと同じ。reference と違い、compute が行列積と足し算の 2 段なので数が多い)
        const TimingPart parts[] = {
            {"reader", "全体", 0, 0}, {"reader", "初期値の読み込み(始まりから)", 1, 0}, {"reader", "同期の待ち(進め)", 2, 0},
            {"reader", "CB の空きの待ち", 3, 0}, {"reader", "タイルを写す(自分・西隣・東隣の 3 枚)", 4, 0}, {"reader", "北・南のタイルを作る(行をずらして写す 16 回)", 30, 0},
            {"reader", "隣のコアから読む(コア間の通信。出すまで)", 31, 0}, {"reader", "写し終わりの待ち(自分の L1 だけのタイル)", 5, 0}, {"reader", "読み終わりの待ち(隣のコアからも読んだタイル)", 32, 0},
            {"reader", "push", 6, 0},
            {"unpack", "全体", 7, 7}, {"unpack", "入力の待ち(reader から u・西隣・東隣)", 8, 7}, {"unpack", "北・南(reader から)と西・東(行列積の結果)の待ち", 9, 7},
            {"math", "全体", 10, 10}, {"math", "入力の待ち(reader から。MATH が自分で確かめた)", 11, 10}, {"math", "DST の待ち(合計)", 12, 10},
            {"math", "タイル作成の FPU(行列積 4 回)", 13, 10}, {"math", "行列積の結果(西・東)の待ち", 14, 10}, {"math", "ステンシル計算の FPU(足し算 3 回と × 0.25)", 15, 10},
            {"pack", "全体", 16, 16}, {"pack", "西・東の CB の空きの待ち", 17, 16}, {"pack", "行列積を待つ", 18, 16},
            {"pack", "行列積の結果の pack と push", 19, 16}, {"pack", "結果の CB の空きの待ち", 20, 16}, {"pack", "4 回の演算を待つ", 21, 16},
            {"pack", "pack と push", 22, 16},
            {"writer", "全体", 23, 23}, {"writer", "最初の同期", 24, 23}, {"writer", "結果の待ち", 25, 23}, {"writer", "u′ に写す", 26, 23},
            {"writer", "書き終わりの待ちと着いたの +1", 27, 23}, {"writer", "まとめ役の待ちと配る処理", 28, 23}, {"writer", "DRAM に書き戻す", 29, 23}};
        std::printf("[proposal3] デバイス側の時間の内訳(サイクル数。全コアの平均と最大。割合は、そのカーネルの全体の平均に対して):\n");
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
            std::printf("  %-7s %-50s 平均 %14.0f  最大 %14llu  %6.2f %%\n", part.kernel, part.part, mean, static_cast<unsigned long long>(maximum), percent);
            device_breakdown.push_back({{"kernel", part.kernel}, {"part", part.part}, {"mean_cycles", mean}, {"max_cycles", maximum}, {"percent", percent}});
        }
    }

    // 結果を 1 行の JSON で表示する(run_params.sh がこの行を読んで result.json に足す。SPEC_COMMON.md の 7 章)
    const nlohmann::json result_line = {
        {"nx", nx}, {"ny", ny}, {"iterations", iterations}, {"seed", seed},
        {"measured_seconds", end_time}, {"preparation_seconds", preparation_end_time}, {"updates_per_second", updates_per_second},
        {"cores_x", cores_used_x}, {"cores_y", cores_used_y}, {"cores", cores_used_x * cores_used_y},
        {"check", check_status}, {"passed", answer_loaded ? nlohmann::json(passed) : nlohmann::json(nullptr)}, {"checked", answer_loaded},  // check は pass・failure・no-file。比べなかったときの合否は null
        {"mismatches", answer_loaded ? nlohmann::json(mismatch_count) : nlohmann::json(nullptr)}, {"points", result_values.size()},
        {"environment", environment == 0 ? "sim" : "machine"},
        {"write_seconds", write_seconds}, {"kernel_seconds", kernel_seconds}, {"read_seconds", read_seconds},
        {"device_breakdown", device_breakdown}};
    std::printf("[result] %s\n", result_line.dump().c_str());

    mesh_device->close();  // デバイスを閉じる
    return (check_status == "failure") ? 2 : 0;  // failure は 2、pass・no-file は 0(2026-12-15 から。no-file でも run_params.sh が次の組に進めるように)
}
