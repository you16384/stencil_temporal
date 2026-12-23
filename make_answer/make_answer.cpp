// make_answer:答え合わせ用の正解(CPU で計算したステンシルの結果)を作るプログラム
//
// 5 点の Jacobi 法を CPU で計算し、正解のファイル(SPEC_COMMON.md の 6 章と同じ名前・同じ形)を、リポジトリの answers/ の直下に書く。
// デバイス(Blackhole)も tt-metal も使わない。ホストで直接コンパイルして動かす(2026-12-14。ブランチ make-answer):
//     g++ -std=c++17 -O2 -pthread -o make_answer make_answer.cpp
//     ./make_answer
// reference・reference_dram・proposal1 などのプログラムが、このファイルを読んで答え合わせをする。
//
// ==== 作る組(下の「設定」の定数で決める。引数は取らない) ====
//   格子:1 コアの塊が k × k タイルになる大きさ 352k × 320k(横 11・縦 10 のコアに分けると TX = TY = k)、k = BLOCK_FIRST 〜 BLOCK_LAST
//   seed:SEED_FIRST 〜 SEED_LAST、反復回数:ITERATIONS。いまは k = 1〜16 × seed 1 × 65536 回 = 16 組
//   並び:seed ごとに、k の小さい順(途中で止めても、seed の小さい順にすべての大きさがそろう)
//   もうある正解のファイル(ヘッダと長さが合うもの)は飛ばす(OVERWRITE が true なら作り直す)。止めても、もう一度動かせば続きから作る
//
// ==== 計算(SPEC_COMMON.md の 2 章・4 章。reference.cpp の【9-3】と同じ結果になる) ====
//   初期値:std::mt19937(seed) と uniform_real_distribution<float>(0, 1) で、行優先に Nx × Ny 個作り、最も近い bf16 に丸める
//   境界  :西(x = −1)は 1.0、東・北・南は 0.0
//   1 反復:u′(x, y) = (((西 + 東) + 北) + 南) × 0.25。足し算は FPU の bf16 の足し算をまねる(device_add)。× 0.25 は誤差なし
//   device_add は、reference.cpp と同じ double で計算する版と、同じ結果を整数だけで速く出す版(add_bits)の 2 つを持つ。
//   ふだんは速い add_bits を使う。SELF_TEST を true にすると、計算はせず、0 以上のすべての bf16 の組(約 10 億組)で 2 つが同じかを確かめる
//   (2026-12-14 に確かめた:違い 0)
//
// ==== 起動したときの確かめ ====
//   uniform_real_distribution の作り方は C++ の規格で決まっておらず、標準ライブラリに任されている。
//   そこで、352 × 320・seed 12345 の初期値のハッシュ(FNV-1a)が、デバイスのプログラムと同じコンテナの標準ライブラリで求めた値と同じかを確かめる。
//   違えば(初期値が reference などと違うので)、何も書かずに止まる(終了コード 1)
//
// ==== 出すもの ====
//   <リポジトリ>/answers/answer_<Nx>x<Ny>_seed<seed>_it<反復回数>.bin(answers/ は git の外なので、ブランチを変えても残る)
//   置き場所は、実行ファイルの場所(/proc/self/exe)から求める(make_answer/ の 1 つ上の answers/)。なければ作る
//   中身:ヘッダ(uint32 × 9:印 0x4A414342、仕様の版 1、Nx、Ny、seed、反復回数、作った環境 1(machine)、値の数、0)+ 内部の点の bf16 を行優先に
//
// ==== 終了コード ====
//   0 = 全部作れた(または、もうあった)、1 = ファイルを書けなかった・確かめで違いがあった

#include <algorithm>
#include <atomic>  // 束の番号と、反復ごとの待ち合わせ(SpinBarrier)
#include <chrono>
#include <cmath>    // frexp・ldexp・round(device_add)
#include <cstdint>
#include <cstdio>
#include <cstdlib>  // strtoul(引数)
#include <cstring>  // memcpy
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

// ---------------------------------------------------------------- 設定(変えるときは書き換えて、コンパイルし直す)
// 下の 5 つは既定の値(2026-12-21:k = 1〜16 × seed 1 だけ × 65536 回の 16 組。利用者の指示で、答え合わせは seed 1 だけにして時間を減らした)。
// 2026-12-18 から、引数 ./make_answer <k の最初> <k の最後> <seed の最初> <seed の最後> <反復回数> でも変えられる
uint32_t BLOCK_FIRST = 1;     // k の最初(1 コアの塊が k × k タイル。格子は 352k × 320k)
uint32_t BLOCK_LAST = 16;      // k の最後
uint32_t SEED_FIRST = 1;      // 乱数の種の最初
uint32_t SEED_LAST = 10;     // 乱数の種の最後
uint32_t ITERATIONS = 65536;   // 反復回数
constexpr bool OVERWRITE = false;       // true なら、もうある正解のファイルも作り直す
constexpr bool SELF_TEST = false;       // true なら、正解は作らず、add_bits と device_add がすべての組で同じかを確かめるだけ

// ---------------------------------------------------------------- 定数(SPEC_COMMON.md の 6 章。reference.cpp と同じ値)
constexpr uint32_t file_magic = 0x4A414342;  // 印(このプロジェクトのファイルだという目印)
constexpr uint32_t spec_version = 1;         // 仕様の版(初期値の作り方・境界・計算の順番を変えたら上げる)
constexpr uint32_t environment_machine = 1;  // 作った環境(sim = 0、machine = 1)。記録として書く(答えは環境によらない)
constexpr uint64_t initial_values_hash = 0x2330EE672A21A7C7ULL;  // 352 × 320・seed 12345 の初期値の FNV-1a(コンテナの g++・clang++ とホストの g++ 11 で同じ値。2026-12-14)

// ---------------------------------------------------------------- 関数(2 か所以上から呼ぶもの)

// float_to_bf16:float を bfloat16(uint16_t のビット列)に直す。最も近い値に丸め、ちょうど中間なら偶数の方にする(reference.cpp と同じ)
// 方法:float のビット列の上 16 ビットを取り、捨てる下 16 ビットの先頭(丸めのビット)と残り(sticky)、残す側の最下位ビットを見て繰り上げる
// 位置づけ:初期値を作るのと(【手順 3・5】)、quarter_bits・self_test で使う
uint16_t float_to_bf16(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    uint16_t bf16_bits = static_cast<uint16_t>(bits >> 16);
    const uint32_t round_bit = (bits >> 15) & 1;
    const uint32_t sticky_bits = bits & 0x7FFF;
    if (round_bit && (sticky_bits || (bf16_bits & 1))) {
        bf16_bits++;
    }
    return bf16_bits;
}

// bf16_to_float:bfloat16(uint16_t のビット列)を float に直す(値は変わらない。reference.cpp と同じ)
// 位置づけ:device_add を使うところ(add_bits の例外の場合と self_test)で使う
float bf16_to_float(uint16_t bits) {
    const uint32_t float_bits = static_cast<uint32_t>(bits) << 16;
    float value;
    std::memcpy(&value, &float_bits, sizeof(value));
    return value;
}

// device_add:FPU の bf16 の足し算(DST も bf16)を、CPU でビットまで同じにまねる(reference.cpp の device_add と同じ。NOTES.md の「FPU の bf16 の足し算の丸め方」)
// 方法:1. 指数の大きい方にそろえ、小さい方を「大きい方の最上位ビットから 11 ビット目」の単位に丸める(ちょうど中間なら 0 から遠い方)
//       2. 足した結果を bf16(仮数 8 ビット)に丸める。ちょうど中間なら 0 から遠い方
// 位置づけ:add_bits が扱わない値(負・非正規化数・無限大など)のときと、self_test で add_bits と比べるのに使う
float device_add(float first, float second) {
    double sum = static_cast<double>(first) + second;
    if (first != 0.0f && second != 0.0f) {
        int first_exponent = 0;
        int second_exponent = 0;
        std::frexp(first, &first_exponent);
        std::frexp(second, &second_exponent);
        const bool first_is_larger = first_exponent >= second_exponent;
        const double unit = std::ldexp(1.0, (first_is_larger ? first_exponent : second_exponent) - 11);
        const double larger = first_is_larger ? first : second;
        const double smaller = first_is_larger ? second : first;
        sum = larger + std::round(smaller / unit) * unit;
    }
    if (sum == 0.0) {
        return 0.0f;
    }
    int exponent = 0;
    const double mantissa = std::frexp(sum, &exponent);
    return static_cast<float>(std::ldexp(std::round(mantissa * 256.0) / 256.0, exponent));
}

// add_bits:device_add と同じ結果を、bf16 のビット列のまま整数だけで求める(速くするため。2026-12-14)
// 方法:0 以上の正規化数 a・b を、指数の欄 f(1〜254)と、隠れた 1 を足した仮数 s(128〜255)に分ける(値 = s × 2^(f − 134))。
//   指数の大きい方 L の単位 2^(f_L − 137) で数えると、大きい方は s_L × 8。小さい方は、指数の差 d = f_L − f_S で
//   s_S × 2^(3 − d)(d ≤ 3 ならちょうど割り切れる。d > 3 なら半分を足して切り捨て = 0 から遠い方への丸め)。
//   足した T(1024 以上 4096 未満)を 8 ビットに丸める:T < 2048 なら (T + 4) ÷ 8、そうでなければ (T + 8) ÷ 16 で指数 +1。256 になったら 128 にして指数 +1。
//   どちらかが 0 なら、もう一方をそのまま返す。負の数・非正規化数・無限大・NaN は device_add に任せる(ステンシルの値は 0 以上の正規化数か 0 なので、ふつうは通らない)
// 位置づけ:【手順 6】の 1 点の計算で、1 点に 3 回(西 + 東、+ 北、+ 南)呼ぶ
uint16_t add_bits(uint16_t first, uint16_t second) {
    if (first == 0) {
        return second;
    }
    if (second == 0) {
        return first;
    }
    const uint32_t first_field = (first >> 7) & 0xFF;    // 指数の欄
    const uint32_t second_field = (second >> 7) & 0xFF;
    if ((first & 0x8000) || (second & 0x8000) || first_field == 0 || second_field == 0 || first_field == 255 || second_field == 255) {
        return float_to_bf16(device_add(bf16_to_float(first), bf16_to_float(second)));  // 扱わない値(device_add の結果は bf16 でちょうど表せる)
    }
    const bool first_is_larger = first_field >= second_field;
    const uint32_t large_field = first_is_larger ? first_field : second_field;
    const uint32_t small_field = first_is_larger ? second_field : first_field;
    const uint32_t large_mantissa = 128 | ((first_is_larger ? first : second) & 0x7F);  // 隠れた 1 を足した仮数
    const uint32_t small_mantissa = 128 | ((first_is_larger ? second : first) & 0x7F);
    const uint32_t difference = large_field - small_field;  // d
    uint32_t small_units = 0;  // 小さい方を、単位 2^(f_L − 137) で数えて丸めた数
    if (difference <= 3) {
        small_units = small_mantissa << (3 - difference);
    } else if (difference < 20) {
        small_units = (small_mantissa + (1u << (difference - 4))) >> (difference - 3);  // 半分を足して切り捨て
    }
    const uint32_t total = large_mantissa * 8 + small_units;  // T
    uint32_t field = large_field;
    uint32_t mantissa = 0;
    if (total < 2048) {
        mantissa = (total + 4) >> 3;
    } else {
        mantissa = (total + 8) >> 4;
        field++;
    }
    if (mantissa == 256) {
        mantissa = 128;
        field++;
    }
    if (field >= 255) {
        return float_to_bf16(device_add(bf16_to_float(first), bf16_to_float(second)));  // 大きすぎる(ふつうは通らない)
    }
    return static_cast<uint16_t>((field << 7) | (mantissa & 0x7F));
}

// quarter_bits:bf16 の値を 0.25 倍する(float で × 0.25 してから bf16 に丸めるのと同じ結果)
// 方法:指数の欄が 3 以上の 0 以上の正規化数なら、指数の欄から 2 を引くだけ(ちょうど 4 で割れる)。それ以外は float で計算する
// 位置づけ:【手順 6】の 1 点の計算と、【手順 2】の self_test で使う
uint16_t quarter_bits(uint16_t value) {
    const uint32_t field = (value >> 7) & 0xFF;
    if (!(value & 0x8000) && field >= 3 && field != 255) {
        return static_cast<uint16_t>(value - (2 << 7));
    }
    return float_to_bf16(bf16_to_float(value) * 0.25f);
}

// ================================================================ main
// main:設定の組を順に、CPU で計算して正解のファイルを書く
// 方法:【手順 1〜6】を上から順に行う(組ごとに【手順 3〜6】を繰り返す)
// SpinBarrier:決まった数のスレッドがそろうまで待つ(C++17 には std::barrier がないので作る。反復ごとに 1 回使う。2026-12-18)
//   最後に来たスレッドが「世代」を 1 つ進め、ほかのスレッドは世代が変わるまで回って待つ(長くなったら yield して CPU を譲る)
class SpinBarrier {
public:
    explicit SpinBarrier(uint32_t total) : total_(total) {}
    void wait() {
        const uint32_t generation = generation_.load(std::memory_order_acquire);
        if (arrived_.fetch_add(1, std::memory_order_acq_rel) + 1 == total_) {
            arrived_.store(0, std::memory_order_relaxed);
            generation_.fetch_add(1, std::memory_order_release);
            return;
        }
        uint32_t spins = 0;
        while (generation_.load(std::memory_order_acquire) == generation) {
            if (++spins > 2000) {
                std::this_thread::yield();
            }
        }
    }

private:
    const uint32_t total_;
    std::atomic<uint32_t> arrived_{0};
    std::atomic<uint32_t> generation_{0};
};

int main(int argc, char** argv) {
// ================================================================ 【手順 1】準備:引数(なし、または 5 つ)、置き場所、スレッドの数
    if (argc != 1 && argc != 6) {
        std::printf("使い方: ./make_answer [<k の最初> <k の最後> <seed の最初> <seed の最後> <反復回数>](省くと make_answer.cpp の先頭の「設定」の値)\n");
        return 1;
    }
    if (argc == 6) {
        uint32_t* const targets[5] = {&BLOCK_FIRST, &BLOCK_LAST, &SEED_FIRST, &SEED_LAST, &ITERATIONS};
        for (int index = 0; index < 5; index++) {
            char* end = nullptr;
            const unsigned long value = std::strtoul(argv[index + 1], &end, 10);
            if (end == argv[index + 1] || *end != '\0' || value == 0 || value > 0xFFFFFFFFUL) {
                std::printf("エラー: 引数 %s は 1 以上の整数にしてください\n", argv[index + 1]);
                return 1;
            }
            *targets[index] = static_cast<uint32_t>(value);
        }
        if (BLOCK_FIRST > BLOCK_LAST || SEED_FIRST > SEED_LAST) {
            std::printf("エラー: 最初は最後以下にしてください\n");
            return 1;
        }
    }
    std::printf("[make_answer] k = %u〜%u、seed %u〜%u、反復 %u 回\n", BLOCK_FIRST, BLOCK_LAST, SEED_FIRST, SEED_LAST, ITERATIONS);
    std::error_code error;
    const std::filesystem::path executable = std::filesystem::read_symlink("/proc/self/exe", error);  // 実行ファイルの場所
    if (error) {
        std::printf("エラー: 実行ファイルの場所が分かりません(%s)\n", error.message().c_str());
        return 1;
    }
    const std::filesystem::path answers_dir = executable.parent_path().parent_path() / "answers";  // make_answer/ の 1 つ上の answers/
    std::filesystem::create_directories(answers_dir, error);  // なければ作る(あれば何もしない)
    if (error || !std::filesystem::is_directory(answers_dir)) {
        std::printf("エラー: 置き場所 %s を作れません(%s)\n", answers_dir.c_str(), error.message().c_str());
        return 1;
    }
    const uint32_t thread_count = std::max(1u, std::thread::hardware_concurrency());  // 同時に動かすスレッドの数(この PC の CPU のスレッドの数)
    std::printf("[make_answer] 置き場所 %s、スレッド %u 個\n", answers_dir.c_str(), thread_count);

// ================================================================ 【手順 2】(SELF_TEST なら)add_bits と device_add を、0 以上のすべての bf16 の組で比べて終わる
// - 値は 0 と、指数の欄 1〜254 の正規化数(32513 個)。その全部の組(約 10 億組)をスレッドに分けて比べる。quarter_bits も 32513 個で比べる
    if (SELF_TEST) {
        const auto start_time = std::chrono::steady_clock::now();
        std::vector<uint16_t> values = {0};
        for (uint32_t field = 1; field <= 254; field++) {
            for (uint32_t mantissa = 0; mantissa < 128; mantissa++) {
                values.push_back(static_cast<uint16_t>((field << 7) | mantissa));
            }
        }
        std::vector<uint64_t> mismatches(thread_count, 0);  // スレッドごとの違う組の数
        std::vector<std::thread> threads;
        for (uint32_t thread_index = 0; thread_index < thread_count; thread_index++) {
            threads.emplace_back([&, thread_index]() {
                for (std::size_t first = thread_index; first < values.size(); first += thread_count) {
                    for (std::size_t second = 0; second < values.size(); second++) {
                        const uint16_t fast = add_bits(values[first], values[second]);
                        const uint16_t slow = float_to_bf16(device_add(bf16_to_float(values[first]), bf16_to_float(values[second])));
                        if (fast != slow) {
                            if (mismatches[thread_index] == 0) {
                                std::printf("  違う組の例:0x%04X + 0x%04X → add_bits 0x%04X、device_add 0x%04X\n", values[first], values[second], fast, slow);
                            }
                            mismatches[thread_index]++;
                        }
                    }
                }
            });
        }
        for (std::thread& thread : threads) {
            thread.join();
        }
        uint64_t total_mismatches = 0;
        for (const uint64_t count : mismatches) {
            total_mismatches += count;
        }
        for (const uint16_t value : values) {
            if (quarter_bits(value) != float_to_bf16(bf16_to_float(value) * 0.25f)) {
                total_mismatches++;
            }
        }
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time).count();
        std::printf("[make_answer] self_test:%zu × %zu 組の足し算と %zu 個の × 0.25 を比べ、違いは %llu(%.1f 秒)→ %s\n", values.size(), values.size(), values.size(),
                    static_cast<unsigned long long>(total_mismatches), seconds, total_mismatches == 0 ? "同じ" : "違いあり");
        return total_mismatches == 0 ? 0 : 1;
    }

// ================================================================ 【手順 3】初期値の乱数が、デバイスのプログラムと同じかを確かめる(起動したときの確かめ)
// - 352 × 320・seed 12345 の初期値(【手順 5】と同じ作り方)の FNV-1a が、initial_values_hash と同じでなければ止まる
    {
        std::mt19937 engine(12345);
        std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
        uint64_t hash = 1469598103934665603ULL;  // FNV-1a(64 ビット)の初めの値
        for (uint32_t index = 0; index < 352 * 320; index++) {
            const uint16_t value = float_to_bf16(uniform(engine));
            hash = (hash ^ (value & 0xFF)) * 1099511628211ULL;  // 下の 1 バイト
            hash = (hash ^ (value >> 8)) * 1099511628211ULL;    // 上の 1 バイト
        }
        if (hash != initial_values_hash) {
            std::printf("エラー: 初期値の乱数が、デバイスのプログラム(コンテナの標準ライブラリ)と違います(ハッシュ 0x%016llX、正しくは 0x%016llX)。\n"
                        "       この PC の標準ライブラリでは、reference などと同じ初期値を作れないので、何も書かずに止まります\n",
                        static_cast<unsigned long long>(hash), static_cast<unsigned long long>(initial_values_hash));
            return 1;
        }
    }

    const uint32_t set_count = (BLOCK_LAST - BLOCK_FIRST + 1) * (SEED_LAST - SEED_FIRST + 1);  // 作る組の数
    uint32_t set_number = 0;            // 何組目か(表示に使う)
    uint32_t made = 0, skipped = 0;     // 作った組・飛ばした組の数(最後に表示する)
    const auto all_start_time = std::chrono::steady_clock::now();
    for (uint32_t seed = SEED_FIRST; seed <= SEED_LAST; seed++) {
        for (uint32_t block = BLOCK_FIRST; block <= BLOCK_LAST; block++) {
            set_number++;
            const uint32_t nx = 352 * block, ny = 320 * block;  // 格子の内部の横・縦の点の数
            const std::size_t point_count = static_cast<std::size_t>(nx) * ny;  // 内部の点の数
            const auto start_time = std::chrono::steady_clock::now();
            const std::filesystem::path path = answers_dir / ("answer_" + std::to_string(nx) + "x" + std::to_string(ny) + "_seed" + std::to_string(seed) + "_it" + std::to_string(ITERATIONS) + ".bin");

// ================================================================ 【手順 4】正解のファイルがもうあれば飛ばす(OVERWRITE なら作り直す)
// - ヘッダの 1〜6・8(印・版・Nx・Ny・seed・反復回数・値の数)と長さが合えば、できているとみなす(7 の作った環境は見ない。答えは環境によらない)
            if (!OVERWRITE) {
                std::ifstream file(path, std::ios::binary);
                if (file) {
                    uint32_t header[9] = {};
                    file.read(reinterpret_cast<char*>(header), sizeof(header));
                    const bool header_matches = file && header[0] == file_magic && header[1] == spec_version && header[2] == nx && header[3] == ny &&
                                                header[4] == seed && header[5] == ITERATIONS && header[7] == point_count;
                    const std::uintmax_t expected_size = sizeof(header) + header[8] + point_count * sizeof(uint16_t);
                    if (header_matches && std::filesystem::file_size(path, error) == expected_size) {
                        std::printf("[make_answer] %u / %u:%s はもうあるので飛ばします\n", set_number, set_count, path.c_str());
                        skipped++;
                        continue;
                    }
                    std::printf("[make_answer] 注意:%s のヘッダか長さが合わないので、作り直します\n", path.c_str());
                }
            }

// ================================================================ 【手順 5】初期値を作る(reference.cpp の【2-1】と同じ)
// - std::mt19937(seed) と uniform_real_distribution<float>(0, 1) で、行優先(y = 0 の行の x = 0, 1, …、次の行…)に作り、最も近い bf16 に丸める
            std::vector<uint16_t> current(point_count);  // 今の反復の入力(行優先)
            std::vector<uint16_t> next(point_count);     // 今の反復の出力
            {
                std::mt19937 engine(seed);
                std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
                for (std::size_t index = 0; index < point_count; index++) {
                    current[index] = float_to_bf16(uniform(engine));
                }
            }

// ================================================================ 【手順 6】反復回数だけ計算して、正解のファイルを書く(reference.cpp の【9-3】と同じ順番・同じ丸め)
// - 1 点:((西 + 東) + 北) + 南 を add_bits で足し、quarter_bits で × 0.25。格子の外は境界の値(西 1.0 = 0x3F80、ほか 0)
// - 行を小さな束に分け、使い回すスレッドが空いたものから取って計算する。全部のスレッドが終わってから次の反復に進む(読む場所と書く場所を反復ごとに入れ替える)
// - 書きかけのファイルが残らないよう、いったん「名前 + .tmp」に書いてから、名前を変える
            // 2026-12-18 の速くする直し(結果は前と同じ):
            //   - スレッドは組ごとに 1 回だけ作り、全部の反復で使い回す(前は反復ごとに作り直していた)
            //   - 行を小さな束(チャンク)に分け、空いたスレッドから順に取る。P コアと E コアのように速さが違っても、遅いスレッドを待ちにくい
            //   - 反復 i は buffers[i mod 2] を読んで buffers[(i + 1) mod 2] に書く。反復の終わりに、全部のスレッドがそろうのを待つ(SpinBarrier)
            const uint32_t used_threads = std::min(thread_count, ny);  // 行より多いスレッドは使わない
            const uint32_t chunk_rows = std::max(1u, ny / (used_threads * 8));  // 1 つの束の行の数(スレッドあたり 8 束くらい)
            const uint32_t chunk_count = (ny + chunk_rows - 1) / chunk_rows;
            uint16_t* const buffers[2] = {current.data(), next.data()};
            std::atomic<uint32_t> next_chunk[2];  // 反復の偶奇ごとの、次に取る束の番号(使わない側を、前の反復のうちに 0 に戻す)
            next_chunk[0].store(0);
            next_chunk[1].store(0);
            SpinBarrier barrier(used_threads);
            auto worker = [&](uint32_t thread_index) {
                for (uint32_t iteration = 0; iteration < ITERATIONS; iteration++) {
                    const uint32_t parity = iteration & 1;
                    if (thread_index == 0) {
                        next_chunk[parity ^ 1].store(0, std::memory_order_relaxed);  // 次の反復の数え始め(次の反復は、この反復の終わりの待ち合わせのあと)
                    }
                    const uint16_t* const input = buffers[parity];
                    uint16_t* const output_all = buffers[parity ^ 1];
                    while (true) {
                        const uint32_t chunk = next_chunk[parity].fetch_add(1, std::memory_order_relaxed);
                        if (chunk >= chunk_count) {
                            break;
                        }
                        const uint32_t first_row = chunk * chunk_rows;
                        const uint32_t end_row = std::min(ny, first_row + chunk_rows);
                        for (uint32_t y = first_row; y < end_row; y++) {
                            const uint16_t* row = input + static_cast<std::size_t>(y) * nx;            // この行
                            const uint16_t* north_row = (y > 0) ? row - nx : nullptr;                // 1 行上(なければ境界)
                            const uint16_t* south_row = (y + 1 < ny) ? row + nx : nullptr;           // 1 行下
                            uint16_t* output = output_all + static_cast<std::size_t>(y) * nx;
                            for (uint32_t x = 0; x < nx; x++) {
                                const uint16_t west = (x > 0) ? row[x - 1] : 0x3F80;   // 西の境界は 1.0
                                const uint16_t east = (x + 1 < nx) ? row[x + 1] : 0;   // 東・北・南の境界は 0
                                const uint16_t north = north_row ? north_row[x] : 0;
                                const uint16_t south = south_row ? south_row[x] : 0;
                                output[x] = quarter_bits(add_bits(add_bits(add_bits(west, east), north), south));
                            }
                        }
                    }
                    barrier.wait();  // 全部のスレッドが、この反復を書き終えた
                }
            };
            {
                std::vector<std::thread> threads;
                for (uint32_t thread_index = 1; thread_index < used_threads; thread_index++) {
                    threads.emplace_back(worker, thread_index);
                }
                worker(0);  // このスレッドも計算する
                for (std::thread& thread : threads) {
                    thread.join();
                }
            }
            if (ITERATIONS % 2 == 1) {
                current.swap(next);  // 反復回数が奇数なら、最後の値は next にある
            }
            {
                const std::filesystem::path temporary_path = path.string() + ".tmp";
                std::ofstream file(temporary_path, std::ios::binary | std::ios::trunc);
                const uint32_t header[9] = {file_magic, spec_version, nx, ny, seed, ITERATIONS, environment_machine, static_cast<uint32_t>(point_count), 0};
                file.write(reinterpret_cast<const char*>(header), sizeof(header));
                file.write(reinterpret_cast<const char*>(current.data()), static_cast<std::streamsize>(point_count * sizeof(uint16_t)));
                file.close();
                if (file.fail()) {
                    std::printf("エラー: %s を書けませんでした(answers/ に書く権限がない場合は、sudo chown -R $USER <リポジトリ>/answers)\n", temporary_path.c_str());
                    return 1;
                }
                std::filesystem::rename(temporary_path, path, error);
                if (error) {
                    std::printf("エラー: %s を %s に名前を変えられませんでした(%s)\n", temporary_path.c_str(), path.c_str(), error.message().c_str());
                    return 1;
                }
            }
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time).count();
            std::printf("[make_answer] %u / %u:%u × %u、反復 %u 回、seed %u → %s(%.1f 秒)\n", set_number, set_count, nx, ny, ITERATIONS, seed, path.c_str(), seconds);
            made++;
        }
    }
    const double all_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - all_start_time).count();
    std::printf("[make_answer] 終わり:作った %u 組、もうあったので飛ばした %u 組(%.1f 秒)\n", made, skipped, all_seconds);
    return 0;
}
