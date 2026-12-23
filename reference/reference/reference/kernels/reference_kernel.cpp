// reference の compute カーネル(UNPACK・MATH・PACK の 3 つの TRISC で分担する)。全コアが同じファイルを使う(../../README.md。2026-12-17)
//
// ../../../reference_machine_time/reference/kernels/reference_kernel.cpp を写したもの。reference と違うのは、西・東を「転置 → 1 行ずらす → 転置」で作るための
// 転置 2 回が入ったこと(論文 Taylor ら、reference1 と同じ考え方。ずらすのは reader)。1 タイルにつき:
//   1. u を転置して uᵀ を reader に返す(transpose_tile。FPU のアンパックで面の入れ替えと面の中の転置をして DST に写すだけなので、値は変わらない)
//   2. reader が作った 西ᵀ・東ᵀ を足す:X = 西ᵀ + 東ᵀ(= (西 + 東)ᵀ。転置は値を動かすだけなので、足してから転置しても、転置してから足しても同じビットになる)
//   3. X を転置して DST に置き(= 西 + 東)、北・南を足して 0.25 を掛ける(reference の 2・3 回目・4 回目の演算と同じ順番)
//      結果 = (((西 + 東) + 北) + 南) × 0.25        (SPEC_COMMON.md の 2 章の順番。reference と同じ)
// 流れ(kernel_main の中に同じ【 】の印を付ける):
//   【初期設定】FPU を準備し、0.25 のタイルが届くのを待つ
//   【反復】反復回数 × 塊のタイルの数だけ、1 タイルずつ(reader・writer と同じ順番・同じ数):1 u の転置、2 西ᵀ + 東ᵀ、3 転置と 3 回の演算、4 書き出す
//   【終わり】0.25 のタイルを返す
//
// ==== 実行時引数 ====
//   0 塊のタイルの数(実際の横 × 縦)
// ==== 共通の実行時引数 ====
//   0 反復回数(【手順 3c】の空の起動では 0)、1 時間の内訳を書く L1 の場所(measure_device_time のとき)

// ---------------------------------------------------------------- インクルード
// compute のカーネルの関数:common.h、cb_api.h、reg_api.h、eltwise_binary.h(足し算・掛け算)、pack.h、transpose.h(タイルの転置。reference だけ)
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "api/compute/reg_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/pack.h"
#include "api/compute/transpose.h"
#include "api/compute/compute_kernel_hw_startup.h"
#if defined(MEASURE_TIME) && defined(TRISC_MATH)
#include "stream_io_map.h"  // get_cb_tiles_received_ptr(CB に届いたタイルの数。MATH が入力のそろうのを自分で確かめて、演算の時間だけを測るのに使う。2026-12-22)
#endif
// ---------------------------------------------------------------- 時間の内訳を測る(ホストの measure_device_time が true のときだけ)
// ホストが MEASURE_TIME を定義したときだけ、区間の始めと終わりで時刻(RISC-V から読める壁時計のサイクル数)を読み、差を足し込む。
// 定義しないときは、下のマクロは何もしない(測るコードがコンパイルされないので、速さは測らないときと同じ)。
// 足し込んだ値は最後に 1 回だけ、ホストが決めた L1 の場所(共通の実行時引数 1)に書く。並び(uint64 の番号)はホストの reference.cpp と同じ:
//   reader 0〜8、compute の UNPACK 9〜12・MATH 13〜17・PACK 18〜21、writer 22〜28
#if defined(MEASURE_TIME)
#define TIMER_NOW() (*reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L))  // 壁時計の下 32 ビット(1 回の読み取り)
#define TIMER_START(t) const uint32_t t = TIMER_NOW()                                        // 区間の始まりの時刻を t に取る
#define TIMER_ADD(sum, t) sum += static_cast<uint32_t>(TIMER_NOW() - (t))                  // 区間の長さを sum に足す(下 32 ビットの差。1 区間は約 3 秒まで)
// timer_now64:壁時計の 64 ビットの値(全体の時間のように、長い区間を測るのに使う)
// 方法:下 32 ビットを読むと上 32 ビットが固定されるので、下・上の順に読む(tt-metal の riscv_wait と同じ読み方)
inline uint64_t timer_now64() {
    const uint32_t low = *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    const uint32_t high = *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_H);
    return (static_cast<uint64_t>(high) << 32) | low;
}
// store_time:測った値 value を、L1 の場所 timing_address の slot 番目(uint64)に書く
// 方法:下 32 ビットと上 32 ビットに分けて書く。ホストは【手順 8】のあとに、この場所を直接読む
inline void store_time(uint32_t timing_address, uint32_t slot, uint64_t value) {
    volatile uint32_t* words = reinterpret_cast<volatile uint32_t*>(timing_address);
    words[slot * 2] = static_cast<uint32_t>(value);
    words[slot * 2 + 1] = static_cast<uint32_t>(value >> 32);
}
#else
#define TIMER_START(t)
#define TIMER_ADD(sum, t)
#endif

// ================================================================ kernel_main
void kernel_main() {
#if defined(MEASURE_TIME)
    // 3 つのスレッドがそれぞれ自分の分を測る(下の書き出しを見る)
    const uint64_t time_kernel_start = timer_now64();  // 全体の始まり
    uint64_t time_part_a = 0, time_part_b = 0, time_part_c = 0, time_part_d = 0, time_part_e = 0, time_part_f = 0;  // スレッドごとに意味が違う(part_e は MATH の X の転置。2026-12-22 に分けた)
#endif

// ---------------------------------------------------------------- 【初期設定】
    constexpr uint32_t north_cb = 0;  // 北のタイルの CB の番号(reader から)
    constexpr uint32_t south_cb = 1;  // 南のタイルの CB の番号(reader から)
    constexpr uint32_t west_cb = 2;   // 西ᵀ(転置したままの西)の CB の番号(reader から)
    constexpr uint32_t east_cb = 3;   // 東ᵀ の CB の番号(reader から)
    constexpr uint32_t quarter_cb = 4;  // 0.25 のタイルの CB の番号
    constexpr uint32_t center_cb = 5;   // u のタイル(reader から。転置する)
    constexpr uint32_t transposed_cb = 6;  // uᵀ(reader へ返す)
    constexpr uint32_t sum_cb = 7;      // X = 西ᵀ + 東ᵀ(この compute の中だけで使う。次に転置して読む)
    constexpr uint32_t result_cb = 16; // 結果の CB の番号

    const uint32_t block_tiles = get_arg_val<uint32_t>(0);  // 塊のタイルの数(実際の横 × 縦)
    const uint32_t iterations = get_common_arg_val<uint32_t>(0);   // 反復回数(【手順 3c】の空の起動では 0)
    compute_kernel_hw_startup(west_cb, east_cb, result_cb);  // FPU を準備する。どれも bf16 なので、データ形式の切り替えは要らない
    cb_wait_front(quarter_cb, 1);
#if defined(MEASURE_TIME) && defined(TRISC_MATH)
    // 2026-12-22:MATH は入力の CB に新しいタイルが届くのを自分で確かめてから測る(UNPACK の待ちが演算の時間に入らないように。proposal1-and-3 と同じやり方)
    uint16_t math_seen[8] = {0, 0, 0, 0, 0, 0, 0, 0};  // CB ごとに、MATH が見た届いたタイルの数(16 ビットで回る。レジスタと同じ)
    auto math_wait_input = [&](uint32_t cb) {
        while (static_cast<uint16_t>(static_cast<uint16_t>(*get_cb_tiles_received_ptr(cb)) - math_seen[cb]) == 0) {
        }
        math_seen[cb]++;
    };
#endif

// ---------------------------------------------------------------- 【反復】
    for (uint32_t iteration = 0; iteration < iterations; iteration++) {
        for (uint32_t tile = 0; tile < block_tiles; tile++) {
// ---- 【反復 1】u を転置して、reader に返す(transpose_init → transpose_tile → pack)
#if defined(MEASURE_TIME) && defined(TRISC_UNPACK)
            TIMER_START(time_center_start);
#endif
            cb_wait_front(center_cb, 1);
#if defined(MEASURE_TIME) && defined(TRISC_UNPACK)
            TIMER_ADD(time_part_a, time_center_start);  // UNPACK:u の待ち
#endif
#if defined(MEASURE_TIME) && defined(TRISC_PACK)
            TIMER_START(time_space1_start);
#endif
            cb_reserve_back(transposed_cb, 1);
#if defined(MEASURE_TIME) && defined(TRISC_PACK)
            TIMER_ADD(time_part_a, time_space1_start);  // PACK:出力の空きの待ち
#endif
#if defined(MEASURE_TIME) && defined(TRISC_MATH)
            {
                TIMER_START(time_math_input1_start);
                math_wait_input(center_cb);
                TIMER_ADD(time_part_f, time_math_input1_start);  // MATH:入力の待ち
            }
            TIMER_START(time_acquire1_start);
#endif
            tile_regs_acquire();
#if defined(MEASURE_TIME) && defined(TRISC_MATH)
            TIMER_ADD(time_part_a, time_acquire1_start);  // MATH:DST の待ち
            TIMER_START(time_transpose1_start);
#endif
            transpose_init(center_cb);
            transpose_tile(center_cb, 0, 0);  // DST[0] = uᵀ
            tile_regs_commit();
#if defined(MEASURE_TIME) && defined(TRISC_MATH)
            TIMER_ADD(time_part_b, time_transpose1_start);  // MATH:u の転置
#endif
#if defined(MEASURE_TIME) && defined(TRISC_PACK)
            TIMER_START(time_dst1_start);
#endif
            tile_regs_wait();
#if defined(MEASURE_TIME) && defined(TRISC_PACK)
            TIMER_ADD(time_part_b, time_dst1_start);  // PACK:MATH を待つ
            TIMER_START(time_pack1_start);
#endif
            pack_tile(0, transposed_cb);
            tile_regs_release();
            cb_push_back(transposed_cb, 1);  // uᵀ を reader へ
#if defined(MEASURE_TIME) && defined(TRISC_PACK)
            TIMER_ADD(time_part_c, time_pack1_start);  // PACK:pack と push
#endif
            cb_pop_front(center_cb, 1);

// ---- 【反復 2】X = 西ᵀ + 東ᵀ を作る(add_init → add_tiles → pack)
#if defined(MEASURE_TIME) && defined(TRISC_UNPACK)
            TIMER_START(time_we_start);
#endif
            cb_wait_front(west_cb, 1);
            cb_wait_front(east_cb, 1);
#if defined(MEASURE_TIME) && defined(TRISC_UNPACK)
            TIMER_ADD(time_part_b, time_we_start);  // UNPACK:西ᵀ・東ᵀ の待ち(reader が uᵀ から作る)
#endif
#if defined(MEASURE_TIME) && defined(TRISC_PACK)
            TIMER_START(time_space2_start);
#endif
            cb_reserve_back(sum_cb, 1);
#if defined(MEASURE_TIME) && defined(TRISC_PACK)
            TIMER_ADD(time_part_a, time_space2_start);
#endif
#if defined(MEASURE_TIME) && defined(TRISC_MATH)
            {
                TIMER_START(time_math_input2_start);
                math_wait_input(west_cb);
                math_wait_input(east_cb);
                TIMER_ADD(time_part_f, time_math_input2_start);  // MATH:入力の待ち
            }
            TIMER_START(time_acquire2_start);
#endif
            tile_regs_acquire();
#if defined(MEASURE_TIME) && defined(TRISC_MATH)
            TIMER_ADD(time_part_a, time_acquire2_start);
            TIMER_START(time_add_start);
#endif
            add_init(west_cb, east_cb);
            add_tiles(west_cb, east_cb, 0, 0, 0);  // DST[0] = 西ᵀ + 東ᵀ
            tile_regs_commit();
#if defined(MEASURE_TIME) && defined(TRISC_MATH)
            TIMER_ADD(time_part_c, time_add_start);  // MATH:西ᵀ + 東ᵀ
#endif
#if defined(MEASURE_TIME) && defined(TRISC_PACK)
            TIMER_START(time_dst2_start);
#endif
            tile_regs_wait();
#if defined(MEASURE_TIME) && defined(TRISC_PACK)
            TIMER_ADD(time_part_b, time_dst2_start);
            TIMER_START(time_pack2_start);
#endif
            pack_tile(0, sum_cb);
            tile_regs_release();
            cb_push_back(sum_cb, 1);
#if defined(MEASURE_TIME) && defined(TRISC_PACK)
            TIMER_ADD(time_part_c, time_pack2_start);
#endif
            cb_pop_front(west_cb, 1);
            cb_pop_front(east_cb, 1);

// ---- 【反復 3】X を転置して DST に置き(= 西 + 東)、北・南を足して 0.25 を掛ける(reference の 2〜4 回目の演算と同じ)
#if defined(MEASURE_TIME) && defined(TRISC_UNPACK)
            TIMER_START(time_rest_start);
#endif
            cb_wait_front(sum_cb, 1);
            cb_wait_front(north_cb, 1);
            cb_wait_front(south_cb, 1);
#if defined(MEASURE_TIME) && defined(TRISC_UNPACK)
            TIMER_ADD(time_part_c, time_rest_start);  // UNPACK:北・南と X の待ち
#endif
#if defined(MEASURE_TIME) && defined(TRISC_PACK)
            TIMER_START(time_space3_start);
#endif
            cb_reserve_back(result_cb, 1);
#if defined(MEASURE_TIME) && defined(TRISC_PACK)
            TIMER_ADD(time_part_a, time_space3_start);
#endif
#if defined(MEASURE_TIME) && defined(TRISC_MATH)
            {
                TIMER_START(time_math_input3_start);
                math_wait_input(sum_cb);
                math_wait_input(north_cb);
                math_wait_input(south_cb);
                TIMER_ADD(time_part_f, time_math_input3_start);  // MATH:入力の待ち
            }
            TIMER_START(time_acquire3_start);
#endif
            tile_regs_acquire();
#if defined(MEASURE_TIME) && defined(TRISC_MATH)
            TIMER_ADD(time_part_a, time_acquire3_start);
            TIMER_START(time_rest_math_start);
#endif
            transpose_init(sum_cb);
            transpose_tile(sum_cb, 0, 0);  // DST[0] = Xᵀ = 西 + 東
#if defined(MEASURE_TIME) && defined(TRISC_MATH)
            TIMER_ADD(time_part_e, time_rest_math_start);  // MATH:X の転置(2026-12-22:転置とステンシル計算の演算を分けて測る)
            TIMER_START(time_stencil_ops_start);
#endif
            add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(north_cb);
            add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(north_cb, 0, 0);
            add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(south_cb);
            add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(south_cb, 0, 0);
            mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(quarter_cb);
            mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(quarter_cb, 0, 0);
            tile_regs_commit();
#if defined(MEASURE_TIME) && defined(TRISC_MATH)
            TIMER_ADD(time_part_d, time_stencil_ops_start);  // MATH:3 回の演算(+ 北、+ 南、× 0.25)
#endif
// ---- 【反復 4】結果を書き出す(reference と同じ)
#if defined(MEASURE_TIME) && defined(TRISC_PACK)
            TIMER_START(time_dst3_start);
#endif
            tile_regs_wait();
#if defined(MEASURE_TIME) && defined(TRISC_PACK)
            TIMER_ADD(time_part_b, time_dst3_start);
            TIMER_START(time_pack3_start);
#endif
            pack_tile(0, result_cb);
            tile_regs_release();
            cb_push_back(result_cb, 1);
#if defined(MEASURE_TIME) && defined(TRISC_PACK)
            TIMER_ADD(time_part_c, time_pack3_start);
#endif
            cb_pop_front(sum_cb, 1);
            cb_pop_front(north_cb, 1);
            cb_pop_front(south_cb, 1);
        }
    }

// ---------------------------------------------------------------- 【終わり】
    cb_pop_front(quarter_cb, 1);
#if defined(MEASURE_TIME)
    // ---- 測った値を書く(スレッドごとに自分の番号へ)
    const uint32_t timing_address = get_common_arg_val<uint32_t>(1);
    const uint64_t time_total = timer_now64() - time_kernel_start;
#if defined(TRISC_UNPACK)
    store_time(timing_address, 9, time_total);
    store_time(timing_address, 10, time_part_a);  // u の待ち
    store_time(timing_address, 11, time_part_b);  // 西ᵀ・東ᵀ の待ち
    store_time(timing_address, 12, time_part_c);  // 北・南と X の待ち
#elif defined(TRISC_MATH)
    store_time(timing_address, 13, time_total);
    store_time(timing_address, 14, time_part_a);  // DST の待ち(3 回分)
    store_time(timing_address, 15, time_part_b);  // u の転置
    store_time(timing_address, 16, time_part_c);  // 西ᵀ + 東ᵀ
    store_time(timing_address, 17, time_part_d);  // 3 回の演算(+ 北、+ 南、× 0.25)
    store_time(timing_address, 29, time_part_e);
    store_time(timing_address, 30, time_part_f);  // 入力の待ち(MATH が自分で確かめた。2026-12-22)  // X の転置(2026-12-22 に 17 から分けた)
#elif defined(TRISC_PACK)
    store_time(timing_address, 18, time_total);
    store_time(timing_address, 19, time_part_a);  // 出力の空きの待ち(3 回分)
    store_time(timing_address, 20, time_part_b);  // MATH を待つ(3 回分)
    store_time(timing_address, 21, time_part_c);  // pack と push(3 回分)
#endif
    (void)time_part_a; (void)time_part_b; (void)time_part_c; (void)time_part_d; (void)time_part_e; (void)time_part_f;
#endif
}
