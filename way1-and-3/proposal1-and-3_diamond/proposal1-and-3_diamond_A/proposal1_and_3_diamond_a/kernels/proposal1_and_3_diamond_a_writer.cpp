// proposal1_and_3_diamond_a の writer カーネル(2026-12-20 に、作り直した proposal1-and-3 から作り直した)
//   ==== proposal1-and-3_diamond_machine_time の計測用:../../../proposal1-and-3_diamond/proposal1-and-3_diamond_A/proposal1_and_3_diamond_a/ の writer と同じ(測った値の番号だけ違う) ====
//   ../../../../proposal1-and-3/proposal1_and_3/kernels/proposal1_and_3_writer.cpp を写して、【フェーズ】をダイヤモンドのかけら(../../../DESIGN.md の _A の章)に変えたもの:
//     - のりしろの幅は HT ではなく M。受け取る場所は使わない(隣へ送らず、ほかのコアのかけらを持ち主の L1 から読んで写す。作業場所の CB c_7 を使う)
//     - 【フェーズ】フェーズごとに、かけら UU → DU → UD → DD の順に:段 1〜h_p の結果のうち、かけらの範囲の点だけを書く → 全コアの同期 → ほかのコアのかけらを写す → reader に合図
//   初期設定(最初の同期)と【終わり】(DRAM に書く)は proposal1-and-3 と同じ。かけらの式は kernels/proposal1_and_3_diamond_a_region.h(reader・compute・ホストと同じ)
//
// proposal1 の writer カーネル。全コアが同じファイルを使う。コア (0, 0) の writer は「まとめ役」も兼ねる(SPEC.md の 8.5・8.9・8.10)
//
// 役割:結果を書く係、隣へ送る係と、全コアの同期のまとめ役(コア (0, 0) だけ)。
//   compute の結果のタイルを、書く場所(A か B)の同じ位置に書く。段の終わりに reader へ合図を出す。
//   フェーズの最後の段を書き終えたら、隣が次のフェーズで使う帯と角を隣の受け取る場所に送り、コア (0, 0) の「着いた」を +1 する。
//   最後のフェーズのあと、塊を DRAM に書く。
//   まとめ役は、「着いた」が全コアの分そろうのを待ち、全コアの「進め」を書く(reader がそれを待って次のフェーズに進む)。
// 流れ(kernel_main の中に同じ【 】の印を付ける。2026-12-14 に、reference と同じ形の同期にした):
//   【初期設定】引数を受け取る
//   【初期設定 2】(まとめ役だけ)全コアの reader が初期値を置く(B・C は初期値の端を送る)のを待ち、「進め」を 1 にする(reference と同じ最初の同期)
//   【フェーズ】p = 0 〜 P − 1、かけらの種類 UU・DU・UD・DD ごとに:
//     1. 段 s = 1 〜 h_p:自分が計算するかけらの、段 s の範囲の点だけを書く。s < h_p なら、書き終えてから reader へ合図を出す
//     2. 全コアの同期(コア (0, 0) の「着いた」を +1。まとめ役は全コアがそろうのを待って「進め」を配る。全コアが「進め」を待つ)
//     3. ほかのコアが計算した、この種類のかけらの点のうち、自分の計算する場所にあるものを、持ち主の L1 から読んで写す(A・B の両方)
//     4. (いちばん最後を除き)reader へ合図を出す
//   【終わり】最後の結果の塊を DRAM に書く
//
// ==== コンパイル時引数(SPEC.md の 8.11) ====
//   0 TX、1 TY、2 TXall、3 TYall、4 CX、5 CY、6 h、7 M(proposal1-and-3 の HT の場所)、8〜 出力のバッファの置き方(TensorAccessorArgs)
// ==== 実行時引数 ====
//   0 出力のアドレス、1 このコアの列 i、2 行 j、3 塊の実際の横のタイルの数 bx、4 縦 by、5〜8 北・南・西・東に隣があるか、9「着いた」の ID、10「進め」の ID、
//   11・12 コア (0, 0) の NoC 座標、13〜28 隣 8 つの NoC 座標(北・南・西・東・北西・北東・南西・南東の順に x・y。ない隣は 0)
//   29〜 全コアの NoC 座標(x・y の順に、コア (i, j) が j × CX + i 番目。reference と同じ並び。2026-12-14 から、まとめ役だけでなく全コアに渡す。送る相手の座標に使う)
//   (5〜8 の隣の有無と、13〜28 の隣 8 つの NoC 座標は、2026-12-14 から使わない)
// ==== 共通の実行時引数 ====
//   0 反復回数(【手順 3c】の空の起動では 0)、1 時間の内訳を書く L1 の場所(MEASURE_TIME のときだけ使う)

// ---------------------------------------------------------------- インクルード
// dataflow_api.h:データを動かすカーネルの関数(get_arg_val、CB、NoC の読み書き、セマフォ、TensorAccessor など)をまとめて使えるようにする
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "proposal1_and_3_diamond_a_region.h"  // proposal1_and_3_diamond_a だけの式(かけらの範囲と持ち主、書く点。reader・compute・ホストと同じ式)

// ---------------------------------------------------------------- 時間の内訳を測る(ホストの measure_device_time が true のときだけ。reference_machine_time と同じ作り)
// ホストが MEASURE_TIME を定義したときだけ、区間の始めと終わりで時刻(RISC-V から読める壁時計のサイクル数)を読み、差を足し込む。
// 定義しないときは、下のマクロは何もしない(測るコードがコンパイルされないので、速さは測らないときと同じ)。
// 足し込んだ値は最後に 1 回だけ、ホストが決めた L1 の場所(共通の実行時引数 1)に書く。並び(uint64 の番号)はホストの proposal1_and_3_diamond_a.cpp と同じ:
//   reader 0〜11、compute の UNPACK 12〜14・MATH 15〜20・PACK 21〜27、writer 28〜37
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


// ---------------------------------------------------------------- 関数(2 か所以上から呼ぶもの)

// copy_rect:タイル src の長方形 [r0, r1] × [c0, c1](タイルの中の行・列。空なら何もしない)を、タイル dst(自分の L1)の同じ点に写す(proposal1_and_3_diamond_a だけ)
// 方法:タイルは 16 × 16 の面 4 つ(面 0 = 左上、1 = 右上、2 = 左下、3 = 右下。面の中は行優先、1 行 32 バイト)。面ごとに、
//   列が面の 16 列ぜんぶなら、続いた行をまとめて NoC で写す(自分への書き込み)。一部の列だけなら、RISC-V で 1 点(2 バイト)ずつ写す
//   (NoC は 16 バイト単位の位置合わせが要るので、2 バイトずつずれた列の切れ目は写せない)
// 位置づけ:【フェーズ 1】(結果のタイルのうち、かけらの範囲の点だけを書く)と【フェーズ 3】(ほかのコアのかけらの点だけを写す)で使う
void copy_rect(uint32_t src, uint32_t dst, uint64_t my_noc_base, int32_t r0, int32_t r1, int32_t c0, int32_t c1) {
    for (int32_t face_row = 0; face_row < 2; face_row++) {
        for (int32_t face_col = 0; face_col < 2; face_col++) {
            const int32_t rr0 = (r0 > face_row * 16) ? r0 : face_row * 16;            // この面にかかる行の始め
            const int32_t rr1 = (r1 < face_row * 16 + 15) ? r1 : face_row * 16 + 15;  // 終わり
            const int32_t cc0 = (c0 > face_col * 16) ? c0 : face_col * 16;            // この面にかかる列の始め
            const int32_t cc1 = (c1 < face_col * 16 + 15) ? c1 : face_col * 16 + 15;  // 終わり
            if (rr0 > rr1 || cc0 > cc1) {
                continue;  // この面には長方形がかからない
            }
            const uint32_t face_offset = static_cast<uint32_t>(face_row * 2 + face_col) * 512;  // 面の先頭(バイト)
            if (cc0 == face_col * 16 && cc1 == face_col * 16 + 15) {
                const uint32_t offset = face_offset + static_cast<uint32_t>(rr0 - face_row * 16) * 32;
                noc_async_write(src + offset, my_noc_base + dst + offset, static_cast<uint32_t>(rr1 - rr0 + 1) * 32);  // 面の行 rr0〜rr1 をまとめて
            } else {
                for (int32_t r = rr0; r <= rr1; r++) {
                    const uint32_t row_offset = face_offset + static_cast<uint32_t>(r - face_row * 16) * 32;
                    volatile tt_l1_ptr uint16_t* from = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(src + row_offset);
                    volatile tt_l1_ptr uint16_t* to = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(dst + row_offset);
                    for (int32_t c = cc0; c <= cc1; c++) {
                        to[c - face_col * 16] = from[c - face_col * 16];  // 1 点(bf16)ずつ
                    }
                }
            }
        }
    }
}

// distribute_proceed:「着いた」≥ arrive_target になるのを待ち、全コアの「進め」を proceed_value にする(まとめ役だけが呼ぶ。reference_writer.cpp と同じ)
// 方法:「着いた」を自分の L1 で待ち(差を符号付き 32 ビットで見て、負の間だけ待つ。一周しても正しく比べる)、配る値を自分の「進め」に置いて、
//   その 4 バイトを全コアの「進め」に 1 コアずつ書く(自分も含む)。全コアの NoC 座標は、実行時引数の 29 から x・y の順に並んでいる
// 位置づけ:【初期設定 2】(全 reader の初期値を待ち、「進め」= 1)と、【フェーズ 2】(かけらの種類ごとに、全 writer を待つ)で使う
//   (2026-12-14 に、reference と同じ形の最初の同期を足して 2 か所で使うようになったので、関数にした)
void distribute_proceed(uint32_t arrive_address, uint32_t arrive_target, uint32_t proceed_address, uint32_t proceed_value, uint32_t core_count) {
    volatile tt_l1_ptr uint32_t* arrive = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrive_address);
    do {
        invalidate_l1_cache();  // L1 のキャッシュを捨てて、ほかのコアが足した値を読み直す
    } while (static_cast<int32_t>(*arrive - arrive_target) < 0);  // 全コアの +1 がそろうまで待つ
    noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(proceed_address), proceed_value);  // 自分の「進め」に配る値を置く
    for (uint32_t core = 0; core < core_count; core++) {
        const uint32_t x = get_arg_val<uint32_t>(29 + core * 2);      // 配る先のコアの NoC 座標 x
        const uint32_t y = get_arg_val<uint32_t>(29 + core * 2 + 1);  // 配る先のコアの NoC 座標 y
        noc_semaphore_set_remote(proceed_address, get_noc_addr(x, y, proceed_address));  // 自分の「進め」の 4 バイトを、相手の「進め」に書く
    }
    noc_async_write_barrier();  // 全コアに届くのを待つ
}

// ================================================================ kernel_main
// kernel_main:結果を書く場所に書き、段の終わりに合図、フェーズの終わりに隣へ送って同期する。最後に塊を DRAM に書く
// 方法:手順はファイルの先頭の「流れ」のとおり。タイルを回る順番は reader・compute と同じにする
void kernel_main() {
#if defined(MEASURE_TIME)
    const uint64_t time_kernel_start = timer_now64();  // 全体の始まり
    uint64_t time_init_signal = 0, time_send = 0, time_arrive = 0, time_coordinator = 0, time_result_wait = 0, time_copy = 0, time_frame = 0, time_stage_end = 0, time_dram_write = 0;  // 区間ごとのサイクル数の合計
#endif

// ---------------------------------------------------------------- 【初期設定】引数を受け取る
//      - コンパイル時引数・実行時引数・共通の実行時引数(反復回数)を読む。出力のバッファの書き方(TensorAccessor)を作る
//      - A・B・受け取る場所 0・1 の L1 アドレス、セマフォの L1 アドレス、コア (0, 0) の「着いた」の NoC アドレス、自分の NoC 座標を求める
//      - フェーズの数 P と最後のフェーズの段の数 h_last を、reader と同じ式で求める。まとめ役か(このコアが (0, 0) か)とコアの数 CX × CY を求める
    constexpr uint32_t signal_cb = 5;      // 段の合図の CB の番号(writer → reader)
    constexpr uint32_t result_cb = 16;     // 結果のタイルの CB の番号(compute から)
    constexpr uint32_t area_a_cb = 24;     // 計算する場所 A の CB の番号
    constexpr uint32_t area_b_cb = 25;     // 計算する場所 B の CB の番号
    constexpr uint32_t scratch_cb = 7;     // 作業場所の CB の番号(1 ページ。ほかのコアのタイルをいったん読む。writer だけが、ただのメモリとして使う。proposal1_and_3_diamond_a だけ)

    // ---- コンパイル時引数(ホストの【3b-4】writer_compile_args の順番)
    constexpr uint32_t tiles_per_core_x = get_compile_time_arg_val(0);  // 塊の幅の最大値(TX)
    constexpr uint32_t tiles_per_core_y = get_compile_time_arg_val(1);  // 塊の高さの最大値(TY)
    constexpr uint32_t tiles_x = get_compile_time_arg_val(2);  // 格子の横のタイルの数(TXall)
    constexpr uint32_t tiles_y = get_compile_time_arg_val(3);  // 格子の縦のタイルの数(TYall)
    constexpr uint32_t cores_used_x = get_compile_time_arg_val(4);  // 使うコアの横の数(CX)
    constexpr uint32_t cores_used_y = get_compile_time_arg_val(5);  // 使うコアの縦の数(CY)
    constexpr uint32_t levels = get_compile_time_arg_val(6);        // フェーズの段の数(h)
    constexpr uint32_t halo_tiles = get_compile_time_arg_val(7);    // 塊のまわりに持つタイルの数(M。proposal1-and-3 の HT の代わり)
    constexpr auto output_args = TensorAccessorArgs<8>();  // 出力のバッファの置き方(コンパイル時引数の 8 番から)
    constexpr uint32_t area_width = tiles_per_core_x + 2 * halo_tiles;  // 計算する場所の横のタイルの数(TX + 2M)
    constexpr uint32_t area_height = tiles_per_core_y + 2 * halo_tiles;  // 縦(TY + 2M)
    constexpr Axis axis_x = {static_cast<int32_t>(tiles_per_core_x), static_cast<int32_t>(tiles_x), static_cast<int32_t>(cores_used_x)};  // 横の分け方(かけらの式に渡す)
    constexpr Axis axis_y = {static_cast<int32_t>(tiles_per_core_y), static_cast<int32_t>(tiles_y), static_cast<int32_t>(cores_used_y)};  // 縦の分け方

    // ---- 実行時引数(ホストの【3b-5】writer_args の順番)
    const uint32_t output_address = get_arg_val<uint32_t>(0);  // 出力のバッファのアドレス
    const uint32_t core_x = get_arg_val<uint32_t>(1);          // このコアの列 i
    const uint32_t core_y = get_arg_val<uint32_t>(2);          // このコアの行 j
    const uint32_t block_tiles_x = get_arg_val<uint32_t>(3);   // 塊の実際の横のタイルの数(bx)
    const uint32_t block_tiles_y = get_arg_val<uint32_t>(4);   // 塊の実際の縦のタイルの数(by)
    const uint32_t semaphore_arrive_id = get_arg_val<uint32_t>(9);    // 「着いた」のセマフォの ID
    const uint32_t semaphore_proceed_id = get_arg_val<uint32_t>(10);  // 「進め」のセマフォの ID
    const uint32_t core_0_0_x = get_arg_val<uint32_t>(11);  // コア (0, 0) の NoC 座標 x
    const uint32_t core_0_0_y = get_arg_val<uint32_t>(12);  // コア (0, 0) の NoC 座標 y
    // (29 から全コアの NoC 座標が続く。【フェーズ 2】(まとめ役が配る先)と【フェーズ 3】(かけらの持ち主)で読む)
    const uint32_t iterations = get_common_arg_val<uint32_t>(0);  // 反復回数(共通の実行時引数 0)
    // 計算する場所のタイル (0, 0) の、格子全体のタイルの座標(負にもなる。reader と同じ式)
    const int32_t grid_origin_x = static_cast<int32_t>(core_x * tiles_per_core_x) - static_cast<int32_t>(halo_tiles);
    const int32_t grid_origin_y = static_cast<int32_t>(core_y * tiles_per_core_y) - static_cast<int32_t>(halo_tiles);

    // ---- アドレスと、まとめ役か
    const uint32_t area_a_addr = get_write_ptr(area_a_cb);  // 計算する場所 A の L1 アドレス(全コアで同じ)
    const uint32_t area_b_addr = get_write_ptr(area_b_cb);  // 計算する場所 B
    const uint32_t arrive_address = get_semaphore(semaphore_arrive_id);    // 「着いた」の L1 アドレス(使うのはコア (0, 0) のものだけ)
    const uint32_t proceed_address = get_semaphore(semaphore_proceed_id);  // 「進め」の L1 アドレス(全コアで同じ)
    const uint64_t arrive_noc_address = get_noc_addr(core_0_0_x, core_0_0_y, arrive_address);  // コア (0, 0) の「着いた」の NoC アドレス
    const uint64_t my_noc_base = get_noc_addr(my_x[noc_index], my_y[noc_index], 0);  // 自分の L1 の NoC アドレスの土台(L1 のアドレスを足して使う)
    const auto output_accessor = TensorAccessor(output_args, output_address, 2048);  // 出力のバッファの書き方
    const bool is_coordinator = (core_x == 0 && core_y == 0);  // このコアがまとめ役(コア (0, 0))か
    constexpr uint32_t core_count = cores_used_x * cores_used_y;  // 使うコアの数(CX × CY)
    // フェーズの数 P と、最後のフェーズの段の数(reader・compute と同じ式)
    const uint32_t phase_count = (iterations + levels - 1) / levels;
    const uint32_t last_phase_levels = iterations - (phase_count - 1) * levels;  // P = 0 のときは使わない

// ---------------------------------------------------------------- 【初期設定 2】(まとめ役だけ)全コアが初期値を置くのを待ち、「進め」を 1 にする(reference_writer.cpp の【初期設定 2】と同じ。2026-12-14)
//      - 各コアの reader は、初期値を置き終えたら(B・C は、初期値の端を隣へ送り終えてから)コア (0, 0) の「着いた」を +1 する。その全コアの分(コアの数)を待って、全コアの「進め」に 1 を書く
// 後:各コアの reader が、フェーズ 0 を始める(「進め」≥ 1 を待っている)
    if (is_coordinator) {
        TIMER_START(time_init_signal_start);
        distribute_proceed(arrive_address, core_count, proceed_address, 1, core_count);  // 全 reader の初期値の +1(コアの数)を待ち、「進め」= 1
        TIMER_ADD(time_init_signal, time_init_signal_start);  // 最初の同期(まとめ役が全 reader の初期値を待って配る)
    }

// ---------------------------------------------------------------- 【フェーズ】p = 0 〜 P − 1(proposal1_and_3_diamond_a:かけら UU → DU → UD → DD の順に、種類ごとに 1〜4)
    const uint32_t scratch_addr = get_write_ptr(scratch_cb);  // ほかのコアのタイルをいったん読む場所(【フェーズ 3】)
    uint32_t completed_levels = 0;  // 前のフェーズまでに終えた段の数(このフェーズの段 s は、全体の段 t = completed_levels + s。t が奇数なら B に書き、偶数なら A に書く。reader の読む場所の逆)
    uint32_t sync_count = 1;  // 最後に配った「進め」の値(最初の同期で 1。かけらの種類の終わりの同期のたびに 1 増える)
    for (uint32_t phase = 0; phase < phase_count; phase++) {
        const uint32_t phase_levels = (phase + 1 == phase_count) ? last_phase_levels : levels;  // このフェーズの段の数 h_p
        const int32_t signed_phase = static_cast<int32_t>(phase);  // かけらの式に渡すフェーズの番号
        for (int32_t kind = 0; kind < 4; kind++) {
            const bool x_d = (kind & 1) != 0;  // かけらの種類 0 UU、1 DU、2 UD、3 DD(1 文字目が横、2 文字目が縦)。横が D か
            const bool y_d = (kind & 2) != 0;  // 縦が D か
// ---- 【フェーズ 1】段 s = 1 〜 h_p:自分が計算するかけらの、段 s の範囲の点だけを書く(範囲の外の点には前の値が残る。斜面の値として、あとのかけらが使う)
//      - タイルを回る順番は reader の【フェーズ 3b】と同じ(かけら → 範囲と重なるタイル、行優先)。結果を待ち(cb_wait_front)、書く場所のタイル (ax, ay) に写し、
//        書き込みが出ていったら(noc_async_writes_flushed)pop する。範囲がタイル全体なら丸ごと NoC で、一部なら長方形の点だけ(copy_rect)
//      - s < h_p なら:書き終わるのを待ち(noc_async_write_barrier)、合図の CB に 1 つ push する。後:reader が段 s + 1 を作り始める
            for (uint32_t level = 1; level <= phase_levels; level++) {
                const uint32_t write_addr = ((completed_levels + level - 1) % 2 == 0) ? area_b_addr : area_a_addr;  // この段で書く場所(全体の段 t が奇数なら B)
                for (int32_t piece_y = 0; piece_y < piece_count(axis_y, signed_phase, y_d); piece_y++) {
                    if (piece_owner(axis_y, signed_phase, y_d, piece_y) != static_cast<int32_t>(core_y)) {
                        continue;  // 縦の持ち主が自分の行でない
                    }
                    int32_t y_lo, y_hi, first_gy, end_gy;  // かけらの段 s の縦の範囲(点)と、重なるタイルの範囲
                    piece_range(axis_y, signed_phase, y_d, piece_y, static_cast<int32_t>(level), y_lo, y_hi);
                    tile_range(y_lo, y_hi, first_gy, end_gy);
                    for (int32_t piece_x = 0; piece_x < piece_count(axis_x, signed_phase, x_d); piece_x++) {
                        if (piece_owner(axis_x, signed_phase, x_d, piece_x) != static_cast<int32_t>(core_x)) {
                            continue;  // 横の持ち主が自分の列でない
                        }
                        int32_t x_lo, x_hi, first_gx, end_gx;  // 横の範囲(点)と、重なるタイルの範囲
                        piece_range(axis_x, signed_phase, x_d, piece_x, static_cast<int32_t>(level), x_lo, x_hi);
                        tile_range(x_lo, x_hi, first_gx, end_gx);
                        for (int32_t grid_y = first_gy; grid_y < end_gy; grid_y++) {
                            for (int32_t grid_x = first_gx; grid_x < end_gx; grid_x++) {
                                const TilePlan plan = plan_rect(x_lo, x_hi, y_lo, y_hi, grid_x, grid_y);  // このタイルの、書く点の長方形
                                TIMER_START(time_wait_start);
                                cb_wait_front(result_cb, 1);  // compute の結果のタイルを待つ
                                TIMER_ADD(time_result_wait, time_wait_start);  // 結果の待ち(reader・compute が遅いと長くなる)
                                TIMER_START(time_copy_start);
                                const uint32_t destination = write_addr + (static_cast<uint32_t>(grid_y - grid_origin_y) * area_width + static_cast<uint32_t>(grid_x - grid_origin_x)) * 2048;  // 書く場所のタイル (ax, ay) の L1 アドレス
                                if (plan.mode == 0) {
                                    noc_async_write(get_read_ptr(result_cb), my_noc_base + destination, 2048);  // タイル丸ごと:自分の L1 の中で 2048 バイト写す
                                } else {
                                    copy_rect(get_read_ptr(result_cb), destination, my_noc_base, plan.r0, plan.r1, plan.c0, plan.c1);  // 長方形(かけらの範囲)の点だけ
                                }
                                noc_async_writes_flushed();  // 結果の CB から読み出し終わるのを待つ(終わる前に pop すると、compute が次の結果で上書きしてしまう)
                                cb_pop_front(result_cb, 1);  // 結果の CB を compute に返す
                                TIMER_ADD(time_copy, time_copy_start);  // 書く場所に写す
                            }
                        }
                    }
                }
                TIMER_START(time_stage_end_start);
                noc_async_write_barrier();  // この段の全部が書く場所に届くまで待つ
                if (level < phase_levels) {
                    cb_reserve_back(signal_cb, 1);  // 合図を出す(中身は使わない。reader は段 s + 1 を作る前に pop するので待たない)
                    cb_push_back(signal_cb, 1);
                }
                TIMER_ADD(time_stage_end, time_stage_end_start);  // 段の書き終わりの待ちと合図
            }
// ---- 【フェーズ 2】全コアの同期(全コアが、この種類のかけらを書き終えた):コア (0, 0) の「着いた」を +1 し、まとめ役は「進め」を配り、全コアが「進め」を待つ
//      - 目標は、最初の同期の分(コアの数)と、ここまでの種類の分(コアの数 × 種類の数)。proposal1-and-3 のフェーズの終わりの同期と同じ形(送るものはない)
            TIMER_START(time_arrive_start);
            noc_semaphore_inc(arrive_noc_address, 1);
            noc_async_atomic_barrier();
            TIMER_ADD(time_arrive, time_arrive_start);  // 「着いた」の +1
            TIMER_START(time_coordinator_start);
            sync_count++;
            if (is_coordinator) {
                distribute_proceed(arrive_address, sync_count * core_count, proceed_address, sync_count, core_count);
            }
            TIMER_ADD(time_coordinator, time_coordinator_start);  // まとめ役の待ちと配る処理(まとめ役以外は 0 に近い)
            TIMER_START(time_sync_wait_start);
            noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(proceed_address), sync_count);
            TIMER_ADD(time_frame, time_sync_wait_start);  // 全コアの同期の待ち
// ---- 【フェーズ 3】ほかのコアが計算した、この種類のかけらの点のうち、自分の計算する場所にあるものを、持ち主の L1 から読んで写す(A・B の両方)
//      - 写すのは、かけらが書く点を囲む長方形(piece_footprint。U は段 1、D は段 h_p の範囲がいちばん広い)の中だけ。同じ種類のかけらの長方形は重ならないので、ほかのコアの値を消さない
//      - タイル全体なら、タイル丸ごと読む。一部なら、作業場所に読んでから長方形の点だけを写す(copy_rect)
//      - 長方形の中で、このかけらが書かなかった点も写すが、その点の値は持ち主も自分も同じ(前の種類の値は、前の同期のあとに写し終えている。まだ計算していない種類の点は、あとで写し直す)
//      - 持ち主が次の種類のかけらを書き始めても困らない(書くのは次の種類の点だけで、それはあとで写し直す)ので、写し終えた後の同期は要らない
            TIMER_START(time_send_start);
            for (int32_t piece_y = 0; piece_y < piece_count(axis_y, signed_phase, y_d); piece_y++) {
                const int32_t owner_y = piece_owner(axis_y, signed_phase, y_d, piece_y);  // かけらの持ち主の行
                int32_t footprint_y_lo, footprint_y_hi;  // かけらが書く点を囲む縦の範囲
                piece_footprint(axis_y, signed_phase, y_d, piece_y, static_cast<int32_t>(phase_levels), footprint_y_lo, footprint_y_hi);
                for (int32_t piece_x = 0; piece_x < piece_count(axis_x, signed_phase, x_d); piece_x++) {
                    const int32_t owner_x = piece_owner(axis_x, signed_phase, x_d, piece_x);  // 持ち主の列
                    if (owner_x == static_cast<int32_t>(core_x) && owner_y == static_cast<int32_t>(core_y)) {
                        continue;  // 自分のかけら(もう書いてある)
                    }
                    int32_t footprint_x_lo, footprint_x_hi;  // 横の範囲
                    piece_footprint(axis_x, signed_phase, x_d, piece_x, static_cast<int32_t>(phase_levels), footprint_x_lo, footprint_x_hi);
                    // 範囲と重なるタイルのうち、自分の計算する場所(と格子)の中のもの
                    int32_t first_gx, end_gx, first_gy, end_gy;
                    tile_range(footprint_x_lo, footprint_x_hi, first_gx, end_gx);
                    tile_range(footprint_y_lo, footprint_y_hi, first_gy, end_gy);
                    if (first_gx < grid_origin_x) first_gx = grid_origin_x;
                    if (first_gy < grid_origin_y) first_gy = grid_origin_y;
                    if (end_gx > grid_origin_x + static_cast<int32_t>(area_width)) end_gx = grid_origin_x + static_cast<int32_t>(area_width);
                    if (end_gy > grid_origin_y + static_cast<int32_t>(area_height)) end_gy = grid_origin_y + static_cast<int32_t>(area_height);
                    if (first_gx >= end_gx || first_gy >= end_gy) {
                        continue;  // 自分の計算する場所にかからない
                    }
                    const uint32_t owner_index = static_cast<uint32_t>(owner_y) * cores_used_x + static_cast<uint32_t>(owner_x);  // 持ち主のコアの番号(j × CX + i)
                    const uint32_t owner_noc_x = get_arg_val<uint32_t>(29 + owner_index * 2);      // 持ち主の NoC 座標
                    const uint32_t owner_noc_y = get_arg_val<uint32_t>(29 + owner_index * 2 + 1);
                    const int32_t owner_origin_x = owner_x * static_cast<int32_t>(tiles_per_core_x) - static_cast<int32_t>(halo_tiles);  // 持ち主の計算する場所のタイル (0, 0) の格子全体の座標
                    const int32_t owner_origin_y = owner_y * static_cast<int32_t>(tiles_per_core_y) - static_cast<int32_t>(halo_tiles);
                    for (int32_t grid_y = first_gy; grid_y < end_gy; grid_y++) {
                        for (int32_t grid_x = first_gx; grid_x < end_gx; grid_x++) {
                            const TilePlan plan = plan_rect(footprint_x_lo, footprint_x_hi, footprint_y_lo, footprint_y_hi, grid_x, grid_y);  // このタイルの、写す点の長方形
                            const uint32_t mine = (static_cast<uint32_t>(grid_y - grid_origin_y) * area_width + static_cast<uint32_t>(grid_x - grid_origin_x)) * 2048;  // 自分の計算する場所の中の位置(バイト)
                            const uint32_t theirs = (static_cast<uint32_t>(grid_y - owner_origin_y) * area_width + static_cast<uint32_t>(grid_x - owner_origin_x)) * 2048;  // 持ち主の計算する場所の中の位置
                            for (uint32_t buffer = 0; buffer < 2; buffer++) {
                                const uint32_t base = (buffer == 0) ? area_a_addr : area_b_addr;  // A・B(全コアで同じアドレス)
                                if (plan.mode == 0) {
                                    noc_async_read(get_noc_addr(owner_noc_x, owner_noc_y, base + theirs), base + mine, 2048);  // タイル丸ごと
                                } else {
                                    noc_async_read(get_noc_addr(owner_noc_x, owner_noc_y, base + theirs), scratch_addr, 2048);  // 作業場所に読み、
                                    noc_async_read_barrier();
                                    copy_rect(scratch_addr, base + mine, my_noc_base, plan.r0, plan.r1, plan.c0, plan.c1);  // 長方形の点だけを写す
                                    noc_async_writes_flushed();  // 次に作業場所に読む前に、作業場所から出ていくのを待つ
                                }
                            }
                        }
                    }
                }
            }
            noc_async_read_barrier();  // 写し終わるのを待つ
            noc_async_write_barrier();
            TIMER_ADD(time_send, time_send_start);  // ほかのコアのかけらを写す
// ---- 【フェーズ 4】(いちばん最後を除き)reader に合図する(次の種類のかけら、または次のフェーズへ)
            if (!(phase + 1 == phase_count && kind == 3)) {
                cb_reserve_back(signal_cb, 1);
                cb_push_back(signal_cb, 1);
            }
        }
        completed_levels += phase_levels;  // このフェーズの段を終えた
    }

    TIMER_START(time_dram_start);
// ---------------------------------------------------------------- 【終わり】最後の結果の塊を DRAM に書く
//      - 最後の段の書き込みは、上の noc_async_write_barrier で終わっている
//      - 最後の結果がある場所:反復回数が偶数なら A、奇数なら B(反復 0 回なら初期値のまま = A)。proposal1_and_3_diamond_a:ほかのコアが計算した自分の塊の点は、最後の DD の【フェーズ 3】で写し終えている
//      - 塊のタイル (tx, ty) ごとに:その場所のタイル (HT + tx, HT + ty) → DRAM のページ (j × TY + ty) × TXall + (i × TX + tx)
    const uint32_t final_addr = (iterations % 2 == 0) ? area_a_addr : area_b_addr;
    for (uint32_t ty = 0; ty < block_tiles_y; ty++) {
        for (uint32_t tx = 0; tx < block_tiles_x; tx++) {
            const uint32_t page = (core_y * tiles_per_core_y + ty) * tiles_x + (core_x * tiles_per_core_x + tx);  // DRAM のページの番号
            noc_async_write_page(page, output_accessor, final_addr + ((halo_tiles + ty) * area_width + halo_tiles + tx) * 2048);  // L1 のタイル → DRAM のページ
        }
    }
    noc_async_write_barrier();  // 書き終わるのを待つ
    TIMER_ADD(time_dram_write, time_dram_start);  // 最後の結果を DRAM に書く(書き終わるまで)
#if defined(MEASURE_TIME)
    // ---- 測った値を書く(ホストが【手順 8】のあとに読む)
    const uint32_t timing_address = get_common_arg_val<uint32_t>(1);  // 書く場所(共通の実行時引数 1)
    store_time(timing_address, 28, timer_now64() - time_kernel_start);  // 全体
    store_time(timing_address, 29, time_init_signal);
    store_time(timing_address, 30, time_send);
    store_time(timing_address, 31, time_arrive);
    store_time(timing_address, 32, time_coordinator);
    store_time(timing_address, 33, time_result_wait);
    store_time(timing_address, 34, time_copy);
    store_time(timing_address, 35, time_frame);
    store_time(timing_address, 36, time_stage_end);
    store_time(timing_address, 37, time_dram_write);
#endif
}
