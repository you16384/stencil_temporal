// proposal2_diamond_b の compute カーネル(2026-12-21 に、作り直した proposal2 から作り直した。
//   ../../../../proposal1-and-3_diamond/proposal1-and-3_diamond_B/proposal1_and_3_diamond_b/kernels/proposal1_and_3_diamond_b_kernel.cpp と、名前のほかはまったく同じ)
//   ../../../../proposal2/proposal2/kernels/proposal2_kernel.cpp(proposal1-and-3 の compute とまったく同じもの)を写したもの。1 タイルの計算はまったく同じ。
//   ==== proposal2_diamond_machine_time の計測用:../../../proposal2_diamond/proposal2_diamond_B/proposal2_diamond_b/ の compute カーネルの、MATH の測り方だけを変えたもの(proposal2_machine_time と同じ変え方。../../../proposal1-and-3_diamond_machine_time/ の compute と名前のほかは同じ)(MATH が入力のそろうのを自分で確かめ、タイル作成の FPU とステンシル計算の FPU を分けて測る) ====
//   違うのは、各段で計算するタイルの数の数え方だけ(h_p > 32 なら、上向きの段 1〜h_p のあとに逆向きの段 33〜h_p がある。
//   範囲は kernels/proposal2_diamond_b_region.h の sweep_range・plan_tile で、reader・writer と同じ式)
//
// proposal1 の compute カーネル(UNPACK・MATH・PACK の 3 つの TRISC で分担する)。全コアが同じファイルを使う
//
// 役割:計算する係。データの集め方・書き方は知らない(それは reader・writer)。
//   reader が渡す u と西隣・東隣のタイル、reader が作った北・南のタイルから、タイルごとに
//     1. 西・東のタイルを、FPU の行列積で作る(../../../proposal3_sim/proposal3.md の 4 章):西 = u × P + 西隣 × Q、東 = u × Pᵀ + 東隣 × Qᵀ
//     2. 結果 = (((西 + 東) + 北) + 南) × 0.25 を FPU で計算し、結果の CB に置く(writer が書く場所に書く)
//   何タイル計算するか(フェーズ・段ごとの範囲のタイルの数。SPEC.md の 8.6)は、h ≤ 32 なら proposal1_A と同じ(h > 32 は上の「違うのは」のとおり)。
//   proposal1_A と違うのは、1 タイルの計算(proposal3_fix_buffered と同じ:行列積 4 回 + 4 回の演算)だけ。
// 流れ(kernel_main の中に同じ【 】の印を付ける):
//   【初期設定】引数を読み、FPU を準備し、0.25 のタイルと行列 P・Pᵀ・Q・Qᵀ が届くのを待つ
//   【フェーズ】p = 0 〜 P − 1、段 s = 1 〜 h_p(と、h_p > 32 なら逆向きの段 33 〜 h_p):計算する範囲のタイルの数だけ、1 タイルずつ計算する(reader・writer と同じ数)
//   【終わり】0.25 のタイルと行列を返す
//
// ==== コンパイル時引数(SPEC.md の 8.11) ====
//   0 h、1 TX、2 TY、3 TXall、4 TYall、5 M(1〜5 は proposal2_diamond_b だけ。逆向きのタイルを plan_tile で数えるのに使う)
// ==== 実行時引数 ====
//   0 塊の実際の横のタイルの数 bx、1 縦 by、2〜5 塊から格子の西・東・北・南の端までのタイルの数(余白)、6 このコアの列 i、7 行 j(6・7 は proposal2_diamond_b だけ)
//   (compute は計算する範囲の「タイルの数」だけを知ればよい。2026-12-14 に、広げる向きの数 2 つから余白 4 つに変えた。
//    h が塊より大きいと、範囲を格子の中に切り詰めるので、向きの数では数えられないため)
// ==== 共通の実行時引数 ====
//   0 反復回数(【手順 3c】の空の起動では 0)、1 時間の内訳を書く L1 の場所(MEASURE_TIME のときだけ使う)

// ---------------------------------------------------------------- インクルード
// compute のカーネルの関数:common.h(get_arg_val など)、cb_api.h(CB を待つ・返す)、reg_api.h(DST を取る・渡す)、
//   eltwise_binary.h(タイルどうしの足し算・掛け算。DST の値を使い回す形も)、pack.h(DST → CB)、matmul.h(タイルの行列積)
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "api/compute/reg_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/pack.h"
#include "api/compute/matmul.h"  // タイルの行列積(FPU を利用したタイル作成)
#include "api/compute/compute_kernel_hw_startup.h"
#include "proposal2_diamond_b_region.h"  // proposal2_diamond_b だけの式(上向き・逆向きで計算するタイル。reader・writer と同じ式)
#if defined(MEASURE_TIME) && defined(TRISC_MATH)
#include "stream_io_map.h"  // get_cb_tiles_received_ptr(CB に届いたタイルの数のレジスタ。MATH が入力のそろうのを自分で確かめて、FPU の時間だけを測るのに使う)
#endif

// ---------------------------------------------------------------- 時間の内訳を測る(ホストの measure_device_time が true のときだけ。reference_machine_time と同じ作り)
// ホストが MEASURE_TIME を定義したときだけ、区間の始めと終わりで時刻(RISC-V から読める壁時計のサイクル数)を読み、差を足し込む。
// 定義しないときは、下のマクロは何もしない(測るコードがコンパイルされないので、速さは測らないときと同じ)。
// 足し込んだ値は最後に 1 回だけ、ホストが決めた L1 の場所(共通の実行時引数 1)に書く。並び(uint64 の番号)はホストの proposal2_diamond_b.cpp と同じ:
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


// ================================================================ kernel_main
// kernel_main:1 タイルにつき、行列積 4 回で西・東のタイルを作り(北・南は reader から)、DST の上で 4 回の演算をして結果の CB に書く
// 方法:行列積は DST に足し込む(matmul_tiles は DST += 左 × 右)ので、1 つの向きの 2 つの積を同じ DST の場所に続けて計算する。
//   足し算は reference と同じく、途中の和を DST に置いたまま次の演算に使う(reuse dest)
void kernel_main() {
#if defined(MEASURE_TIME)
    // 3 つのスレッドがそれぞれ自分の分を測る(下の書き出しを見る。【初期設定】の 0.25・行列の待ちは、全体にだけ入る)
    const uint64_t time_kernel_start = timer_now64();  // 全体の始まり
    uint64_t time_part_a = 0, time_part_b = 0, time_part_c = 0, time_part_d = 0, time_part_e = 0, time_part_f = 0;  // スレッドごとに意味が違う(下の書き出しを見る)
#if defined(TRISC_MATH)
    uint16_t math_inputs_seen = 0, math_shifts_seen = 0;  // MATH が見た、南・東の CB に届いたタイルの数(16 ビットで回る。レジスタと同じ)
#endif
#endif

// ---------------------------------------------------------------- 【初期設定】
//      - 引数を読む。フェーズの数 P と最後のフェーズの段の数 h_last を、reader と同じ式で求める
//      - FPU を準備し、0.25 のタイルと行列 4 枚が届くのを待つ(cb_wait_front。最後まで pop しないので、毎回同じタイルを読める)
//        行列積は in0(左)を SrcB、in1(右)を SrcA に入れる(足し算などと逆)ので、SrcOrder::Reverse で準備する(tt-metal の matmul.h・compute_kernel_hw_startup.h の説明)。
//        どの CB も bf16・32 × 32 のタイルなので、足し算に切り替えても、データ形式の設定(reconfig_data_format)は要らない
    constexpr uint32_t north_cb = 0;    // 北のタイルの CB の番号(reader が NoC で行を写して作る)
    constexpr uint32_t south_cb = 1;    // 南のタイルの CB の番号(同じく reader から)
    constexpr uint32_t west_cb = 2;     // 西のタイルの CB の番号(行列積の結果を置き、足し算で読む。この compute の中だけで使う)
    constexpr uint32_t east_cb = 3;     // 東のタイルの CB の番号
    constexpr uint32_t quarter_cb = 4;  // 0.25 のタイルの CB の番号
    constexpr uint32_t center_cb = 6;   // u(計算するタイル)の CB の番号(reader から。c_5 は段の合図なので c_6)
    constexpr uint32_t west_neighbor_cb = 8;   // 西隣のタイルの CB の番号(reader から)
    constexpr uint32_t east_neighbor_cb = 9;   // 東隣のタイルの CB の番号(reader から)
    constexpr uint32_t matrix_cb = 10;  // 行列の CB の番号(4 ページ。reader が最初に 1 回置く)
    constexpr uint32_t result_cb = 16;  // 結果の CB の番号
    // 行列の CB の中の番号(ホストの【3b-2】の定数のタイルのページと同じ順番)
    constexpr uint32_t matrix_p = 0;            // 西ずらし P:(i, i + 1) が 1(u × P で列が東へ 1 つずれる)
    constexpr uint32_t matrix_p_transposed = 1; // 東ずらし Pᵀ:(i + 1, i) が 1(u × Pᵀ で列が西へ 1 つずれる)
    constexpr uint32_t matrix_q = 2;            // 西の端 Q:(31, 0) だけが 1(西隣 × Q で、西隣の列 31 → 列 0)
    constexpr uint32_t matrix_q_transposed = 3; // 東の端 Qᵀ:(0, 31) だけが 1(東隣 × Qᵀ で、東隣の列 0 → 列 31)
    // DST の中の場所(西・東を、1 回の tile_regs_acquire の中で別々の場所に作る)
    constexpr uint32_t west_dst = 0;
    constexpr uint32_t east_dst = 1;

    constexpr uint32_t levels = get_compile_time_arg_val(0);  // フェーズの段の数(h)
    constexpr uint32_t tiles_per_core_x = get_compile_time_arg_val(1);  // TX(proposal2_diamond_b だけ。ここから 5 まで)
    constexpr uint32_t tiles_per_core_y = get_compile_time_arg_val(2);  // TY
    constexpr uint32_t tiles_x = get_compile_time_arg_val(3);  // TXall
    constexpr uint32_t tiles_y = get_compile_time_arg_val(4);  // TYall
    constexpr uint32_t halo_tiles = get_compile_time_arg_val(5);  // M(塊のまわりに持つタイルの数)
    // 横・縦の分け方(plan_tile に渡す。使うコアの数 CX・CY は、ホストと同じ式 ⌈TXall ÷ TX⌉ で求める)
    constexpr Axis axis_x = {static_cast<int32_t>(tiles_per_core_x), static_cast<int32_t>(tiles_x), static_cast<int32_t>((tiles_x + tiles_per_core_x - 1) / tiles_per_core_x)};
    constexpr Axis axis_y = {static_cast<int32_t>(tiles_per_core_y), static_cast<int32_t>(tiles_y), static_cast<int32_t>((tiles_y + tiles_per_core_y - 1) / tiles_per_core_y)};
    const uint32_t block_tiles_x = get_arg_val<uint32_t>(0);  // 塊の実際の横のタイルの数(bx)
    const uint32_t block_tiles_y = get_arg_val<uint32_t>(1);  // 塊の実際の縦のタイルの数(by)
    const uint32_t west_room = get_arg_val<uint32_t>(2);   // 塊から格子の西の端までのタイルの数
    const uint32_t east_room = get_arg_val<uint32_t>(3);   // 東
    const uint32_t north_room = get_arg_val<uint32_t>(4);  // 北
    const uint32_t south_room = get_arg_val<uint32_t>(5);  // 南
    const uint32_t core_x = get_arg_val<uint32_t>(6);  // このコアの列 i(proposal2_diamond_b だけ)
    const uint32_t core_y = get_arg_val<uint32_t>(7);  // 行 j
    // 計算する場所のタイル (0, 0) の、格子全体のタイルの座標(負にもなる。reader・writer と同じ)
    const int32_t grid_origin_x = static_cast<int32_t>(core_x * tiles_per_core_x) - static_cast<int32_t>(halo_tiles);
    const int32_t grid_origin_y = static_cast<int32_t>(core_y * tiles_per_core_y) - static_cast<int32_t>(halo_tiles);
    const uint32_t iterations = get_common_arg_val<uint32_t>(0);  // 反復回数(共通の実行時引数 0)
    const uint32_t phase_count = (iterations + levels - 1) / levels;  // フェーズの数 P(reader と同じ式)
    const uint32_t last_phase_levels = iterations - (phase_count - 1) * levels;  // 最後のフェーズの段の数(P = 0 のときは使わない)

    compute_kernel_hw_startup<SrcOrder::Reverse>(center_cb, matrix_cb, west_cb);  // FPU を準備する(最初の演算は行列積なので Reverse)
    cb_wait_front(quarter_cb, 1);
    cb_wait_front(matrix_cb, 4);

// ---------------------------------------------------------------- 【フェーズ】p = 0 〜 P − 1、段 s = 1 〜 h_p(SPEC.md の 8.6)
//      - proposal2_diamond_b:段を「向きと段」の通し番号 step で回る。step = 0 〜 h_p − 1 が上向きの段 s = step + 1、step = h_p 〜 が逆向きの段 s = step − h_p + 33(h_p > 32 のときだけ)
//      - この段のタイルの数:reader の【フェーズ 3b】と同じ範囲(sweep_range)のタイルを数える。逆向きは、そのうち plan_tile が計算すると決めたものだけ
//        (上向きで h_p ≤ 32 なら、proposal1-and-3 と同じ (塊の横 + min(m, 西の余白) + min(m, 東の余白)) × (塊の縦 + min(m, 北の余白) + min(m, 南の余白))。m = ⌈(h_p − s) ÷ 32⌉)
//      - その数だけ、proposal3_fix_buffered の 1 タイルの計算をする(【タイル 1】待つ → 【タイル 2】行列積で西・東 → 【タイル 3】4 回の演算 → 【タイル 4】書き出して pop)
    for (uint32_t phase = 0; phase < phase_count; phase++) {
        const uint32_t phase_levels = (phase + 1 == phase_count) ? last_phase_levels : levels;  // このフェーズの段の数 h_p
        const uint32_t step_count = phase_levels + (phase_levels > 32 ? phase_levels - 32 : 0);  // 上向き h_p 段 + 逆向き h_p − 32 段
        for (uint32_t step = 0; step < step_count; step++) {
            const bool down = step >= phase_levels;  // 逆向きか
            const uint32_t level = down ? step - phase_levels + 33 : step + 1;  // 段 s
            const int32_t margin = down ? static_cast<int32_t>(halo_tiles) : upward_margin(level, phase_levels);  // 範囲を塊から広げるタイルの数(負なら縮める)
            uint32_t first_x, end_x, first_y, end_y;  // 範囲 [first, end)(計算する場所の中の座標。reader と同じ式)
            sweep_range(margin, halo_tiles, block_tiles_x, west_room, east_room, first_x, end_x);
            sweep_range(margin, halo_tiles, block_tiles_y, north_room, south_room, first_y, end_y);
            uint32_t tile_count = 0;  // この段のタイルの数
            for (uint32_t area_y = first_y; area_y < end_y; area_y++) {
                for (uint32_t area_x = first_x; area_x < end_x; area_x++) {
                    if (!down || plan_tile(axis_x, axis_y, static_cast<int32_t>(core_x), static_cast<int32_t>(core_y), grid_origin_x + static_cast<int32_t>(area_x), grid_origin_y + static_cast<int32_t>(area_y), static_cast<int32_t>(level), true).compute) {
                        tile_count++;
                    }
                }
            }
            for (uint32_t tile = 0; tile <= tile_count; tile++) {  // math_fix:回の数はタイルの数 + 1(下の説明)
// ---- math_fix(2026-12-22。proposal2 と同じ):行列積と足し算を、タイルをまたいで重ねる。回 t(0 〜 タイルの数)で、t < タイルの数 なら
//      タイル t の行列積(【タイル 1・2】)、t > 0 なら タイル t − 1 の足し算(【タイル 3・4】)を、この順にする。西・東の CB は 2 ページ(ホスト)。
//      段の境目はまたがない(次の段の入力は、この段の結果がそろってから reader が作るので)。計算の中身と順番は前と同じ
                if (tile < tile_count) {
// ---- 【タイル 1】u と西・東の隣のタイルが届くのを待ち(cb_wait_front × 3)、西・東の CB の空きを待つ(cb_reserve_back × 2)
#if defined(MEASURE_TIME) && defined(TRISC_UNPACK)
                    TIMER_START(time_input_start);
#endif
                    cb_wait_front(center_cb, 1);
                    cb_wait_front(west_neighbor_cb, 1);
                    cb_wait_front(east_neighbor_cb, 1);
#if defined(MEASURE_TIME) && defined(TRISC_UNPACK)
                    TIMER_ADD(time_part_a, time_input_start);  // UNPACK:入力の待ち(reader が遅いと長くなる)
#endif
#if defined(MEASURE_TIME) && defined(TRISC_PACK)
                    TIMER_START(time_space_start);
#endif
                    cb_reserve_back(west_cb, 1);
                    cb_reserve_back(east_cb, 1);
#if defined(MEASURE_TIME) && defined(TRISC_PACK)
                    TIMER_ADD(time_part_a, time_space_start);  // PACK:西・東の CB の空きの待ち(足し算が遅いと長くなる)
#endif
// ---- 【タイル 2】行列積で西・東のタイルを作る(MATH。../../../proposal3_sim/proposal3.md の 4 章。北・南は reader が作る)
//      - DST を使い始める(tile_regs_acquire。DST は 0 になる)
//      - matmul_tiles(左の CB, 右の CB, 左のタイルの番号, 右のタイルの番号, DST の場所) は DST += 左 × 右。左右の CB が変わるたびに matmul_init(左の CB, 右の CB) を呼ぶ
//      - 1 つの向きの 2 つの積は、値のある位置が重ならない(2 回目に値があるのは端の行・列だけで、そこは 1 回目が 0)ので、足しても丸めは起きない
//      - 書き終えたら(tile_regs_commit)、DST の 2 つの場所を西・東の CB に書き出し(pack_tile)、DST を返し、push する
//      - 使い終えた u と西・東の隣のタイルを pop する(reader へ空きを返す)
#if defined(MEASURE_TIME) && defined(TRISC_MATH)
                    // MATH:入力の待ち。reader は u・西隣・東隣・北・南の順に push するので、南の CB に届いた数が増えたら 5 枚そろっている。
                    //   MATH はもともとハードウェアの中で UNPACK を待って止まるので、待つ場所が RISC-V に移るだけ(速さは変わらない)。
                    //   こうすると、下の「タイル作成の FPU」に reader を待つ時間が入らない(時間を測るときだけのコード)
                    {
                        TIMER_START(time_math_input_start);
                        while (static_cast<uint16_t>(static_cast<uint16_t>(*get_cb_tiles_received_ptr(south_cb)) - math_inputs_seen) == 0) {
                        }
                        math_inputs_seen++;
                        TIMER_ADD(time_part_e, time_math_input_start);  // MATH:入力の待ち(reader から)
                    }
                    TIMER_START(time_acquire_start);
#endif
                    tile_regs_acquire();
#if defined(MEASURE_TIME) && defined(TRISC_MATH)
                    TIMER_ADD(time_part_a, time_acquire_start);  // MATH:DST の待ち(行列積の前。PACK が DST を返すのを待つ)
                    // ここからが「タイル作成の FPU」(入力は上でそろっているので、reader を待つ時間は入らない)
                    TIMER_START(time_matmul_start);
#endif
                    matmul_init(center_cb, matrix_cb);
                    matmul_tiles(center_cb, matrix_cb, 0, matrix_p, west_dst);             // 西 = u × P(列が東へ 1 つずれる。列 0 は 0)
                    matmul_tiles(center_cb, matrix_cb, 0, matrix_p_transposed, east_dst);  // 東 = u × Pᵀ(列が西へ 1 つずれる。列 31 は 0)
                    matmul_init(west_neighbor_cb, matrix_cb);
                    matmul_tiles(west_neighbor_cb, matrix_cb, 0, matrix_q, west_dst);             // 西 += 西隣 × Q(列 0 に西隣の列 31)
                    matmul_init(east_neighbor_cb, matrix_cb);
                    matmul_tiles(east_neighbor_cb, matrix_cb, 0, matrix_q_transposed, east_dst);  // 東 += 東隣 × Qᵀ(列 31 に東隣の列 0)
                    tile_regs_commit();
#if defined(MEASURE_TIME) && defined(TRISC_MATH)
                    TIMER_ADD(time_part_b, time_matmul_start);  // MATH:タイル作成の FPU(行列積 4 回。入力がそろってから)
#endif
#if defined(MEASURE_TIME) && defined(TRISC_PACK)
                    TIMER_START(time_matmul_wait_start);
#endif
                    tile_regs_wait();
#if defined(MEASURE_TIME) && defined(TRISC_PACK)
                    TIMER_ADD(time_part_b, time_matmul_wait_start);  // PACK:行列積が終わるのを待つ
                    TIMER_START(time_matmul_pack_start);
#endif
                    pack_tile(west_dst, west_cb);    // DST の西 → 西のタイルの CB
                    pack_tile(east_dst, east_cb);    // DST の東 → 東のタイルの CB
                    tile_regs_release();  // DST を返す
                    cb_push_back(west_cb, 1);  // 2 つを、下の足し算に渡す(同じ compute の UNPACK が読む)
                    cb_push_back(east_cb, 1);
#if defined(MEASURE_TIME) && defined(TRISC_PACK)
                    TIMER_ADD(time_part_c, time_matmul_pack_start);  // PACK:行列積の結果の pack と push
#endif
                    cb_pop_front(center_cb, 1);  // 使い終えた u と隣のタイルを返す(reader が次のタイルを置ける)
                    cb_pop_front(west_neighbor_cb, 1);
                    cb_pop_front(east_neighbor_cb, 1);
                }
                if (tile > 0) {  // タイル t − 1 の足し算と書き出し
// ---- 【タイル 3】北・南(reader から)と西・東(【タイル 2】から)のタイルが届くのを待ち(cb_wait_front × 4)、結果の CB の空きを待って(cb_reserve_back)、DST の上で 4 回の演算をする(proposal1_A・reference と同じ)
//      - DST = 西 + 東(add_init → add_tiles)、DST += 北、DST += 南(add_reuse_dest_init<DEST_TO_SRCA> → add_reuse_dest_tiles<DEST_TO_SRCA>)、
//        DST × 0.25(mul_reuse_dest_init<DEST_TO_SRCA> → mul_reuse_dest_tiles<DEST_TO_SRCA>)
//      - 演算の種類が変わるたびに init を呼ぶ(UNPACK・MATH の設定が変わるため。行列積から足し算に戻るときも add_init で設定し直す)
#if defined(MEASURE_TIME) && defined(TRISC_UNPACK)
                    TIMER_START(time_shift_start);
#endif
                    cb_wait_front(north_cb, 1);
                    cb_wait_front(south_cb, 1);
                    cb_wait_front(west_cb, 1);
                    cb_wait_front(east_cb, 1);
#if defined(MEASURE_TIME) && defined(TRISC_UNPACK)
                    TIMER_ADD(time_part_b, time_shift_start);  // UNPACK:北・南(reader から)と西・東(行列積の結果)の待ち
#endif
#if defined(MEASURE_TIME) && defined(TRISC_PACK)
                    TIMER_START(time_result_space_start);
#endif
                    cb_reserve_back(result_cb, 1);
#if defined(MEASURE_TIME) && defined(TRISC_PACK)
                    TIMER_ADD(time_part_d, time_result_space_start);  // PACK:結果の CB の空きの待ち(writer が遅いと長くなる)
#endif
#if defined(MEASURE_TIME) && defined(TRISC_MATH)
                    {
                        TIMER_START(time_math_shift_start);
                        while (static_cast<uint16_t>(static_cast<uint16_t>(*get_cb_tiles_received_ptr(east_cb)) - math_shifts_seen) == 0) {
                        }
                        math_shifts_seen++;
                        TIMER_ADD(time_part_f, time_math_shift_start);  // MATH:行列積の結果(西・東)を PACK が置くのを待つ
                    }
                    TIMER_START(time_acquire2_start);
#endif
                    tile_regs_acquire();
#if defined(MEASURE_TIME) && defined(TRISC_MATH)
                    TIMER_ADD(time_part_a, time_acquire2_start);  // MATH:DST の待ち(足し算の前も、行列積の前と合わせて数える)
                    TIMER_START(time_add_start);
#endif
                    add_init(west_cb, east_cb);
                    add_tiles(west_cb, east_cb, 0, 0, 0);
                    add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(north_cb);
                    add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(north_cb, 0, 0);
                    add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(south_cb);
                    add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(south_cb, 0, 0);
                    mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(quarter_cb);
                    mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(quarter_cb, 0, 0);
                    tile_regs_commit();
#if defined(MEASURE_TIME) && defined(TRISC_MATH)
                    TIMER_ADD(time_part_d, time_add_start);  // MATH:ステンシル計算の FPU(足し算 3 回と × 0.25。入力がそろってから)
#endif
// ---- 【タイル 4】結果を書き出す(PACK。reference の【タイル 3】と同じ)
//      - commit を待ち(tile_regs_wait)、DST → 結果の CB(pack_tile)、DST を返す(tile_regs_release)、push する(writer へ)
//      - 使い終えた北・南・西・東のタイルを pop する(北・南は reader が、西・東は【タイル 2】が、次のタイルで使えるように)
#if defined(MEASURE_TIME) && defined(TRISC_PACK)
                    TIMER_START(time_add_wait_start);
#endif
                    tile_regs_wait();
#if defined(MEASURE_TIME) && defined(TRISC_PACK)
                    TIMER_ADD(time_part_e, time_add_wait_start);  // PACK:4 回の演算を待つ
                    TIMER_START(time_pack_start);
#endif
                    pack_tile(0, result_cb);  // DST[0] → 結果の CB の、reserve した場所
                    tile_regs_release();  // DST を返す(MATH が次のタイルで使えるように)
                    cb_push_back(result_cb, 1);  // 結果を 1 タイル writer に渡す
#if defined(MEASURE_TIME) && defined(TRISC_PACK)
                    TIMER_ADD(time_part_f, time_pack_start);  // PACK:pack と push
#endif
                    cb_pop_front(north_cb, 1);
                    cb_pop_front(south_cb, 1);
                    cb_pop_front(west_cb, 1);
                    cb_pop_front(east_cb, 1);
                }
            }
        }
    }

// ---------------------------------------------------------------- 【終わり】0.25 のタイルと行列を返す
    cb_pop_front(quarter_cb, 1);
    cb_pop_front(matrix_cb, 4);
#if defined(MEASURE_TIME)
    // ---- 測った値を書く(スレッドごとに自分の番号へ。ホストが【手順 8】のあとに読む)
    const uint32_t timing_address = get_common_arg_val<uint32_t>(1);  // 書く場所(共通の実行時引数 1)
    const uint64_t time_total = timer_now64() - time_kernel_start;   // このスレッドの全体
#if defined(TRISC_UNPACK)
    store_time(timing_address, 12, time_total);
    store_time(timing_address, 13, time_part_a);  // 入力の待ち(reader から u・西隣・東隣)
    store_time(timing_address, 14, time_part_b);  // 北・南(reader から)と西・東(行列積の結果)の待ち
#elif defined(TRISC_MATH)
    store_time(timing_address, 15, time_total);
    store_time(timing_address, 16, time_part_e);  // 入力の待ち(reader から。MATH が自分で確かめた)
    store_time(timing_address, 17, time_part_a);  // DST の待ち(行列積の前と足し算の前の合計)
    store_time(timing_address, 18, time_part_b);  // タイル作成の FPU(行列積 4 回)
    store_time(timing_address, 19, time_part_f);  // 行列積の結果(西・東)の待ち
    store_time(timing_address, 20, time_part_d);  // ステンシル計算の FPU(足し算 3 回と × 0.25)
#elif defined(TRISC_PACK)
    store_time(timing_address, 21, time_total);
    store_time(timing_address, 22, time_part_a);  // 西・東の CB の空きの待ち
    store_time(timing_address, 23, time_part_b);  // 行列積を待つ
    store_time(timing_address, 24, time_part_c);  // 行列積の結果の pack と push
    store_time(timing_address, 25, time_part_d);  // 結果の CB の空きの待ち
    store_time(timing_address, 26, time_part_e);  // 4 回の演算を待つ
    store_time(timing_address, 27, time_part_f);  // pack と push
#endif
    (void)time_part_a; (void)time_part_b; (void)time_part_c; (void)time_part_d; (void)time_part_e; (void)time_part_f;  // スレッドによっては使わない値がある
#endif
}
