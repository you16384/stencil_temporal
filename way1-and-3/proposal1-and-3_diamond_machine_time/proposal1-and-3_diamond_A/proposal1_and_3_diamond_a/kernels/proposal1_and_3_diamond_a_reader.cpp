// proposal1_and_3_diamond_a の reader カーネル(2026-12-20 に、作り直した proposal1-and-3 から作り直した)
//   ==== proposal1-and-3_diamond_machine_time の計測用:../../../proposal1-and-3_diamond/proposal1-and-3_diamond_A/proposal1_and_3_diamond_a/ の reader と同じ(測った値の番号だけ違う) ====
//   ../../../../proposal1-and-3/proposal1_and_3/kernels/proposal1_and_3_reader.cpp を写して、【フェーズ】をダイヤモンドのかけら(../../../DESIGN.md の _A の章)に変えたもの:
//     - のりしろの幅は HT ではなく M(自分が計算するかけらと、その 1 点外側が入るタイルの数。ホストが region.h の diamond_margin_tiles で求める)
//     - 受け取る場所は使わない(ほかのコアが計算した値は、writer が持ち主の L1 から読んで、計算する場所 A・B に写す)
//     - 【フェーズ】フェーズごとに、かけら UU → DU → UD → DD の順に、種類ごとに段 1〜h_p。自分が計算するかけらの、段 s の範囲と重なるタイルを渡す
//       (最初の同期のあとは「進め」を待たない。種類の間の全コアの同期は writer がとり、写し終えてから合図する)
//   タイルの作り方(【初期設定 2】【フェーズ 3b】の中身)は proposal1-and-3 とまったく同じ。かけらの式は kernels/proposal1_and_3_diamond_a_region.h(compute・writer・ホストと同じ)
//
// proposal1 の reader カーネル。全コアが同じファイルを使う(SPEC.md の 8.5〜8.8・8.10)
//
// 役割:データを集める係。計算はしない。
//   初期値を DRAM から計算する場所 A(塊とのりしろ)に読む。フェーズ 1 からは、全コアの同期(「進め」)を待ち、受け取る場所の帯と角をのりしろに写す。
//   段ごとに、計算する範囲のタイルについて、u と西隣・東隣のタイルを写し、北・南のタイルを作って compute に渡す。隣のコアの L1 は読まない(要る値は隣が送ってきて、自分の L1 にある)。
//   proposal1_A と違うのは、タイルの作り方(【初期設定 2】【フェーズ 3b】)だけ。proposal3_fix_buffered と同じ作り方(FPU を利用したタイル作成):
//     u・西隣・東隣はタイル丸ごと写す(東西にずらすのは compute の行列積)。北・南は、面の行(32 バイト)のかたまりを NoC で写して作る(1 枚に 8 回)
// 流れ(kernel_main の中に同じ【 】の印を付ける):
//   【初期設定 1】引数を受け取る
//   【初期設定 2】0.25 のタイルと行列 P・Pᵀ・Q・Qᵀ を compute に渡し、境界のタイルを読んでおく(proposal3_fix_buffered と同じ)
//   【初期設定 3】初期値を DRAM から、A の塊とのりしろ(格子の中のタイル全部)に読み、コア (0, 0) の「着いた」を +1 する(reference と同じ。2026-12-14)
//   【フェーズ】(最初だけ「進め」≥ 1 を待ち)p = 0 〜 P − 1、かけらの種類 UU・DU・UD・DD ごとに、段 s = 1 〜 h_p:
//        a. (いちばん最初の段を除き)writer の合図を待つ
//        b. 自分が計算するかけらの、段 s の範囲と重なるタイルごとに、u と西隣・東隣のタイルを写し、北・南のタイルを作って compute に渡す
//
// ==== コンパイル時引数(SPEC.md の 8.11) ====
//   0 TX、1 TY、2 TXall、3 TYall、4 h、5 M(proposal1-and-3 の HT の場所)、6〜 入力のバッファの置き方、続けて 0.25 のバッファの置き方、定数のタイルのバッファの置き方(TensorAccessorArgs)
// ==== 実行時引数 ====
//   0 入力のアドレス、1 0.25 のアドレス、2 このコアの列 i、3 行 j、4 塊の実際の横のタイルの数 bx、5 縦 by、6〜9 北・南・西・東に隣があるか(2026-12-14 から使わない)、10「進め」のセマフォの ID、
//   11「着いた」のセマフォの ID、12・13 コア (0, 0) の NoC 座標、14〜 全コアの NoC 座標(x・y の順に、コア (i, j) が j × CX + i 番目。B・C が初期値の端を送るのに使う。11〜 は 2026-12-14 から)
// ==== 共通の実行時引数 ====
//   0 反復回数(【手順 3c】の空の起動では 0)、1 時間の内訳を書く L1 の場所(MEASURE_TIME のときだけ使う)、2 定数のタイルのバッファのアドレス(行列と境界のタイル)

// ---------------------------------------------------------------- インクルード
// dataflow_api.h:データを動かすカーネルの関数(get_arg_val、CB、NoC の読み書き、セマフォ、TensorAccessor など)をまとめて使えるようにする
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "proposal1_and_3_diamond_a_region.h"  // proposal1_and_3_diamond_a だけの式(かけらの範囲と持ち主。compute・writer・ホストと同じ式)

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


// ---------------------------------------------------------------- 定数
// 隣のタイルの種類(neighbor_kind が返す値。SPEC.md の 8.7 の表)
constexpr uint32_t outside_grid = 0;  // 格子の外 → 境界のタイル(西 全部 1.0、ほか 全部 0)
constexpr uint32_t outside_area = 1;  // 計算する場所の外 → 全部 0 のタイル(この値を使った点は使われない。SPEC.md の 8.6)
constexpr uint32_t inside_area = 2;   // 読む場所のタイル → そこから写す

// ---------------------------------------------------------------- 関数(2 か所以上から呼ぶもの)
// neighbor_kind:計算する場所のタイル (area_x, area_y) が、格子の外か・計算する場所の外か・読む場所のタイルか(SPEC.md の 8.7 の表)
// 方法:格子全体の座標 (gx, gy) = (grid_origin_x + area_x, grid_origin_y + area_y) が 0 ≤ gx < tiles_x、0 ≤ gy < tiles_y でなければ格子の外。
//   そうでなくて、0 ≤ area_x < area_width、0 ≤ area_y < area_height でなければ計算する場所の外。どちらでもなければ読む場所のタイル(上から順に当てはめる)
//   grid_origin は「計算する場所のタイル (0, 0) の格子全体の座標」= (i × TX − HT, j × TY − HT)。座標は負にもなるので int32_t で受ける
// 位置づけ:【フェーズ 3b】で、北・南・西・東の隣のタイルについて 1 回ずつ呼ぶ(写し元を決める)
uint32_t neighbor_kind(int32_t area_x, int32_t area_y, int32_t grid_origin_x, int32_t grid_origin_y, int32_t area_width, int32_t area_height, int32_t tiles_x, int32_t tiles_y) {
    const int32_t grid_x = grid_origin_x + area_x;
    const int32_t grid_y = grid_origin_y + area_y;
    if (grid_x < 0 || grid_y < 0 || grid_x >= tiles_x || grid_y >= tiles_y) {
        return outside_grid;
    }
    if (area_x < 0 || area_y < 0 || area_x >= area_width || area_y >= area_height) {
        return outside_area;
    }
    return inside_area;
}

// ================================================================ kernel_main
// kernel_main:初期値を読み、フェーズ・段ごとに、北・南・西・東のタイルを作って compute に渡す
// 方法:手順はファイルの先頭の「流れ」のとおり。タイルを回る順番は compute・writer と同じにする
void kernel_main() {
#if defined(MEASURE_TIME)
    const uint64_t time_kernel_start = timer_now64();  // 全体の始まり
    uint64_t time_load = 0, time_sync = 0, time_halo = 0, time_signal = 0, time_boundary = 0, time_cb_space = 0, time_build = 0, time_read_wait = 0, time_finish = 0, time_ring = 0;  // 区間ごとのサイクル数の合計
#endif

// ---------------------------------------------------------------- 【初期設定 1】引数を受け取る
//      - コンパイル時引数・実行時引数・共通の実行時引数(反復回数)を読む。入力・0.25・定数のタイルのバッファの読み方(TensorAccessor)を作る
//      - A・B・受け取る場所 0・1 の L1 アドレス(get_write_ptr)、「進め」の L1 アドレス(get_semaphore)、自分の NoC 座標(自分の L1 を NoC で読むのに使う)
//      - フェーズの数 P = ⌈反復回数 ÷ h⌉、最後のフェーズの段の数 h_last = 反復回数 − (P − 1) × h(反復回数 0 なら P = 0)
    constexpr uint32_t north_cb = 0;     // 北のタイルの CB の番号
    constexpr uint32_t south_cb = 1;     // 南のタイルの CB の番号
    constexpr uint32_t west_cb = 2;      // 西のタイルの CB の番号
    constexpr uint32_t east_cb = 3;      // 東のタイルの CB の番号
    constexpr uint32_t quarter_cb = 4;   // 0.25 のタイルの CB の番号
    constexpr uint32_t signal_cb = 5;    // 段の合図の CB の番号(writer → reader)
    constexpr uint32_t center_cb = 6;    // u(計算するタイル)の CB の番号(reader → compute。2 ページ)
    constexpr uint32_t west_neighbor_cb = 8;  // 西隣のタイルの CB の番号(2 ページ)
    constexpr uint32_t east_neighbor_cb = 9;  // 東隣のタイルの CB の番号(2 ページ)
    constexpr uint32_t matrix_cb = 10;   // 行列 P・Pᵀ・Q・Qᵀ の CB の番号(4 ページ)
    constexpr uint32_t boundary_cb = 11; // 境界のタイルの CB の番号(2 ページ。reader だけが、ただのメモリとして使う)
    constexpr uint32_t area_a_cb = 24;   // 計算する場所 A の CB の番号
    constexpr uint32_t area_b_cb = 25;   // 計算する場所 B の CB の番号

    // ---- コンパイル時引数(ホストの【3b-4】reader_compile_args の順番)
    constexpr uint32_t tiles_per_core_x = get_compile_time_arg_val(0);  // 塊の幅の最大値(TX)
    constexpr uint32_t tiles_per_core_y = get_compile_time_arg_val(1);  // 塊の高さの最大値(TY)
    constexpr uint32_t tiles_x = get_compile_time_arg_val(2);  // 格子の横のタイルの数(TXall)
    constexpr uint32_t tiles_y = get_compile_time_arg_val(3);  // 格子の縦のタイルの数(TYall)
    constexpr uint32_t levels = get_compile_time_arg_val(4);   // フェーズの段の数(h)
    constexpr uint32_t halo_tiles = get_compile_time_arg_val(5);  // 塊のまわりに持つタイルの数(M。proposal1-and-3 の HT の代わり。自分が計算するかけらと、その 1 点外側が入る)
    constexpr auto input_args = TensorAccessorArgs<6>();  // 入力のバッファの置き方(コンパイル時引数の 6 番から)
    constexpr auto quarter_args = TensorAccessorArgs<input_args.next_compile_time_args_offset()>();  // 0.25 のバッファの置き方(入力の分のすぐ後ろから)
    constexpr auto constant_args = TensorAccessorArgs<quarter_args.next_compile_time_args_offset()>();  // 定数のタイルのバッファの置き方(0.25 の分のすぐ後ろから)
    constexpr uint32_t area_width = tiles_per_core_x + 2 * halo_tiles;   // 計算する場所の横のタイルの数(TX + 2M)
    constexpr uint32_t area_height = tiles_per_core_y + 2 * halo_tiles;  // 計算する場所の縦のタイルの数(TY + 2M)
    // 横・縦の分け方(かけらの式に渡す。使うコアの数 CX・CY は、ホストと同じ式 ⌈TXall ÷ TX⌉ で求める)
    constexpr Axis axis_x = {static_cast<int32_t>(tiles_per_core_x), static_cast<int32_t>(tiles_x), static_cast<int32_t>((tiles_x + tiles_per_core_x - 1) / tiles_per_core_x)};
    constexpr Axis axis_y = {static_cast<int32_t>(tiles_per_core_y), static_cast<int32_t>(tiles_y), static_cast<int32_t>((tiles_y + tiles_per_core_y - 1) / tiles_per_core_y)};

    // ---- 実行時引数(ホストの【3b-5】reader_args の順番)
    const uint32_t input_address = get_arg_val<uint32_t>(0);    // 入力のバッファのアドレス
    const uint32_t quarter_address = get_arg_val<uint32_t>(1);  // 0.25 のバッファのアドレス
    const uint32_t core_x = get_arg_val<uint32_t>(2);           // このコアの列 i
    const uint32_t core_y = get_arg_val<uint32_t>(3);           // このコアの行 j
    const uint32_t block_tiles_x = get_arg_val<uint32_t>(4);    // 塊の実際の横のタイルの数(bx)
    const uint32_t block_tiles_y = get_arg_val<uint32_t>(5);    // 塊の実際の縦のタイルの数(by)
    // 6〜9(北・南・西・東に隣があるか)は使わない(proposal1_and_3_diamond_a は、計算するタイルをかけらの式で決める)
    const uint32_t semaphore_proceed_id = get_arg_val<uint32_t>(10);  // 「進め」のセマフォの ID
    const uint32_t semaphore_arrive_id = get_arg_val<uint32_t>(11);  // 「着いた」のセマフォの ID(2026-12-14 から。reference の reader と同じく、初期値を置き終えたら +1 する)
    const uint32_t core_0_0_x = get_arg_val<uint32_t>(12);  // コア (0, 0)(まとめ役)の NoC 座標 x
    const uint32_t core_0_0_y = get_arg_val<uint32_t>(13);  // コア (0, 0) の NoC 座標 y
    const uint64_t arrive_noc_address = get_noc_addr(core_0_0_x, core_0_0_y, get_semaphore(semaphore_arrive_id));  // コア (0, 0) の「着いた」の NoC アドレス
    const uint32_t iterations = get_common_arg_val<uint32_t>(0);  // 反復回数(共通の実行時引数 0)
    const uint32_t constant_address = get_common_arg_val<uint32_t>(2);  // 定数のタイルのバッファのアドレス(共通の実行時引数 2)

    // ---- L1 アドレスなど
    const uint32_t area_a_addr = get_write_ptr(area_a_cb);  // 計算する場所 A の L1 アドレス(全コアで同じ)
    const uint32_t area_b_addr = get_write_ptr(area_b_cb);  // 計算する場所 B
    volatile tt_l1_ptr uint32_t* proceed_semaphore = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(semaphore_proceed_id));  // 「進め」の L1 アドレス
    const uint32_t my_noc_x = my_x[noc_index];  // このコアの NoC 座標 x(自分の L1 の別の場所を NoC で読むのに使う)
    const uint32_t my_noc_y = my_y[noc_index];  // このコアの NoC 座標 y
    const auto input_accessor = TensorAccessor(input_args, input_address, 2048);  // 入力のバッファの読み方
    const auto quarter_accessor = TensorAccessor(quarter_args, quarter_address, 2048);  // 0.25 のバッファの読み方
    const auto constant_accessor = TensorAccessor(constant_args, constant_address, 2048);  // 定数のタイルのバッファの読み方
    // 計算する場所のタイル (0, 0) の、格子全体のタイルの座標(負にもなる)。タイル (ax, ay) の格子全体の座標は (grid_origin_x + ax, grid_origin_y + ay)
    const int32_t grid_origin_x = static_cast<int32_t>(core_x * tiles_per_core_x) - static_cast<int32_t>(halo_tiles);
    const int32_t grid_origin_y = static_cast<int32_t>(core_y * tiles_per_core_y) - static_cast<int32_t>(halo_tiles);
    // フェーズの数 P と、最後のフェーズの段の数(compute・writer と同じ式)
    const uint32_t phase_count = (iterations + levels - 1) / levels;
    const uint32_t last_phase_levels = iterations - (phase_count - 1) * levels;  // P = 0 のときは使わない

// ---------------------------------------------------------------- 【初期設定 2】0.25 のタイルと行列を compute に渡し、境界のタイルを読んでおく(compute は 0.25 と行列を最後まで pop しない。proposal3_fix_buffered と同じ)
//      - 行列:定数のタイルのページ 0〜3(P・Pᵀ・Q・Qᵀ)を行列の CB に読み、4 ページ push する(compute は番号 0〜3 で使い分ける)
//      - 境界のタイル:ページ 4(全部 1.0)・5(全部 0)を境界のタイルの CB に読む。push しない(【フェーズ 3b】で写し元にするだけ)
    cb_reserve_back(quarter_cb, 1);  // 0.25 のタイルの CB:1 ページの空きを待つ
    noc_async_read_page(0, quarter_accessor, get_write_ptr(quarter_cb));  // 0.25 のタイルのページ 0 を、CB の書き込み位置に読む
    cb_reserve_back(matrix_cb, 4);  // 行列の CB:4 ページの空きを待つ
    const uint32_t matrix_addr = get_write_ptr(matrix_cb);  // 行列の CB の書き込み位置
    for (uint32_t page = 0; page < 4; page++) {
        noc_async_read_page(page, constant_accessor, matrix_addr + page * 2048);  // P・Pᵀ・Q・Qᵀ を順に読む
    }
    const uint32_t boundary_addr = get_write_ptr(boundary_cb);  // 境界のタイルの L1 アドレス(+0 が全部 1.0、+2048 が全部 0)
    noc_async_read_page(4, constant_accessor, boundary_addr);         // 西の境界のタイル(全部 1.0)
    noc_async_read_page(5, constant_accessor, boundary_addr + 2048);  // ほかの境界のタイル(全部 0)
    noc_async_read_barrier();  // 読み終わるのを待つ
    cb_push_back(quarter_cb, 1);  // 0.25 のタイルを compute に渡す
    cb_push_back(matrix_cb, 4);   // 行列を compute に渡す
    const uint32_t west_boundary_addr = boundary_addr;          // 西の境界のタイル(全部 1.0)
    const uint32_t zero_boundary_addr = boundary_addr + 2048;   // 東・北・南の境界のタイルと、計算する場所の外(全部 0)

#if defined(MEASURE_TIME)
    const uint64_t time_init = timer_now64() - time_kernel_start;  // 始まりから 0.25 のタイルと行列を渡すまで(初期設定 1・2)
#endif
    TIMER_START(time_load_start);
// ---------------------------------------------------------------- 【初期設定 3】初期値を DRAM から、A の塊とのりしろに読む(SPEC.md の 8.8)
//      - A のタイル (ax, ay) のうち、格子全体の座標 (gx, gy) が格子の中のものを、DRAM のページ gy × TXall + gx から読む
//        (塊も、隣の塊ののりしろも、角も、同じ式で読める。端の小さい塊では、塊の外の東・南は格子の外になるので読まない)
// 後:コア (0, 0) の「着いた」を +1 する(reference と同じ最初の同期。A はのりしろの初期値も自分で読むので、正しさには要らないが、reference と同じ形にそろえた。2026-12-14)
    for (uint32_t area_y = 0; area_y < area_height; area_y++) {
        for (uint32_t area_x = 0; area_x < area_width; area_x++) {
            const int32_t grid_x = grid_origin_x + static_cast<int32_t>(area_x);
            const int32_t grid_y = grid_origin_y + static_cast<int32_t>(area_y);
            if (grid_x < 0 || grid_y < 0 || grid_x >= static_cast<int32_t>(tiles_x) || grid_y >= static_cast<int32_t>(tiles_y)) {
                continue;  // 格子の外(のりしろの、隣のコアがない側)
            }
            const uint32_t page = static_cast<uint32_t>(grid_y) * tiles_x + static_cast<uint32_t>(grid_x);  // DRAM のページの番号
            noc_async_read_page(page, input_accessor, area_a_addr + (area_y * area_width + area_x) * 2048);  // DRAM のページ → A のタイル (ax, ay)
        }
    }
    noc_async_read_barrier();  // 読み終わるのを待つ
    noc_semaphore_inc(arrive_noc_address, 1);  // コア (0, 0) の「着いた」を +1(reference_reader.cpp の【初期設定 3】と同じ。2026-12-14)
    noc_async_atomic_barrier();  // 「着いた」が届くのを待つ

    TIMER_ADD(time_load, time_load_start);  // 初期値を DRAM から読み、「着いた」を +1 する(B は区切り直し、B・C は初期値の端を送るのも含む)
// ---------------------------------------------------------------- 【フェーズ】p = 0 〜 P − 1(proposal1_and_3_diamond_a:かけら UU → DU → UD → DD の順に、種類ごとに段 1 〜 h_p)
// ---- 【フェーズ 1】(最初だけ)自分の「進め」≥ 1 を待つ(reference と同じ最初の同期。まとめ役が、全コアが初期値を置き終えたあとに書く)
//      proposal1_and_3_diamond_a:そのあとは「進め」を待たない。writer が、かけらの種類の終わりに全コアの同期と、ほかのコアのかけらの写しを済ませてから合図する(【フェーズ 3a】で待つ)
    TIMER_START(time_sync_start);
    noc_semaphore_wait_min(proceed_semaphore, 1);
    TIMER_ADD(time_sync, time_sync_start);  // 「進め」の待ち(全コアの同期)
    uint32_t completed_levels = 0;  // 前のフェーズまでに終えた段の数(このフェーズの段 s は、全体の段 t = completed_levels + s。t が奇数なら A を読み、偶数なら B を読む)
    for (uint32_t phase = 0; phase < phase_count; phase++) {
        const uint32_t phase_levels = (phase + 1 == phase_count) ? last_phase_levels : levels;  // このフェーズの段の数 h_p
        const int32_t signed_phase = static_cast<int32_t>(phase);  // かけらの式に渡すフェーズの番号(線の位置がフェーズの偶奇で変わる)
        for (int32_t kind = 0; kind < 4; kind++) {
            const bool x_d = (kind & 1) != 0;  // かけらの種類 0 UU、1 DU、2 UD、3 DD(1 文字目が横、2 文字目が縦)。横が D か
            const bool y_d = (kind & 2) != 0;  // 縦が D か
// ---- 【フェーズ 3】段 s = 1 〜 h_p
            for (uint32_t level = 1; level <= phase_levels; level++) {
// ---- 【フェーズ 3a】(いちばん最初の段を除き)writer の合図を待って pop する(writer が前の段の結果を全部書き終えた印。種類の最初の段では、全コアの同期とほかのコアのかけらの写しも済んでいる)
                if (phase != 0 || kind != 0 || level != 1) {
                    TIMER_START(time_signal_start);
                    cb_wait_front(signal_cb, 1);
                    TIMER_ADD(time_signal, time_signal_start);  // writer の段の合図の待ち
                    cb_pop_front(signal_cb, 1);
                }
// ---- 【フェーズ 3b】自分が計算するかけら(中心が自分の塊にあるもの)ごとに、段 s の範囲と重なるタイルについて、u と西隣・東隣のタイルを写し、北・南のタイルを作って compute に渡す
//      - かけら:縦の番号 jy(持ち主の行が自分の行 j のもの)ごとに、横の番号 jx(持ち主の列が自分の列 i のもの)。段 s の範囲は piece_range、重なるタイルは tile_range。タイルは行優先(北から、各行は西から)
//      - タイルの作り方(FPU を利用したタイル作成。proposal3_fix_buffered と同じ):5 つの CB(u・西隣・東隣・北・南。2 ページずつ)の空きを待ち、NoC で写して、読み終わるのを待って push する
//        u・西隣・東隣:タイル丸ごと(2048 バイト)写す。北・南:面 f の行 r はタイルの先頭から f × 512 + r × 32 バイト目なので、行のかたまりを写して作る(1 枚に 8 回)
//          北(各点に 1 つ北の値):面 f の行 1〜15 ← T の面 f の行 0〜14(480 バイト)、面 2・3 の行 0 ← T の面 0・1 の行 15、面 0・1 の行 0 ← 上のタイルの面 2・3 の行 15
//          南(各点に 1 つ南の値):面 f の行 0〜14 ← T の面 f の行 1〜15(480 バイト)、面 0・1 の行 15 ← T の面 2・3 の行 0、面 2・3 の行 15 ← 下のタイルの面 0・1 の行 0
//        隣のタイルの写し元(neighbor_kind):読む場所のタイルならそのタイル(自分の L1)、格子の外なら境界のタイル(西は全部 1.0、ほかは全部 0)、計算する場所の外なら全部 0 のタイル
                const uint32_t read_addr = ((completed_levels + level - 1) % 2 == 0) ? area_a_addr : area_b_addr;  // この段で読む場所(全体の段 t が奇数なら A)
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
                                const uint32_t area_x = static_cast<uint32_t>(grid_x - grid_origin_x);  // 計算する場所の中の座標(M は、自分のかけらがいつも入るように決めてある)
                                const uint32_t area_y = static_cast<uint32_t>(grid_y - grid_origin_y);
                                TIMER_START(time_space_start);
                                cb_reserve_back(center_cb, 1);  // 5 つの CB に 1 ページずつ空きができるのを待つ(compute が使い終えて pop すると空く)
                                cb_reserve_back(west_neighbor_cb, 1);
                                cb_reserve_back(east_neighbor_cb, 1);
                                cb_reserve_back(north_cb, 1);
                                cb_reserve_back(south_cb, 1);
                                TIMER_ADD(time_cb_space, time_space_start);  // CB の空きの待ち(compute が遅いと長くなる)
                                TIMER_START(time_build_start);
                                const uint32_t tile_addr = read_addr + (area_y * area_width + area_x) * 2048;  // 計算するタイル T の L1 アドレス
                                // 隣のタイル Q の種類(北 (ax, ay − 1)、南 (ax, ay + 1)、西 (ax − 1, ay)、東 (ax + 1, ay))
                                const int32_t signed_x = static_cast<int32_t>(area_x);
                                const int32_t signed_y = static_cast<int32_t>(area_y);
                                const uint32_t north_kind = neighbor_kind(signed_x, signed_y - 1, grid_origin_x, grid_origin_y, area_width, area_height, tiles_x, tiles_y);
                                const uint32_t south_kind = neighbor_kind(signed_x, signed_y + 1, grid_origin_x, grid_origin_y, area_width, area_height, tiles_x, tiles_y);
                                const uint32_t west_kind = neighbor_kind(signed_x - 1, signed_y, grid_origin_x, grid_origin_y, area_width, area_height, tiles_x, tiles_y);
                                const uint32_t east_kind = neighbor_kind(signed_x + 1, signed_y, grid_origin_x, grid_origin_y, area_width, area_height, tiles_x, tiles_y);

                                // ---- u:T をタイル丸ごと
                                noc_async_read(get_noc_addr(my_noc_x, my_noc_y, tile_addr), get_write_ptr(center_cb), 2048);

                                // ---- 西隣・東隣:タイル丸ごと(東西にずらすのは compute の行列積)
                                const uint32_t west_source = (west_kind == inside_area) ? tile_addr - 2048 : ((west_kind == outside_grid) ? west_boundary_addr : zero_boundary_addr);  // 1 列左のタイル / 格子の西の端は 1.0 / 計算する場所の外は 0
                                const uint32_t east_source = (east_kind == inside_area) ? tile_addr + 2048 : zero_boundary_addr;  // 1 列右のタイル / 格子の東の端も、計算する場所の外も 0
                                noc_async_read(get_noc_addr(my_noc_x, my_noc_y, west_source), get_write_ptr(west_neighbor_cb), 2048);
                                noc_async_read(get_noc_addr(my_noc_x, my_noc_y, east_source), get_write_ptr(east_neighbor_cb), 2048);

                                // ---- 北のタイル(北(r, c) = u(r − 1, c)):行が南へ 1 つずれる
                                const uint32_t above_addr = (north_kind == inside_area) ? tile_addr - area_width * 2048 : zero_boundary_addr;  // 1 行上のタイル / 格子の北の端も、計算する場所の外も 0
                                const uint32_t north_addr = get_write_ptr(north_cb);  // 北のタイルを作る場所(CB の書き込み位置)
                                for (uint32_t face = 0; face < 4; face++) {
                                    noc_async_read(get_noc_addr(my_noc_x, my_noc_y, tile_addr + face * 512), north_addr + face * 512 + 32, 480);  // 面 face の行 1〜15 ← T の面 face の行 0〜14
                                }
                                noc_async_read(get_noc_addr(my_noc_x, my_noc_y, tile_addr + 0 * 512 + 480), north_addr + 2 * 512, 32);  // 面 2 の行 0 ← T の面 0 の行 15
                                noc_async_read(get_noc_addr(my_noc_x, my_noc_y, tile_addr + 1 * 512 + 480), north_addr + 3 * 512, 32);  // 面 3 の行 0 ← T の面 1 の行 15
                                noc_async_read(get_noc_addr(my_noc_x, my_noc_y, above_addr + 2 * 512 + 480), north_addr + 0 * 512, 32);  // 面 0 の行 0 ← 上のタイルの面 2 の行 15
                                noc_async_read(get_noc_addr(my_noc_x, my_noc_y, above_addr + 3 * 512 + 480), north_addr + 1 * 512, 32);  // 面 1 の行 0 ← 上のタイルの面 3 の行 15

                                // ---- 南のタイル(南(r, c) = u(r + 1, c)):行が北へ 1 つずれる
                                const uint32_t below_addr = (south_kind == inside_area) ? tile_addr + area_width * 2048 : zero_boundary_addr;  // 1 行下のタイル / 格子の南の端も、計算する場所の外も 0
                                const uint32_t south_addr = get_write_ptr(south_cb);  // 南のタイルを作る場所
                                for (uint32_t face = 0; face < 4; face++) {
                                    noc_async_read(get_noc_addr(my_noc_x, my_noc_y, tile_addr + face * 512 + 32), south_addr + face * 512, 480);  // 面 face の行 0〜14 ← T の面 face の行 1〜15
                                }
                                noc_async_read(get_noc_addr(my_noc_x, my_noc_y, tile_addr + 2 * 512), south_addr + 0 * 512 + 480, 32);  // 面 0 の行 15 ← T の面 2 の行 0
                                noc_async_read(get_noc_addr(my_noc_x, my_noc_y, tile_addr + 3 * 512), south_addr + 1 * 512 + 480, 32);  // 面 1 の行 15 ← T の面 3 の行 0
                                noc_async_read(get_noc_addr(my_noc_x, my_noc_y, below_addr + 0 * 512), south_addr + 2 * 512 + 480, 32);  // 面 2 の行 15 ← 下のタイルの面 0 の行 0
                                noc_async_read(get_noc_addr(my_noc_x, my_noc_y, below_addr + 1 * 512), south_addr + 3 * 512 + 480, 32);  // 面 3 の行 15 ← 下のタイルの面 1 の行 0

                                // ---- 読み終わるのを待って、compute に渡す
                                TIMER_ADD(time_build, time_build_start);  // NoC の読み込みを出す(タイル 3 枚と、北・南の行 16 回。出すだけで、終わるのは待たない)
                                TIMER_START(time_read_start);
                                noc_async_read_barrier();  // 上で始めた NoC の読み込みが、全部終わるのを待つ
                                TIMER_ADD(time_read_wait, time_read_start);  // NoC の読み込みの完了待ち
                                TIMER_START(time_finish_start);
                                cb_push_back(center_cb, 1);  // 5 つを compute に渡す
                                cb_push_back(west_neighbor_cb, 1);
                                cb_push_back(east_neighbor_cb, 1);
                                cb_push_back(north_cb, 1);
                                cb_push_back(south_cb, 1);
                                TIMER_ADD(time_finish, time_finish_start);  // push する
                            }
                        }
                    }
                }
            }
        }
        completed_levels += phase_levels;  // このフェーズの段を終えた
    }

// ---------------------------------------------------------------- 【終わり】
//      - することはない(0.25 のタイルは compute が最後に pop する)
#if defined(MEASURE_TIME)
    // ---- 測った値を書く(ホストが【手順 8】のあとに読む)
    const uint32_t timing_address = get_common_arg_val<uint32_t>(1);  // 書く場所(共通の実行時引数 1)
    store_time(timing_address, 0, timer_now64() - time_kernel_start);  // 全体
    store_time(timing_address, 1, time_init);
    store_time(timing_address, 2, time_load);
    store_time(timing_address, 3, time_sync);
    store_time(timing_address, 4, time_halo);
    store_time(timing_address, 5, time_signal);
    store_time(timing_address, 6, time_boundary);
    store_time(timing_address, 7, time_cb_space);
    store_time(timing_address, 8, time_build);
    store_time(timing_address, 9, time_read_wait);
    store_time(timing_address, 10, time_finish);
    store_time(timing_address, 11, time_ring);
#endif
}
