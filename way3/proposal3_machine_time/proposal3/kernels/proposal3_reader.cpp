// proposal3 の reader カーネル。全コアが同じファイルを使う(../../../proposal3_sim/proposal3.md)(proposal3:proposal3_fix の reader → compute の CB を 2 ページにした版。処理は proposal3_fix と同じ)
//
// 役割:データを集める係。計算はしない。
//   初期値を DRAM から u に読む。毎反復、全コアの同期(「進め」)を待ってから、塊のタイルごとに、
//   計算するタイル u と、西・東の隣のタイルを、NoC でタイル丸ごと(2048 バイト)写して compute に渡す(東西にずらすのは compute の行列積)。
//   北・南のずらしたタイルは、NoC で行(32 バイト)のかたまりを写して作り、compute に渡す(proposal3 で変えたところ)。
//   写し元は、自分の u か、隣のコアの u か、格子の端なら境界のタイル(西 1.0、ほか 0)。
//   ../../../proposal3_sim/proposal3/kernels/proposal3_reader.cpp を写して作った。proposal3 と違うのは次のところだけ:
//     【初期設定 2】行列は東西の 4 枚、【反復 2】北隣・南隣のタイルを写す代わりに、北・南のずらしたタイルを作る
// 流れ(kernel_main の中に同じ【 】の印を付ける):
//   【初期設定 1】引数を受け取る
//   【初期設定 2】0.25 のタイルと行列 P・Pᵀ・Q・Qᵀ を compute に渡し、境界のタイルを読んでおく
//   【初期設定 3】初期値を DRAM から u(反復 0 の入力)に読み、コア (0, 0) の「着いた」を +1 する
//   【反復】反復 k = 0 〜 反復回数 − 1:
//     1. この反復の u を決め、自分の「進め」≥ k + 1 を待つ
//     2. タイルごとに、u と西・東の隣のタイルを写し、北・南のずらしたタイルを作って compute に渡す
//
// ==== コンパイル時引数(ホストの【3b-4】。reference と同じ並び) ====
//   0 TX、1 TY、2 TXall、3 TYall、4 CX、5 CY、6 Nx、7 Ny、8〜 入力のバッファの置き方、続けて 0.25、定数のタイル(proposal3 だけ)のバッファの置き方
// ==== 実行時引数(ホストの【3b-5】。reference の 22 個と、22 定数のタイルのアドレス) ====
//   0 入力のアドレス、1 0.25 のアドレス、2 このコアの列 i、3 行 j、4 塊の実際の横のタイルの数、5 縦、6「進め」の ID、7「着いた」の ID、8・9 コア (0, 0) の NoC 座標、
//   10〜21 北・南・西・東の隣があるか・NoC 座標 x・y(3 個ずつ)、22 定数のタイルのアドレス
// ==== 共通の実行時引数 ====
//   0 反復回数(【手順 3c】の空の起動では 0)、1 時間の内訳を書く L1 の場所(measure_device_time のとき。proposal3_machine_time だけ)

// ---------------------------------------------------------------- インクルード
// dataflow_api.h:データを動かすカーネルの関数(get_arg_val、CB、NoC の読み書き、セマフォ、TensorAccessor など)をまとめて使えるようにする
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

// ---------------------------------------------------------------- 時間の内訳を測る(ホストの measure_device_time が true のときだけ)
// ホストが MEASURE_TIME を定義したときだけ、区間の始めと終わりで時刻(RISC-V から読める壁時計のサイクル数)を読み、差を足し込む。
// 定義しないときは、下のマクロは何もしない(測るコードがコンパイルされないので、速さは測らないときと同じ)。
// 足し込んだ値は最後に 1 回だけ、ホストが決めた L1 の場所(共通の実行時引数 1)に書く。並び(uint64 の番号)はホストの proposal3.cpp と同じ:
//   reader 0〜6、compute の UNPACK 7〜9・MATH 10〜15・PACK 16〜22、writer 23〜29
#if defined(MEASURE_TIME)
#define TIMER_NOW() (*reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L))  // 壁時計の下 32 ビット(1 回の読み取り)
#define TIMER_START(t) const uint32_t t = TIMER_NOW()                                        // 区間の始まりの時刻を t に取る
#define TIMER_ADD(sum, t) sum += static_cast<uint32_t>(TIMER_NOW() - (t))                  // 区間の長さを sum に足す(下 32 ビットの差。1 区間は約 3 秒まで)
// TIMER_SPLIT:続いている 2 つの区間の境目。いまの時刻を next に取り、始まり t からの長さを sum に足す(時刻を読むのは 1 回だけなので、分けて測っても遅くなりにくい。2026-12-23)
#define TIMER_SPLIT(sum, t, next) const uint32_t next = TIMER_NOW(); sum += static_cast<uint32_t>(next - (t))
// TIMER_MOVE:区間の中の一部(始まり t からいままで)を、外側の区間の合計 from から引いて、別の合計 to に足す
#define TIMER_MOVE(from, to, t) do { const uint32_t moved = static_cast<uint32_t>(TIMER_NOW() - (t)); (from) -= moved; (to) += moved; } while (false)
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
#define TIMER_SPLIT(sum, t, next)
#define TIMER_MOVE(from, to, t)
#endif

// ---------------------------------------------------------------- 関数(2 か所以上から呼ぶもの)
// なし(reference の set_row・set_column・copy_column は、ずらしたタイルを RISC-V で作るためのものなので、proposal3 では要らない)

// ================================================================ kernel_main
// kernel_main:塊のタイルごとに、u と西・東の隣のタイルを写し、北・南のずらしたタイルを作って compute に渡す(反復回数だけ)
// 方法:手順はファイルの先頭の「流れ」のとおり。タイルを回る順番は compute・writer と同じにする
void kernel_main() {
#if defined(MEASURE_TIME)
    const uint64_t time_kernel_start = timer_now64();  // 全体の始まり
    uint64_t time_sync = 0, time_cb_space = 0, time_copy = 0, time_rows = 0, time_between = 0, time_edge_wait = 0, time_noc_wait = 0, time_push = 0;  // 区間ごとのサイクル数の合計
#endif

// ---------------------------------------------------------------- 【初期設定 1】引数を受け取る
//      - コンパイル時引数(get_compile_time_arg_val)、入力・0.25・定数のタイルのバッファの置き方(TensorAccessorArgs<番号>()。2 つ目からは
//        前の next_compile_time_args_offset() から)、実行時引数(get_arg_val。並びはファイルの先頭の一覧)を読む
//      - u・u′ の L1 アドレス(get_write_ptr(CB の番号)。全コアで同じ)、セマフォの L1 アドレス(get_semaphore(ID))、
//        コア (0, 0) の「着いた」の NoC アドレス(get_noc_addr(x, y, アドレス))を求める
//      - 入力・0.25・定数のタイルのバッファの読み方を作る(TensorAccessor(置き方, アドレス, 2048))
    constexpr uint32_t quarter_cb = 4;   // 0.25 のタイルの CB の番号
    constexpr uint32_t north_cb = 0;     // 北のずらしたタイルの CB の番号(reader が作る。proposal3 で変えた)
    constexpr uint32_t south_cb = 1;     // 南のずらしたタイルの CB の番号
    constexpr uint32_t center_cb = 5;    // u(計算するタイル)の CB の番号(proposal3 だけ。5・8〜11。6・7 は proposal3 の北隣・南隣で、proposal3 では使わない)
    constexpr uint32_t west_neighbor_cb = 8;   // 西隣のタイルの CB の番号
    constexpr uint32_t east_neighbor_cb = 9;   // 東隣のタイルの CB の番号
    constexpr uint32_t matrix_cb = 10;   // 行列 P・Pᵀ・Q・Qᵀ の CB の番号(4 ページ)
    constexpr uint32_t boundary_cb = 11; // 境界のタイルの CB の番号(2 ページ。reader だけが、ただのメモリとして使う)
    constexpr uint32_t u_cb = 24;      // u の CB の番号
    constexpr uint32_t u_prime_cb = 25;  // u′ の CB の番号

    // ---- コンパイル時引数(ホストの【3b-4】reader_compile_args の順番。get_compile_time_arg_val(番号) で読む。コンパイルのときに決まるので constexpr)
    constexpr uint32_t tiles_per_core_x = get_compile_time_arg_val(0);  // 塊の幅の最大値(TX)
    constexpr uint32_t tiles_per_core_y = get_compile_time_arg_val(1);  // 塊の高さの最大値(TY)
    constexpr uint32_t tiles_x = get_compile_time_arg_val(2);  // 格子の横のタイルの数(TXall)
    constexpr uint32_t tiles_y = get_compile_time_arg_val(3);  // 格子の縦のタイルの数(TYall。ここでは使わないが、reference と並びをそろえてある)
    constexpr uint32_t cores_used_x = get_compile_time_arg_val(4);  // 使うコアの横の数(CX。同じく使わない)
    constexpr uint32_t cores_used_y = get_compile_time_arg_val(5);  // 使うコアの縦の数(CY。同じく使わない)
    constexpr uint32_t nx = get_compile_time_arg_val(6);  // 格子の横の点の数(Nx。reference のはみ出しの処理に使っていた。32 の倍数なので、proposal3 では使わない)
    constexpr uint32_t ny = get_compile_time_arg_val(7);  // 格子の縦の点の数(Ny。同じく使わない)
    (void)tiles_y;  // 使わないことを示す(使わない変数の警告を出さないため)
    (void)cores_used_x;
    (void)cores_used_y;
    (void)nx;
    (void)ny;

    // ---- 実行時引数(ホストの【3b-5】reader_args の順番。get_arg_val<uint32_t>(番号) で読む。動き出してから決まるので const)
    const uint32_t input_address = get_arg_val<uint32_t>(0);  // 入力のバッファのアドレス
    const uint32_t quarter_address = get_arg_val<uint32_t>(1);  // 0.25 のバッファのアドレス
    const uint32_t core_x = get_arg_val<uint32_t>(2);  // このコアの列 i
    const uint32_t core_y = get_arg_val<uint32_t>(3);  // このコアの行 j
    const uint32_t block_tiles_x = get_arg_val<uint32_t>(4);  // 塊の実際の横のタイルの数
    const uint32_t block_tiles_y = get_arg_val<uint32_t>(5);  // 塊の実際の縦のタイルの数
    const uint32_t semaphore_proceed_id = get_arg_val<uint32_t>(6);  // 「進め」のセマフォの ID
    const uint32_t semaphore_arrive_id = get_arg_val<uint32_t>(7);  // 「着いた」のセマフォの ID
    const uint32_t core_0_0_x = get_arg_val<uint32_t>(8);  // コア (0, 0) の NoC 座標 x
    const uint32_t core_0_0_y = get_arg_val<uint32_t>(9);  // コア (0, 0) の NoC 座標 y
    const uint32_t constant_address = get_arg_val<uint32_t>(22);  // 定数のタイルのバッファのアドレス(proposal3 だけ)

    constexpr auto input_args = TensorAccessorArgs<8>();  // 入力のバッファの置き方(コンパイル時引数の 8 番から。0〜7 は TX〜Ny)
    constexpr auto quarter_args = TensorAccessorArgs<input_args.next_compile_time_args_offset()>();  // 0.25 のバッファの置き方(入力の分のすぐ後ろから)
    constexpr auto constant_args = TensorAccessorArgs<quarter_args.next_compile_time_args_offset()>();  // 定数のタイルのバッファの置き方(0.25 の分のすぐ後ろから。proposal3 だけ)

    const uint32_t u_first_addr = get_write_ptr(u_cb);  // u の L1 アドレス(全コアで同じ)
    volatile tt_l1_ptr uint32_t* proceed_semaphore = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(semaphore_proceed_id));  // 「進め」のセマフォの L1 アドレス
    const uint64_t arrive_noc_address = get_noc_addr(core_0_0_x, core_0_0_y, get_semaphore(semaphore_arrive_id));  // コア (0, 0) の「着いた」の NoC アドレス

    const auto input_accessor = TensorAccessor(input_args, input_address, 2048);  // 入力のバッファの読み方(TensorAccessor(置き方, アドレス, 2048))
    const auto quarter_accessor = TensorAccessor(quarter_args, quarter_address, 2048);  // 0.25 のバッファの読み方
    const auto constant_accessor = TensorAccessor(constant_args, constant_address, 2048);  // 定数のタイルのバッファの読み方(proposal3 だけ)

// ---------------------------------------------------------------- 【初期設定 2】0.25 のタイルと行列を compute に渡し、境界のタイルを読んでおく(compute は 0.25 と行列を最後まで pop しない)
//      - 0.25:空きを待ち(cb_reserve_back)、ページ 0 を書き込み位置に読み(noc_async_read_page)、待って(noc_async_read_barrier)、push する(reference と同じ)
//      - 行列(proposal3 だけ):定数のタイルのページ 0〜3(P・Pᵀ・Q・Qᵀ)を行列の CB に読み、4 ページ push する(compute は番号 0〜3 で使い分ける)
//      - 境界のタイル(proposal3 だけ):ページ 4(全部 1.0)・5(全部 0)を境界のタイルの CB に読む。push しない(reader が【反復 2】で写し元にするだけ)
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

// ---------------------------------------------------------------- 【初期設定 3】初期値を u に読み、「着いた」を +1 する(reference と同じ)
//      - 塊のタイル(塊の中の行 ty、列 tx)ごとに:DRAM のページ (j × TY + ty) × TXall + (i × TX + tx) → u(1 つ目)のタイル ty × TX + tx
//      - 読み終わるのを待ち、コア (0, 0) の「着いた」を +1 して(noc_semaphore_inc)、届くのを待つ(noc_async_atomic_barrier)
//        → まとめ役(コア (0, 0) の writer)が、全コアの初期値がそろったのを知る
// 後:反復 0 で「進め」を待つ。これで、隣の u から読むときには、隣の初期値も置き終わっている
    for(uint32_t ty = 0; ty < block_tiles_y; ty++) {
        for(uint32_t tx = 0; tx < block_tiles_x; tx++) {
            const uint32_t page = (core_y * tiles_per_core_y + ty) * tiles_x + (core_x * tiles_per_core_x + tx);  // DRAM のページ番号
            noc_async_read_page(page, input_accessor, u_first_addr + (ty * tiles_per_core_x + tx) * 2048);  // DRAM のページ → u(1 つ目)のタイル
        }
    }
    noc_async_read_barrier();  // 読み終わるのを待つ
    noc_semaphore_inc(arrive_noc_address, 1);  // コア (0, 0) の「着いた」を +1
    noc_async_atomic_barrier();  // 「着いた」が届くのを待つ
#if defined(MEASURE_TIME)
    const uint64_t time_init = timer_now64() - time_kernel_start;  // 始まりから初期値を置き終えるまで(0.25・行列・境界のタイルの読み込みも入る)
#endif

// ---------------------------------------------------------------- 【反復】反復 k = 0 〜 反復回数 − 1
    // ---- 反復で使う引数と L1 アドレス(ここから使うので、ここで読む)
    const uint32_t iterations = get_common_arg_val<uint32_t>(0);  // 反復回数(共通の実行時引数 0。【手順 3c】の空の起動では 0)
    const uint32_t has_north = get_arg_val<uint32_t>(10);  // 北の隣のコアがあるか(1 = ある、0 = ない = 格子の北の端)
    const uint32_t north_x = get_arg_val<uint32_t>(11);    // 北の隣の NoC 座標 x
    const uint32_t north_y = get_arg_val<uint32_t>(12);    // 北の隣の NoC 座標 y
    const uint32_t has_south = get_arg_val<uint32_t>(13);  // 南の隣があるか
    const uint32_t south_x = get_arg_val<uint32_t>(14);
    const uint32_t south_y = get_arg_val<uint32_t>(15);
    const uint32_t has_west = get_arg_val<uint32_t>(16);   // 西の隣があるか
    const uint32_t west_x = get_arg_val<uint32_t>(17);
    const uint32_t west_y = get_arg_val<uint32_t>(18);
    const uint32_t has_east = get_arg_val<uint32_t>(19);   // 東の隣があるか
    const uint32_t east_x = get_arg_val<uint32_t>(20);
    const uint32_t east_y = get_arg_val<uint32_t>(21);
    const uint32_t u_second_addr = get_write_ptr(u_prime_cb);  // u′(2 つ目)の L1 アドレス(全コアで同じ)
    const uint32_t my_noc_x = my_x[noc_index];  // このコアの NoC 座標 x(自分の u のタイルも、隣のコアと同じく NoC で読むので使う)
    const uint32_t my_noc_y = my_y[noc_index];  // このコアの NoC 座標 y
    const uint32_t west_boundary_addr = boundary_addr;          // 西の境界のタイル(全部 1.0)
    const uint32_t zero_boundary_addr = boundary_addr + 2048;   // 東・北・南の境界のタイル(全部 0)

    for (uint32_t iteration = 0; iteration < iterations; iteration++) {
// ---- 【反復 1】この反復の u を決め(k が偶数なら 1 つ目、奇数なら 2 つ目。writer はその逆に書く)、自分の「進め」≥ k + 1 を待つ
//      (noc_semaphore_wait_min。自分の L1 を読むだけ)。この時点で、全コアが反復 k − 1 の結果を書き終えている(reference と同じ)
        const uint32_t u_addr = (iteration % 2 == 0) ? u_first_addr : u_second_addr;  // この反復で読む u(writer はもう一方に書く)
        TIMER_START(time_sync_start);
        noc_semaphore_wait_min(proceed_semaphore, iteration + 1);  // 「進め」≥ k + 1 を待つ(待つたびに L1 のキャッシュを捨てて読み直す)
        TIMER_ADD(time_sync, time_sync_start);  // 同期の待ち

// ---- 【反復 2】塊のタイル(ty、tx。順番は compute・writer と同じ)ごとに、u と西・東の隣のタイルを写し、北・南のずらしたタイルを作って compute に渡す
//      - 計算するタイルを T = u のタイル ty × TX + tx とし、5 つの CB(u・西隣・東隣・北・南)の空きを待つ(cb_reserve_back × 5)
//      - u・西隣・東隣:写し元のタイルを NoC でタイル丸ごと(2048 バイト)CB の書き込み位置に読む(proposal3 と同じ。ずらすのは compute の行列積)
//        西隣:tx > 0 なら自分の u のタイル ty × TX + (tx − 1)、西の隣があれば西の隣のコアの u のタイル ty × TX + (TX − 1)(幅 TX いっぱい)、なければ境界のタイル(1.0)
//        東隣:tx + 1 < 塊の幅なら自分の u のタイル ty × TX + (tx + 1)、東の隣があれば東の隣のコアの u のタイル ty × TX + 0、なければ境界のタイル(0)
//      - 北・南のずらしたタイル(proposal3 で変えたところ。proposal3 では compute が行列積で作っていた):
//        タイルの形では、面(16 × 16)の 1 行 = 16 点 = 32 バイトがメモリ上で続いている。行を 1 つずらすだけなので、点を 1 つずつ動かさずに、行のかたまりを NoC で写す
//        (面 f の行 r は、タイルの先頭から f × 512 + r × 32 バイト目。面 0・1 がタイルの行 0〜15、面 2・3 が行 16〜31)
//        北(各点に 1 つ北の値。行が南へ 1 つずれる):面 f の行 1〜15 ← T の面 f の行 0〜14(480 バイト続けて 1 回)、
//          面 2・3 の行 0(タイルの行 16)← T の面 0・1 の行 15、面 0・1 の行 0(タイルの行 0)← 上のタイルの面 2・3 の行 15(タイルの行 31)
//        南(各点に 1 つ南の値。行が北へ 1 つずれる):面 f の行 0〜14 ← T の面 f の行 1〜15(480 バイト続けて 1 回)、
//          面 0・1 の行 15(タイルの行 15)← T の面 2・3 の行 0、面 2・3 の行 15(タイルの行 31)← 下のタイルの面 0・1 の行 0(タイルの行 0)
//        上のタイル:ty > 0 なら自分の u のタイル (ty − 1) × TX + tx、ty = 0 で北の隣があれば北の隣のコアの u のタイル (TY − 1) × TX + tx(北の隣は端のコアではないので高さ TY いっぱい)、
//          なければ境界のタイル(0。どの行も 0 なので、同じ場所の行を写せばよい)
//        下のタイル:ty + 1 < 塊の高さなら自分の u のタイル (ty + 1) × TX + tx、南の隣があれば南の隣のコアの u のタイル 0 × TX + tx、なければ境界のタイル(0)
//        1 枚につき NoC の読み込み 8 回(480 バイト × 4、32 バイト × 4)。どれも 32 バイトの倍数の位置なので、NoC の位置合わせ(16 バイト)の決まりを満たす
//      - 読み終わるのを待ってから(noc_async_read_barrier)、5 つを push する(cb_push_back × 5)
        for (uint32_t ty = 0; ty < block_tiles_y; ty++) {
#if defined(MEASURE_TIME)
            const bool reads_north = ty == 0 && has_north != 0;                  // この行のタイルは、北の隣のコアからも読むか
            const bool reads_south = ty + 1 == block_tiles_y && has_south != 0;  // 南
#endif
            for (uint32_t tx = 0; tx < block_tiles_x; tx++) {
                TIMER_START(time_space_start);
                cb_reserve_back(center_cb, 1);  // 5 つの CB に 1 ページずつ空きができるのを待つ(compute が使い終えて pop すると空く)
                cb_reserve_back(west_neighbor_cb, 1);
                cb_reserve_back(east_neighbor_cb, 1);
                cb_reserve_back(north_cb, 1);
                cb_reserve_back(south_cb, 1);
                TIMER_ADD(time_cb_space, time_space_start);  // CB の空きの待ち(compute が遅いと長くなる)
                TIMER_START(time_copy_start);
                const uint32_t tile_addr = u_addr + (ty * tiles_per_core_x + tx) * 2048;  // 計算するタイル T の L1 アドレス

                // ---- u:自分の u のタイル T
                noc_async_read(get_noc_addr(my_noc_x, my_noc_y, tile_addr), get_write_ptr(center_cb), 2048);

                // ---- 西隣
                if (tx > 0) {
                    noc_async_read(get_noc_addr(my_noc_x, my_noc_y, tile_addr - 2048), get_write_ptr(west_neighbor_cb), 2048);  // 自分の u の 1 列左
                } else if (has_west != 0) {
                    TIMER_START(time_west_start);
                    noc_async_read(get_noc_addr(west_x, west_y, u_addr + (ty * tiles_per_core_x + (tiles_per_core_x - 1)) * 2048), get_write_ptr(west_neighbor_cb), 2048);  // 西の隣のコアのいちばん東の列
                    TIMER_MOVE(time_copy, time_between, time_west_start);  // 隣のコアから読む分は、写しから引いて、通信に足す
                } else {
                    noc_async_read(get_noc_addr(my_noc_x, my_noc_y, west_boundary_addr), get_write_ptr(west_neighbor_cb), 2048);  // 格子の西の端:境界のタイル(1.0)
                }

                // ---- 東隣
                if (tx + 1 < block_tiles_x) {
                    noc_async_read(get_noc_addr(my_noc_x, my_noc_y, tile_addr + 2048), get_write_ptr(east_neighbor_cb), 2048);  // 自分の u の 1 列右
                } else if (has_east != 0) {
                    TIMER_START(time_east_start);
                    noc_async_read(get_noc_addr(east_x, east_y, u_addr + (ty * tiles_per_core_x + 0) * 2048), get_write_ptr(east_neighbor_cb), 2048);  // 東の隣のコアのいちばん西の列
                    TIMER_MOVE(time_copy, time_between, time_east_start);  // 隣のコアから読む分は、写しから引いて、通信に足す
                } else {
                    noc_async_read(get_noc_addr(my_noc_x, my_noc_y, zero_boundary_addr), get_write_ptr(east_neighbor_cb), 2048);  // 格子の東の端:境界のタイル(0)
                }

                // ---- 上のタイル(北の端の行の写し元)と、下のタイル(南の端の行の写し元)の、コアの NoC 座標と L1 アドレス
                uint32_t above_x = my_noc_x;  // 上のタイルのあるコアの NoC 座標 x(まず自分)
                uint32_t above_y = my_noc_y;
                uint32_t above_addr = zero_boundary_addr;  // 上のタイルの L1 アドレス(まず格子の北の端 = 境界のタイル(0))
                if (ty > 0) {
                    above_addr = tile_addr - tiles_per_core_x * 2048;  // 自分の u の 1 行上
                } else if (has_north != 0) {
                    above_x = north_x;  // 北の隣のコアのいちばん南の行
                    above_y = north_y;
                    above_addr = u_addr + ((tiles_per_core_y - 1) * tiles_per_core_x + tx) * 2048;
                }
                uint32_t below_x = my_noc_x;  // 下のタイルのあるコアの NoC 座標 x(まず自分)
                uint32_t below_y = my_noc_y;
                uint32_t below_addr = zero_boundary_addr;  // 下のタイルの L1 アドレス(まず格子の南の端 = 境界のタイル(0))
                if (ty + 1 < block_tiles_y) {
                    below_addr = tile_addr + tiles_per_core_x * 2048;  // 自分の u の 1 行下
                } else if (has_south != 0) {
                    below_x = south_x;  // 南の隣のコアのいちばん北の行
                    below_y = south_y;
                    below_addr = u_addr + (0 * tiles_per_core_x + tx) * 2048;
                }

                TIMER_SPLIT(time_copy, time_copy_start, time_rows_start);  // ここまで:タイルを写す(自分・西隣・東隣の 3 枚)。ここから:北・南のタイルを作る(2026-12-23 に分けた)
                // ---- 北のタイル:行が南へ 1 つずれる
                const uint32_t north_addr = get_write_ptr(north_cb);  // 北のタイルの書き込み位置
                for (uint32_t face = 0; face < 4; face++) {
                    noc_async_read(get_noc_addr(my_noc_x, my_noc_y, tile_addr + face * 512), north_addr + face * 512 + 32, 480);  // 面 face の行 1〜15 ← T の面 face の行 0〜14
                }
                noc_async_read(get_noc_addr(my_noc_x, my_noc_y, tile_addr + 0 * 512 + 480), north_addr + 2 * 512, 32);  // 面 2 の行 0(タイルの行 16、列 0〜15)← T の面 0 の行 15
                noc_async_read(get_noc_addr(my_noc_x, my_noc_y, tile_addr + 1 * 512 + 480), north_addr + 3 * 512, 32);  // 面 3 の行 0(タイルの行 16、列 16〜31)← T の面 1 の行 15
#if defined(MEASURE_TIME)
                const uint32_t time_above_start = reads_north ? TIMER_NOW() : 0;
#endif
                noc_async_read(get_noc_addr(above_x, above_y, above_addr + 2 * 512 + 480), north_addr + 0 * 512, 32);  // 面 0 の行 0(タイルの行 0、列 0〜15)← 上のタイルの面 2 の行 15
                noc_async_read(get_noc_addr(above_x, above_y, above_addr + 3 * 512 + 480), north_addr + 1 * 512, 32);  // 面 1 の行 0(タイルの行 0、列 16〜31)← 上のタイルの面 3 の行 15
#if defined(MEASURE_TIME)
                if (reads_north) {
                    TIMER_MOVE(time_rows, time_between, time_above_start);  // 隣のコアから読む行
                }
#endif

                // ---- 南のタイル:行が北へ 1 つずれる
                const uint32_t south_addr = get_write_ptr(south_cb);  // 南のタイルの書き込み位置
                for (uint32_t face = 0; face < 4; face++) {
                    noc_async_read(get_noc_addr(my_noc_x, my_noc_y, tile_addr + face * 512 + 32), south_addr + face * 512, 480);  // 面 face の行 0〜14 ← T の面 face の行 1〜15
                }
                noc_async_read(get_noc_addr(my_noc_x, my_noc_y, tile_addr + 2 * 512), south_addr + 0 * 512 + 480, 32);  // 面 0 の行 15(タイルの行 15、列 0〜15)← T の面 2 の行 0
                noc_async_read(get_noc_addr(my_noc_x, my_noc_y, tile_addr + 3 * 512), south_addr + 1 * 512 + 480, 32);  // 面 1 の行 15(タイルの行 15、列 16〜31)← T の面 3 の行 0
#if defined(MEASURE_TIME)
                const uint32_t time_below_start = reads_south ? TIMER_NOW() : 0;
#endif
                noc_async_read(get_noc_addr(below_x, below_y, below_addr + 0 * 512), south_addr + 2 * 512 + 480, 32);  // 面 2 の行 15(タイルの行 31、列 0〜15)← 下のタイルの面 0 の行 0
                noc_async_read(get_noc_addr(below_x, below_y, below_addr + 1 * 512), south_addr + 3 * 512 + 480, 32);  // 面 3 の行 15(タイルの行 31、列 16〜31)← 下のタイルの面 1 の行 0
#if defined(MEASURE_TIME)
                if (reads_south) {
                    TIMER_MOVE(time_rows, time_between, time_below_start);  // 隣のコアから読む行
                }
#endif

                TIMER_ADD(time_rows, time_rows_start);  // 北・南のタイルを作る(行をずらして写す 16 回)。読み込みを出すだけで、終わるのは待たない
                TIMER_START(time_noc_start);
                noc_async_read_barrier();  // 読み込み(u・西隣・東隣の 3 回と、北・南の 8 回ずつ)が、全部終わるのを待つ
#if defined(MEASURE_TIME)
                const uint32_t time_waited = TIMER_NOW() - time_noc_start;
                // 隣のコアからも読んだタイルの待ちは、別に足す(隣のコアは遠い分だけ、待ちが長くなる)
                if (reads_north || reads_south || (tx == 0 && has_west != 0) || (tx + 1 == block_tiles_x && has_east != 0)) {
                    time_edge_wait += time_waited;
                } else {
                    time_noc_wait += time_waited;  // 自分の L1 の中だけを読んだタイル
                }
#endif
                TIMER_START(time_push_start);
                cb_push_back(center_cb, 1);  // 5 つを compute に渡す
                cb_push_back(west_neighbor_cb, 1);
                cb_push_back(east_neighbor_cb, 1);
                cb_push_back(north_cb, 1);
                cb_push_back(south_cb, 1);
                TIMER_ADD(time_push, time_push_start);  // push する
            }
        }
    }
#if defined(MEASURE_TIME)
    // ---- 測った値を書く(ホストが【手順 8】のあとに読む)
    const uint32_t timing_address = get_common_arg_val<uint32_t>(1);  // 書く場所(共通の実行時引数 1)
    store_time(timing_address, 0, timer_now64() - time_kernel_start);  // 全体
    store_time(timing_address, 1, time_init);
    store_time(timing_address, 2, time_sync);
    store_time(timing_address, 3, time_cb_space);
    store_time(timing_address, 4, time_copy);   // タイルを写す(自分・西隣・東隣の 3 枚)(自分の L1 の中だけ)
    store_time(timing_address, 5, time_noc_wait);
    store_time(timing_address, 6, time_push);
    store_time(timing_address, 30, time_rows);       // 北・南のタイルを作る(自分の L1 の中だけ)
    store_time(timing_address, 31, time_between);    // 隣のコアから読む(コア間の通信)
    store_time(timing_address, 32, time_edge_wait);  // 隣のコアからも読んだタイルの、読み終わりの待ち
#endif
//
// この反復のあと:writer が u′ を書き終えて「着いた」を +1 し、まとめ役が「進め」を k + 2 にする → 次の反復の【反復 1】の待ちが通る
}
