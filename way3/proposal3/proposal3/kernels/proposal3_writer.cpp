// proposal3 の writer カーネル。全コアが同じファイルを使う。コア (0, 0) の writer は「まとめ役」も兼ねる(../../../proposal3_sim/proposal3.md)(proposal3:proposal3_fix の reader → compute の CB を 2 ページにした版。処理は proposal3_fix と同じ)
//
// ../../../reference_sim/reference/kernels/reference_writer.cpp を写したもの。処理は reference とまったく同じ(proposal3 で変わるのは reader と compute だけ)。
//
// 役割:結果を書く係と、全コアの同期のまとめ役(コア (0, 0) だけ)。
//   compute の結果のタイルを u′ の同じ番号の場所に書く。反復の終わりに、コア (0, 0) の「着いた」を +1 する。
//   最後の反復のあと、塊を DRAM に書く。
//   まとめ役は、「着いた」が全コアの分そろうのを待ち、全コアの「進め」を書く(reader がそれを待って次の反復に進む)。
// 流れ(kernel_main の中に同じ【 】の印を付ける):
//   【初期設定 1】引数を受け取る
//   【初期設定 2】(まとめ役だけ)全コアが初期値を置くのを待ち、「進め」を 1 にする
//   【反復】反復 k = 0 〜 反復回数 − 1:
//     1. タイルごとに、結果を u′ に書く
//     2. 書き終えたら、コア (0, 0) の「着いた」を +1 する
//     3.(まとめ役だけ。最後の反復を除く)全コアがそろうのを待ち、「進め」を k + 2 にする
//   【終わり】最後の結果の塊を DRAM に書く
//
// ==== コンパイル時引数(案) ====
//   TX、TY、TXall、TYall、CX、CY、出力のバッファの置き方(TensorAccessorArgs)
// ==== 実行時引数(案) ====
//   出力のアドレス、このコアの列・行、塊の実際の横・縦のタイルの数、反復回数、
//   「着いた」と「進め」のセマフォの ID、コア (0, 0) の NoC 座標、
//   まとめ役だけ:全コアの NoC 座標(CX × CY 個)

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


// ---------------------------------------------------------------- CB の番号と定数(ホストの proposal3.cpp と同じ値)
// 結果(compute から)、u と u′

// ---------------------------------------------------------------- 関数(2 か所以上から呼ぶもの)

// distribute_proceed:「着いた」≥ arrive_target になるのを待ち、全コアの「進め」を proceed_value にする(まとめ役だけが呼ぶ)
// 方法:「着いた」を自分の L1 で待ち(noc_semaphore_wait_min。待つたびに L1 のキャッシュを捨てて読み直す)、配る値を自分の「進め」に置いて
//   (noc_semaphore_set)、その 4 バイトを全コアの「進め」に 1 コアずつ書く(noc_semaphore_set_remote。自分も含むが、同じ値を同じ場所に書くだけ)。
//   全コアの NoC 座標は、実行時引数の 9 から x・y の順に、コア (i, j) が j × CX + i 番目になるように並んでいる(ホストの【3b-5】)
// 位置づけ:【初期設定 2】(全 reader の初期値を待ち、「進め」= 1)と、【反復 3】(反復 k の全 writer を待ち、「進め」= k + 2)で使う
void distribute_proceed(uint32_t arrive_address, uint32_t arrive_target, uint32_t proceed_address, uint32_t proceed_value, uint32_t core_count) {
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrive_address), arrive_target);  // 全コアの +1 がそろうまで待つ
    noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(proceed_address), proceed_value);  // 自分の「進め」に配る値を置く
    for (uint32_t core = 0; core < core_count; core++) {
        const uint32_t x = get_arg_val<uint32_t>(9 + core * 2);      // 配る先のコアの NoC 座標 x
        const uint32_t y = get_arg_val<uint32_t>(9 + core * 2 + 1);  // 配る先のコアの NoC 座標 y
        noc_semaphore_set_remote(proceed_address, get_noc_addr(x, y, proceed_address));  // 自分の「進め」の 4 バイトを、相手の「進め」に書く
    }
    noc_async_write_barrier();  // 全コアに届くのを待つ
}

// ================================================================ kernel_main
// kernel_main:結果を u′ に書き、反復の終わりを知らせる。まとめ役は全コアをそろえる。最後に塊を DRAM に書く
// 方法:手順はファイルの先頭の「流れ」のとおり。タイルを回る順番は reader・compute と同じにする
void kernel_main() {
#if defined(MEASURE_TIME)
    const uint64_t time_kernel_start = timer_now64();  // 全体の始まり
    uint64_t time_first_sync = 0, time_result_wait = 0, time_copy = 0, time_arrive = 0, time_coordinate = 0, time_final = 0;  // 区間ごとのサイクル数の合計
#endif

// ---------------------------------------------------------------- 【初期設定 1】引数を受け取る
//      - コンパイル時引数と出力のバッファの置き方、実行時引数を読む(まとめ役だけ、後ろに全コアの NoC 座標がある)
//      - u・u′ の L1 アドレス(get_write_ptr)、セマフォの L1 アドレス(get_semaphore)、コア (0, 0) の「着いた」の NoC アドレスを求める
//      - 出力のバッファの書き方(TensorAccessor)を作り、まとめ役か(このコアが (0, 0) か)とコアの数 CX × CY を求める
    constexpr uint32_t result_cb = 16;   // 結果のタイルの CB の番号(compute から。ホストの c_16)
    constexpr uint32_t u_cb = 24;        // u(1 つ目)の CB の番号(ホストの c_24)
    constexpr uint32_t u_prime_cb = 25;  // u′(2 つ目)の CB の番号(ホストの c_25)

    // ---- コンパイル時引数(ホストの【3b-4】writer_compile_args の順番。get_compile_time_arg_val(番号) で読む)
    constexpr uint32_t tiles_per_core_x = get_compile_time_arg_val(0);  // 塊の幅の最大値(TX)
    constexpr uint32_t tiles_per_core_y = get_compile_time_arg_val(1);  // 塊の高さの最大値(TY)
    constexpr uint32_t tiles_x = get_compile_time_arg_val(2);  // 格子の横のタイルの数(TXall)
    constexpr uint32_t tiles_y = get_compile_time_arg_val(3);  // 格子の縦のタイルの数(TYall)
    constexpr uint32_t cores_used_x = get_compile_time_arg_val(4);  // 使うコアの横の数(CX)
    constexpr uint32_t cores_used_y = get_compile_time_arg_val(5);  // 使うコアの縦の数(CY)
    constexpr auto output_args = TensorAccessorArgs<6>();  // 出力のバッファの置き方(コンパイル時引数の 6 番から。0〜5 は TX〜CY)

    // ---- 実行時引数(ホストの【3b-5】writer_args の順番。get_arg_val<uint32_t>(番号) で読む。reader と違い、「着いた」が 5、「進め」が 6)
    const uint32_t output_address = get_arg_val<uint32_t>(0);  // 出力のバッファのアドレス
    const uint32_t core_x = get_arg_val<uint32_t>(1);  // このコアの列 i
    const uint32_t core_y = get_arg_val<uint32_t>(2);  // このコアの行 j
    const uint32_t block_tiles_x = get_arg_val<uint32_t>(3);  // 塊の実際の横のタイルの数
    const uint32_t block_tiles_y = get_arg_val<uint32_t>(4);  // 塊の実際の縦のタイルの数
    const uint32_t semaphore_arrive_id = get_arg_val<uint32_t>(5);   // 「着いた」のセマフォの ID
    const uint32_t semaphore_proceed_id = get_arg_val<uint32_t>(6);  // 「進め」のセマフォの ID
    const uint32_t core_0_0_x = get_arg_val<uint32_t>(7);  // コア (0, 0) の NoC 座標 x
    const uint32_t core_0_0_y = get_arg_val<uint32_t>(8);  // コア (0, 0) の NoC 座標 y
    // (まとめ役だけ、9 から全コアの NoC 座標が続く。distribute_proceed の中で読む)
    const uint32_t iterations = get_common_arg_val<uint32_t>(0);  // 反復回数(共通の実行時引数 0。【手順 3c】の空の起動では 0)

    // ---- アドレスと、まとめ役か
    const uint32_t u_first_addr = get_write_ptr(u_cb);         // u(1 つ目)の L1 アドレス(全コアで同じ)
    const uint32_t u_second_addr = get_write_ptr(u_prime_cb);  // u′(2 つ目)の L1 アドレス
    const uint32_t arrive_address = get_semaphore(semaphore_arrive_id);    // 「着いた」の L1 アドレス(全コアで同じ。使うのはコア (0, 0) のものだけ)
    const uint32_t proceed_address = get_semaphore(semaphore_proceed_id);  // 「進め」の L1 アドレス(全コアで同じ)
    const uint64_t arrive_noc_address = get_noc_addr(core_0_0_x, core_0_0_y, arrive_address);  // コア (0, 0) の「着いた」の NoC アドレス(64 ビット)
    const uint64_t my_noc_base = get_noc_addr(my_x[noc_index], my_y[noc_index], 0);  // 自分の L1 の NoC アドレスの土台(L1 のアドレスを足して使う)
    const auto output_accessor = TensorAccessor(output_args, output_address, 2048);  // 出力のバッファの書き方(1 ページ 2048 バイト)
    const bool is_coordinator = (core_x == 0 && core_y == 0);  // このコアがまとめ役(コア (0, 0))か
    const uint32_t core_count = cores_used_x * cores_used_y;   // 使うコアの数(CX × CY)

// ---------------------------------------------------------------- 【初期設定 2】(まとめ役だけ)全コアが初期値を置くのを待ち、「進め」を 1 にする
//      - 自分の L1 の「着いた」≥ コアの数(全 reader の初期値の +1)を待つ(noc_semaphore_wait_min)
//      - 配る値 1 を自分の「進め」に置き(noc_semaphore_set)、全コア(自分も)の「進め」に 1 コアずつ書いて
//        (noc_semaphore_set_remote(自分の「進め」のアドレス, 相手の NoC アドレス))、届くのを待つ(noc_async_write_barrier)
//      - 【反復 3】でも同じことをするので、「目標の数を待って、値を全コアに配る」関数にするとよい
// 後:各コアの reader が、反復 0 を始める
    TIMER_START(time_first_start);
    if (is_coordinator) {
        distribute_proceed(arrive_address, core_count, proceed_address, 1, core_count);  // 全 reader の初期値の +1(コアの数)を待ち、「進め」= 1
    }
    TIMER_ADD(time_first_sync, time_first_start);  // 最初の同期(まとめ役が、全コアの初期値を待って配る)

// ---------------------------------------------------------------- 【反復】反復 k = 0 〜 反復回数 − 1
    for (uint32_t iteration = 0; iteration < iterations; iteration++) {
// ---- 【反復 1】結果を u′ に書く
//      - この反復の u′ を決める(k が偶数なら 2 つ目、奇数なら 1 つ目。reader が読む u の逆)
//      - 塊のタイル(ty、tx の順番は reader と同じ)ごとに:結果を待ち(cb_wait_front)、u′ のタイル ty × TX + tx に写し
//        (自分の L1 への noc_async_write、または RISC-V で写す)、書き込みが出ていったら(noc_async_writes_flushed)pop する
        const uint32_t u_prime_addr = (iteration % 2 == 0) ? u_second_addr : u_first_addr;  // この反復で書く u′(reader が読む方の逆)
        for (uint32_t ty = 0; ty < block_tiles_y; ty++) {
            for (uint32_t tx = 0; tx < block_tiles_x; tx++) {
                TIMER_START(time_wait_start);
                cb_wait_front(result_cb, 1);  // compute の結果のタイルを待つ
                TIMER_ADD(time_result_wait, time_wait_start);  // 結果の待ち(compute が遅いと長くなる)
                TIMER_START(time_copy_start);
                const uint32_t destination = u_prime_addr + (ty * tiles_per_core_x + tx) * 2048;  // u′ のタイル ty × TX + tx の L1 アドレス
                noc_async_write(get_read_ptr(result_cb), my_noc_base + destination, 2048);  // 自分の L1 の中で 2048 バイト写す(NoC の書き込みを自分に向ける)
                noc_async_writes_flushed();  // 結果の CB から読み出し終わるのを待つ(終わる前に pop すると、compute が次の結果で上書きしてしまう)
                cb_pop_front(result_cb, 1);  // 結果の CB を compute に返す
                TIMER_ADD(time_copy, time_copy_start);  // u′ に写す
            }
        }
// ---- 【反復 2】塊の全部を書き終わるのを待ってから(noc_async_write_barrier)、コア (0, 0) の「着いた」を +1 して、届くのを待つ
//      (書き終わる前に +1 すると、隣のコアが書きかけの u′ を読んでしまう)
        TIMER_START(time_arrive_start);
        noc_async_write_barrier();  // 塊の全部が u′ に届くまで待つ
        noc_semaphore_inc(arrive_noc_address, 1);  // コア (0, 0) の「着いた」を +1
        noc_async_atomic_barrier();  // +1 が届くのを待つ
        TIMER_ADD(time_arrive, time_arrive_start);  // 書き終わりの待ちと「着いた」の +1
        TIMER_START(time_coordinate_start);
// ---- 【反復 3】(まとめ役だけ。k が最後の反復でなければ)「着いた」≥ (k + 2) × コアの数 を待ち、「進め」= k + 2 を全コアに配る
//      (目標の数 = 初期値の 1 回 + 反復 0〜k の k + 1 回。値は 0 に戻さず増やし続ける)。後:各コアの reader が、反復 k + 1 を始める
        if (is_coordinator && iteration + 1 < iterations) {  // 最後の反復のあとは、だれも「進め」を待たないので配らない
            distribute_proceed(arrive_address, (iteration + 2) * core_count, proceed_address, iteration + 2, core_count);
        }
        TIMER_ADD(time_coordinate, time_coordinate_start);  // まとめ役の待ちと配る処理(まとめ役以外は 0 に近い)
    }

// ---------------------------------------------------------------- 【終わり】最後の結果の塊を DRAM に書く
//      - 最後の結果がある場所:反復回数が偶数なら 1 つ目、奇数なら 2 つ目(反復 0 回なら初期値のまま = 1 つ目)
//      - 塊のタイル(ty、tx)ごとに:u のタイル ty × TX + tx → DRAM のページ (j × TY + ty) × TXall + (i × TX + tx)(noc_async_write_page)
//      - 書き終わるのを待つ(noc_async_write_barrier)
    TIMER_START(time_final_start);
    const uint32_t final_addr = (iterations % 2 == 0) ? u_first_addr : u_second_addr;  // 最後の結果がある場所
    for (uint32_t ty = 0; ty < block_tiles_y; ty++) {
        for (uint32_t tx = 0; tx < block_tiles_x; tx++) {
            const uint32_t page = (core_y * tiles_per_core_y + ty) * tiles_x + (core_x * tiles_per_core_x + tx);  // DRAM のページの番号(reader の【初期設定 3】と同じ)
            noc_async_write_page(page, output_accessor, final_addr + (ty * tiles_per_core_x + tx) * 2048);  // L1 のタイル → DRAM のページ
        }
    }
    noc_async_write_barrier();  // 書き終わるのを待つ
    TIMER_ADD(time_final, time_final_start);  // 最後の結果を DRAM に書く
#if defined(MEASURE_TIME)
    // ---- 測った値を書く(ホストが【手順 8】のあとに読む)
    const uint32_t timing_address = get_common_arg_val<uint32_t>(1);  // 書く場所(共通の実行時引数 1)
    store_time(timing_address, 23, timer_now64() - time_kernel_start);  // 全体
    store_time(timing_address, 24, time_first_sync);
    store_time(timing_address, 25, time_result_wait);
    store_time(timing_address, 26, time_copy);
    store_time(timing_address, 27, time_arrive);
    store_time(timing_address, 28, time_coordinate);
    store_time(timing_address, 29, time_final);
#endif
}
