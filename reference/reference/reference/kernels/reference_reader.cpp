// reference の reader カーネル。全コアが同じファイルを使う(../../README.md。2026-12-17)
//
// ../../../reference_machine_time/reference/kernels/reference_reader.cpp を写したもの。reference と違うのは、西・東のタイルの作り方だけ:
//   reference:西・東は、各行の中で 1 点(2 バイト)ずらす(RISC-V で 2 点入りの 32 ビットの語を組み直す)
//   reference:論文(Taylor ら、reference1)と同じく「転置 → 1 行ずらす → 転置」。転置は compute が FPU で行い、ずらすのは reader:
//     1. u のタイルを compute に渡し(c_5)、転置したタイル uᵀ を受け取る(c_6)
//     2. uᵀ を、北・南のタイルと同じ写し方(面の行を 1 行ずらす)で 1 行ずらし、西ᵀ(1 行南へ)・東ᵀ(1 行北へ)を作る。
//        端の行には、隣のタイルの列(西:列 31、東:列 0)を 1 点ずつ入れる(格子の端なら西 1.0、東 0)
//     3. 西ᵀ・東ᵀ を compute に渡す(c_2・c_3)。compute は (西ᵀ + 東ᵀ) を足してから転置で戻し(= 西 + 東)、北・南を足す
//   北・南は reference と同じ。reader → compute の CB は 2 ページ(proposal3_fix_buffered と同じく、compute が計算している間に次のタイルを作れるように)
// 流れ(kernel_main の中に同じ【 】の印を付ける):
//   【初期設定 1】引数を受け取る
//   【初期設定 2】0.25 のタイルを compute に渡す
//   【初期設定 3】初期値を DRAM から u(反復 0 の入力)に読み、コア (0, 0) の「着いた」を +1 する
//   【反復】反復 k = 0 〜 反復回数 − 1:
//     1. この反復の u を決め、自分の「進め」≥ k + 1 を待つ
//     2. タイルごとに:2a 北、2b 南、2c u を compute に渡す・西と東の隣のタイルの面を作業場所に読む、2d 北・南の端と push、
//        2e 転置した u から西ᵀ・東ᵀ を作って push
//
// ==== コンパイル時引数(案) ====
//   TX、TY(塊の幅・高さの最大値。u の中のタイルの番号 = タイルの行 × TX + 列)、TXall、TYall、CX、CY、
//   Nx、Ny(点の数。はみ出しのときに境界の値を入れる場所を求める。SPEC.md の 6.2)、
//   入力のバッファの置き方、0.25 のバッファの置き方(TensorAccessorArgs)
// ==== 実行時引数(案) ====
//   入力のアドレス、0.25 のアドレス、このコアの列・行、塊の実際の横・縦のタイルの数、反復回数、
//   「進め」のセマフォの ID、「着いた」のセマフォの ID、コア (0, 0) の NoC 座標、
//   北・南・西・東の隣のコアの NoC 座標と、隣があるか(なければ格子の端なので境界の値を使う)

// ---------------------------------------------------------------- インクルード
// dataflow_api.h:データを動かすカーネルの関数(get_arg_val、CB、NoC の読み書き、セマフォ、TensorAccessor など)をまとめて使えるようにする
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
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


// ---------------------------------------------------------------- CB の番号と定数(ホストの reference.cpp と同じ値)
// 北・南・西・東のタイル、0.25 のタイル、u と u′、作業場所
// 面の大きさ:16 × 16 要素 = 512 バイト、面の 1 行 = 32 バイト
// 境界の値の bf16:西 1.0 = 0x3F80、ほか 0

// ---------------------------------------------------------------- 関数(2 か所以上から呼ぶもの)
// 面の行の写し(北・南)と 2 バイトずらした写し(西・東)は、それぞれ 1 か所でしか使わないので、kernel_main の中にそのまま書いた。
// タイルの中の要素 (行 row、列 column。どちらも 0〜31) の位置:面 (row ÷ 16) × 2 + (column ÷ 16) の、面の中の行 row mod 16・列 column mod 16。
//   uint16_t の番号では「面 × 256 + 面の中の行 × 16 + 面の中の列」(ホストの【2-2】の index_in_page と同じ式)

// element_index:タイルの中の要素 (row, column) が、タイルの先頭から何番目の uint16_t か
// 方法:上の式(面 × 256 + 面の中の行 × 16 + 面の中の列)
// 位置づけ:set_row・set_column・copy_column の中で使う
uint32_t element_index(uint32_t row, uint32_t column) {
    const uint32_t face = (row / 16) * 2 + (column / 16);
    return face * 256 + (row % 16) * 16 + (column % 16);
}

// set_row:L1 のタイル(先頭 tile_address)の 1 行(row。32 要素)を、すべて value にする
// 方法:RISC-V で 1 要素(2 バイト)ずつ書く。行は面 2 つにまたがる(左の面の 16 要素と、右の面の 16 要素)
// 位置づけ:【反復 2e】で、北・南の格子の端(境界の値 0)と、はみ出しの行(南のタイルの行 (Ny − 1) mod 32 を 0)に使う
void set_row(uint32_t tile_address, uint32_t row, uint16_t value) {
    volatile tt_l1_ptr uint16_t* elements = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(tile_address);
    for (uint32_t column = 0; column < 32; column++) {
        elements[element_index(row, column)] = value;
    }
}

// set_column:L1 のタイル(先頭 tile_address)の 1 列(column。32 要素)を、すべて value にする
// 方法:RISC-V で 1 要素(2 バイト)ずつ書く。列は面 2 つにまたがる(上の面の 16 要素と、下の面の 16 要素)
// 位置づけ:【反復 2e】で、西・東の格子の端(西 1.0、東 0)と、はみ出しの列(東のタイルの列 (Nx − 1) mod 32 を 0)に使う
void set_column(uint32_t tile_address, uint32_t column, uint16_t value) {
    volatile tt_l1_ptr uint16_t* elements = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(tile_address);
    for (uint32_t row = 0; row < 32; row++) {
        elements[element_index(row, column)] = value;
    }
}

// copy_column:L1 のタイル source_address の列 source_column を、タイル destination_address の列 destination_column に写す(32 要素)
// 方法:RISC-V で 1 要素ずつ写す(列の要素は 32 バイトおきに 2 バイトずつ並ぶので、NoC ではずれが合わず、直接は写せない)
// 位置づけ:【反復 2e】で、作業場所に読んだ西の隣のタイルの列 31 → 西のタイルの列 0、東の隣のタイルの列 0 → 東のタイルの列 31 に使う
void copy_column(uint32_t source_address, uint32_t source_column, uint32_t destination_address, uint32_t destination_column) {
    volatile tt_l1_ptr uint16_t* source = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(source_address);
    volatile tt_l1_ptr uint16_t* destination = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(destination_address);
    for (uint32_t row = 0; row < 32; row++) {
        destination[element_index(row, destination_column)] = source[element_index(row, source_column)];
    }
}

// copy_column_to_row:L1 のタイル source_address の列 source_column を、タイル destination_address の行 destination_row に写す(32 要素。転置して写す)
// 方法:RISC-V で 1 要素ずつ写す(copy_column と同じ)
// 位置づけ:【反復 2e】で、作業場所に読んだ西の隣のタイルの列 31 → 西ᵀ の行 0、東の隣のタイルの列 0 → 東ᵀ の行 31 に使う(reference だけ)
void copy_column_to_row(uint32_t source_address, uint32_t source_column, uint32_t destination_address, uint32_t destination_row) {
    volatile tt_l1_ptr uint16_t* source = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(source_address);
    volatile tt_l1_ptr uint16_t* destination = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(destination_address);
    for (uint32_t index = 0; index < 32; index++) {
        destination[element_index(destination_row, index)] = source[element_index(index, source_column)];
    }
}

// ================================================================ kernel_main
// kernel_main:塊のタイルごとに、北・南・西・東のタイルを作って compute に渡す(反復回数だけ)
// 方法:手順はファイルの先頭の「流れ」のとおり。タイルを回る順番は compute・writer と同じにする
void kernel_main() {
#if defined(MEASURE_TIME)
    const uint64_t time_kernel_start = timer_now64();  // 全体の始まり
    uint64_t time_sync = 0, time_cb_space = 0, time_build = 0, time_noc_wait = 0, time_finish = 0, time_transpose_wait = 0, time_build_transposed = 0;  // 区間ごとのサイクル数の合計
#endif

// ---------------------------------------------------------------- 【初期設定 1】引数を受け取る
//      - コンパイル時引数(get_compile_time_arg_val)、入力と 0.25 のバッファの置き方(TensorAccessorArgs<番号>()。2 つ目は
//        1 つ目の next_compile_time_args_offset() から)、実行時引数(get_arg_val。並びはファイルの先頭の一覧)を読む
//      - u・u′ の L1 アドレス(get_write_ptr(CB の番号)。全コアで同じ)、セマフォの L1 アドレス(get_semaphore(ID))、
//        コア (0, 0) の「着いた」の NoC アドレス(get_noc_addr(x, y, アドレス))を求める
//      - 入力と 0.25 のバッファの読み方を作る(TensorAccessor(置き方, アドレス, 2048))
    constexpr uint32_t north_cb = 0;  // 北のタイルの CB の番号
    constexpr uint32_t south_cb = 1;  // 南のタイルの CB の番号
    constexpr uint32_t west_cb = 2;   // 西のタイルの CB の番号
    constexpr uint32_t east_cb = 3;   // 東のタイルの CB の番号
    constexpr uint32_t quarter_cb = 4;  // 0.25 のタイルの CB の番号
    constexpr uint32_t center_cb = 5;   // u のタイルを compute に渡して転置してもらう CB の番号(reference だけ)
    constexpr uint32_t transposed_cb = 6;  // compute が転置したタイル uᵀ を置く CB の番号(compute → reader。reference だけ)
    constexpr uint32_t u_cb = 24;      // u の CB の番号
    constexpr uint32_t u_prime_cb = 25;  // u′ の CB の番号
    constexpr uint32_t work_cb = 26;    // 作業場所の CB の番号

    // ---- コンパイル時引数(ホストの【3b-4】reader_compile_args の順番。get_compile_time_arg_val(番号) で読む。コンパイルのときに決まるので constexpr)
    constexpr uint32_t tiles_per_core_x = get_compile_time_arg_val(0);  // 塊の幅の最大値(TX)
    constexpr uint32_t tiles_per_core_y = get_compile_time_arg_val(1);  // 塊の高さの最大値(TY)
    constexpr uint32_t tiles_x = get_compile_time_arg_val(2);  // 格子の横のタイルの数(TXall)
    constexpr uint32_t tiles_y = get_compile_time_arg_val(3);  // 格子の縦のタイルの数(TYall)
    constexpr uint32_t cores_used_x = get_compile_time_arg_val(4);  // 使うコアの横の数(CX)
    constexpr uint32_t cores_used_y = get_compile_time_arg_val(5);  // 使うコアの縦の数(CY)
    constexpr uint32_t nx = get_compile_time_arg_val(6);  // 格子の横の点の数(Nx)
    constexpr uint32_t ny = get_compile_time_arg_val(7);  // 格子の縦の点の数(Ny)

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

    constexpr auto input_args = TensorAccessorArgs<8>();  // 入力のバッファの置き方(コンパイル時引数の 8 番から。0〜7 は TX〜Ny)
    constexpr auto quarter_args = TensorAccessorArgs<input_args.next_compile_time_args_offset()>();  // 0.25 のバッファの置き方(入力の分のすぐ後ろから)

    const uint32_t u_first_addr = get_write_ptr(u_cb);  // u の L1 アドレス(全コアで同じ)
    volatile tt_l1_ptr uint32_t* proceed_semaphore = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(semaphore_proceed_id));  // 「進め」のセマフォの L1 アドレス
    const uint64_t arrive_noc_address = get_noc_addr(core_0_0_x, core_0_0_y, get_semaphore(semaphore_arrive_id));  // コア (0, 0) の「着いた」の NoC アドレス

    const auto input_accessor = TensorAccessor(input_args, input_address, 2048);  // 入力のバッファの読み方(TensorAccessor(置き方, アドレス, 2048))
    const auto quarter_accessor = TensorAccessor(quarter_args, quarter_address, 2048);  // 0.25 のバッファの読み方

// ---------------------------------------------------------------- 【初期設定 2】0.25 のタイルを compute に渡す(compute は最後まで pop しない)
//      - 空きを待ち(cb_reserve_back)、ページ 0 を書き込み位置に読み(noc_async_read_page)、待って(noc_async_read_barrier)、push する
    cb_reserve_back(quarter_cb, 1);  // 0.25 のタイルの CB:1 ページの空きを待つ
    noc_async_read_page(0, quarter_accessor, get_write_ptr(quarter_cb));  // 0.25 のタイルのページ 0 を、CB の書き込み位置に読む
    noc_async_read_barrier();  // 読み終わるのを待つ
    cb_push_back(quarter_cb, 1);  // 0.25 のタイルを compute に渡す

// ---------------------------------------------------------------- 【初期設定 3】初期値を u に読み、「着いた」を +1 する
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
    const uint64_t time_init = timer_now64() - time_kernel_start;  // 始まりから初期値を置き終えるまで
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
    // 作業場所:西・東の隣のタイルの面を、タイルと同じ位置に読む(面 1・3 = 西の隣のタイルの面 1・3、面 0・2 = 東の隣のタイルの面 0・2)。
    //   こうすると、作業場所を 1 つのタイルとみなして、列 31(西の分)と列 0(東の分)をそのまま取り出せる
    const uint32_t work_addr = get_write_ptr(work_cb);
    const uint32_t my_noc_x = my_x[noc_index];  // このコアの NoC 座標 x(自分の u の隣のタイルも、隣のコアと同じく NoC で読むので使う)
    const uint32_t my_noc_y = my_y[noc_index];  // このコアの NoC 座標 y

    for (uint32_t iteration = 0; iteration < iterations; iteration++) {
// ---- 【反復 1】この反復の u を決め(k が偶数なら 1 つ目、奇数なら 2 つ目。writer はその逆に書く)、自分の「進め」≥ k + 1 を待つ
//      (noc_semaphore_wait_min。自分の L1 を読むだけ)。この時点で、全コアが反復 k − 1 の結果を書き終えている
        const uint32_t u_addr = (iteration % 2 == 0) ? u_first_addr : u_second_addr;  // この反復で読む u(writer はもう一方に書く)
        TIMER_START(time_sync_start);
        noc_semaphore_wait_min(proceed_semaphore, iteration + 1);  // 「進め」≥ k + 1 を待つ(待つたびに L1 のキャッシュを捨てて読み直す)
        TIMER_ADD(time_sync, time_sync_start);  // 同期の待ち

// ---- 【反復 2】塊のタイル(ty、tx。順番は compute・writer と同じ)ごとに、北・南のタイルと、西ᵀ・東ᵀ(転置したままの西・東)を作って compute に渡す
        for (uint32_t ty = 0; ty < block_tiles_y; ty++) {
            for (uint32_t tx = 0; tx < block_tiles_x; tx++) {
                TIMER_START(time_space_start);
                cb_reserve_back(north_cb, 1);  // 北・南・u の CB に 1 ページずつ空きができるのを待つ
                cb_reserve_back(south_cb, 1);
                cb_reserve_back(center_cb, 1);
                TIMER_ADD(time_cb_space, time_space_start);  // CB の空きの待ち(compute が遅いと長くなる)
                TIMER_START(time_build_start);
                const uint32_t tile_addr = u_addr + (ty * tiles_per_core_x + tx) * 2048;  // 計算するタイル T の L1 アドレス
                const uint32_t north_addr = get_write_ptr(north_cb);  // 北のタイルを作る場所(CB の書き込み位置)
                const uint32_t south_addr = get_write_ptr(south_cb);  // 南のタイルを作る場所
                volatile tt_l1_ptr uint32_t* tile_words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile_addr);
                volatile tt_l1_ptr uint32_t* north_words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(north_addr);
                volatile tt_l1_ptr uint32_t* south_words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(south_addr);

// ---- 【反復 2a】北のタイル(北(r, c) = u(r − 1, c))
//      - 4 つの面で、行 1〜15 ← T の同じ面の行 0〜14(480 バイトずつ)。面 2・3 の行 0 ← T の面 0・1 の行 15
//      - 面 0・1 の行 0 ← 北のタイルの行 31(面 2・3 の行 15):ty > 0 なら自分の u のタイル (ty − 1) × TX + tx、
//        ty = 0 で北の隣があれば、北の隣のコアの u のタイル (TY − 1) × TX + tx から NoC で 32 バイト × 2 を直接読む、格子の北の端なら 0
                for (uint32_t face = 0; face < 4; face++) {
                    for (uint32_t word = 0; word < 120; word++) {  // 面の行 0〜14(15 行 × 8 語)→ 行 1〜15
                        north_words[face * 128 + 8 + word] = tile_words[face * 128 + word];
                    }
                }
                for (uint32_t face = 0; face < 2; face++) {
                    for (uint32_t word = 0; word < 8; word++) {  // 面 0・1 の行 15 → 面 2・3 の行 0
                        north_words[(face + 2) * 128 + word] = tile_words[face * 128 + 120 + word];
                    }
                }
                // 面 0・1 の行 0 ← 北のタイル(T のすぐ北)の面 2・3 の行 15。自分の u にあっても、隣のコアにあっても、NoC で 32 バイトずつ読む
                const bool north_inside = (ty > 0);  // 北のタイルが自分の塊の中にあるか
                const bool north_available = north_inside || (has_north != 0);  // 北のタイルがあるか(ないなら格子の北の端。2e で 0 を入れる)
                if (north_available) {
                    const uint32_t source_x = north_inside ? my_noc_x : north_x;
                    const uint32_t source_y = north_inside ? my_noc_y : north_y;
                    const uint32_t source_tile = north_inside ? tile_addr - tiles_per_core_x * 2048 : u_addr + ((tiles_per_core_y - 1) * tiles_per_core_x + tx) * 2048;  // 北の隣のコアでは、いちばん南の行(高さ TY いっぱい)
                    noc_async_read(get_noc_addr(source_x, source_y, source_tile + 2 * 512 + 15 * 32), north_addr + 0 * 512, 32);  // 面 2 の行 15 → 面 0 の行 0
                    noc_async_read(get_noc_addr(source_x, source_y, source_tile + 3 * 512 + 15 * 32), north_addr + 1 * 512, 32);  // 面 3 の行 15 → 面 1 の行 0
                }

// ---- 【反復 2b】南のタイル(南(r, c) = u(r + 1, c)):北の向きを逆にしたもの
//      - 面 2・3 の行 15 ← 南のタイルの行 0(面 0・1 の行 0):自分の u / 南の隣のコアの u のタイル 0 × TX + tx / 格子の南の端なら 0
                for (uint32_t face = 0; face < 4; face++) {
                    for (uint32_t word = 0; word < 120; word++) {  // 面の行 1〜15 → 行 0〜14
                        south_words[face * 128 + word] = tile_words[face * 128 + 8 + word];
                    }
                }
                for (uint32_t face = 0; face < 2; face++) {
                    for (uint32_t word = 0; word < 8; word++) {  // 面 2・3 の行 0 → 面 0・1 の行 15
                        south_words[face * 128 + 120 + word] = tile_words[(face + 2) * 128 + word];
                    }
                }
                // 面 2・3 の行 15 ← 南のタイル(T のすぐ南)の面 0・1 の行 0
                const bool south_inside = (ty + 1 < block_tiles_y);  // 南のタイルが自分の塊の中にあるか(塊の実際の高さで比べる)
                const bool south_available = south_inside || (has_south != 0);
                if (south_available) {
                    const uint32_t source_x = south_inside ? my_noc_x : south_x;
                    const uint32_t source_y = south_inside ? my_noc_y : south_y;
                    const uint32_t source_tile = south_inside ? tile_addr + tiles_per_core_x * 2048 : u_addr + (0 * tiles_per_core_x + tx) * 2048;  // 南の隣のコアでは、いちばん北の行
                    noc_async_read(get_noc_addr(source_x, source_y, source_tile + 0 * 512 + 0 * 32), south_addr + 2 * 512 + 15 * 32, 32);  // 面 0 の行 0 → 面 2 の行 15
                    noc_async_read(get_noc_addr(source_x, source_y, source_tile + 1 * 512 + 0 * 32), south_addr + 3 * 512 + 15 * 32, 32);  // 面 1 の行 0 → 面 3 の行 15
                }

// ---- 【反復 2c】u のタイルを compute に渡す場所に写し(compute が転置する)、西・東の隣のタイルの面を作業場所に読む(西ᵀ・東ᵀ の端の行に使う。reference の 2c・2d と同じ読み方)
                noc_async_read(get_noc_addr(my_noc_x, my_noc_y, tile_addr), get_write_ptr(center_cb), 2048);  // u のタイル → compute へ(自分の L1 の中の写し)
                const bool west_inside = (tx > 0);
                const bool west_available = west_inside || (has_west != 0);  // ないなら格子の西の端(2e で 1.0 を入れる)
                if (west_available) {
                    const uint32_t source_x = west_inside ? my_noc_x : west_x;
                    const uint32_t source_y = west_inside ? my_noc_y : west_y;
                    const uint32_t source_tile = west_inside ? tile_addr - 2048 : u_addr + (ty * tiles_per_core_x + (tiles_per_core_x - 1)) * 2048;  // 西の隣のコアでは、いちばん東の列(幅 TX いっぱい)
                    noc_async_read(get_noc_addr(source_x, source_y, source_tile + 1 * 512), work_addr + 1 * 512, 512);  // 面 1 → 作業場所の面 1
                    noc_async_read(get_noc_addr(source_x, source_y, source_tile + 3 * 512), work_addr + 3 * 512, 512);  // 面 3 → 作業場所の面 3
                }

                const bool east_inside = (tx + 1 < block_tiles_x);  // 塊の実際の幅で比べる
                const bool east_available = east_inside || (has_east != 0);  // ないなら格子の東の端(2e で 0 を入れる)
                if (east_available) {
                    const uint32_t source_x = east_inside ? my_noc_x : east_x;
                    const uint32_t source_y = east_inside ? my_noc_y : east_y;
                    const uint32_t source_tile = east_inside ? tile_addr + 2048 : u_addr + (ty * tiles_per_core_x + 0) * 2048;  // 東の隣のコアでは、いちばん西の列
                    noc_async_read(get_noc_addr(source_x, source_y, source_tile + 0 * 512), work_addr + 0 * 512, 512);  // 面 0 → 作業場所の面 0
                    noc_async_read(get_noc_addr(source_x, source_y, source_tile + 2 * 512), work_addr + 2 * 512, 512);  // 面 2 → 作業場所の面 2
                }


// ---- 【反復 2d】NoC の読み込みを待ち、北・南の端の行を入れて、u・北・南を compute に渡す
                TIMER_ADD(time_build, time_build_start);  // ずらしたタイルを作る(北・南の RISC-V のコピーと、NoC の読み込みを始めるまで)
                TIMER_START(time_noc_start);
                noc_async_read_barrier();
                TIMER_ADD(time_noc_wait, time_noc_start);  // NoC の読み込みの完了待ち
                TIMER_START(time_finish_start);
                if (!north_available) {
                    set_row(north_addr, 0, 0);  // 格子の北の端:境界の値 0
                }
                if (!south_available) {
                    set_row(south_addr, 31, 0);  // 格子の南の端:境界の値 0
                }
                cb_push_back(center_cb, 1);  // u を compute に渡す(転置してもらう)
                cb_push_back(north_cb, 1);
                cb_push_back(south_cb, 1);
                TIMER_ADD(time_finish, time_finish_start);  // 境界の値を入れて push する

// ---- 【反復 2e】転置した u(uᵀ)を受け取り、西ᵀ・東ᵀ を作って compute に渡す(reference だけ)
//      - 西ᵀ(r, c) = uᵀ(r − 1, c):uᵀ を 1 行南へ(北のタイルと同じ写し方)。行 0 ← 西の隣のタイルの列 31(転置して)、格子の西の端なら 1.0
//      - 東ᵀ(r, c) = uᵀ(r + 1, c):uᵀ を 1 行北へ(南のタイルと同じ写し方)。行 31 ← 東の隣のタイルの列 0(転置して)、格子の東の端なら 0
//      (西ᵀ・東ᵀ を転置すると西・東のタイルになる。compute は 西ᵀ + 東ᵀ を足してから転置する。転置は値を動かすだけなので、先に足しても結果は同じ)
                TIMER_START(time_space2_start);
                cb_reserve_back(west_cb, 1);
                cb_reserve_back(east_cb, 1);
                TIMER_ADD(time_cb_space, time_space2_start);
                TIMER_START(time_transpose_start);
                cb_wait_front(transposed_cb, 1);  // compute が u を転置し終えるのを待つ
                TIMER_ADD(time_transpose_wait, time_transpose_start);  // 転置の待ち
                TIMER_START(time_transposed_start);
                const uint32_t west_addr = get_write_ptr(west_cb);    // 西ᵀ を作る場所
                const uint32_t east_addr = get_write_ptr(east_cb);    // 東ᵀ を作る場所
                volatile tt_l1_ptr uint32_t* transposed_words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(transposed_cb));
                volatile tt_l1_ptr uint32_t* west_words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(west_addr);
                volatile tt_l1_ptr uint32_t* east_words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(east_addr);
                for (uint32_t face = 0; face < 4; face++) {
                    for (uint32_t word = 0; word < 120; word++) {  // 面の行 0〜14(15 行 × 8 語)→ 行 1〜15
                        west_words[face * 128 + 8 + word] = transposed_words[face * 128 + word];
                    }
                }
                for (uint32_t face = 0; face < 2; face++) {
                    for (uint32_t word = 0; word < 8; word++) {  // 面 0・1 の行 15 → 面 2・3 の行 0
                        west_words[(face + 2) * 128 + word] = transposed_words[face * 128 + 120 + word];
                    }
                }
                for (uint32_t face = 0; face < 4; face++) {
                    for (uint32_t word = 0; word < 120; word++) {  // 面の行 1〜15 → 行 0〜14
                        east_words[face * 128 + word] = transposed_words[face * 128 + 8 + word];
                    }
                }
                for (uint32_t face = 0; face < 2; face++) {
                    for (uint32_t word = 0; word < 8; word++) {  // 面 2・3 の行 0 → 面 0・1 の行 15
                        east_words[face * 128 + 120 + word] = transposed_words[(face + 2) * 128 + word];
                    }
                }
                if (west_available) {
                    copy_column_to_row(work_addr, 31, west_addr, 0);  // 西の隣のタイルの列 31 → 西ᵀ の行 0
                } else {
                    set_row(west_addr, 0, 0x3F80);  // 格子の西の端:境界の値 1.0
                }
                if (east_available) {
                    copy_column_to_row(work_addr, 0, east_addr, 31);  // 東の隣のタイルの列 0 → 東ᵀ の行 31
                } else {
                    set_row(east_addr, 31, 0);  // 格子の東の端:境界の値 0
                }
                cb_pop_front(transposed_cb, 1);  // uᵀ を compute に返す
                cb_push_back(west_cb, 1);  // 西ᵀ・東ᵀ を compute に渡す
                cb_push_back(east_cb, 1);
                TIMER_ADD(time_build_transposed, time_transposed_start);  // 西ᵀ・東ᵀ を作る(RISC-V のコピー)
            }
        }
    }
//
// この反復のあと:writer が u′ を書き終えて「着いた」を +1 し、まとめ役が「進め」を k + 2 にする → 次の反復の【反復 1】の待ちが通る
#if defined(MEASURE_TIME)
    // ---- 測った値を書く(ホストが【手順 8】のあとに読む)
    const uint32_t timing_address = get_common_arg_val<uint32_t>(1);  // 書く場所(共通の実行時引数 1)
    store_time(timing_address, 0, timer_now64() - time_kernel_start);  // 全体
    store_time(timing_address, 1, time_init);
    store_time(timing_address, 2, time_sync);
    store_time(timing_address, 3, time_cb_space);
    store_time(timing_address, 4, time_build);
    store_time(timing_address, 5, time_noc_wait);
    store_time(timing_address, 6, time_finish);
    store_time(timing_address, 7, time_transpose_wait);
    store_time(timing_address, 8, time_build_transposed);
#endif
}
