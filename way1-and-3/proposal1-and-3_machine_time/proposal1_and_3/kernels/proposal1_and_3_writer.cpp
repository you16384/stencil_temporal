// proposal1_and_3(台形タイリング + FPU を利用したタイル作成)の writer カーネル(2026-12-20 に proposal1_A から作り直した)
//   ../../../proposal1_machine_time/proposal1_A/kernels/proposal1_A_writer.cpp(proposal1_A に時間の内訳を測るコードを足したもの)を写したもの。処理は proposal1_A とまったく同じ(違うのは、測った値の番号と名前だけ)。SPEC.md は ../../../proposal1_sim/SPEC.md
//   ==== proposal1-and-3_machine_time の計測用:../../proposal1-and-3/proposal1_and_3/ の writer と同じ(測った値の番号だけ違う) ====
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
//   【フェーズ】p = 0 〜 P − 1:
//     1. 段 s = 1 〜 h_p:計算する範囲のタイルごとに、結果を書く場所に書く。s < h_p なら、書き終えてから reader へ合図を出す
//     2. (最後のフェーズでなければ)隣へ帯と角を送る
//     3. (最後のフェーズでなければ)送り終えてから、コア (0, 0) の「着いた」を +1 する
//     4. (まとめ役だけ。最後のフェーズでなければ)全コアがそろうのを待ち、「進め」を p + 2 にする
//   【終わり】最後の結果の塊を DRAM に書く
//
// ==== コンパイル時引数(SPEC.md の 8.11) ====
//   0 TX、1 TY、2 TXall、3 TYall、4 CX、5 CY、6 h、7 HT、8〜 出力のバッファの置き方(TensorAccessorArgs)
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

// ---------------------------------------------------------------- 時間の内訳を測る(ホストの measure_device_time が true のときだけ。reference_machine_time と同じ作り)
// ホストが MEASURE_TIME を定義したときだけ、区間の始めと終わりで時刻(RISC-V から読める壁時計のサイクル数)を読み、差を足し込む。
// 定義しないときは、下のマクロは何もしない(測るコードがコンパイルされないので、速さは測らないときと同じ)。
// 足し込んだ値は最後に 1 回だけ、ホストが決めた L1 の場所(共通の実行時引数 1)に書く。並び(uint64 の番号)はホストの proposal1_and_3.cpp と同じ:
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

// receive_index:受け取る場所の中の、受け取る側の計算する場所のタイル (ax, ay) の番号(SPEC.md の 8.4 の並び。2026-12-14 に、のりしろが隣の隣まで届く h のために足した)
// 方法:(ax, ay) は受け取る側の A の形の座標(塊のタイル (tx, ty) が (HT + tx, HT + ty))。bx・by は受け取る側の塊の大きさ。
//   行が北の HT 行なら北の帯か北西・北東の角、南の HT 行なら南の帯か南西・南東の角、それ以外の行なら西か東の帯。帯・角の中は行優先(北・南の帯の行の幅は TX、ほかは HT)
// 位置づけ:writer は送る先の番号を、reader は写す元の番号を、この同じ式で求める(送る側と受け取る側でずれないように)
uint32_t receive_index(uint32_t area_x, uint32_t area_y, uint32_t block_tiles_x, uint32_t block_tiles_y, uint32_t halo_tiles, uint32_t tiles_per_core_x, uint32_t tiles_per_core_y) {
    const uint32_t south_band = halo_tiles * tiles_per_core_x;                // 南の帯の先頭
    const uint32_t west_band = 2 * halo_tiles * tiles_per_core_x;             // 西の帯の先頭
    const uint32_t east_band = west_band + tiles_per_core_y * halo_tiles;     // 東の帯の先頭
    const uint32_t corners = west_band + 2 * tiles_per_core_y * halo_tiles;   // 北西の角の先頭(北東・南西・南東は HT² ずつ後ろ)
    const uint32_t corner_tiles = halo_tiles * halo_tiles;
    const bool west_side = area_x < halo_tiles;                    // 西ののりしろの列
    const bool east_side = area_x >= halo_tiles + block_tiles_x;   // 東ののりしろの列
    if (area_y < halo_tiles) {  // 北ののりしろの行
        if (west_side) return corners + area_y * halo_tiles + area_x;
        if (east_side) return corners + corner_tiles + area_y * halo_tiles + (area_x - halo_tiles - block_tiles_x);
        return area_y * tiles_per_core_x + (area_x - halo_tiles);
    }
    if (area_y >= halo_tiles + block_tiles_y) {  // 南ののりしろの行
        const uint32_t row = area_y - halo_tiles - block_tiles_y;
        if (west_side) return corners + 2 * corner_tiles + row * halo_tiles + area_x;
        if (east_side) return corners + 3 * corner_tiles + row * halo_tiles + (area_x - halo_tiles - block_tiles_x);
        return south_band + row * tiles_per_core_x + (area_x - halo_tiles);
    }
    const uint32_t row = area_y - halo_tiles;  // 塊の横の行
    if (west_side) return west_band + row * halo_tiles + area_x;
    return east_band + row * halo_tiles + (area_x - halo_tiles - block_tiles_x);
}


// distribute_proceed:「着いた」≥ arrive_target になるのを待ち、全コアの「進め」を proceed_value にする(まとめ役だけが呼ぶ。reference_writer.cpp と同じ)
// 方法:「着いた」を自分の L1 で待ち(差を符号付き 32 ビットで見て、負の間だけ待つ。一周しても正しく比べる)、配る値を自分の「進め」に置いて、
//   その 4 バイトを全コアの「進め」に 1 コアずつ書く(自分も含む)。全コアの NoC 座標は、実行時引数の 29 から x・y の順に並んでいる
// 位置づけ:【初期設定 2】(全 reader の初期値を待ち、「進め」= 1)と、【フェーズ 4】(フェーズ p の全 writer を待ち、「進め」= p + 2)で使う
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
    constexpr uint32_t receive_0_cb = 27;  // 受け取る場所 0 の CB の番号
    constexpr uint32_t receive_1_cb = 28;  // 受け取る場所 1 の CB の番号

    // ---- コンパイル時引数(ホストの【3b-4】writer_compile_args の順番)
    constexpr uint32_t tiles_per_core_x = get_compile_time_arg_val(0);  // 塊の幅の最大値(TX)
    constexpr uint32_t tiles_per_core_y = get_compile_time_arg_val(1);  // 塊の高さの最大値(TY)
    constexpr uint32_t tiles_x = get_compile_time_arg_val(2);  // 格子の横のタイルの数(TXall)
    constexpr uint32_t tiles_y = get_compile_time_arg_val(3);  // 格子の縦のタイルの数(TYall)
    constexpr uint32_t cores_used_x = get_compile_time_arg_val(4);  // 使うコアの横の数(CX)
    constexpr uint32_t cores_used_y = get_compile_time_arg_val(5);  // 使うコアの縦の数(CY)
    constexpr uint32_t levels = get_compile_time_arg_val(6);        // フェーズの段の数(h)
    constexpr uint32_t halo_tiles = get_compile_time_arg_val(7);    // のりしろの幅(HT)
    constexpr auto output_args = TensorAccessorArgs<8>();  // 出力のバッファの置き方(コンパイル時引数の 8 番から)
    constexpr uint32_t area_width = tiles_per_core_x + 2 * halo_tiles;  // 計算する場所の横のタイルの数(TX + 2HT)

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
    // (29 から全コアの NoC 座標が続く。【フェーズ 2】(送る相手)と【フェーズ 4】(まとめ役が配る先)で読む)
    const uint32_t iterations = get_common_arg_val<uint32_t>(0);  // 反復回数(共通の実行時引数 0)
    // 塊から格子の端までのタイルの数(余白。reader と同じ式。範囲を格子の中に切り詰めるのに使う。2026-12-14)
    const uint32_t west_room = core_x * tiles_per_core_x;
    const uint32_t east_room = tiles_x - core_x * tiles_per_core_x - block_tiles_x;
    const uint32_t north_room = core_y * tiles_per_core_y;
    const uint32_t south_room = tiles_y - core_y * tiles_per_core_y - block_tiles_y;

    // ---- アドレスと、まとめ役か
    const uint32_t area_a_addr = get_write_ptr(area_a_cb);  // 計算する場所 A の L1 アドレス(全コアで同じ)
    const uint32_t area_b_addr = get_write_ptr(area_b_cb);  // 計算する場所 B
    const uint32_t receive_addrs[2] = {get_write_ptr(receive_0_cb), get_write_ptr(receive_1_cb)};  // 受け取る場所 0・1(全コアで同じなので、相手の場所もこのアドレス)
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

// ---------------------------------------------------------------- 【フェーズ】p = 0 〜 P − 1
    uint32_t completed_levels = 0;  // ここまでに終えた段の数(全体の段 t = completed_levels + 1 が奇数なら B に書き、偶数なら A に書く。reader の読む場所の逆)
    uint32_t last_written_addr = area_a_addr;  // いちばん最近の段で書いた場所(フェーズの終わりに、ここから隣へ送る)
    for (uint32_t phase = 0; phase < phase_count; phase++) {
        const uint32_t phase_levels = (phase + 1 == phase_count) ? last_phase_levels : levels;  // このフェーズの段の数 h_p
// ---- 【フェーズ 1】段 s = 1 〜 h_p:計算する範囲のタイルごとに、結果を書く場所に書く
//      - 範囲と順番は reader の【フェーズ 3b】と同じ。結果を待ち(cb_wait_front)、書く場所のタイル (ax, ay) に自分の L1 への NoC で写し、
//        書き込みが出ていったら(noc_async_writes_flushed)pop する(reference_writer.cpp の【反復 1】と同じ)
//      - s < h_p なら:書き終わるのを待ち(noc_async_write_barrier)、合図の CB に 1 つ push する。後:reader が段 s + 1 を作り始める
        for (uint32_t level = 1; level <= phase_levels; level++) {
            const uint32_t write_addr = (completed_levels % 2 == 0) ? area_b_addr : area_a_addr;  // この段で書く場所
            const uint32_t margin = (phase_levels - level + 31) / 32;  // m
            const uint32_t first_x = halo_tiles - (margin < west_room ? margin : west_room);  // reader と同じ式(格子の中に切り詰める)
            const uint32_t end_x = halo_tiles + block_tiles_x + (margin < east_room ? margin : east_room);
            const uint32_t first_y = halo_tiles - (margin < north_room ? margin : north_room);
            const uint32_t end_y = halo_tiles + block_tiles_y + (margin < south_room ? margin : south_room);
            for (uint32_t area_y = first_y; area_y < end_y; area_y++) {
                for (uint32_t area_x = first_x; area_x < end_x; area_x++) {
                    TIMER_START(time_wait_start);
                    cb_wait_front(result_cb, 1);  // compute の結果のタイルを待つ
                    TIMER_ADD(time_result_wait, time_wait_start);  // 結果の待ち(reader・compute が遅いと長くなる)
                    TIMER_START(time_copy_start);
                    const uint32_t destination = write_addr + (area_y * area_width + area_x) * 2048;  // 書く場所のタイル (ax, ay) の L1 アドレス
                    noc_async_write(get_read_ptr(result_cb), my_noc_base + destination, 2048);  // 自分の L1 の中で 2048 バイト写す
                    noc_async_writes_flushed();  // 結果の CB から読み出し終わるのを待つ(終わる前に pop すると、compute が次の結果で上書きしてしまう)
                    cb_pop_front(result_cb, 1);  // 結果の CB を compute に返す
                    TIMER_ADD(time_copy, time_copy_start);  // 書く場所に写す
                }
            }
            TIMER_START(time_stage_end_start);
            noc_async_write_barrier();  // この段の全部が書く場所に届くまで待つ
            if (level < phase_levels) {
                cb_reserve_back(signal_cb, 1);  // 合図を出す(中身は使わない。reader が pop するまで次は出さないが、reader は段 s + 1 を作る前に pop するので待たない)
                cb_push_back(signal_cb, 1);
            }
            TIMER_ADD(time_stage_end, time_stage_end_start);  // 段の書き終わりの待ちと合図
            last_written_addr = write_addr;
            completed_levels++;
        }

        if (phase + 1 < phase_count) {  // 最後のフェーズのあとは、送ることも同期もしない
// ---- 【フェーズ 2】隣へ帯と角を送る(SPEC.md の 8.9 の表。halo_unit "tile"、corner_route "direct")
//      - 送る元:最後の段を書いた場所の、塊の部分(塊のタイル (tx, ty) は (HT + tx, HT + ty))。送る先:相手の受け取る場所 (p + 1) mod 2
//      - 送る前に、フェーズ 1 の書き込みが終わっていること(上の noc_async_write_barrier で済んでいる)
            TIMER_START(time_send_start);
            const uint32_t receive_addr = receive_addrs[(phase + 1) % 2];
            // 送る相手(2026-12-14 に、隣 8 つに帯と角を送る形から書き直した。h が塊より大きいと、のりしろが隣の隣のコアまで届くため):
            //   自分以外の全コア (ti, tj) のうち、相手の枠(相手の塊のまわり HT タイル)に自分の塊がかかるもの。かかるタイル (gx, gy)(格子全体の座標)を、
            //   相手の受け取る場所の receive_index(相手の A の形の座標 (gx − (ti × TX − HT), gy − (tj × TY − HT)))に送る。h = 1 なら角(斜め)は送らない。
            //   h ≤ H なら、前の作り(北・南・西・東・斜めの隣に、塊の端の HT 行・列と角)と同じタイルを同じ場所に送る
            const int32_t my_first_x = static_cast<int32_t>(core_x * tiles_per_core_x);  // 自分の塊の左上のタイル(格子全体の座標)
            const int32_t my_first_y = static_cast<int32_t>(core_y * tiles_per_core_y);
            for (uint32_t target_y = 0; target_y < cores_used_y; target_y++) {
                for (uint32_t target_x = 0; target_x < cores_used_x; target_x++) {
                    if (target_x == core_x && target_y == core_y) {
                        continue;  // 自分には送らない
                    }
                    const int32_t target_first_x = static_cast<int32_t>(target_x * tiles_per_core_x);  // 相手の塊の左上のタイル
                    const int32_t target_first_y = static_cast<int32_t>(target_y * tiles_per_core_y);
                    const int32_t target_block_x = (static_cast<int32_t>(tiles_x) - target_first_x < static_cast<int32_t>(tiles_per_core_x)) ? static_cast<int32_t>(tiles_x) - target_first_x : static_cast<int32_t>(tiles_per_core_x);  // 相手の塊の横のタイルの数
                    const int32_t target_block_y = (static_cast<int32_t>(tiles_y) - target_first_y < static_cast<int32_t>(tiles_per_core_y)) ? static_cast<int32_t>(tiles_y) - target_first_y : static_cast<int32_t>(tiles_per_core_y);
                    const int32_t frame_first_x = target_first_x - static_cast<int32_t>(halo_tiles);  // 相手の計算する場所のタイル (0, 0) の格子全体の座標
                    const int32_t frame_first_y = target_first_y - static_cast<int32_t>(halo_tiles);
                    // 相手の枠 [frame_first, frame_first + 2HT + 相手の塊) と、自分の塊 [my_first, my_first + 自分の塊) の重なり
                    const int32_t frame_end_x = frame_first_x + 2 * static_cast<int32_t>(halo_tiles) + target_block_x;
                    const int32_t frame_end_y = frame_first_y + 2 * static_cast<int32_t>(halo_tiles) + target_block_y;
                    const int32_t first_x = (frame_first_x > my_first_x) ? frame_first_x : my_first_x;
                    const int32_t first_y = (frame_first_y > my_first_y) ? frame_first_y : my_first_y;
                    const int32_t end_x = (frame_end_x < my_first_x + static_cast<int32_t>(block_tiles_x)) ? frame_end_x : my_first_x + static_cast<int32_t>(block_tiles_x);
                    const int32_t end_y = (frame_end_y < my_first_y + static_cast<int32_t>(block_tiles_y)) ? frame_end_y : my_first_y + static_cast<int32_t>(block_tiles_y);
                    if (first_x >= end_x || first_y >= end_y) {
                        continue;  // 重ならない(この相手には送らない)
                    }
                    const uint32_t target_noc_x = get_arg_val<uint32_t>(29 + (target_y * cores_used_x + target_x) * 2);      // 相手の NoC 座標
                    const uint32_t target_noc_y = get_arg_val<uint32_t>(29 + (target_y * cores_used_x + target_x) * 2 + 1);
                    for (int32_t grid_y = first_y; grid_y < end_y; grid_y++) {
                        for (int32_t grid_x = first_x; grid_x < end_x; grid_x++) {
                            const uint32_t target_area_x = static_cast<uint32_t>(grid_x - frame_first_x);  // 相手の計算する場所の中の座標
                            const uint32_t target_area_y = static_cast<uint32_t>(grid_y - frame_first_y);
                            const bool outer_x = target_area_x < halo_tiles || target_area_x >= halo_tiles + static_cast<uint32_t>(target_block_x);
                            const bool outer_y = target_area_y < halo_tiles || target_area_y >= halo_tiles + static_cast<uint32_t>(target_block_y);
                            if (outer_x && outer_y && levels < 2) {
                                continue;  // 角は h ≥ 2 のときだけ
                            }
                            const uint32_t source = last_written_addr + ((static_cast<uint32_t>(grid_y - my_first_y) + halo_tiles) * area_width + static_cast<uint32_t>(grid_x - my_first_x) + halo_tiles) * 2048;  // 自分の計算する場所のタイル
                            const uint32_t index = receive_index(target_area_x, target_area_y, static_cast<uint32_t>(target_block_x), static_cast<uint32_t>(target_block_y), halo_tiles, tiles_per_core_x, tiles_per_core_y);
                            noc_async_write(source, get_noc_addr(target_noc_x, target_noc_y, receive_addr + index * 2048), 2048);
                        }
                    }
                }
            }
// ---- 【フェーズ 3】送り終わるのを待ってから、コア (0, 0) の「着いた」を +1 して、届くのを待つ(reference_writer.cpp の【反復 2】と同じ)
//      (送り終わる前に +1 すると、隣が届いていない受け取る場所を写してしまう)
            noc_async_write_barrier();
            TIMER_ADD(time_send, time_send_start);  // 隣へ帯と角を送る(送り終わるまで)
            TIMER_START(time_arrive_start);
            noc_semaphore_inc(arrive_noc_address, 1);
            noc_async_atomic_barrier();
            TIMER_ADD(time_arrive, time_arrive_start);  // 「着いた」の +1
// ---- 【フェーズ 4】(まとめ役だけ)「着いた」≥ (p + 2) × コアの数 を待ち、「進め」= p + 2 を全コアに配る(distribute_proceed。reference の【反復 3】と同じ)
//      - 目標は、最初の同期の分(コアの数)とフェーズ 0〜p の分(コアの数 × (p + 1))。後:各コアの reader が、フェーズ p + 1 を始める(「進め」≥ p + 2 を待っている)
            TIMER_START(time_coordinator_start);
            if (is_coordinator) {
                distribute_proceed(arrive_address, (phase + 2) * core_count, proceed_address, phase + 2, core_count);  // 初期値の分 + フェーズ 0〜p の分(コアの数 × (p + 2))を待ち、「進め」= p + 2
            }
            TIMER_ADD(time_coordinator, time_coordinator_start);  // まとめ役の待ちと配る処理(まとめ役以外は 0 に近い)
        }
    }

    TIMER_START(time_dram_start);
// ---------------------------------------------------------------- 【終わり】最後の結果の塊を DRAM に書く
//      - 最後の段の書き込みは、上の noc_async_write_barrier で終わっている
//      - 最後の結果がある場所:反復回数が偶数なら A、奇数なら B(反復 0 回なら初期値のまま = A。last_written_addr と同じ)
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
