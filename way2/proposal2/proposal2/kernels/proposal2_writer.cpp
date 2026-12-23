// ==== proposal2(2026-12-22):このファイルは proposal2 と同じ(名前だけ違う。違うのは compute とホスト) ====
// proposal2(提案手法 2:proposal1-and-3 から全コアの同期をなくし、処理を重ねたもの)の writer カーネル(2026-12-20 に proposal1-and-3 から作り直した)
//   ../../../proposal1-and-3/proposal1_and_3/kernels/proposal1_and_3_writer.cpp(proposal1_A の writer と同じもの)を写したもの。SPEC.md は ../../../proposal1_sim/SPEC.md
//   ==== proposal2_machine_time の計測用:../../proposal2/proposal2/ の writer と同じ(測った値の番号だけ違う) ====
//
// proposal2 の writer カーネル。全コアが同じファイルを使う(まとめ役はない)
//
// 役割:結果を書く係と、隣へ送る係。
//   compute の結果のタイルを、書く場所(A か B)の同じ位置に書く。段の終わりに reader へ合図を出す。
//   次のフェーズがあるなら、フェーズの最後の段で、隣が次のフェーズで使う帯と角を、隣の受け取る場所に送り、送り終えたら相手ごとに「届いた」を +1 する(send_halo)。
//   最後のフェーズのあと、塊を DRAM に書く。
//   proposal1-and-3 と違うのは、全コアの同期をなくしたところ(proposal2):
//     - 「着いた」「進め」とまとめ役をなくし、送った相手の「届いた」(受け取る場所 0・1 ごと)を +1 する
//     - フェーズの最後の段で、送るタイルを先に書き(回 0。reader と同じ順番)、書き終えたらすぐ送る(残りのタイルの計算と重なる)。
//       ただし、フェーズ p ≥ 1 の段 1 が最後の段を兼ねる(h = 1)ときは、内側を先にするので、段を書き終えてから送る
//     - 段の合図を、フェーズの境目でも出す(reader が、前のフェーズの最後の段の書き終わりを確かめる。proposal1-and-3 では全コアの同期が代わりをしていた)
// 流れ(kernel_main の中に同じ【 】の印を付ける):
//   【初期設定】引数を受け取る
//   【フェーズ】p = 0 〜 P − 1、段 s = 1 〜 h_p:
//     1. 計算する範囲のタイルを、回 0 → 回 1 の順に(stage_order・tile_pass。reader と同じ)、結果を書く場所に書く。
//        次のフェーズがあるフェーズの最後の段では、送るタイル(回 0)を書き終えたら、隣へ帯と角を送り、相手の「届いた」を +1 する(段 1 が最後の段を兼ねるときは段の終わりに)
//     2. 書き終わるのを待ち、(最後のフェーズの最後の段でなければ)reader へ合図を出す
//   【終わり】最後の結果の塊を DRAM に書く
//
// ==== コンパイル時引数(SPEC.md の 8.11) ====
//   0 TX、1 TY、2 TXall、3 TYall、4 CX、5 CY、6 h、7 HT、8〜 出力のバッファの置き方(TensorAccessorArgs)
// ==== 実行時引数 ====
//   0 出力のアドレス、1 このコアの列 i、2 行 j、3 塊の実際の横のタイルの数 bx、4 縦 by、5〜8 北・南・西・東に隣があるか、9・10 受け取る場所 0・1 の「届いた」の ID(proposal2)、
//   11・12 使わない、13〜28 隣 8 つの NoC 座標(北・南・西・東・北西・北東・南西・南東の順に x・y。ない隣は 0)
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


// ---------------------------------------------------------------- 段の中の順番(proposal2 だけ。reader と同じ式。説明は reader の同じ名前の関数を見る)
constexpr uint32_t order_plain = 0;        // 順番を変えない(回 0 で全部)
constexpr uint32_t order_inner_first = 1;  // 回 0 = のりしろの要らないタイル、回 1 = 残り(フェーズ p ≥ 1 の段 1)
constexpr uint32_t order_send_first = 2;   // 回 0 = 隣へ送るタイル、回 1 = 残り(次のフェーズがあるフェーズの最後の段)

// stage_order:フェーズ phase の段 level の順番の種類(reader と同じ式)
uint32_t stage_order(uint32_t phase, uint32_t level, uint32_t phase_levels, uint32_t phase_count) {
    if (phase >= 1 && level == 1) {
        return order_inner_first;
    }
    if (level == phase_levels && phase + 1 < phase_count) {
        return order_send_first;
    }
    return order_plain;
}

// tile_pass:計算する場所のタイル (ax, ay) を、回 0・回 1 のどちらで回るか(reader と同じ式)
uint32_t tile_pass(uint32_t order, uint32_t area_x, uint32_t area_y, uint32_t block_tiles_x, uint32_t block_tiles_y, uint32_t halo_tiles, uint32_t west_room, uint32_t east_room, uint32_t north_room, uint32_t south_room) {
    const bool inside_block = area_x >= halo_tiles && area_x < halo_tiles + block_tiles_x && area_y >= halo_tiles && area_y < halo_tiles + block_tiles_y;
    if (order == order_inner_first) {
        const bool needs_halo = !inside_block || (area_x == halo_tiles && west_room > 0) || (area_x + 1 == halo_tiles + block_tiles_x && east_room > 0) ||
                                (area_y == halo_tiles && north_room > 0) || (area_y + 1 == halo_tiles + block_tiles_y && south_room > 0);
        return needs_halo ? 1 : 0;
    }
    if (order == order_send_first) {
        const bool sent = inside_block && ((area_x < 2 * halo_tiles && west_room > 0) || (area_x >= block_tiles_x && east_room > 0) ||
                                           (area_y < 2 * halo_tiles && north_room > 0) || (area_y >= block_tiles_y && south_room > 0));
        return sent ? 0 : 1;
    }
    return 0;
}

// send_halo:隣が次のフェーズで使う帯と角を、相手の受け取る場所 receive_addr に送り、送り終えたら相手の「届いた」(arrived_address)を +1 する(SPEC.md の 8.9 の表。halo_unit "tile"、corner_route "direct")
// 方法:送る相手は、自分以外の全コア (ti, tj) のうち、相手の枠(相手の塊のまわり HT タイル)に自分の塊がかかるもの(proposal1-and-3 の【フェーズ 2】と同じ)。
//   かかるタイル (gx, gy)(格子全体の座標)を、相手の受け取る場所の receive_index(相手の A の形の座標 (gx − (ti × TX − HT), gy − (tj × TY − HT)))に送る。h = 1 なら角(斜め)は送らない。
//   全部送ってから書き込みが届くのを待ち(noc_async_write_barrier)、送った相手(h = 1 なら斜めの相手を除く。ホストが数えた相手の数と同じ決まり)の「届いた」を +1 する
//   source_addr は、送るタイルを書いた場所(この段で書く場所)。送るタイルは、そこに書き終わっていること
// 位置づけ:【フェーズ 1】で、送るタイル(回 0)を書き終えたとき(order_send_first)か、段を書き終えたとき(段 1 が最後の段を兼ねるとき)に呼ぶ
void send_halo(uint32_t source_addr, uint32_t receive_addr, uint32_t arrived_address, uint32_t core_x, uint32_t core_y, uint32_t block_tiles_x, uint32_t block_tiles_y,
               uint32_t tiles_per_core_x, uint32_t tiles_per_core_y, uint32_t tiles_x, uint32_t tiles_y, uint32_t cores_used_x, uint32_t cores_used_y, uint32_t halo_tiles, uint32_t levels, uint32_t area_width) {
    const int32_t my_first_x = static_cast<int32_t>(core_x * tiles_per_core_x);  // 自分の塊の左上のタイル(格子全体の座標)
    const int32_t my_first_y = static_cast<int32_t>(core_y * tiles_per_core_y);
    for (uint32_t round = 0; round < 2; round++) {  // 回 0:送る。回 1:書き込みが届いてから、同じ相手の「届いた」を +1 する
        if (round == 1) {
            noc_async_write_barrier();  // 送った書き込みが、全部届くのを待つ(届く前に +1 すると、相手が届いていない受け取る場所を写してしまう)
        }
        for (uint32_t target_y = 0; target_y < cores_used_y; target_y++) {
            for (uint32_t target_x = 0; target_x < cores_used_x; target_x++) {
                if (target_x == core_x && target_y == core_y) {
                    continue;  // 自分には送らない
                }
                if (levels < 2 && target_x != core_x && target_y != core_y) {
                    continue;  // h = 1 では、斜めの相手には何も送らない(角は要らない)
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
                if (round == 1) {
                    noc_semaphore_inc(get_noc_addr(target_noc_x, target_noc_y, arrived_address), 1);  // 相手の「届いた」を +1
                    continue;
                }
                for (int32_t grid_y = first_y; grid_y < end_y; grid_y++) {
                    for (int32_t grid_x = first_x; grid_x < end_x; grid_x++) {
                        const uint32_t target_area_x = static_cast<uint32_t>(grid_x - frame_first_x);  // 相手の計算する場所の中の座標
                        const uint32_t target_area_y = static_cast<uint32_t>(grid_y - frame_first_y);
                        const bool outer_x = target_area_x < halo_tiles || target_area_x >= halo_tiles + static_cast<uint32_t>(target_block_x);
                        const bool outer_y = target_area_y < halo_tiles || target_area_y >= halo_tiles + static_cast<uint32_t>(target_block_y);
                        if (outer_x && outer_y && levels < 2) {
                            continue;  // 角は h ≥ 2 のときだけ
                        }
                        const uint32_t source = source_addr + ((static_cast<uint32_t>(grid_y - my_first_y) + halo_tiles) * area_width + static_cast<uint32_t>(grid_x - my_first_x) + halo_tiles) * 2048;  // 自分の計算する場所のタイル
                        const uint32_t index = receive_index(target_area_x, target_area_y, static_cast<uint32_t>(target_block_x), static_cast<uint32_t>(target_block_y), halo_tiles, tiles_per_core_x, tiles_per_core_y);
                        noc_async_write(source, get_noc_addr(target_noc_x, target_noc_y, receive_addr + index * 2048), 2048);
                    }
                }
            }
        }
    }
    noc_async_atomic_barrier();  // 「届いた」の +1 が、全部届くのを待つ
}

// ================================================================ kernel_main
// kernel_main:結果を書く場所に書き、段の終わりに合図、フェーズの最後の段で隣へ送る(全コアの同期はしない)。最後に塊を DRAM に書く
// 方法:手順はファイルの先頭の「流れ」のとおり。タイルを回る順番は reader・compute と同じにする
void kernel_main() {
#if defined(MEASURE_TIME)
    const uint64_t time_kernel_start = timer_now64();  // 全体の始まり
    uint64_t time_init_signal = 0, time_send = 0, time_arrive = 0, time_coordinator = 0, time_result_wait = 0, time_copy = 0, time_frame = 0, time_stage_end = 0, time_dram_write = 0;  // 区間ごとのサイクル数の合計
#endif

// ---------------------------------------------------------------- 【初期設定】引数を受け取る
//      - コンパイル時引数・実行時引数・共通の実行時引数(反復回数)を読む。出力のバッファの書き方(TensorAccessor)を作る
//      - A・B・受け取る場所 0・1 の L1 アドレス、「届いた」の L1 アドレス(相手の「届いた」も同じアドレス)、自分の NoC 座標を求める
//      - フェーズの数 P と最後のフェーズの段の数 h_last を、reader と同じ式で求める
    constexpr uint32_t stamps_cb = 5;    // 印の場所の CB の番号(writer → reader。2026-12-23 から。reader の説明を見る)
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
    const uint32_t semaphore_arrived_0_id = get_arg_val<uint32_t>(9);   // 受け取る場所 0 の「届いた」のセマフォの ID(proposal2)
    const uint32_t semaphore_arrived_1_id = get_arg_val<uint32_t>(10);  // 受け取る場所 1 の「届いた」のセマフォの ID(proposal2)
    // (29 から全コアの NoC 座標が続く。send_halo(送る相手)で読む)
    const uint32_t iterations = get_common_arg_val<uint32_t>(0);  // 反復回数(共通の実行時引数 0)
    // 塊から格子の端までのタイルの数(余白。reader と同じ式。範囲を格子の中に切り詰めるのに使う。2026-12-14)
    const uint32_t west_room = core_x * tiles_per_core_x;
    const uint32_t east_room = tiles_x - core_x * tiles_per_core_x - block_tiles_x;
    const uint32_t north_room = core_y * tiles_per_core_y;
    const uint32_t south_room = tiles_y - core_y * tiles_per_core_y - block_tiles_y;

    // ---- アドレス
    const uint32_t area_a_addr = get_write_ptr(area_a_cb);  // 計算する場所 A の L1 アドレス(全コアで同じ)
    const uint32_t area_b_addr = get_write_ptr(area_b_cb);  // 計算する場所 B
    const uint32_t receive_addrs[2] = {get_write_ptr(receive_0_cb), get_write_ptr(receive_1_cb)};  // 受け取る場所 0・1(全コアで同じなので、相手の場所もこのアドレス)
    const uint32_t arrived_addresses[2] = {get_semaphore(semaphore_arrived_0_id), get_semaphore(semaphore_arrived_1_id)};  // 受け取る場所 0・1 の「届いた」の L1 アドレス(全コアで同じなので、相手のものもこのアドレス)
    const uint64_t my_noc_base = get_noc_addr(my_x[noc_index], my_y[noc_index], 0);  // 自分の L1 の NoC アドレスの土台(L1 のアドレスを足して使う)
    const auto output_accessor = TensorAccessor(output_args, output_address, 2048);  // 出力のバッファの書き方
    // フェーズの数 P と、最後のフェーズの段の数(reader・compute と同じ式)
    const uint32_t phase_count = (iterations + levels - 1) / levels;
    const uint32_t last_phase_levels = iterations - (phase_count - 1) * levels;  // P = 0 のときは使わない

    volatile tt_l1_ptr uint32_t* stamps = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(stamps_cb));  // 印(0 にするのは reader)
    constexpr uint32_t stamps_done = area_width * (tiles_per_core_y + 2 * halo_tiles);  // 「書き終えた段の数」の位置(= 計算する場所のタイルの数)

// ---------------------------------------------------------------- 【フェーズ】p = 0 〜 P − 1
    uint32_t completed_levels = 0;  // ここまでに終えた段の数(全体の段 t = completed_levels + 1 が奇数なら B に書き、偶数なら A に書く。reader の読む場所の逆)
    for (uint32_t phase = 0; phase < phase_count; phase++) {
        const uint32_t phase_levels = (phase + 1 == phase_count) ? last_phase_levels : levels;  // このフェーズの段の数 h_p
// ---- 【フェーズ 1】段 s = 1 〜 h_p:計算する範囲のタイルを、回 0 → 回 1 の順に(reader と同じ)、結果を書く場所に書く
//      - 範囲は reader の【フェーズ 3b】と同じ。結果を待ち(cb_wait_front)、書く場所のタイル (ax, ay) に自分の L1 への NoC で写し、
//        書き込みが出ていったら(noc_async_writes_flushed)pop する(reference_writer.cpp の【反復 1】と同じ)
//      - 次のフェーズがあるフェーズの最後の段:送るタイル(回 0)を書き終えたら、書き込みが届くのを待って、隣へ帯と角を送り、相手の「届いた」を +1 する(send_halo)。
//        送る先は相手の受け取る場所 (p + 1) mod 2 と、その「届いた」。段 1 が最後の段を兼ねる(order_inner_first)ときは、段を書き終えてから送る
// ---- 【フェーズ 2】書き終わるのを待ち、「この段を全部書き終えた」印を付ける。reader は、これを待たずに、タイルごとの印を見て次の段(次のフェーズの段 1 も)を作り始めている(2026-12-23 から)
        for (uint32_t level = 1; level <= phase_levels; level++) {
            const uint32_t write_addr = (completed_levels % 2 == 0) ? area_b_addr : area_a_addr;  // この段で書く場所
            const uint32_t margin = (phase_levels - level + 31) / 32;  // m
            const uint32_t first_x = halo_tiles - (margin < west_room ? margin : west_room);  // reader と同じ式(格子の中に切り詰める)
            const uint32_t end_x = halo_tiles + block_tiles_x + (margin < east_room ? margin : east_room);
            const uint32_t first_y = halo_tiles - (margin < north_room ? margin : north_room);
            const uint32_t end_y = halo_tiles + block_tiles_y + (margin < south_room ? margin : south_room);
            const uint32_t order = stage_order(phase, level, phase_levels, phase_count);  // この段の順番の種類(reader と同じ)
            const bool send_after_stage = (level == phase_levels && phase + 1 < phase_count);  // この段のあとに、隣へ送るか(次のフェーズがあるフェーズの最後の段)
            for (uint32_t pass = 0; pass < 2; pass++) {
                if (pass == 1 && order == order_send_first) {
                    // 送るタイル(回 0)を書き終えた:書き込みが届くのを待って、隣へ送る(残りのタイルの計算と重なる)
                    TIMER_START(time_send_start);
                    noc_async_write_barrier();
                    send_halo(write_addr, receive_addrs[(phase + 1) % 2], arrived_addresses[(phase + 1) % 2], core_x, core_y, block_tiles_x, block_tiles_y,
                              tiles_per_core_x, tiles_per_core_y, tiles_x, tiles_y, cores_used_x, cores_used_y, halo_tiles, levels, area_width);
                    TIMER_ADD(time_send, time_send_start);  // 隣へ帯と角を送り、相手の「届いた」を +1 する
                }
                for (uint32_t area_y = first_y; area_y < end_y; area_y++) {
                    for (uint32_t area_x = first_x; area_x < end_x; area_x++) {
                        if (tile_pass(order, area_x, area_y, block_tiles_x, block_tiles_y, halo_tiles, west_room, east_room, north_room, south_room) != pass) {
                            continue;  // この回ではないタイル
                        }
                        TIMER_START(time_wait_start);
                        cb_wait_front(result_cb, 1);  // compute の結果のタイルを待つ
                        TIMER_ADD(time_result_wait, time_wait_start);  // 結果の待ち(reader・compute が遅いと長くなる)
                        TIMER_START(time_copy_start);
                        const uint32_t destination = write_addr + (area_y * area_width + area_x) * 2048;  // 書く場所のタイル (ax, ay) の L1 アドレス
                        noc_async_write(get_read_ptr(result_cb), my_noc_base + destination, 2048);  // 自分の L1 の中で 2048 バイト写す
                        noc_async_write_barrier();   // 書く場所に届くのを待つ(2026-12-23:届いてから印を付ける。結果の CB からの読み出しも終わっている)
                        cb_pop_front(result_cb, 1);  // 結果の CB を compute に返す
                        stamps[area_y * area_width + area_x] = completed_levels + 1;  // 印:このタイルは、この段の結果になった(reader がすぐ次の段に使える)
                        TIMER_ADD(time_copy, time_copy_start);  // 書く場所に写す
                    }
                }
            }
            TIMER_START(time_stage_end_start);
            noc_async_write_barrier();  // この段の全部が書く場所に届くまで待つ
            TIMER_ADD(time_stage_end, time_stage_end_start);  // 段の書き終わりの待ちと合図
            if (send_after_stage && order != order_send_first) {
                // 段 1 が最後の段を兼ねる(h = 1 のフェーズ p ≥ 1):内側を先にしたので、段を書き終えてから送る
                TIMER_START(time_send_start);
                send_halo(write_addr, receive_addrs[(phase + 1) % 2], arrived_addresses[(phase + 1) % 2], core_x, core_y, block_tiles_x, block_tiles_y,
                          tiles_per_core_x, tiles_per_core_y, tiles_x, tiles_y, cores_used_x, cores_used_y, halo_tiles, levels, area_width);
                TIMER_ADD(time_send, time_send_start);  // 隣へ帯と角を送り、相手の「届いた」を +1 する
            }
            TIMER_START(time_signal_start);
            stamps[stamps_done] = completed_levels + 1;  // 印:この段を全部書き終えた(2026-12-23 から。前は合図の CB)
            TIMER_ADD(time_stage_end, time_signal_start);  // 段の書き終わりの待ちと合図
            completed_levels++;
        }
    }

    TIMER_START(time_dram_start);
// ---------------------------------------------------------------- 【終わり】最後の結果の塊を DRAM に書く
//      - 最後の段の書き込みは、上の noc_async_write_barrier で終わっている
//      - 最後の結果がある場所:反復回数が偶数なら A、奇数なら B(反復 0 回なら初期値のまま = A)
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
