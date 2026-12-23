// proposal2_diamond_b の reader カーネル(2026-12-21 に、作り直した proposal2 から作り直した)
//   ==== proposal2_diamond_machine_time の計測用:../../../proposal2_diamond/proposal2_diamond_B/proposal2_diamond_b/ の reader と同じ(測った値の番号だけ違う) ====
//   ../../../../proposal2/proposal2/kernels/proposal2_reader.cpp を写して、_B だけのところ(../../../DESIGN.md の _B の章)を足したもの。
//   足したところは、../../../../proposal1-and-3_diamond/proposal1-and-3_diamond_B/proposal1_and_3_diamond_b/kernels/proposal1_and_3_diamond_b_reader.cpp と同じ:
//     - のりしろの幅は HT ではなく M(h ≤ 32 では 1 で、proposal2 とまったく同じ動き)
//     - 【フェーズ 2】受け取る場所から写すのは、塊のまわり 1 タイル(枠)だけ
//     - 【フェーズ 3b】上向きの範囲は upward_margin(h_p > 32 の段 s ≥ 32 では塊より縮む)
//     - 【フェーズ 3】h_p > 32 なら、上向きのあとに、逆向き(段 33〜h_p)のタイルを同じ作り方で渡す
//   proposal1_and_3_diamond_b と違うのは、proposal2 と同じく全コアの同期をなくしたところ(下の「proposal1-and-3 と違うのは」)と、次の 2 つ:
//     - 逆向きの最初の段(段 33)の前は、writer の合図を待つ(writer が、端の帯を受け渡す相手と待ち合わせてから合図を出す。proposal1_and_3_diamond_b では「進め」を待っていた)
//     - 段の中の順番(stage_order・tile_pass):h_p > 32 のフェーズの最後の段は、逆向きの段 h_p。隣へ送るタイルは、塊の端の 1 列・1 行(proposal2 の HT 列・HT 行の代わり)
//   kernels/proposal2_diamond_b_region.h の式(sweep_range・plan_tile)は、compute・writer と同じものを使う
//
// proposal1 の reader カーネル。全コアが同じファイルを使う(SPEC.md の 8.5〜8.8・8.10)
//
// 役割:データを集める係。計算はしない。
//   初期値を DRAM から計算する場所 A(塊とのりしろ)に読む。フェーズ 1 からは、段 1 の途中で、相手ののりしろが届くのを待ち(「届いた」)、受け取る場所の帯と角をのりしろに写す。
//   段ごとに、計算する範囲のタイルについて、u と西隣・東隣のタイルを写し、北・南のタイルを作って compute に渡す。隣のコアの L1 は読まない(要る値は隣が送ってきて、自分の L1 にある)。
//   proposal1_A と違うのは、タイルの作り方(【初期設定 2】【フェーズ 3b】)だけ。proposal3_fix_buffered と同じ作り方(FPU を利用したタイル作成):
//     u・西隣・東隣はタイル丸ごと写す(東西にずらすのは compute の行列積)。北・南は、面の行(32 バイト)のかたまりを NoC で写して作る(1 枚に 8 回)
//   proposal1-and-3 と違うのは、全コアの同期をなくしたところ(proposal2):
//     - 「進め」を待たない。フェーズ p ≥ 1 の段 1 では、のりしろの要らない内側を先に作り(回 0)、そのあとで受け取る場所 p mod 2 の「届いた」を待ってのりしろを写し、残りを作る(回 1)
//     - フェーズの最後の段は、隣へ送るタイルを先に作る(回 0。writer が書き終えたらすぐ送る)
//     - writer の段の合図を、フェーズの境目でも待つ(前のフェーズの最後の段の書き終わりを確かめる。proposal1-and-3 では全コアの同期が代わりをしていた)
//     - 初期値を読んだあと、「着いた」を +1 しない(最初の同期もない。フェーズ 0 は自分で読んだ初期値だけを使う)
// 流れ(kernel_main の中に同じ【 】の印を付ける):
//   【初期設定 1】引数を受け取る
//   【初期設定 2】0.25 のタイルと行列 P・Pᵀ・Q・Qᵀ を compute に渡し、境界のタイルを読んでおく(proposal3_fix_buffered と同じ)
//   【初期設定 3】初期値を DRAM から、A の塊とのりしろ(格子の中のタイル全部)に読む
//   【フェーズ】p = 0 〜 P − 1:
//     段 s(上向きは 1 〜 h_p、h_p > 32 なら続けて逆向きの 33 〜 h_p):
//       a. (フェーズ 0 の段 1 を除いて)writer の合図を待つ
//       b. 計算する範囲のタイルを、回 0 → 回 1 の順に(stage_order・tile_pass)、u と西隣・東隣のタイルを写し、北・南のタイルを作って compute に渡す。
//          フェーズ p ≥ 1 の段 1 では、回 0 と回 1 の間で、受け取る場所 p mod 2 の「届いた」を待って、枠(塊のまわり 1 タイル)を読む場所ののりしろに写す
//
// ==== コンパイル時引数(SPEC.md の 8.11) ====
//   0 TX、1 TY、2 TXall、3 TYall、4 h、5 M(proposal1-and-3 の HT の場所)、6〜 入力のバッファの置き方、続けて 0.25 のバッファの置き方、定数のタイルのバッファの置き方(TensorAccessorArgs)
// ==== 実行時引数 ====
//   0 入力のアドレス、1 0.25 のアドレス、2 このコアの列 i、3 行 j、4 塊の実際の横のタイルの数 bx、5 縦 by、6〜9 北・南・西・東に隣があるか(2026-12-14 から使わない)、
//   10・11 受け取る場所 0・1 の「届いた」のセマフォの ID、12 のりしろを受け渡す相手の数(proposal2。proposal1-and-3 の「進め」「着いた」・コア (0, 0) の座標の場所)、13 使わない、
//   14〜 全コアの NoC 座標(使わない。proposal1-and-3 と同じ並び)
// ==== 共通の実行時引数 ====
//   0 反復回数(【手順 3c】の空の起動では 0)、1 時間の内訳を書く L1 の場所(MEASURE_TIME のときだけ使う)、2 定数のタイルのバッファのアドレス(行列と境界のタイル)

// ---------------------------------------------------------------- インクルード
// dataflow_api.h:データを動かすカーネルの関数(get_arg_val、CB、NoC の読み書き、セマフォ、TensorAccessor など)をまとめて使えるようにする
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "proposal2_diamond_b_region.h"  // proposal2_diamond_b だけの式(上向き・逆向きで計算するタイル。compute・writer と同じ式)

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

// receive_index:受け取る場所の中の、受け取る側の計算する場所のタイル (ax, ay) の番号(SPEC.md の 8.4 の並び。2026-12-14 に、のりしろが隣の隣まで届く h のために足した)
// 方法:(ax, ay) は受け取る側の A の形の座標(塊のタイル (tx, ty) が (HT + tx, HT + ty))。bx・by は受け取る側の塊の大きさ。
//   行が北の HT 行なら北の帯か北西・北東の角、南の HT 行なら南の帯か南西・南東の角、それ以外の行なら西か東の帯。帯・角の中は行優先(北・南の帯の行の幅は TX、ほかは HT)
// 位置づけ:writer は送る先の番号を、reader は写す元の番号を、この同じ式で求める(送る側と受け取る側でずれないように)
//   proposal2_diamond_b:いつも halo_tiles = 1 で呼び、(ax, ay) には枠(塊のまわり 1 タイル)の座標を渡す(受け取る場所は幅 1 の並び。【フェーズ 2】)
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

// ---------------------------------------------------------------- 段の中の順番(proposal2 から。writer と同じ式。2026-12-20)
constexpr uint32_t order_plain = 0;        // 順番を変えない(回 0 で全部。proposal1-and-3 と同じ)
constexpr uint32_t order_inner_first = 1;  // 回 0 = のりしろの要らないタイル、回 1 = 残り(フェーズ p ≥ 1 の段 1。回 1 の前に、のりしろが届くのを待って写す)
constexpr uint32_t order_send_first = 2;   // 回 0 = 隣へ送るタイル、回 1 = 残り(次のフェーズがあるフェーズの最後の段。writer は回 0 を書き終えたら送る)

// stage_order:フェーズ phase の段 level(向き down)の順番の種類
// 方法:フェーズ p ≥ 1 の段 1 なら order_inner_first(h = 1 で最後の段を兼ねても、のりしろを待つ方を先にする)、次のフェーズがあるフェーズの最後の段なら order_send_first、ほかは order_plain
//   proposal2_diamond_b:フェーズの最後の段は、h_p ≤ 32 なら上向きの段 h_p、h_p > 32 なら逆向きの段 h_p(上向きの段 h_p は order_plain)
// 位置づけ:reader の【フェーズ 3b】と writer の【フェーズ 1】で、段ごとに 1 回呼ぶ(両方で同じ順番にするため、同じ式を writer にも書いてある)
uint32_t stage_order(uint32_t phase, uint32_t level, uint32_t phase_levels, uint32_t phase_count, bool down) {
    if (phase >= 1 && level == 1) {
        return order_inner_first;
    }
    if (level == phase_levels && phase + 1 < phase_count && (down || phase_levels <= 32)) {
        return order_send_first;
    }
    return order_plain;
}

// tile_pass:計算する場所のタイル (ax, ay) を、回 0・回 1 のどちらで回るか
// 方法:order_inner_first では、のりしろが要るタイル(塊の外のタイルと、隣のコアがある側の塊の端の 1 列・1 行)を回 1 に。
//   order_send_first では、隣へ送るタイル(塊のうち、隣のコアがある側の端の 1 列・1 行。writer が送るタイルを必ず含む)を回 0 に。order_plain は全部回 0
//   proposal2_diamond_b:次のフェーズへ送るのは塊のまわり 1 タイル(枠)だけなので、送るタイルは端の 1 列・1 行(proposal2 では HT 列・HT 行)。halo_tiles は M(塊の左上が (M, M))
//   rooms は塊から格子の西・東・北・南の端までのタイルの数(0 ならその向きに隣のコアはない)
// 位置づけ:reader の【フェーズ 3b】と writer の【フェーズ 1】で、タイルごとに呼ぶ(両方で同じ順番にするため、同じ式を writer にも書いてある)
uint32_t tile_pass(uint32_t order, uint32_t area_x, uint32_t area_y, uint32_t block_tiles_x, uint32_t block_tiles_y, uint32_t halo_tiles, uint32_t west_room, uint32_t east_room, uint32_t north_room, uint32_t south_room) {
    const bool inside_block = area_x >= halo_tiles && area_x < halo_tiles + block_tiles_x && area_y >= halo_tiles && area_y < halo_tiles + block_tiles_y;
    if (order == order_inner_first) {
        const bool needs_halo = !inside_block || (area_x == halo_tiles && west_room > 0) || (area_x + 1 == halo_tiles + block_tiles_x && east_room > 0) ||
                                (area_y == halo_tiles && north_room > 0) || (area_y + 1 == halo_tiles + block_tiles_y && south_room > 0);
        return needs_halo ? 1 : 0;
    }
    if (order == order_send_first) {
        const bool sent = inside_block && ((area_x == halo_tiles && west_room > 0) || (area_x + 1 == halo_tiles + block_tiles_x && east_room > 0) ||
                                           (area_y == halo_tiles && north_room > 0) || (area_y + 1 == halo_tiles + block_tiles_y && south_room > 0));
        return sent ? 0 : 1;
    }
    return 0;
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
//      - A・B・受け取る場所 0・1 の L1 アドレス(get_write_ptr)、「届いた」の L1 アドレス(get_semaphore)、自分の NoC 座標(自分の L1 を NoC で読むのに使う)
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
    constexpr uint32_t receive_0_cb = 27;  // 受け取る場所 0 の CB の番号
    constexpr uint32_t receive_1_cb = 28;  // 受け取る場所 1 の CB の番号

    // ---- コンパイル時引数(ホストの【3b-4】reader_compile_args の順番)
    constexpr uint32_t tiles_per_core_x = get_compile_time_arg_val(0);  // 塊の幅の最大値(TX)
    constexpr uint32_t tiles_per_core_y = get_compile_time_arg_val(1);  // 塊の高さの最大値(TY)
    constexpr uint32_t tiles_x = get_compile_time_arg_val(2);  // 格子の横のタイルの数(TXall)
    constexpr uint32_t tiles_y = get_compile_time_arg_val(3);  // 格子の縦のタイルの数(TYall)
    constexpr uint32_t levels = get_compile_time_arg_val(4);   // フェーズの段の数(h)
    constexpr uint32_t halo_tiles = get_compile_time_arg_val(5);  // 塊のまわりに持つタイルの数(M。proposal1-and-3 の HT の代わり)
    constexpr auto input_args = TensorAccessorArgs<6>();  // 入力のバッファの置き方(コンパイル時引数の 6 番から)
    constexpr auto quarter_args = TensorAccessorArgs<input_args.next_compile_time_args_offset()>();  // 0.25 のバッファの置き方(入力の分のすぐ後ろから)
    constexpr auto constant_args = TensorAccessorArgs<quarter_args.next_compile_time_args_offset()>();  // 定数のタイルのバッファの置き方(0.25 の分のすぐ後ろから)
    constexpr uint32_t area_width = tiles_per_core_x + 2 * halo_tiles;   // 計算する場所の横のタイルの数(TX + 2M)
    constexpr uint32_t area_height = tiles_per_core_y + 2 * halo_tiles;  // 計算する場所の縦のタイルの数(TY + 2M)
    // 横・縦の分け方(plan_tile に渡す。使うコアの数 CX・CY は、ホストと同じ式 ⌈TXall ÷ TX⌉ で求める)
    constexpr Axis axis_x = {static_cast<int32_t>(tiles_per_core_x), static_cast<int32_t>(tiles_x), static_cast<int32_t>((tiles_x + tiles_per_core_x - 1) / tiles_per_core_x)};
    constexpr Axis axis_y = {static_cast<int32_t>(tiles_per_core_y), static_cast<int32_t>(tiles_y), static_cast<int32_t>((tiles_y + tiles_per_core_y - 1) / tiles_per_core_y)};

    // ---- 実行時引数(ホストの【3b-5】reader_args の順番)
    const uint32_t input_address = get_arg_val<uint32_t>(0);    // 入力のバッファのアドレス
    const uint32_t quarter_address = get_arg_val<uint32_t>(1);  // 0.25 のバッファのアドレス
    const uint32_t core_x = get_arg_val<uint32_t>(2);           // このコアの列 i
    const uint32_t core_y = get_arg_val<uint32_t>(3);           // このコアの行 j
    const uint32_t block_tiles_x = get_arg_val<uint32_t>(4);    // 塊の実際の横のタイルの数(bx)
    const uint32_t block_tiles_y = get_arg_val<uint32_t>(5);    // 塊の実際の縦のタイルの数(by)
    // 6〜9(北・南・西・東に隣があるか)は、2026-12-14 から使わない。h が塊より大きいと、のりしろが隣の隣のコアまで届くので、
    //   隣の有無ではなく、塊から格子の端までのタイルの数(余白)で、広げる範囲と写す範囲を決める
    const uint32_t west_room = core_x * tiles_per_core_x;                             // 塊の西の端から格子の西の端までのタイルの数(0 なら格子の西の端)
    const uint32_t east_room = tiles_x - core_x * tiles_per_core_x - block_tiles_x;   // 塊の東の端から格子の東の端まで
    const uint32_t north_room = core_y * tiles_per_core_y;                            // 北
    const uint32_t south_room = tiles_y - core_y * tiles_per_core_y - block_tiles_y;  // 南
    const uint32_t semaphore_arrived_0_id = get_arg_val<uint32_t>(10);  // 受け取る場所 0 の「届いた」のセマフォの ID(proposal2)
    const uint32_t semaphore_arrived_1_id = get_arg_val<uint32_t>(11);  // 受け取る場所 1 の「届いた」のセマフォの ID(proposal2)
    const uint32_t partner_count = get_arg_val<uint32_t>(12);  // のりしろを受け渡す相手の数(ホストが writer の送る相手と同じ決まりで数えた。proposal2。proposal2_diamond_b では塊のまわり 1 タイルの枠の相手)
    const uint32_t iterations = get_common_arg_val<uint32_t>(0);  // 反復回数(共通の実行時引数 0)
    const uint32_t constant_address = get_common_arg_val<uint32_t>(2);  // 定数のタイルのバッファのアドレス(共通の実行時引数 2)

    // ---- L1 アドレスなど
    const uint32_t area_a_addr = get_write_ptr(area_a_cb);  // 計算する場所 A の L1 アドレス(全コアで同じ)
    const uint32_t area_b_addr = get_write_ptr(area_b_cb);  // 計算する場所 B
    const uint32_t receive_addrs[2] = {get_write_ptr(receive_0_cb), get_write_ptr(receive_1_cb)};  // 受け取る場所 0・1
    // 受け取る場所 0・1 の「届いた」の L1 アドレス(相手の writer が、受け取る場所 q mod 2 に送り終えたら +1 する。proposal2)
    volatile tt_l1_ptr uint32_t* arrived_semaphores[2] = {reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(semaphore_arrived_0_id)),
                                                          reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(semaphore_arrived_1_id))};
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
// 後:フェーズ 0 を始める(proposal2 では最初の同期をしない。のりしろの初期値も自分で読むので、フェーズ 0 は自分の L1 だけで計算できる)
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

    TIMER_ADD(time_load, time_load_start);  // 初期値を DRAM から読む
// ---------------------------------------------------------------- 【フェーズ】p = 0 〜 P − 1
    uint32_t completed_levels = 0;  // 前のフェーズまでに終えた段の数(このフェーズの段 s は、全体の段 t = completed_levels + s。t が奇数なら A を読み、偶数なら B を読む)
    for (uint32_t phase = 0; phase < phase_count; phase++) {
        const uint32_t phase_levels = (phase + 1 == phase_count) ? last_phase_levels : levels;  // このフェーズの段の数 h_p
        // proposal2_diamond_b:向き down = 0 が上向き(段 1〜h_p)、down = 1 が逆向き(段 33〜h_p。h_p > 32 のときだけ)
        for (uint32_t down = 0; down < 2; down++) {
            const uint32_t sweep_first = down ? 33 : 1;  // この向きの最初の段
            if (sweep_first > phase_levels) {
                break;  // 逆向きはない(h_p ≤ 32)
            }
// ---- 【フェーズ 3】段 s(上向きは 1 〜 h_p、逆向きは 33 〜 h_p)
            for (uint32_t level = sweep_first; level <= phase_levels; level++) {
// ---- 【フェーズ 3a】(フェーズ 0 の段 1 を除いて)writer の合図を待って pop する(writer が前の段の結果を全部書き終えた印。これがないと、まだ書かれていないタイルを読んでしまう)
//      proposal2 では、フェーズの境目(段 1)でも待つ(proposal1-and-3 では、全コアの同期が、自分の writer の書き終わりも確かめていた)
//      proposal2_diamond_b:逆向きの最初の段(段 33)の前の合図は、writer が、上向きを書き終え、端の帯を受け渡す相手と待ち合わせてから出す(隣の塊の端の帯が、A・B ののりしろに届いている)
                if (level >= 2 || phase >= 1) {
                    TIMER_START(time_signal_start);
                    cb_wait_front(signal_cb, 1);
                    TIMER_ADD(time_signal, time_signal_start);  // writer の段の合図の待ち
                    cb_pop_front(signal_cb, 1);
                }
// ---- 【フェーズ 3b】計算する範囲のタイルごとに、u と西隣・東隣のタイルを写し、北・南のタイルを作って compute に渡す(SPEC.md の 8.6・8.7)
//      - 順番(proposal2):回 0 → 回 1(stage_order・tile_pass。範囲の中で、回ごとに行優先)。compute は数だけ数えるので変わらない
//      - 範囲(proposal2_diamond_b_region.h の sweep_range。行優先(北から、各行は西から)):
//          上向き:塊を upward_margin(s, h_p) タイル広げた(負なら縮めた)長方形を、格子の中に切り詰めたもの。h_p ≤ 32 なら proposal2 と同じ(⌈(h_p − s) ÷ 32⌉)
//          逆向き:計算する場所の全部(塊のまわり M タイル)を格子の中に切り詰めたもののうち、plan_tile が計算すると決めたタイル(タイルを持つ塊の正しい範囲に入りきらないもの)
//      - タイルの作り方(FPU を利用したタイル作成。proposal3_fix_buffered と同じ):5 つの CB(u・西隣・東隣・北・南。2 ページずつ)の空きを待ち、NoC で写して、読み終わるのを待って push する
//        u・西隣・東隣:タイル丸ごと(2048 バイト)写す。北・南:面 f の行 r はタイルの先頭から f × 512 + r × 32 バイト目なので、行のかたまりを写して作る(1 枚に 8 回)
//          北(各点に 1 つ北の値):面 f の行 1〜15 ← T の面 f の行 0〜14(480 バイト)、面 2・3 の行 0 ← T の面 0・1 の行 15、面 0・1 の行 0 ← 上のタイルの面 2・3 の行 15
//          南(各点に 1 つ南の値):面 f の行 0〜14 ← T の面 f の行 1〜15(480 バイト)、面 0・1 の行 15 ← T の面 2・3 の行 0、面 2・3 の行 15 ← 下のタイルの面 0・1 の行 0
//        隣のタイルの写し元(neighbor_kind):読む場所のタイルならそのタイル(自分の L1)、格子の外なら境界のタイル(西は全部 1.0、ほかは全部 0)、計算する場所の外なら全部 0 のタイル
                const uint32_t read_addr = ((completed_levels + level - 1) % 2 == 0) ? area_a_addr : area_b_addr;  // この段で読む場所(全体の段 t が奇数なら A)
                const int32_t margin = down ? static_cast<int32_t>(halo_tiles) : upward_margin(level, phase_levels);  // 範囲を塊から広げるタイルの数(負なら縮める)
                uint32_t first_x, end_x, first_y, end_y;  // 範囲 [first, end)(計算する場所の中の座標)
                sweep_range(margin, halo_tiles, block_tiles_x, west_room, east_room, first_x, end_x);
                sweep_range(margin, halo_tiles, block_tiles_y, north_room, south_room, first_y, end_y);
                const uint32_t order = stage_order(phase, level, phase_levels, phase_count, down != 0);  // この段の順番の種類(proposal2)
                for (uint32_t pass = 0; pass < 2; pass++) {
                    if (pass == 1 && order == order_inner_first) {
// ---- 【フェーズ 2】(フェーズ p ≥ 1 の段 1 の、回 0 と回 1 の間)受け取る場所 p mod 2 の「届いた」を待ち、枠を、読む場所ののりしろに写す(SPEC.md の 8.8 の表)
//      - 「届いた」≥ ((p + 1) ÷ 2) × 相手の数:受け取る場所 p mod 2 を使うフェーズ(1 〜 p のうち p と偶奇が同じもの)の数 × 相手の数。相手は、送り終えて書き込みが届いてから +1 する
//        (受け取る場所ごとに数えるので、速い相手が 1 フェーズ先の分を送ってきても、もう一方の「届いた」に数えられ、取り違えない。相手は、こちらの前のフェーズの分を受け取るまで
//         それより先へは進めないので、1 フェーズより先には進まない)
//      - 受け取る場所は 2 つあり、相手が次に受け取る場所 p mod 2 に書くのはフェーズ p + 1 の終わり(こちらがここで写し終えた後)なので、「空いた」の知らせは要らない
//      - 読む場所:前のフェーズの最後の結果がある場所(この段で読む場所)。h = 1 なら角は写さない
//      - proposal2_diamond_b:写すのは塊のまわり 1 タイル(枠)だけ(上向きが使うのはそこまで。writer も枠だけを送る)。
//        受け取る場所の中の並びは、のりしろの幅 1 の receive_index(枠の座標 = 計算する場所の座標 − (M − 1))。h ≤ 32 では M = 1 なので proposal2 と同じ
                        TIMER_START(time_sync_start);
                        noc_semaphore_wait_min(arrived_semaphores[phase % 2], ((phase + 1) / 2) * partner_count);  // 相手全部の、前のフェーズの終わりの分がそろうのを待つ
                        TIMER_ADD(time_sync, time_sync_start);  // のりしろが届くのを待つ(相手とだけ)
                        TIMER_START(time_halo_start);
                        const uint32_t receive_addr = receive_addrs[phase % 2];  // このフェーズで使う受け取る場所(相手が前のフェーズの終わりに送ってきた)
                        for (uint32_t frame_y = 0; frame_y < 2 + block_tiles_y; frame_y++) {
                            for (uint32_t frame_x = 0; frame_x < 2 + block_tiles_x; frame_x++) {
                                const bool outer_x = frame_x < 1 || frame_x >= 1 + block_tiles_x;  // 枠の列か
                                const bool outer_y = frame_y < 1 || frame_y >= 1 + block_tiles_y;  // 枠の行か
                                if (!outer_x && !outer_y) {
                                    continue;  // 塊(自分の値。写さない)
                                }
                                if (outer_x && outer_y && levels < 2) {
                                    continue;  // 角は h ≥ 2 のときだけ要る(5 点のステンシルは、1 段では角を使わない)
                                }
                                const uint32_t area_x = frame_x + halo_tiles - 1;  // 計算する場所の中の座標
                                const uint32_t area_y = frame_y + halo_tiles - 1;
                                const int32_t grid_x = grid_origin_x + static_cast<int32_t>(area_x);
                                const int32_t grid_y = grid_origin_y + static_cast<int32_t>(area_y);
                                if (grid_x < 0 || grid_y < 0 || grid_x >= static_cast<int32_t>(tiles_x) || grid_y >= static_cast<int32_t>(tiles_y)) {
                                    continue;  // 格子の外(送ってくるコアがない)
                                }
                                const uint32_t index = receive_index(frame_x, frame_y, block_tiles_x, block_tiles_y, 1, tiles_per_core_x, tiles_per_core_y);  // 受け取る場所のタイル
                                noc_async_read(get_noc_addr(my_noc_x, my_noc_y, receive_addr + index * 2048), read_addr + (area_y * area_width + area_x) * 2048, 2048);
                            }
                        }
                        noc_async_read_barrier();  // 写し終わるのを待つ
                        TIMER_ADD(time_halo, time_halo_start);  // のりしろを写す(受け取る場所 → 枠)
                    }
                    for (uint32_t area_y = first_y; area_y < end_y; area_y++) {
                        for (uint32_t area_x = first_x; area_x < end_x; area_x++) {
                            if (tile_pass(order, area_x, area_y, block_tiles_x, block_tiles_y, halo_tiles, west_room, east_room, north_room, south_room) != pass) {
                                continue;  // この回ではないタイル
                            }
                            if (down && !plan_tile(axis_x, axis_y, static_cast<int32_t>(core_x), static_cast<int32_t>(core_y), grid_origin_x + static_cast<int32_t>(area_x), grid_origin_y + static_cast<int32_t>(area_y), static_cast<int32_t>(level), true).compute) {
                                continue;  // 逆向きで、タイルを持つ塊の正しい範囲に入りきるタイル(計算しない)
                            }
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
