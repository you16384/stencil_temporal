// proposal1_and_3_diamond_b の writer カーネル(2026-12-20 に、作り直した proposal1-and-3 から作り直した)
//   ==== proposal1-and-3_diamond_machine_time の計測用:../../../proposal1-and-3_diamond/proposal1-and-3_diamond_B/proposal1_and_3_diamond_b/ の writer と同じ(測った値の番号だけ違う) ====
//   ../../../../proposal1-and-3/proposal1_and_3/kernels/proposal1_and_3_writer.cpp を写して、_B だけのところ(../../../DESIGN.md の _B の章)を足したもの:
//     - のりしろの幅は HT ではなく M(h ≤ 32 では 1 で、proposal1-and-3 とまったく同じ動き)
//     - 【フェーズ 1】上向きの範囲は upward_margin(h_p > 32 の段 s ≥ 32 では塊より縮む)。h_p > 32 の上向きの段 s > 32 は、正しい範囲の中の点だけを書く(copy_rect)
//     - 【フェーズ 1b】h_p > 32 なら、上向きのあとに全コアの同期 → 隣へ端の帯(A・B の両方、相手の計算する場所へ直接)→「着いた」を +1。そのあと逆向き(段 33〜h_p)を書く
//     - 【フェーズ 2】次のフェーズへ送るのは、相手の塊のまわり 1 タイル(枠)だけ(受け取る場所は幅 1 の並び)
//   kernels/proposal1_and_3_diamond_b_region.h の式(sweep_range・plan_tile)は、reader・compute と同じものを使う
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
//     1. 段 s = 1 〜 h_p(上向き):計算する範囲のタイルごとに、結果を書く場所に書く(s > 32 は正しい範囲の中の点だけ)。s < h_p なら、書き終えてから reader へ合図を出す
//     1b.(h_p > 32 なら)全コアの同期 → 隣へ端の帯を送る → 「着いた」を +1(まとめ役は配る)。そのあと段 s = 33 〜 h_p(逆向き)を 1 と同じように書く(正しい範囲の外の点だけ)
//     2. (最後のフェーズでなければ)隣へのりしろ(塊のまわり 1 タイル)を送る
//     3. (最後のフェーズでなければ)送り終えてから、コア (0, 0) の「着いた」を +1 する
//     4. (まとめ役だけ。最後のフェーズでなければ)全コアがそろうのを待ち、「進め」を配る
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
#include "proposal1_and_3_diamond_b_region.h"  // proposal1_and_3_diamond_b だけの式(上向き・逆向きで計算するタイルと書く点。reader・compute・ホストと同じ式)

// ---------------------------------------------------------------- 時間の内訳を測る(ホストの measure_device_time が true のときだけ。reference_machine_time と同じ作り)
// ホストが MEASURE_TIME を定義したときだけ、区間の始めと終わりで時刻(RISC-V から読める壁時計のサイクル数)を読み、差を足し込む。
// 定義しないときは、下のマクロは何もしない(測るコードがコンパイルされないので、速さは測らないときと同じ)。
// 足し込んだ値は最後に 1 回だけ、ホストが決めた L1 の場所(共通の実行時引数 1)に書く。並び(uint64 の番号)はホストの proposal1_and_3_diamond_b.cpp と同じ:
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
//   proposal1_and_3_diamond_b:いつも halo_tiles = 1 で呼び、(ax, ay) には枠(塊のまわり 1 タイル)の座標を渡す(受け取る場所は幅 1 の並び。【フェーズ 2】)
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


// copy_rect:タイル src(結果の CB)の長方形 [r0, r1] × [c0, c1](タイルの中の行・列。空なら何もしない)を、タイル dst(自分の L1)の同じ点に写す(proposal1_and_3_diamond_b だけ)
// 方法:タイルは 16 × 16 の面 4 つ(面 0 = 左上、1 = 右上、2 = 左下、3 = 右下。面の中は行優先、1 行 32 バイト)。面ごとに、
//   列が面の 16 列ぜんぶなら、続いた行をまとめて NoC で写す(自分への書き込み)。一部の列だけなら、RISC-V で 1 点(2 バイト)ずつ写す
//   (NoC は 16 バイト単位の位置合わせが要るので、2 バイトずつずれた列の切れ目は写せない)
// 位置づけ:【フェーズ 1】で、タイルの一部だけを書くとき(上向きの段 s > 32 と逆向き)に使う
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
// 位置づけ:【初期設定 2】(全 reader の初期値を待ち、「進め」= 1)と、【フェーズ 4】(フェーズ p の全 writer を待つ)で使う。proposal1_and_3_diamond_b は【フェーズ 1b】の 2 回でも使う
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
    constexpr uint32_t halo_tiles = get_compile_time_arg_val(7);    // 塊のまわりに持つタイルの数(M。proposal1-and-3 の HT の代わり)
    constexpr auto output_args = TensorAccessorArgs<8>();  // 出力のバッファの置き方(コンパイル時引数の 8 番から)
    constexpr uint32_t area_width = tiles_per_core_x + 2 * halo_tiles;  // 計算する場所の横のタイルの数(TX + 2M)
    constexpr Axis axis_x = {static_cast<int32_t>(tiles_per_core_x), static_cast<int32_t>(tiles_x), static_cast<int32_t>(cores_used_x)};  // 横の分け方(plan_tile に渡す)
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
    // (29 から全コアの NoC 座標が続く。【フェーズ 2】(送る相手)と【フェーズ 4】(まとめ役が配る先)で読む)
    const uint32_t iterations = get_common_arg_val<uint32_t>(0);  // 反復回数(共通の実行時引数 0)
    // 塊から格子の端までのタイルの数(余白。reader と同じ式。範囲を格子の中に切り詰めるのに使う。2026-12-14)
    const uint32_t west_room = core_x * tiles_per_core_x;
    const uint32_t east_room = tiles_x - core_x * tiles_per_core_x - block_tiles_x;
    const uint32_t north_room = core_y * tiles_per_core_y;
    const uint32_t south_room = tiles_y - core_y * tiles_per_core_y - block_tiles_y;
    // 計算する場所のタイル (0, 0) の、格子全体のタイルの座標(負にもなる。plan_tile に渡す格子全体の座標を求めるのに使う)
    const int32_t grid_origin_x = static_cast<int32_t>(core_x * tiles_per_core_x) - static_cast<int32_t>(halo_tiles);
    const int32_t grid_origin_y = static_cast<int32_t>(core_y * tiles_per_core_y) - static_cast<int32_t>(halo_tiles);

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
    uint32_t completed_levels = 0;  // 前のフェーズまでに終えた段の数(このフェーズの段 s は、全体の段 t = completed_levels + s。t が奇数なら B に書き、偶数なら A に書く。reader の読む場所の逆)
    uint32_t last_written_addr = area_a_addr;  // いちばん最近の段で書いた場所(フェーズの終わりに、ここから隣へ送る)
    uint32_t sync_count = 1;  // 最後に配った「進め」の値(最初の同期で 1。全コアの同期のたびに 1 増える。reader と同じ数え方)
    for (uint32_t phase = 0; phase < phase_count; phase++) {
        const uint32_t phase_levels = (phase + 1 == phase_count) ? last_phase_levels : levels;  // このフェーズの段の数 h_p
        // proposal1_and_3_diamond_b:向き down = 0 が上向き(段 1〜h_p)、down = 1 が逆向き(段 33〜h_p。h_p > 32 のときだけ)
        for (uint32_t down = 0; down < 2; down++) {
            const uint32_t sweep_first = down ? 33 : 1;  // この向きの最初の段
            if (sweep_first > phase_levels) {
                break;  // 逆向きはない(h_p ≤ 32)
            }
// ---- 【フェーズ 1】段 s(上向きは 1 〜 h_p、逆向きは 33 〜 h_p):計算する範囲のタイルごとに、結果を書く場所に書く
//      - 範囲と順番は reader の【フェーズ 3b】と同じ(proposal1_and_3_diamond_b_region.h の sweep_range と plan_tile)。結果を待ち(cb_wait_front)、書く場所のタイル (ax, ay) に自分の L1 への NoC で写し、
//        書き込みが出ていったら(noc_async_writes_flushed)pop する(reference_writer.cpp の【反復 1】と同じ)
//      - proposal1_and_3_diamond_b:上向きの段 s > 32 では、自分の塊の正しい範囲の中の点だけを書く(範囲の外の点は、前の段の値を残す。逆向きで使う)。
//        逆向きでは、タイルを持つ塊の正しい範囲の外の点だけを書く(中の点は、上向き(自分の塊)か、隣から受け取った値(隣の塊)をそのまま残す)。h_p ≤ 32 なら proposal1-and-3 と同じ(タイル丸ごと書く)
//      - s < h_p なら:書き終わるのを待ち(noc_async_write_barrier)、合図の CB に 1 つ push する。後:reader が段 s + 1 を作り始める
            for (uint32_t level = sweep_first; level <= phase_levels; level++) {
                const uint32_t write_addr = ((completed_levels + level - 1) % 2 == 0) ? area_b_addr : area_a_addr;  // この段で書く場所(全体の段 t が奇数なら B)
                const int32_t margin = down ? static_cast<int32_t>(halo_tiles) : upward_margin(level, phase_levels);  // 範囲を塊から広げるタイルの数(負なら縮める)
                uint32_t first_x, end_x, first_y, end_y;  // 範囲 [first, end)(計算する場所の中の座標。reader と同じ式)
                sweep_range(margin, halo_tiles, block_tiles_x, west_room, east_room, first_x, end_x);
                sweep_range(margin, halo_tiles, block_tiles_y, north_room, south_room, first_y, end_y);
                for (uint32_t area_y = first_y; area_y < end_y; area_y++) {
                    for (uint32_t area_x = first_x; area_x < end_x; area_x++) {
                        TilePlan plan = {true, 0, 0, 31, 0, 31};  // 上向きの段 s ≤ 32:タイル丸ごと書く
                        if (down || level > 32) {
                            plan = plan_tile(axis_x, axis_y, static_cast<int32_t>(core_x), static_cast<int32_t>(core_y), grid_origin_x + static_cast<int32_t>(area_x), grid_origin_y + static_cast<int32_t>(area_y), static_cast<int32_t>(level), down != 0);
                        }
                        if (!plan.compute) {
                            continue;  // 逆向きで、タイルを持つ塊の正しい範囲に入りきるタイル(計算しない。reader・compute も飛ばす)
                        }
                        TIMER_START(time_wait_start);
                        cb_wait_front(result_cb, 1);  // compute の結果のタイルを待つ
                        TIMER_ADD(time_result_wait, time_wait_start);  // 結果の待ち(reader・compute が遅いと長くなる)
                        TIMER_START(time_copy_start);
                        const uint32_t source = get_read_ptr(result_cb);  // 結果のタイルの L1 アドレス
                        const uint32_t destination = write_addr + (area_y * area_width + area_x) * 2048;  // 書く場所のタイル (ax, ay) の L1 アドレス
                        if (plan.mode == 0) {
                            noc_async_write(source, my_noc_base + destination, 2048);  // タイル丸ごと:自分の L1 の中で 2048 バイト写す
                        } else if (plan.mode == 1) {
                            copy_rect(source, destination, my_noc_base, plan.r0, plan.r1, plan.c0, plan.c1);  // 長方形(正しい範囲)の中だけ
                        } else {
                            copy_rect(source, destination, my_noc_base, 0, plan.r0 - 1, 0, 31);              // 長方形の外:上の行
                            copy_rect(source, destination, my_noc_base, plan.r1 + 1, 31, 0, 31);             // 下の行
                            copy_rect(source, destination, my_noc_base, plan.r0, plan.r1, 0, plan.c0 - 1);   // 長方形の行の左
                            copy_rect(source, destination, my_noc_base, plan.r0, plan.r1, plan.c1 + 1, 31);  // 長方形の行の右
                        }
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
            }
            if (down == 1 || phase_levels <= 32) {
                continue;  // 逆向きのあと(と、逆向きがないフェーズ)は、下の【フェーズ 2】〜【フェーズ 4】へ
            }
// ---- 【フェーズ 1b】(proposal1_and_3_diamond_b だけ。h_p > 32 の上向きのあと)全コアの同期 → 隣へ端の帯を送る → 「着いた」を +1
//      - 同期:全コアが上向きを書き終えたのを待つ(送る先の、相手の計算する場所 A・B ののりしろを、相手がもう読まない)。自分の書き込みが届いてから「着いた」を +1 し、まとめ役が配った「進め」を待つ
//      - 送るもの:相手の計算する場所(相手の塊のまわり M タイル)にかかる、自分の塊のタイル。A・B の両方(点ごとに、最後の 2 段の値が A・B に分かれて残っている)
//      - 送る先:相手の A・B の、同じ格子の点のタイル(受け取る場所は通さない。相手の計算する場所の左上は (ti × TX − M, tj × TY − M))
//      - 送り終えたら「着いた」を +1 する(まとめ役が「進め」を配ると、各コアの reader が逆向きを始める)。writer はここで待たない(逆向きの結果は、reader が待ったあとにしか来ない)
            TIMER_START(time_frame_start);
            noc_async_write_barrier();
            noc_semaphore_inc(arrive_noc_address, 1);
            noc_async_atomic_barrier();
            sync_count++;
            if (is_coordinator) {
                distribute_proceed(arrive_address, sync_count * core_count, proceed_address, sync_count, core_count);
            }
            noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(proceed_address), sync_count);
            TIMER_ADD(time_frame, time_frame_start);  // 逆向きの前の全コアの同期
            TIMER_START(time_skin_start);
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
                    // 相手の計算する場所 [frame_first, frame_first + 2M + 相手の塊) と、自分の塊の重なり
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
                            const uint32_t mine = ((static_cast<uint32_t>(grid_y - my_first_y) + halo_tiles) * area_width + static_cast<uint32_t>(grid_x - my_first_x) + halo_tiles) * 2048;  // 自分の計算する場所の中の位置(バイト)
                            const uint32_t theirs = (static_cast<uint32_t>(grid_y - frame_first_y) * area_width + static_cast<uint32_t>(grid_x - frame_first_x)) * 2048;  // 相手の計算する場所の中の位置
                            noc_async_write(area_a_addr + mine, get_noc_addr(target_noc_x, target_noc_y, area_a_addr + theirs), 2048);  // A → 相手の A
                            noc_async_write(area_b_addr + mine, get_noc_addr(target_noc_x, target_noc_y, area_b_addr + theirs), 2048);  // B → 相手の B
                        }
                    }
                }
            }
            noc_async_write_barrier();  // 送り終わるのを待つ(届く前に +1 すると、相手が届いていない値で逆向きを始めてしまう)
            TIMER_ADD(time_send, time_skin_start);  // 隣へ送る(のりしろ・端の帯)
            TIMER_START(time_skin_arrive_start);
            noc_semaphore_inc(arrive_noc_address, 1);
            noc_async_atomic_barrier();
            TIMER_ADD(time_arrive, time_skin_arrive_start);  // 「着いた」の +1
            TIMER_START(time_skin_coordinator_start);
            sync_count++;
            if (is_coordinator) {
                distribute_proceed(arrive_address, sync_count * core_count, proceed_address, sync_count, core_count);  // 全コアが送り終えたら「進め」を配る(reader が逆向きを始める)
            }
            TIMER_ADD(time_coordinator, time_skin_coordinator_start);  // まとめ役の待ちと配る処理
        }
        completed_levels += phase_levels;  // このフェーズの段を終えた

        if (phase + 1 < phase_count) {  // 最後のフェーズのあとは、送ることも同期もしない
// ---- 【フェーズ 2】隣へのりしろを送る(SPEC.md の 8.9 の表。halo_unit "tile"、corner_route "direct")
//      - 送る元:最後の段を書いた場所の、塊の部分(塊のタイル (tx, ty) は (M + tx, M + ty))。送る先:相手の受け取る場所 (p + 1) mod 2
//      - 送る前に、フェーズ 1 の書き込みが終わっていること(上の noc_async_write_barrier で済んでいる)
//      - proposal1_and_3_diamond_b:次のフェーズの上向きが使うのは塊のまわり 1 タイルだけなので、相手の塊のまわり 1 タイル(枠)にかかるタイルだけを送る。
//        受け取る場所は、のりしろの幅 1 の並び(receive_index の HT = 1。相手の枠の座標 = 相手の計算する場所の座標 − (M − 1))。h ≤ 32 では M = 1 なので proposal1-and-3 と同じ
            TIMER_START(time_send_start);
            const uint32_t receive_addr = receive_addrs[(phase + 1) % 2];
            // 送る相手(2026-12-14 に、隣 8 つに帯と角を送る形から書き直した。h が塊より大きいと、のりしろが隣の隣のコアまで届くため):
            //   自分以外の全コア (ti, tj) のうち、相手の枠(相手の塊のまわり 1 タイル)に自分の塊がかかるもの。かかるタイル (gx, gy)(格子全体の座標)を、
            //   相手の受け取る場所の receive_index(相手の枠の座標 (gx − (ti × TX − 1), gy − (tj × TY − 1)))に送る。h = 1 なら角(斜め)は送らない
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
                    const int32_t frame_first_x = target_first_x - 1;  // 相手の枠のタイル (0, 0) の格子全体の座標
                    const int32_t frame_first_y = target_first_y - 1;
                    // 相手の枠 [frame_first, frame_first + 2 + 相手の塊) と、自分の塊 [my_first, my_first + 自分の塊) の重なり
                    const int32_t frame_end_x = frame_first_x + 2 + target_block_x;
                    const int32_t frame_end_y = frame_first_y + 2 + target_block_y;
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
                            const uint32_t target_frame_x = static_cast<uint32_t>(grid_x - frame_first_x);  // 相手の枠の中の座標
                            const uint32_t target_frame_y = static_cast<uint32_t>(grid_y - frame_first_y);
                            const bool outer_x = target_frame_x < 1 || target_frame_x >= 1 + static_cast<uint32_t>(target_block_x);
                            const bool outer_y = target_frame_y < 1 || target_frame_y >= 1 + static_cast<uint32_t>(target_block_y);
                            if (outer_x && outer_y && levels < 2) {
                                continue;  // 角は h ≥ 2 のときだけ
                            }
                            const uint32_t source = last_written_addr + ((static_cast<uint32_t>(grid_y - my_first_y) + halo_tiles) * area_width + static_cast<uint32_t>(grid_x - my_first_x) + halo_tiles) * 2048;  // 自分の計算する場所のタイル
                            const uint32_t index = receive_index(target_frame_x, target_frame_y, static_cast<uint32_t>(target_block_x), static_cast<uint32_t>(target_block_y), 1, tiles_per_core_x, tiles_per_core_y);
                            noc_async_write(source, get_noc_addr(target_noc_x, target_noc_y, receive_addr + index * 2048), 2048);
                        }
                    }
                }
            }
// ---- 【フェーズ 3】送り終わるのを待ってから、コア (0, 0) の「着いた」を +1 して、届くのを待つ(reference_writer.cpp の【反復 2】と同じ)
//      (送り終わる前に +1 すると、隣が届いていない受け取る場所を写してしまう)
            noc_async_write_barrier();
            TIMER_ADD(time_send, time_send_start);  // 隣へ送る(のりしろ・端の帯)
            TIMER_START(time_arrive_start);
            noc_semaphore_inc(arrive_noc_address, 1);
            noc_async_atomic_barrier();
            TIMER_ADD(time_arrive, time_arrive_start);  // 「着いた」の +1
// ---- 【フェーズ 4】(まとめ役だけ)「着いた」≥ (同期の数) × コアの数 を待ち、「進め」= 同期の数 を全コアに配る(distribute_proceed。reference の【反復 3】と同じ)
//      - proposal1-and-3 では同期の数 = p + 2。proposal1_and_3_diamond_b は、h_p > 32 のフェーズで【フェーズ 1b】の 2 回が足される。後:各コアの reader が、フェーズ p + 1 を始める
            TIMER_START(time_coordinator_start);
            sync_count++;
            if (is_coordinator) {
                distribute_proceed(arrive_address, sync_count * core_count, proceed_address, sync_count, core_count);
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
