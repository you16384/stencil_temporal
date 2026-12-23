// proposal2_diamond_b の writer カーネル(2026-12-21 に、作り直した proposal2 から作り直した)
//   ==== proposal2_diamond_machine_time の計測用:../../../proposal2_diamond/proposal2_diamond_B/proposal2_diamond_b/ の writer と同じ(測った値の番号だけ違う) ====
//   ../../../../proposal2/proposal2/kernels/proposal2_writer.cpp を写して、_B だけのところ(../../../DESIGN.md の _B の章)を足したもの。
//   足したところは、../../../../proposal1-and-3_diamond/proposal1-and-3_diamond_B/proposal1_and_3_diamond_b/kernels/proposal1_and_3_diamond_b_writer.cpp と同じ:
//     - のりしろの幅は HT ではなく M(h ≤ 32 では 1 で、proposal2 とまったく同じ動き)
//     - 【フェーズ 1】上向きの範囲は upward_margin(h_p > 32 の段 s ≥ 32 では塊より縮む)。h_p > 32 の上向きの段 s > 32 は、正しい範囲の中の点だけを書く(copy_rect)
//     - 【フェーズ 1b】h_p > 32 なら、上向きのあとに、隣へ端の帯(A・B の両方、相手の計算する場所へ直接)を送る。そのあと逆向き(段 33〜h_p)を書く
//     - 次のフェーズへ送るのは、相手の塊のまわり 1 タイル(枠)だけ(send_halo。受け取る場所は幅 1 の並び)
//   proposal1_and_3_diamond_b と違うのは、proposal2 と同じく全コアの同期をなくしたところ(下の「proposal1-and-3 と違うのは」)と、次の 2 つ:
//     - 【フェーズ 1b】の全コアの同期 2 回の代わりに、端の帯を受け渡す相手とだけ「書き終えた」「帯が届いた」を知らせ合う(セマフォ 2 つ)。待ち終えたら reader に合図を出す
//     - 段の中の順番(stage_order・tile_pass):h_p > 32 のフェーズの最後の段は、逆向きの段 h_p。隣へ送るタイルは、塊の端の 1 列・1 行(proposal2 の HT 列・HT 行の代わり)
//   kernels/proposal2_diamond_b_region.h の式(sweep_range・plan_tile)は、reader・compute と同じものを使う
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
//   【フェーズ】p = 0 〜 P − 1、段 s(上向きは 1 〜 h_p、h_p > 32 なら続けて逆向きの 33 〜 h_p):
//     1. 計算する範囲のタイルを、回 0 → 回 1 の順に(stage_order・tile_pass。reader と同じ)、結果を書く場所に書く(h_p > 32 の段 s > 32 は、正しい範囲の中か外の点だけ)。
//        次のフェーズがあるフェーズの最後の段では、送るタイル(回 0)を書き終えたら、隣へ枠を送り、相手の「届いた」を +1 する(段 1 が最後の段を兼ねるときは段の終わりに)
//     2. 書き終わるのを待ち、reader へ合図を出す(最後のフェーズの最後の段を除く。h_p > 32 の上向きの段 h_p の分は、1b のあとに出す)
//     1b.(h_p > 32 の上向きのあと)端の帯を受け渡す相手と「書き終えた」を知らせ合い、相手の A・B へ端の帯を送り、「帯が届いた」を知らせ合う。待ち終えたら reader へ合図を出す
//   【終わり】最後の結果の塊を DRAM に書く
//
// ==== コンパイル時引数(SPEC.md の 8.11) ====
//   0 TX、1 TY、2 TXall、3 TYall、4 CX、5 CY、6 h、7 M(proposal1-and-3 の HT の場所)、8〜 出力のバッファの置き方(TensorAccessorArgs)
// ==== 実行時引数 ====
//   0 出力のアドレス、1 このコアの列 i、2 行 j、3 塊の実際の横のタイルの数 bx、4 縦 by、5〜8 北・南・西・東に隣があるか、9・10 受け取る場所 0・1 の「届いた」の ID(proposal2)、
//   11「書き終えた」の ID、12「帯が届いた」の ID(proposal2_diamond_b だけ。proposal2 では使わない場所)、13〜28 隣 8 つの NoC 座標(北・南・西・東・北西・北東・南西・南東の順に x・y。ない隣は 0)
//   29〜 全コアの NoC 座標(x・y の順に、コア (i, j) が j × CX + i 番目。reference と同じ並び。2026-12-14 から、まとめ役だけでなく全コアに渡す。送る相手の座標に使う)
//   (5〜8 の隣の有無と、13〜28 の隣 8 つの NoC 座標は、2026-12-14 から使わない)
// ==== 共通の実行時引数 ====
//   0 反復回数(【手順 3c】の空の起動では 0)、1 時間の内訳を書く L1 の場所(MEASURE_TIME のときだけ使う)

// ---------------------------------------------------------------- インクルード
// dataflow_api.h:データを動かすカーネルの関数(get_arg_val、CB、NoC の読み書き、セマフォ、TensorAccessor など)をまとめて使えるようにする
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "proposal2_diamond_b_region.h"  // proposal2_diamond_b だけの式(上向き・逆向きで計算するタイルと書く点。reader・compute・ホストと同じ式)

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


// ---------------------------------------------------------------- 関数(2 か所以上から呼ぶもの)

// receive_index:受け取る場所の中の、受け取る側の計算する場所のタイル (ax, ay) の番号(SPEC.md の 8.4 の並び。2026-12-14 に、のりしろが隣の隣まで届く h のために足した)
// 方法:(ax, ay) は受け取る側の A の形の座標(塊のタイル (tx, ty) が (HT + tx, HT + ty))。bx・by は受け取る側の塊の大きさ。
//   行が北の HT 行なら北の帯か北西・北東の角、南の HT 行なら南の帯か南西・南東の角、それ以外の行なら西か東の帯。帯・角の中は行優先(北・南の帯の行の幅は TX、ほかは HT)
// 位置づけ:writer は送る先の番号を、reader は写す元の番号を、この同じ式で求める(送る側と受け取る側でずれないように)
//   proposal2_diamond_b:いつも halo_tiles = 1 で呼び、(ax, ay) には枠(塊のまわり 1 タイル)の座標を渡す(受け取る場所は幅 1 の並び。send_halo)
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


// copy_rect:タイル src(結果の CB)の長方形 [r0, r1] × [c0, c1](タイルの中の行・列。空なら何もしない)を、タイル dst(自分の L1)の同じ点に写す(proposal2_diamond_b だけ)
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

// ---------------------------------------------------------------- 段の中の順番(proposal2 から。reader と同じ式。説明は reader の同じ名前の関数を見る)
constexpr uint32_t order_plain = 0;        // 順番を変えない(回 0 で全部)
constexpr uint32_t order_inner_first = 1;  // 回 0 = のりしろの要らないタイル、回 1 = 残り(フェーズ p ≥ 1 の段 1)
constexpr uint32_t order_send_first = 2;   // 回 0 = 隣へ送るタイル、回 1 = 残り(次のフェーズがあるフェーズの最後の段)

// stage_order:フェーズ phase の段 level(向き down)の順番の種類(reader と同じ式。proposal2_diamond_b:h_p > 32 のフェーズの最後の段は逆向きの段 h_p)
uint32_t stage_order(uint32_t phase, uint32_t level, uint32_t phase_levels, uint32_t phase_count, bool down) {
    if (phase >= 1 && level == 1) {
        return order_inner_first;
    }
    if (level == phase_levels && phase + 1 < phase_count && (down || phase_levels <= 32)) {
        return order_send_first;
    }
    return order_plain;
}

// tile_pass:計算する場所のタイル (ax, ay) を、回 0・回 1 のどちらで回るか(reader と同じ式。proposal2_diamond_b:送るタイルは塊の端の 1 列・1 行)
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

// send_halo:隣が次のフェーズで使う帯と角を、相手の受け取る場所 receive_addr に送り、送り終えたら相手の「届いた」(arrived_address)を +1 する(SPEC.md の 8.9 の表。halo_unit "tile"、corner_route "direct")
// 方法:送る相手は、自分以外の全コア (ti, tj) のうち、相手の枠(相手の塊のまわり 1 タイル)に自分の塊がかかるもの(proposal1_and_3_diamond_b の【フェーズ 2】と同じ)。
//   かかるタイル (gx, gy)(格子全体の座標)を、相手の受け取る場所の receive_index(相手の枠の座標 (gx − (ti × TX − 1), gy − (tj × TY − 1))、のりしろの幅 1)に送る。h = 1 なら角(斜め)は送らない。
//   全部送ってから書き込みが届くのを待ち(noc_async_write_barrier)、送った相手(h = 1 なら斜めの相手を除く。ホストが数えた相手の数と同じ決まり)の「届いた」を +1 する
//   source_addr は、送るタイルを書いた場所(この段で書く場所)。送るタイルは、そこに書き終わっていること。自分の塊のタイル (tx, ty) は、計算する場所の (M + tx, M + ty)
//   proposal2_diamond_b:次のフェーズの上向きが使うのは塊のまわり 1 タイルだけなので、枠の幅は 1(h ≤ 32 では M = 1 なので proposal2 と同じ)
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
                if (round == 1) {
                    noc_semaphore_inc(get_noc_addr(target_noc_x, target_noc_y, arrived_address), 1);  // 相手の「届いた」を +1
                    continue;
                }
                for (int32_t grid_y = first_y; grid_y < end_y; grid_y++) {
                    for (int32_t grid_x = first_x; grid_x < end_x; grid_x++) {
                        const uint32_t target_frame_x = static_cast<uint32_t>(grid_x - frame_first_x);  // 相手の枠の中の座標
                        const uint32_t target_frame_y = static_cast<uint32_t>(grid_y - frame_first_y);
                        const bool outer_x = target_frame_x < 1 || target_frame_x >= 1 + static_cast<uint32_t>(target_block_x);
                        const bool outer_y = target_frame_y < 1 || target_frame_y >= 1 + static_cast<uint32_t>(target_block_y);
                        if (outer_x && outer_y && levels < 2) {
                            continue;  // 角は h ≥ 2 のときだけ
                        }
                        const uint32_t source = source_addr + ((static_cast<uint32_t>(grid_y - my_first_y) + halo_tiles) * area_width + static_cast<uint32_t>(grid_x - my_first_x) + halo_tiles) * 2048;  // 自分の計算する場所のタイル
                        const uint32_t index = receive_index(target_frame_x, target_frame_y, static_cast<uint32_t>(target_block_x), static_cast<uint32_t>(target_block_y), 1, tiles_per_core_x, tiles_per_core_y);
                        noc_async_write(source, get_noc_addr(target_noc_x, target_noc_y, receive_addr + index * 2048), 2048);
                    }
                }
            }
        }
    }
    noc_async_atomic_barrier();  // 「届いた」の +1 が、全部届くのを待つ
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
//      - A・B・受け取る場所 0・1 の L1 アドレス、「届いた」「書き終えた」「帯が届いた」の L1 アドレス(相手のものも同じアドレス)、自分の NoC 座標を求める
//      - フェーズの数 P と最後のフェーズの段の数 h_last を、reader と同じ式で求める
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
    const uint32_t semaphore_arrived_0_id = get_arg_val<uint32_t>(9);   // 受け取る場所 0 の「届いた」のセマフォの ID(proposal2)
    const uint32_t semaphore_arrived_1_id = get_arg_val<uint32_t>(10);  // 受け取る場所 1 の「届いた」のセマフォの ID(proposal2)
    const uint32_t semaphore_upward_done_id = get_arg_val<uint32_t>(11);    // 「書き終えた」のセマフォの ID(proposal2_diamond_b だけ。【フェーズ 1b】)
    const uint32_t semaphore_strip_arrived_id = get_arg_val<uint32_t>(12);  // 「帯が届いた」のセマフォの ID(proposal2_diamond_b だけ。【フェーズ 1b】)
    // (29 から全コアの NoC 座標が続く。send_halo と【フェーズ 1b】(送る相手)で読む)
    const uint32_t iterations = get_common_arg_val<uint32_t>(0);  // 反復回数(共通の実行時引数 0)
    // 塊から格子の端までのタイルの数(余白。reader と同じ式。範囲を格子の中に切り詰めるのに使う。2026-12-14)
    const uint32_t west_room = core_x * tiles_per_core_x;
    const uint32_t east_room = tiles_x - core_x * tiles_per_core_x - block_tiles_x;
    const uint32_t north_room = core_y * tiles_per_core_y;
    const uint32_t south_room = tiles_y - core_y * tiles_per_core_y - block_tiles_y;
    // 計算する場所のタイル (0, 0) の、格子全体のタイルの座標(負にもなる。plan_tile に渡す格子全体の座標を求めるのに使う)
    const int32_t grid_origin_x = static_cast<int32_t>(core_x * tiles_per_core_x) - static_cast<int32_t>(halo_tiles);
    const int32_t grid_origin_y = static_cast<int32_t>(core_y * tiles_per_core_y) - static_cast<int32_t>(halo_tiles);

    // ---- アドレス
    const uint32_t area_a_addr = get_write_ptr(area_a_cb);  // 計算する場所 A の L1 アドレス(全コアで同じ)
    const uint32_t area_b_addr = get_write_ptr(area_b_cb);  // 計算する場所 B
    const uint32_t receive_addrs[2] = {get_write_ptr(receive_0_cb), get_write_ptr(receive_1_cb)};  // 受け取る場所 0・1(全コアで同じなので、相手の場所もこのアドレス)
    const uint32_t arrived_addresses[2] = {get_semaphore(semaphore_arrived_0_id), get_semaphore(semaphore_arrived_1_id)};  // 受け取る場所 0・1 の「届いた」の L1 アドレス(全コアで同じなので、相手のものもこのアドレス)
    const uint32_t upward_done_address = get_semaphore(semaphore_upward_done_id);      // 「書き終えた」の L1 アドレス(全コアで同じ)
    const uint32_t strip_arrived_address = get_semaphore(semaphore_strip_arrived_id);  // 「帯が届いた」の L1 アドレス(全コアで同じ)
    const uint64_t my_noc_base = get_noc_addr(my_x[noc_index], my_y[noc_index], 0);  // 自分の L1 の NoC アドレスの土台(L1 のアドレスを足して使う)
    const auto output_accessor = TensorAccessor(output_args, output_address, 2048);  // 出力のバッファの書き方
    // フェーズの数 P と、最後のフェーズの段の数(reader・compute と同じ式)
    const uint32_t phase_count = (iterations + levels - 1) / levels;
    const uint32_t last_phase_levels = iterations - (phase_count - 1) * levels;  // P = 0 のときは使わない

// ---------------------------------------------------------------- 【フェーズ】p = 0 〜 P − 1
    uint32_t completed_levels = 0;  // 前のフェーズまでに終えた段の数(このフェーズの段 s は、全体の段 t = completed_levels + s。t が奇数なら B に書き、偶数なら A に書く。reader の読む場所の逆)
    for (uint32_t phase = 0; phase < phase_count; phase++) {
        const uint32_t phase_levels = (phase + 1 == phase_count) ? last_phase_levels : levels;  // このフェーズの段の数 h_p
        // proposal2_diamond_b:向き down = 0 が上向き(段 1〜h_p)、down = 1 が逆向き(段 33〜h_p。h_p > 32 のときだけ)
        for (uint32_t down = 0; down < 2; down++) {
            const uint32_t sweep_first = down ? 33 : 1;  // この向きの最初の段
            if (sweep_first > phase_levels) {
                break;  // 逆向きはない(h_p ≤ 32)
            }
// ---- 【フェーズ 1】段 s(上向きは 1 〜 h_p、逆向きは 33 〜 h_p):計算する範囲のタイルを、回 0 → 回 1 の順に(reader と同じ)、結果を書く場所に書く
//      - 範囲と順番は reader の【フェーズ 3b】と同じ(proposal2_diamond_b_region.h の sweep_range と plan_tile、stage_order・tile_pass)。結果を待ち(cb_wait_front)、
//        書く場所のタイル (ax, ay) に自分の L1 への NoC で写し、書き込みが出ていったら(noc_async_writes_flushed)pop する(reference_writer.cpp の【反復 1】と同じ)
//      - proposal2_diamond_b:上向きの段 s > 32 では、自分の塊の正しい範囲の中の点だけを書く(範囲の外の点は、前の段の値を残す。逆向きで使う)。
//        逆向きでは、タイルを持つ塊の正しい範囲の外の点だけを書く(中の点は、上向き(自分の塊)か、隣から受け取った値(隣の塊)をそのまま残す)。h_p ≤ 32 なら proposal2 と同じ(タイル丸ごと書く)
//      - 次のフェーズがあるフェーズの最後の段(h_p > 32 なら逆向きの段 h_p):送るタイル(回 0)を書き終えたら、書き込みが届くのを待って、隣へ枠を送り、相手の「届いた」を +1 する(send_halo)。
//        送る先は相手の受け取る場所 (p + 1) mod 2 と、その「届いた」。段 1 が最後の段を兼ねる(order_inner_first)ときは、段を書き終えてから送る
// ---- 【フェーズ 2】書き終わるのを待ち、合図の CB に 1 つ push する。後:reader が次の段(次のフェーズの段 1 も)を作り始める
//      - 出さないのは、最後のフェーズの最後の段と、h_p > 32 の上向きの段 h_p(この分は【フェーズ 1b】の終わりに出す。reader は逆向きの段 33 の前に待つ)
            for (uint32_t level = sweep_first; level <= phase_levels; level++) {
                const uint32_t write_addr = ((completed_levels + level - 1) % 2 == 0) ? area_b_addr : area_a_addr;  // この段で書く場所(全体の段 t が奇数なら B)
                const int32_t margin = down ? static_cast<int32_t>(halo_tiles) : upward_margin(level, phase_levels);  // 範囲を塊から広げるタイルの数(負なら縮める)
                uint32_t first_x, end_x, first_y, end_y;  // 範囲 [first, end)(計算する場所の中の座標。reader と同じ式)
                sweep_range(margin, halo_tiles, block_tiles_x, west_room, east_room, first_x, end_x);
                sweep_range(margin, halo_tiles, block_tiles_y, north_room, south_room, first_y, end_y);
                const uint32_t order = stage_order(phase, level, phase_levels, phase_count, down != 0);  // この段の順番の種類(reader と同じ)
                const bool last_stage = (level == phase_levels) && (down == 1 || phase_levels <= 32);  // フェーズの最後の段か(h_p > 32 なら逆向きの段 h_p)
                const bool send_after_stage = last_stage && phase + 1 < phase_count;  // この段のあとに、隣へ送るか(次のフェーズがあるフェーズの最後の段)
                for (uint32_t pass = 0; pass < 2; pass++) {
                    if (pass == 1 && order == order_send_first) {
                        // 送るタイル(回 0)を書き終えた:書き込みが届くのを待って、隣へ送る(残りのタイルの計算と重なる)
                        TIMER_START(time_send_start);
                        noc_async_write_barrier();
                        send_halo(write_addr, receive_addrs[(phase + 1) % 2], arrived_addresses[(phase + 1) % 2], core_x, core_y, block_tiles_x, block_tiles_y,
                                  tiles_per_core_x, tiles_per_core_y, tiles_x, tiles_y, cores_used_x, cores_used_y, halo_tiles, levels, area_width);
                        TIMER_ADD(time_send, time_send_start);  // 隣へ枠を送り、相手の「届いた」を +1 する
                    }
                    for (uint32_t area_y = first_y; area_y < end_y; area_y++) {
                        for (uint32_t area_x = first_x; area_x < end_x; area_x++) {
                            if (tile_pass(order, area_x, area_y, block_tiles_x, block_tiles_y, halo_tiles, west_room, east_room, north_room, south_room) != pass) {
                                continue;  // この回ではないタイル
                            }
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
                }
                TIMER_START(time_stage_end_start);
                noc_async_write_barrier();  // この段の全部が書く場所に届くまで待つ
                TIMER_ADD(time_stage_end, time_stage_end_start);  // 段の書き終わりの待ちと合図
                if (send_after_stage && order != order_send_first) {
                    // 段 1 が最後の段を兼ねる(h = 1 のフェーズ p ≥ 1):内側を先にしたので、段を書き終えてから送る
                    TIMER_START(time_send_start);
                    send_halo(write_addr, receive_addrs[(phase + 1) % 2], arrived_addresses[(phase + 1) % 2], core_x, core_y, block_tiles_x, block_tiles_y,
                              tiles_per_core_x, tiles_per_core_y, tiles_x, tiles_y, cores_used_x, cores_used_y, halo_tiles, levels, area_width);
                    TIMER_ADD(time_send, time_send_start);  // 隣へ枠を送り、相手の「届いた」を +1 する
                }
                TIMER_START(time_signal_start);
                if (level < phase_levels || send_after_stage) {
                    cb_reserve_back(signal_cb, 1);  // 合図を出す(中身は使わない。reader が pop するまで次は出さないが、reader は次の段を作る前に pop するので待たない)
                    cb_push_back(signal_cb, 1);
                }
                TIMER_ADD(time_stage_end, time_signal_start);  // 段の書き終わりの待ちと合図
            }
            if (down == 1 || phase_levels <= 32) {
                continue;  // 逆向きのあと(と、逆向きがないフェーズ)は、次のフェーズへ
            }
// ---- 【フェーズ 1b】(proposal2_diamond_b だけ。h_p > 32 の上向きのあと)端の帯を受け渡す相手とだけ待ち合わせて、隣へ端の帯を送る
//      (proposal1_and_3_diamond_b の全コアの同期 2 回の代わり。上向きの書き込みは、上の noc_async_write_barrier で届いている)
//      - 相手:自分以外のコアのうち、相手の計算する場所(相手の塊のまわり M タイル)に自分の塊がかかるもの。この関係は向きを入れ替えても同じなので、送る相手 = 送ってくる相手
//      - 回 0:相手の「書き終えた」を +1 し、相手の数を数える(こちらは上向きを書き終えたので、こちらの A・B ののりしろを、もう読まない・書かない)。
//        回 1 の前に、自分の「書き終えた」≥ (p + 1) × 相手の数 を待つ(相手全部が上向きを書き終えた。送る先の、相手の A・B ののりしろに書いてよい)
//      - 回 1:相手の計算する場所にかかる自分の塊のタイルを、A・B の両方とも、相手の A・B の同じ格子の点のタイルに送り(proposal1_and_3_diamond_b と同じ)、書き込みが届くのを待つ
//      - 回 2:相手の「帯が届いた」を +1 する。そのあと、自分の「帯が届いた」≥ (p + 1) × 相手の数 を待ち(相手全部の帯が、こちらの A・B に届いた)、reader に合図を出す(reader が逆向きを始める)
//      - p + 1:h_p > 32 のフェーズは、最後のフェーズのほかは全部 h 段なので、ここまでの h_p > 32 のフェーズの数はいつも p + 1。
//        相手は、こちらの帯が届くまで逆向きを始められず、次のフェーズの「書き終えた」を +1 できないので、1 フェーズより先には進まない(累計で数えても数がちょうどそろう)
            uint32_t strip_partner_count = 0;  // 端の帯を受け渡す相手の数(回 0 で数える)
            const int32_t my_first_x = static_cast<int32_t>(core_x * tiles_per_core_x);  // 自分の塊の左上のタイル(格子全体の座標)
            const int32_t my_first_y = static_cast<int32_t>(core_y * tiles_per_core_y);
            for (uint32_t round = 0; round < 3; round++) {  // 回 0:「書き終えた」を +1(相手を数える)。回 1:端の帯を送る。回 2:「帯が届いた」を +1
                if (round == 1) {
                    noc_async_atomic_barrier();  // 「書き終えた」の +1 が、全部届くのを待つ
                    TIMER_START(time_upward_wait_start);
                    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(upward_done_address), (phase + 1) * strip_partner_count);  // 相手全部が上向きを書き終えた
                    TIMER_ADD(time_frame, time_upward_wait_start);  // 逆向きの前の待ち合わせ
                }
                TIMER_START(time_strip_start);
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
                        if (round == 0) {
                            noc_semaphore_inc(get_noc_addr(target_noc_x, target_noc_y, upward_done_address), 1);  // 相手の「書き終えた」を +1(こちらは上向きを書き終えた。こちらの A・B ののりしろに書いてよい)
                            strip_partner_count++;
                            continue;
                        }
                        if (round == 2) {
                            noc_semaphore_inc(get_noc_addr(target_noc_x, target_noc_y, strip_arrived_address), 1);  // 相手の「帯が届いた」を +1
                            continue;
                        }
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
                if (round == 1) {
                    noc_async_write_barrier();  // 送り終わるのを待つ(届く前に +1 すると、相手が届いていない値で逆向きを始めてしまう)
                }
                TIMER_ADD(time_send, time_strip_start);  // 隣へ送る(のりしろ・端の帯)と、+1
            }
            noc_async_atomic_barrier();  // 「帯が届いた」の +1 が、全部届くのを待つ
            TIMER_START(time_strip_wait_start);
            noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(strip_arrived_address), (phase + 1) * strip_partner_count);  // 相手全部の帯が届いた
            TIMER_ADD(time_frame, time_strip_wait_start);  // 逆向きの前の待ち合わせ
            cb_reserve_back(signal_cb, 1);  // reader に合図を出す(上向きの段 h_p の分。reader が逆向きを始める)
            cb_push_back(signal_cb, 1);
        }
        completed_levels += phase_levels;  // このフェーズの段を終えた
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
