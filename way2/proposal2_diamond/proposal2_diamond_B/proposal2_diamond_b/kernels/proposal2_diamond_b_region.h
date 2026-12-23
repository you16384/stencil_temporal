// proposal2_diamond_b だけの式(2026-12-20 に、作り直した proposal1-and-3 に合わせて書き直した。考え方は 2026-12-17 の版と同じ):
//   (2026-12-21 に、../../../../proposal1-and-3_diamond/proposal1-and-3_diamond_B/proposal1_and_3_diamond_b/kernels/proposal1_and_3_diamond_b_region.h を写した。名前のほかはまったく同じ)
//   上向きの段で計算するタイルの範囲、上向きの段 s > 32 で書いてよい点、逆向きの段で計算するタイルと書く点
//
// reader(写すタイル)、compute(タイルの数)、writer(書く点)が、このファイルを同じように使う(同じ順番・同じ数でないと止まるので、式を 1 か所にまとめた)。
// 考え方は ../../../DESIGN.md の _B の章。h ≤ 32 では、proposal1-and-3(= proposal1_A)とまったく同じ範囲になる。
//
// ==== 言葉 ====
//   段 s      :フェーズの中で 1 から数えた段(1 段 = 1 反復)。フェーズは h 段(最後のフェーズだけ少ないことがある。h_p)
//   のりしろ  :上向きで使うのは、塊のまわり 1 タイル(32 点)。フェーズの始めに、隣の塊の値(段 0)を受け取って持っている
//   M         :塊のまわりに持つタイルの数(計算する場所 A・B の広さ。proposal1-and-3 の HT の代わり)。h ≤ 63 なら 1
//   正しい範囲:段 s で正しい値にできる点の範囲。塊の、隣の塊がある側の端から「32 − s 点外側」まで(s > 32 なら「s − 32 点内側」まで)。
//               格子の端の側は、格子の端まで(境界の値は決まっているので縮まない)
//   上向き    :段 1〜h_p。各コアが、自分の塊の正しい範囲だけを計算する(h_p ≤ 32 なら proposal1_A と同じ台形)
//   逆向き    :段 33〜h_p(h_p > 32 のときだけ)。塊の境目のまわりの、どの塊の正しい範囲にも入らない点を、上向きで残しておいた値から計算する。
//               各コアは、自分の計算する場所(塊のまわり M タイル)の中の分をすべて計算する(境目の両側のコアが、同じ点を重ねて計算する)
#pragma once
#include <cstdint>

// ---------------------------------------------------------------- 上向きの範囲(タイル)
// (M = max(1, ⌊h ÷ 32⌋) はホストが求めて、コンパイル時引数で渡す。上向きののりしろは 1 タイル。h > 32 では、逆向きで隣の塊の h − 32 点内側まで使うので ⌈(h − 32) ÷ 32⌉ 以上要る)
// upward_margin:上向きの段 s で、塊から「隣の塊がある側」へ広げるタイルの数(負なら、その数だけ縮める)
// 方法:h_p ≤ 32 なら proposal1_A と同じ ⌈(h_p − s) ÷ 32⌉(0 か 1)。h_p > 32 なら、正しい範囲(塊 ± (32 − s) 点)と重なるタイル:
//   s < 32 なら 1(のりしろのタイル)、s ≥ 32 なら −⌊(s − 32) ÷ 32⌋(塊の端から、正しい範囲にまったくかからないタイルを除く)
inline int32_t upward_margin(uint32_t level, uint32_t phase_levels) {
    if (phase_levels <= 32) {
        return static_cast<int32_t>((phase_levels - level + 31) / 32);
    }
    if (level < 32) {
        return 1;
    }
    return -static_cast<int32_t>((level - 32) / 32);
}

// side_extent:ある向きに広げるタイルの数(上の margin を、その向きの余白 room で決める)
// 方法:room が 0(その向きに隣の塊がない = 格子の端)なら広げも縮めもしない。広げるときは余白を越えない(proposal1_A の min(m, 余白) と同じ)
inline int32_t side_extent(int32_t margin, uint32_t room) {
    if (room == 0) {
        return 0;
    }
    return (margin < static_cast<int32_t>(room)) ? margin : static_cast<int32_t>(room);
}

// sweep_range:1 つの向き(横か縦)で、段 s に計算するタイルの範囲 [first, end)(計算する場所の中の座標。塊は [M, M + 塊))
// 方法:塊の前の側(西か北)・後ろの側(東か南)に、それぞれ side_extent(margin, 余白) だけ広げる(負なら縮める)。縮めすぎて空になるときは end = first
//   margin は、上向きなら upward_margin(s, h_p)、逆向きなら M(計算する場所の全部を、格子の中に切り詰めたもの。この中で plan_tile が計算すると決めたタイルだけを計算する)
// 位置づけ:reader・compute・writer が、段ごとに同じ式で範囲を決める(同じ順番・同じ数でないと止まる)
inline void sweep_range(int32_t margin, uint32_t halo_tiles, uint32_t block_tiles, uint32_t room_before, uint32_t room_after, uint32_t& first, uint32_t& end) {
    const int32_t signed_first = static_cast<int32_t>(halo_tiles) - side_extent(margin, room_before);
    const int32_t signed_end = static_cast<int32_t>(halo_tiles + block_tiles) + side_extent(margin, room_after);
    first = static_cast<uint32_t>(signed_first);
    end = (signed_end > signed_first) ? static_cast<uint32_t>(signed_end) : first;
}

// ---------------------------------------------------------------- 点の範囲(上向きの段 s > 32 で書く点、逆向きで書く点)
// 1 つの向き(横か縦)の分け方
struct Axis {
    int32_t per_core;   // 1 コアの塊のタイルの数の最大値(TX か TY)
    int32_t tiles_all;  // 格子のタイルの数(TXall か TYall)
    int32_t cores;      // 使うコアの数(CX か CY)
};

// valid_range:この向きの番号 owner の塊を、隣の塊がある側だけ「shrink 点」縮めた範囲 [lo, hi](格子の点の番号。lo > hi なら空)
//   正しい範囲は shrink = s − 32(s < 32 なら負になり、広がる)
inline void valid_range(const Axis& axis, int32_t owner, int32_t shrink, int32_t& lo, int32_t& hi) {
    const int32_t first_point = owner * axis.per_core * 32;  // 塊の最初の点
    int32_t end_tile = (owner + 1) * axis.per_core;          // 塊の次のタイル
    if (end_tile > axis.tiles_all) {
        end_tile = axis.tiles_all;                           // 端の塊は小さい
    }
    const int32_t last_point = end_tile * 32 - 1;            // 塊の最後の点
    lo = (owner > 0) ? first_point + shrink : 0;                                   // 前に塊があれば縮む
    hi = (owner < axis.cores - 1) ? last_point - shrink : axis.tiles_all * 32 - 1;  // 後ろに塊があれば縮む
}

// mode:0 = タイル丸ごと書く、1 = 長方形 [r0, r1] × [c0, c1](タイルの中の行・列)だけ書く、2 = 長方形の外だけ書く
struct TilePlan {
    bool compute;            // この段でこのタイルを計算するか
    int32_t mode;
    int32_t r0, r1, c0, c1;  // 長方形(mode 1・2 のとき)
};

// plan_tile:格子全体のタイル (gx, gy) を、段 s でどう扱うか(上向き:down = false、逆向き:down = true)
// 方法:上向きは、自分の塊(core_x, core_y)の正しい範囲(shrink = s − 32)と重なるタイルを計算し、範囲の中だけを書く
//   (s ≤ 32 なら丸ごと書いてよい。範囲の外はのりしろで、あとで使わない)。h_p > 32 のときだけ使う(h_p ≤ 32 では proposal1_A と同じく丸ごと書く)。
//   逆向きは、タイルを持つ塊(gx ÷ TX, gy ÷ TY)の正しい範囲に入りきらないタイルを計算し、範囲の外だけを書く
inline TilePlan plan_tile(const Axis& axis_x, const Axis& axis_y, int32_t core_x, int32_t core_y, int32_t gx, int32_t gy, int32_t s, bool down) {
    TilePlan plan = {false, 0, 0, 31, 0, 31};
    const int32_t owner_x = down ? gx / axis_x.per_core : core_x;
    const int32_t owner_y = down ? gy / axis_y.per_core : core_y;
    int32_t lo_x, hi_x, lo_y, hi_y;
    valid_range(axis_x, owner_x, s - 32, lo_x, hi_x);
    valid_range(axis_y, owner_y, s - 32, lo_y, hi_y);
    // 範囲とタイルの重なり(タイルの中の列・行)
    const int32_t c0 = (lo_x - gx * 32 > 0) ? lo_x - gx * 32 : 0;
    const int32_t c1 = (hi_x - gx * 32 < 31) ? hi_x - gx * 32 : 31;
    const int32_t r0 = (lo_y - gy * 32 > 0) ? lo_y - gy * 32 : 0;
    const int32_t r1 = (hi_y - gy * 32 < 31) ? hi_y - gy * 32 : 31;
    const bool overlaps = (c0 <= c1) && (r0 <= r1);                              // 範囲と少しでも重なるか
    const bool inside = overlaps && c0 == 0 && c1 == 31 && r0 == 0 && r1 == 31;  // タイルが範囲に入りきるか
    plan.r0 = r0;
    plan.r1 = r1;
    plan.c0 = c0;
    plan.c1 = c1;
    if (!down) {
        plan.compute = overlaps;
        plan.mode = (s <= 32 || inside) ? 0 : 1;
    } else {
        plan.compute = !inside;
        plan.mode = overlaps ? 2 : 0;
    }
    return plan;
}
