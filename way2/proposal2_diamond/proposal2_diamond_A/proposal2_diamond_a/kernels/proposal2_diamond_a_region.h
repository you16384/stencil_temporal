// proposal2_diamond_a だけの式:ダイヤモンドのかけらの範囲と持ち主、使える h、塊のまわりのタイルの数 M、タイルのどの点を書くか
//   (2026-12-21 に、../../../../proposal1-and-3_diamond/proposal1-and-3_diamond_A/proposal1_and_3_diamond_a/kernels/proposal1_and_3_diamond_a_region.h を写した。名前のほかはまったく同じ)
//   (2026-12-17 に作り、2026-12-20 に、作り直した proposal1-and-3 に合わせて、使わなくなった台形の式(plan_tile など)を除き、tile_range を足した。かけらの式は前と同じ)
//
// ホスト(使える h の上限 L と M)、reader(写すタイル)、compute(タイルの数)、writer(書く点と、ほかのコアから写す点)が、このファイルを同じように使う。
// 同じ順番・同じ数のタイルを扱わないと止まってしまうので、式を 1 か所にまとめた(カーネルは 32 ビットの整数の計算だけ)。考え方は ../../../DESIGN.md の _A の章。
//
// ==== 言葉 ====
//   段 s      :フェーズの中で 1 から数えた段(1 段 = 1 反復)。フェーズは h 段(最後のフェーズだけ少ないことがある。h_p)
//   線        :区切りの線。フェーズ p が偶数なら塊の境目(格子の内側だけ)、奇数なら塊の真ん中(フェーズごとに半分ずらす。diamond.md の 5 章)
//   U・D      :1 つの向きを、線と線の間の U(段ごとに線の側から 1 点ずつ縮む。格子の端の側は縮まない)と、線のまわりの D(段ごとに 1 点ずつ広がる)に分ける
//   かけら    :2 つの向きの組で UU・DU・UD・DD の 4 種類(1 文字目が横、2 文字目が縦)。この順に、全コアで 1 種類ずつ計算する。
//               どの点も、各段でちょうど 1 つのかけらに入り、1 回だけ計算される。かけらは、中心がある塊のコアが計算する
#pragma once
#include <cstdint>

// ---------------------------------------------------------------- 1 つの向き(横か縦)の分け方
struct Axis {
    int32_t per_core;   // 1 コアの塊のタイルの数の最大値(TX か TY)
    int32_t tiles_all;  // 格子のタイルの数(TXall か TYall)
    int32_t cores;      // 使うコアの数(CX か CY)
};

// ---------------------------------------------------------------- ダイヤモンドのかけら

// piece_block_range:この向きの番号 owner の塊のタイルの範囲 [first, end)
inline void piece_block_range(const Axis& axis, int32_t owner, int32_t& first, int32_t& end) {
    first = owner * axis.per_core;
    end = (first + axis.per_core < axis.tiles_all) ? first + axis.per_core : axis.tiles_all;
}

// line_count:フェーズ p の、1 つの向きの線の数
inline int32_t line_count(const Axis& axis, int32_t phase) {
    return (phase % 2 == 0) ? axis.cores - 1 : axis.cores;
}

// line_point:線 j の位置(格子の点の番号。線はこの点の左(上)の境目にある)
inline int32_t line_point(const Axis& axis, int32_t phase, int32_t j) {
    if (phase % 2 == 0) {
        return (j + 1) * axis.per_core * 32;  // 塊 j + 1 の最初の点
    }
    int32_t first, end;
    piece_block_range(axis, j, first, end);
    return first * 32 + (end - first) * 16;  // 塊 j の真ん中
}

// piece_count:1 つの向きの、U(is_d = false)か D(true)の数
inline int32_t piece_count(const Axis& axis, int32_t phase, bool is_d) {
    return is_d ? line_count(axis, phase) : line_count(axis, phase) + 1;
}

// piece_range:1 つの向きの、かけら j の、段 s の範囲 [lo, hi](lo > hi なら空)
//   U j:線 j − 1 から線 j まで(j = 0 は格子の西(北)の端から、j = 線の数 は格子の東(南)の端まで)。線の側だけ s 点縮む
//   D j:線 j のまわり [線 − s, 線 + s)
inline void piece_range(const Axis& axis, int32_t phase, bool is_d, int32_t j, int32_t s, int32_t& lo, int32_t& hi) {
    const int32_t lines = line_count(axis, phase);
    if (is_d) {
        const int32_t l = line_point(axis, phase, j);
        lo = l - s;
        hi = l + s - 1;
        return;
    }
    const int32_t first = (j == 0) ? 0 : line_point(axis, phase, j - 1);
    const int32_t end = (j == lines) ? axis.tiles_all * 32 : line_point(axis, phase, j);
    lo = first + ((j > 0) ? s : 0);
    hi = end - 1 - ((j < lines) ? s : 0);
}

// piece_owner:かけら j を計算するコアの、この向きの番号(かけらの中心の点がある塊)
inline int32_t piece_owner(const Axis& axis, int32_t phase, bool is_d, int32_t j) {
    int32_t point;
    if (is_d) {
        point = line_point(axis, phase, j);
    } else {
        int32_t lo, hi;
        piece_range(axis, phase, false, j, 0, lo, hi);
        point = (lo + hi) / 2;
    }
    const int32_t owner = point / (axis.per_core * 32);
    return (owner < axis.cores - 1) ? owner : axis.cores - 1;
}

// piece_footprint:かけら j が、フェーズの中で書く点を囲む範囲(U は段 1 の範囲、D は段 h_p の範囲がいちばん広い)
inline void piece_footprint(const Axis& axis, int32_t phase, bool is_d, int32_t j, int32_t phase_levels, int32_t& lo, int32_t& hi) {
    piece_range(axis, phase, is_d, j, is_d ? phase_levels : 1, lo, hi);
}

// diamond_valid:h 段のダイヤモンドが作れるか(U の幅が、両側に線があれば 2h 以上、片側なら h 以上。でないと、となりの D どうしが重なる)
inline bool diamond_valid(const Axis& axis, int32_t levels) {
    for (int32_t phase = 0; phase < 2; phase++) {
        const int32_t lines = line_count(axis, phase);
        for (int32_t j = 0; j <= lines; j++) {
            int32_t lo, hi;
            piece_range(axis, phase, false, j, 0, lo, hi);
            const int32_t sides = ((j > 0) ? 1 : 0) + ((j < lines) ? 1 : 0);
            if (hi - lo + 1 < sides * levels) {
                return false;
            }
        }
    }
    return true;
}

// diamond_max_levels:diamond_valid になる h のいちばん大きい値(エラーの表示に使う)
inline int32_t diamond_max_levels(const Axis& axis) {
    int32_t levels = 0;
    while (diamond_valid(axis, levels + 1) && levels < 1000000) {
        levels++;
    }
    return levels;
}

// diamond_margin_tiles:塊のまわりに持つタイルの数(自分が計算するかけらの範囲と、その 1 点外側(計算に使う値)が入るだけ)
inline int32_t diamond_margin_tiles(const Axis& axis, int32_t levels) {
    int32_t extra = 1;  // 塊の外にはみ出す点の数のいちばん大きい値
    for (int32_t phase = 0; phase < 2; phase++) {
        for (int32_t d = 0; d < 2; d++) {
            for (int32_t j = 0; j < piece_count(axis, phase, d != 0); j++) {
                int32_t lo, hi, first, end;
                piece_footprint(axis, phase, d != 0, j, levels, lo, hi);
                piece_block_range(axis, piece_owner(axis, phase, d != 0, j), first, end);
                lo = (lo - 1 > 0) ? lo - 1 : 0;
                hi = (hi + 1 < axis.tiles_all * 32 - 1) ? hi + 1 : axis.tiles_all * 32 - 1;
                if (first * 32 - lo > extra) extra = first * 32 - lo;
                if (hi - (end * 32 - 1) > extra) extra = hi - (end * 32 - 1);
            }
        }
    }
    return (extra + 31) / 32;
}

// ---------------------------------------------------------------- 1 つのタイルの扱い
// mode:0 = タイル丸ごと書く、1 = 長方形 [r0, r1] × [c0, c1](タイルの中の行・列)だけ書く
struct TilePlan {
    bool compute;            // このタイルを計算するか(長方形と重なるか)
    int32_t mode;
    int32_t r0, r1, c0, c1;  // 長方形(mode 1 のとき)
};

// tile_range:点の範囲 [lo, hi](格子の点の番号。lo > hi なら空)と重なるタイルの範囲 [first, end)(格子全体のタイルの番号。空なら first = end)
// 位置づけ:reader・compute・writer が、かけらの段 s の範囲から、計算するタイルを決めるのに使う(行優先:北の行から、各行は西から)
inline void tile_range(int32_t lo, int32_t hi, int32_t& first, int32_t& end) {
    if (lo > hi) {
        first = 0;
        end = 0;
        return;
    }
    first = lo / 32;
    end = hi / 32 + 1;
}

// plan_rect:長方形 [x_lo, x_hi] × [y_lo, y_hi](格子の点)とタイル (gx, gy) の重なり。重なれば計算し、タイル全体なら丸ごと、一部なら長方形だけ書く
inline TilePlan plan_rect(int32_t x_lo, int32_t x_hi, int32_t y_lo, int32_t y_hi, int32_t gx, int32_t gy) {
    TilePlan plan = {false, 0, 0, 31, 0, 31};
    plan.c0 = (x_lo - gx * 32 > 0) ? x_lo - gx * 32 : 0;
    plan.c1 = (x_hi - gx * 32 < 31) ? x_hi - gx * 32 : 31;
    plan.r0 = (y_lo - gy * 32 > 0) ? y_lo - gy * 32 : 0;
    plan.r1 = (y_hi - gy * 32 < 31) ? y_hi - gy * 32 : 31;
    plan.compute = (plan.c0 <= plan.c1) && (plan.r0 <= plan.r1);
    plan.mode = (plan.c0 == 0 && plan.c1 == 31 && plan.r0 == 0 && plan.r1 == 31) ? 0 : 1;
    return plan;
}

// face_part:タイルの長方形 plan(タイルの中の行 r0〜r1・列 c0〜c1)のうち、面 (face_row, face_col)(16 × 16 点。0 = 上・左、1 = 下・右)にかかる部分の行・列を求める。かからなければ false
inline bool face_part(const TilePlan& plan, int32_t face_row, int32_t face_col, int32_t& rr0, int32_t& rr1, int32_t& cc0, int32_t& cc1) {
    rr0 = (plan.r0 > face_row * 16) ? plan.r0 : face_row * 16;
    rr1 = (plan.r1 < face_row * 16 + 15) ? plan.r1 : face_row * 16 + 15;
    cc0 = (plan.c0 > face_col * 16) ? plan.c0 : face_col * 16;
    cc1 = (plan.c1 < face_col * 16 + 15) ? plan.c1 : face_col * 16 + 15;
    return rr0 <= rr1 && cc0 <= cc1;
}

// staged_bytes_before:受け取る側のコア (cx, cy) が、この種類(フェーズ phase、段の数 phase_levels、横・縦が D か)で、ほかのコアから受け取る場所(CB c_7)に
//   書き込まれるバイト数を、決まった順番で足した値のうち、かけら (stop_px, stop_py) より前の分(stop_px < 0 なら全部)を返す(2026-12-21。_A を「送信」にしたときに足し、同じ日に小さくした)
//   受け取る場所に置くのは、かけらが書く点を囲む長方形(piece_footprint)と一部だけ重なるタイルの、列が面の途中で切れる面だけ。その面の行 r0〜r1(1 行 32 バイト)を、A・B の順に続けて置く
//   (列が面の 16 列ぜんぶなら、行 r0〜r1 は面の中で続いているので、相手の計算する場所に直接書き込める。点ごとには NoC で書けない(16 バイト単位)ので、列が切れる面だけ受け取る場所を通す)
//   順番:かけらの縦の番号 → 横の番号(受け取る側が持ち主のかけらは飛ばす)、かけらの中はタイルの行優先、タイルの中は面 0(左上)・1(右上)・2(左下)・3(右下)
//   タイルは受け取る側の計算する場所(塊のまわり halo タイル)の中だけ
// 位置づけ:受け取る場所の中の位置を、送る側(writer の【フェーズ 2】)と受け取る側(【フェーズ 3】)とホスト(ページの数)で同じに決める
inline int32_t staged_bytes_before(const Axis& axis_x, const Axis& axis_y, int32_t cx, int32_t cy, int32_t halo, int32_t phase, int32_t phase_levels, bool x_d, bool y_d,
                                   int32_t stop_px, int32_t stop_py) {
    const int32_t origin_x = cx * axis_x.per_core - halo;  // 受け取る側の計算する場所の左上のタイル(格子全体の座標)
    const int32_t origin_y = cy * axis_y.per_core - halo;
    const int32_t end_x = origin_x + axis_x.per_core + 2 * halo;  // 右下 + 1
    const int32_t end_y = origin_y + axis_y.per_core + 2 * halo;
    int32_t bytes = 0;
    for (int32_t py = 0; py < piece_count(axis_y, phase, y_d); py++) {
        const int32_t owner_y = piece_owner(axis_y, phase, y_d, py);
        int32_t fy_lo, fy_hi;
        piece_footprint(axis_y, phase, y_d, py, phase_levels, fy_lo, fy_hi);
        for (int32_t px = 0; px < piece_count(axis_x, phase, x_d); px++) {
            if (px == stop_px && py == stop_py) {
                return bytes;
            }
            if (piece_owner(axis_x, phase, x_d, px) == cx && owner_y == cy) {
                continue;  // 受け取る側が持ち主のかけら
            }
            int32_t fx_lo, fx_hi;
            piece_footprint(axis_x, phase, x_d, px, phase_levels, fx_lo, fx_hi);
            int32_t first_gx, end_gx, first_gy, end_gy;
            tile_range(fx_lo, fx_hi, first_gx, end_gx);
            tile_range(fy_lo, fy_hi, first_gy, end_gy);
            first_gx = (first_gx > origin_x) ? first_gx : origin_x;
            first_gy = (first_gy > origin_y) ? first_gy : origin_y;
            end_gx = (end_gx < end_x) ? end_gx : end_x;
            end_gy = (end_gy < end_y) ? end_gy : end_y;
            for (int32_t gy = first_gy; gy < end_gy; gy++) {
                for (int32_t gx = first_gx; gx < end_gx; gx++) {
                    const TilePlan plan = plan_rect(fx_lo, fx_hi, fy_lo, fy_hi, gx, gy);
                    if (plan.mode == 0) {
                        continue;  // タイル丸ごと:直接書き込む
                    }
                    for (int32_t face = 0; face < 4; face++) {
                        int32_t rr0, rr1, cc0, cc1;
                        if (!face_part(plan, face / 2, face % 2, rr0, rr1, cc0, cc1)) {
                            continue;
                        }
                        if (cc0 == (face % 2) * 16 && cc1 == (face % 2) * 16 + 15) {
                            continue;  // 列が面の 16 列ぜんぶ:直接書き込む
                        }
                        bytes += 2 * (rr1 - rr0 + 1) * 32;  // A・B
                    }
                }
            }
        }
    }
    return bytes;
}
