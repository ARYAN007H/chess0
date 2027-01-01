use crate::attacks::*;
use crate::board::Board;
use crate::types::*;

#[inline(always)]
fn push_promos(list: &mut MoveList, from: usize, to: usize, is_cap: bool) {
    if is_cap {
        list.push(Move::new(from, to, FLAG_PROMO_CAP_Q));
        list.push(Move::new(from, to, FLAG_PROMO_CAP_R));
        list.push(Move::new(from, to, FLAG_PROMO_CAP_B));
        list.push(Move::new(from, to, FLAG_PROMO_CAP_N));
    } else {
        list.push(Move::new(from, to, FLAG_PROMO_Q));
        list.push(Move::new(from, to, FLAG_PROMO_R));
        list.push(Move::new(from, to, FLAG_PROMO_B));
        list.push(Move::new(from, to, FLAG_PROMO_N));
    }
}

const GEN_ALL: u8 = 0;
const GEN_CAPS: u8 = 1;
const GEN_QUIETS: u8 = 2;

#[inline(always)]
fn emit_piece_moves<const MODE: u8>(
    list: &mut MoveList,
    from: usize,
    targets: u64,
    theirs: u64,
) {
    if MODE == GEN_CAPS {
        let mut caps = targets;
        while caps != 0 {
            let to = pop_lsb(&mut caps);
            list.push(Move::new(from, to, FLAG_CAPTURE));
        }
    } else if MODE == GEN_QUIETS {
        let mut quiets = targets;
        while quiets != 0 {
            let to = pop_lsb(&mut quiets);
            list.push(Move::new(from, to, FLAG_QUIET));
        }
    } else {
        let mut caps = targets & theirs;
        while caps != 0 {
            let to = pop_lsb(&mut caps);
            list.push(Move::new(from, to, FLAG_CAPTURE));
        }
        let mut quiets = targets & !theirs;
        while quiets != 0 {
            let to = pop_lsb(&mut quiets);
            list.push(Move::new(from, to, FLAG_QUIET));
        }
    }
}

#[inline(always)]
fn checkers_and_pinned<const US: usize>(b: &Board, ksq: usize) -> (u64, u64) {
    let them = US ^ 1;
    let ours = b.colors[US];
    let theirs = b.colors[them];

    let e_pawns = b.pieces[PAWN as usize] & theirs;
    let e_knights = b.pieces[KNIGHT as usize] & theirs;
    let e_bq = (b.pieces[BISHOP as usize] | b.pieces[QUEEN as usize]) & theirs;
    let e_rq = (b.pieces[ROOK as usize] | b.pieces[QUEEN as usize]) & theirs;

    let mut checkers = (pawn_attacks(US, ksq) & e_pawns) | (knight_attacks(ksq) & e_knights);
    let mut pinned = 0u64;

    let mut snipers = (rook_attacks(ksq, theirs) & e_rq) | (bishop_attacks(ksq, theirs) & e_bq);
    while snipers != 0 {
        let s = pop_lsb(&mut snipers);
        let between = between_bb(ksq, s) & ours;
        if between == 0 {
            checkers |= 1u64 << s;
        } else if (between & between.wrapping_sub(1)) == 0 {
            pinned |= between;
        }
    }
    (checkers, pinned)
}

#[inline(always)]
pub fn checkers_and_pinned_pub(b: &Board) -> (u64, u64) {
    if b.stm == WHITE as u8 {
        let ksq = (b.pieces[KING as usize] & b.colors[WHITE]).trailing_zeros() as usize;
        checkers_and_pinned::<WHITE>(b, ksq)
    } else {
        let ksq = (b.pieces[KING as usize] & b.colors[BLACK]).trailing_zeros() as usize;
        checkers_and_pinned::<BLACK>(b, ksq)
    }
}

#[inline(always)]
fn gen_pawns_unpinned<const US: usize, const CAPS_ONLY: bool>(
    list: &mut MoveList,
    free_pawns: u64,
    empty: u64,
    theirs: u64,
    check_mask: u64,
) {
    if US == WHITE {
        let push1 = (free_pawns << 8) & empty;
        let push1_valid = push1 & check_mask;

        let mut p1_promos = push1_valid & RANK_8;
        if p1_promos != 0 {
            while p1_promos != 0 {
                let to = pop_lsb(&mut p1_promos);
                if CAPS_ONLY {
                    list.push(Move::new(to - 8, to, FLAG_PROMO_Q));
                } else {
                    push_promos(list, to - 8, to, false);
                }
            }
        }
        if !CAPS_ONLY {
            let mut p1_quiets = push1_valid & !RANK_8;
            while p1_quiets != 0 {
                let to = pop_lsb(&mut p1_quiets);
                list.push(Move::new(to - 8, to, FLAG_QUIET));
            }
            let mut push2 = ((push1 & RANK_3) << 8) & empty & check_mask;
            while push2 != 0 {
                let to = pop_lsb(&mut push2);
                list.push(Move::new(to - 16, to, FLAG_DOUBLE_PUSH));
            }
        }

        let cap_l = ((free_pawns & !FILE_A) << 7) & theirs & check_mask;
        if cap_l != 0 {
            let mut cl_promos = cap_l & RANK_8;
            while cl_promos != 0 {
                let to = pop_lsb(&mut cl_promos);
                if CAPS_ONLY {
                    list.push(Move::new(to - 7, to, FLAG_PROMO_CAP_Q));
                } else {
                    push_promos(list, to - 7, to, true);
                }
            }
            let mut cl_norm = cap_l & !RANK_8;
            while cl_norm != 0 {
                let to = pop_lsb(&mut cl_norm);
                list.push(Move::new(to - 7, to, FLAG_CAPTURE));
            }
        }

        let cap_r = ((free_pawns & !FILE_H) << 9) & theirs & check_mask;
        if cap_r != 0 {
            let mut cr_promos = cap_r & RANK_8;
            while cr_promos != 0 {
                let to = pop_lsb(&mut cr_promos);
                if CAPS_ONLY {
                    list.push(Move::new(to - 9, to, FLAG_PROMO_CAP_Q));
                } else {
                    push_promos(list, to - 9, to, true);
                }
            }
            let mut cr_norm = cap_r & !RANK_8;
            while cr_norm != 0 {
                let to = pop_lsb(&mut cr_norm);
                list.push(Move::new(to - 9, to, FLAG_CAPTURE));
            }
        }
    } else {
        let push1 = (free_pawns >> 8) & empty;
        let push1_valid = push1 & check_mask;

        let mut p1_promos = push1_valid & RANK_1;
        if p1_promos != 0 {
            while p1_promos != 0 {
                let to = pop_lsb(&mut p1_promos);
                if CAPS_ONLY {
                    list.push(Move::new(to + 8, to, FLAG_PROMO_Q));
                } else {
                    push_promos(list, to + 8, to, false);
                }
            }
        }
        if !CAPS_ONLY {
            let mut p1_quiets = push1_valid & !RANK_1;
            while p1_quiets != 0 {
                let to = pop_lsb(&mut p1_quiets);
                list.push(Move::new(to + 8, to, FLAG_QUIET));
            }
            let mut push2 = ((push1 & RANK_6) >> 8) & empty & check_mask;
            while push2 != 0 {
                let to = pop_lsb(&mut push2);
                list.push(Move::new(to + 16, to, FLAG_DOUBLE_PUSH));
            }
        }

        let cap_r = ((free_pawns & !FILE_H) >> 7) & theirs & check_mask;
        if cap_r != 0 {
            let mut cr_promos = cap_r & RANK_1;
            while cr_promos != 0 {
                let to = pop_lsb(&mut cr_promos);
                if CAPS_ONLY {
                    list.push(Move::new(to + 7, to, FLAG_PROMO_CAP_Q));
                } else {
                    push_promos(list, to + 7, to, true);
                }
            }
            let mut cr_norm = cap_r & !RANK_1;
            while cr_norm != 0 {
                let to = pop_lsb(&mut cr_norm);
                list.push(Move::new(to + 7, to, FLAG_CAPTURE));
            }
        }

        let cap_l = ((free_pawns & !FILE_A) >> 9) & theirs & check_mask;
        if cap_l != 0 {
            let mut cl_promos = cap_l & RANK_1;
            while cl_promos != 0 {
                let to = pop_lsb(&mut cl_promos);
                if CAPS_ONLY {
                    list.push(Move::new(to + 9, to, FLAG_PROMO_CAP_Q));
                } else {
                    push_promos(list, to + 9, to, true);
                }
            }
            let mut cl_norm = cap_l & !RANK_1;
            while cl_norm != 0 {
                let to = pop_lsb(&mut cl_norm);
                list.push(Move::new(to + 9, to, FLAG_CAPTURE));
            }
        }
    }
}

#[cold]
#[inline(never)]
fn gen_ep<const US: usize>(
    b: &Board,
    list: &mut MoveList,
    ksq: usize,
    occ: u64,
    theirs: u64,
    my_pawns: u64,
    checkers: u64,
    check_mask: u64,
) {
    let them = US ^ 1;
    let ep = b.ep_sq as usize;
    let cap_sq = if US == WHITE { ep - 8 } else { ep + 8 };
    if checkers == 0 || checkers == (1u64 << cap_sq) || ((1u64 << ep) & check_mask) != 0 {
        let e_bq = (b.pieces[BISHOP as usize] | b.pieces[QUEEN as usize]) & theirs;
        let e_rq = (b.pieces[ROOK as usize] | b.pieces[QUEEN as usize]) & theirs;
        let mut ep_froms = pawn_attacks(them, ep) & my_pawns;
        while ep_froms != 0 {
            let from = pop_lsb(&mut ep_froms);
            let occ_after = (occ ^ (1u64 << from) ^ (1u64 << cap_sq)) | (1u64 << ep);
            if (rook_attacks(ksq, occ_after) & e_rq) == 0
                && (bishop_attacks(ksq, occ_after) & e_bq) == 0
            {
                list.push(Move::new(from, ep, FLAG_EP));
            }
        }
    }
}

#[cold]
#[inline(never)]
fn gen_evasions_non_king<const US: usize>(
    b: &Board,
    list: &mut MoveList,
    ksq: usize,
    checkers: u64,
    pinned: u64,
) {
    if (checkers & checkers.wrapping_sub(1)) != 0 {
        return;
    }

    let ours = b.colors[US];
    let theirs = b.colors[US ^ 1];
    let occ = ours | theirs;
    let empty = !occ;
    let csq = checkers.trailing_zeros() as usize;
    let check_mask = checkers | between_bb(ksq, csq);
    let valid_dest = !ours & check_mask;

    let my_pawns = b.pieces[PAWN as usize] & ours;
    gen_pawns_unpinned::<US, false>(list, my_pawns & !pinned, empty, theirs, check_mask);

    if b.ep_sq < 64 {
        gen_ep::<US>(b, list, ksq, occ, theirs, my_pawns, checkers, check_mask);
    }

    let mut knights = b.pieces[KNIGHT as usize] & ours & !pinned;
    while knights != 0 {
        let from = pop_lsb(&mut knights);
        let targets = knight_attacks(from) & valid_dest;
        emit_piece_moves::<GEN_ALL>(list, from, targets, theirs);
    }

    let mut bq = (b.pieces[BISHOP as usize] | b.pieces[QUEEN as usize]) & ours & !pinned;
    while bq != 0 {
        let from = pop_lsb(&mut bq);
        let targets = bishop_attacks(from, occ) & valid_dest;
        emit_piece_moves::<GEN_ALL>(list, from, targets, theirs);
    }

    let mut rq = (b.pieces[ROOK as usize] | b.pieces[QUEEN as usize]) & ours & !pinned;
    while rq != 0 {
        let from = pop_lsb(&mut rq);
        let targets = rook_attacks(from, occ) & valid_dest;
        emit_piece_moves::<GEN_ALL>(list, from, targets, theirs);
    }
}

#[inline(always)]
fn gen_pawns_quiets_only<const US: usize>(
    list: &mut MoveList,
    free_pawns: u64,
    empty: u64,
    theirs: u64,
) {
    if US == WHITE {
        let push1 = (free_pawns << 8) & empty;
        let mut p1_promos = push1 & RANK_8;
        while p1_promos != 0 {
            let to = pop_lsb(&mut p1_promos);
            list.push(Move::new(to - 8, to, FLAG_PROMO_R));
            list.push(Move::new(to - 8, to, FLAG_PROMO_B));
            list.push(Move::new(to - 8, to, FLAG_PROMO_N));
        }
        let mut p1_quiets = push1 & !RANK_8;
        while p1_quiets != 0 {
            let to = pop_lsb(&mut p1_quiets);
            list.push(Move::new(to - 8, to, FLAG_QUIET));
        }
        let mut push2 = ((push1 & RANK_3) << 8) & empty;
        while push2 != 0 {
            let to = pop_lsb(&mut push2);
            list.push(Move::new(to - 16, to, FLAG_DOUBLE_PUSH));
        }
        let mut cl_promos = ((free_pawns & !FILE_A) << 7) & theirs & RANK_8;
        while cl_promos != 0 {
            let to = pop_lsb(&mut cl_promos);
            list.push(Move::new(to - 7, to, FLAG_PROMO_CAP_R));
            list.push(Move::new(to - 7, to, FLAG_PROMO_CAP_B));
            list.push(Move::new(to - 7, to, FLAG_PROMO_CAP_N));
        }
        let mut cr_promos = ((free_pawns & !FILE_H) << 9) & theirs & RANK_8;
        while cr_promos != 0 {
            let to = pop_lsb(&mut cr_promos);
            list.push(Move::new(to - 9, to, FLAG_PROMO_CAP_R));
            list.push(Move::new(to - 9, to, FLAG_PROMO_CAP_B));
            list.push(Move::new(to - 9, to, FLAG_PROMO_CAP_N));
        }
    } else {
        let push1 = (free_pawns >> 8) & empty;
        let mut p1_promos = push1 & RANK_1;
        while p1_promos != 0 {
            let to = pop_lsb(&mut p1_promos);
            list.push(Move::new(to + 8, to, FLAG_PROMO_R));
            list.push(Move::new(to + 8, to, FLAG_PROMO_B));
            list.push(Move::new(to + 8, to, FLAG_PROMO_N));
        }
        let mut p1_quiets = push1 & !RANK_1;
        while p1_quiets != 0 {
            let to = pop_lsb(&mut p1_quiets);
            list.push(Move::new(to + 8, to, FLAG_QUIET));
        }
        let mut push2 = ((push1 & RANK_6) >> 8) & empty;
        while push2 != 0 {
            let to = pop_lsb(&mut push2);
            list.push(Move::new(to + 16, to, FLAG_DOUBLE_PUSH));
        }
        let mut cl_promos = ((free_pawns & !FILE_A) >> 9) & theirs & RANK_1;
        while cl_promos != 0 {
            let to = pop_lsb(&mut cl_promos);
            list.push(Move::new(to + 9, to, FLAG_PROMO_CAP_R));
            list.push(Move::new(to + 9, to, FLAG_PROMO_CAP_B));
            list.push(Move::new(to + 9, to, FLAG_PROMO_CAP_N));
        }
        let mut cr_promos = ((free_pawns & !FILE_H) >> 7) & theirs & RANK_1;
        while cr_promos != 0 {
            let to = pop_lsb(&mut cr_promos);
            list.push(Move::new(to + 7, to, FLAG_PROMO_CAP_R));
            list.push(Move::new(to + 7, to, FLAG_PROMO_CAP_B));
            list.push(Move::new(to + 7, to, FLAG_PROMO_CAP_N));
        }
    }
}

#[inline(always)]
fn gen_legal_side_cp<const US: usize, const MODE: u8>(
    b: &Board,
    list: &mut MoveList,
    checkers: u64,
    pinned: u64,
) {
    list.len = 0;
    let them = US ^ 1;
    let ours = b.colors[US];
    let theirs = b.colors[them];
    let occ = ours | theirs;
    let empty = !occ;
    let ksq = (b.pieces[KING as usize] & ours).trailing_zeros() as usize;

    // 1. King moves
    let occ_no_king = occ ^ (1u64 << ksq);
    let mut kmoves = king_attacks(ksq)
        & if MODE == GEN_QUIETS {
            empty
        } else if MODE == GEN_CAPS && checkers == 0 {
            theirs
        } else {
            !ours
        };
    while kmoves != 0 {
        let to = pop_lsb(&mut kmoves);
        if !b.is_attacked_by(to, them, occ_no_king) {
            let flag = if MODE == GEN_QUIETS {
                FLAG_QUIET
            } else if MODE == GEN_CAPS && checkers == 0 {
                FLAG_CAPTURE
            } else if (theirs & (1u64 << to)) != 0 {
                FLAG_CAPTURE
            } else {
                FLAG_QUIET
            };
            list.push(Move::new(ksq, to, flag));
        }
    }

    if checkers != 0 {
        gen_evasions_non_king::<US>(b, list, ksq, checkers, pinned);
        return;
    }

    // 2. Castling (not generated in GEN_CAPS)
    if MODE != GEN_CAPS {
        if US == WHITE {
            if (b.castling & 3) != 0 {
                if (b.castling & 1) != 0
                    && (occ & 0x0000_0000_0000_0060) == 0
                    && !b.is_attacked_by(5, BLACK, occ)
                    && !b.is_attacked_by(6, BLACK, occ)
                {
                    list.push(Move::new(4, 6, FLAG_KCASTLE));
                }
                if (b.castling & 2) != 0
                    && (occ & 0x0000_0000_0000_000E) == 0
                    && !b.is_attacked_by(3, BLACK, occ)
                    && !b.is_attacked_by(2, BLACK, occ)
                {
                    list.push(Move::new(4, 2, FLAG_QCASTLE));
                }
            }
        } else if (b.castling & 12) != 0 {
            if (b.castling & 4) != 0
                && (occ & 0x6000_0000_0000_0000) == 0
                && !b.is_attacked_by(61, WHITE, occ)
                && !b.is_attacked_by(62, WHITE, occ)
            {
                list.push(Move::new(60, 62, FLAG_KCASTLE));
            }
            if (b.castling & 8) != 0
                && (occ & 0x0E00_0000_0000_0000) == 0
                && !b.is_attacked_by(59, WHITE, occ)
                && !b.is_attacked_by(58, WHITE, occ)
            {
                list.push(Move::new(60, 58, FLAG_QCASTLE));
            }
        }
    }

    // 3. Pawns
    let my_pawns = b.pieces[PAWN as usize] & ours;
    if MODE == GEN_QUIETS {
        gen_pawns_quiets_only::<US>(list, my_pawns & !pinned, empty, theirs);
    } else if MODE == GEN_CAPS {
        gen_pawns_unpinned::<US, true>(list, my_pawns & !pinned, empty, theirs, !0u64);
    } else {
        gen_pawns_unpinned::<US, false>(list, my_pawns & !pinned, empty, theirs, !0u64);
    }

    let mut pinned_pawns = my_pawns & pinned;
    if pinned_pawns != 0 {
        while pinned_pawns != 0 {
            let from = pop_lsb(&mut pinned_pawns);
            let pin_ray = line_bb(ksq, from);
            if US == WHITE {
                let to1 = from + 8;
                if ((1u64 << to1) & empty & pin_ray) != 0 {
                    if to1 >= 56 {
                        if MODE == GEN_CAPS {
                            list.push(Move::new(from, to1, FLAG_PROMO_Q));
                        } else if MODE == GEN_QUIETS {
                            list.push(Move::new(from, to1, FLAG_PROMO_R));
                            list.push(Move::new(from, to1, FLAG_PROMO_B));
                            list.push(Move::new(from, to1, FLAG_PROMO_N));
                        } else {
                            push_promos(list, from, to1, false);
                        }
                    } else if MODE != GEN_CAPS {
                        list.push(Move::new(from, to1, FLAG_QUIET));
                        if (from >> 3) == 1 {
                            let to2 = from + 16;
                            if ((1u64 << to2) & empty & pin_ray) != 0 {
                                list.push(Move::new(from, to2, FLAG_DOUBLE_PUSH));
                            }
                        }
                    }
                }
                let mut caps = pawn_attacks(WHITE, from) & theirs & pin_ray;
                while caps != 0 {
                    let to = pop_lsb(&mut caps);
                    if to >= 56 {
                        if MODE == GEN_CAPS {
                            list.push(Move::new(from, to, FLAG_PROMO_CAP_Q));
                        } else if MODE == GEN_QUIETS {
                            list.push(Move::new(from, to, FLAG_PROMO_CAP_R));
                            list.push(Move::new(from, to, FLAG_PROMO_CAP_B));
                            list.push(Move::new(from, to, FLAG_PROMO_CAP_N));
                        } else {
                            push_promos(list, from, to, true);
                        }
                    } else if MODE != GEN_QUIETS {
                        list.push(Move::new(from, to, FLAG_CAPTURE));
                    }
                }
            } else {
                let to1 = from - 8;
                if ((1u64 << to1) & empty & pin_ray) != 0 {
                    if to1 < 8 {
                        if MODE == GEN_CAPS {
                            list.push(Move::new(from, to1, FLAG_PROMO_Q));
                        } else if MODE == GEN_QUIETS {
                            list.push(Move::new(from, to1, FLAG_PROMO_R));
                            list.push(Move::new(from, to1, FLAG_PROMO_B));
                            list.push(Move::new(from, to1, FLAG_PROMO_N));
                        } else {
                            push_promos(list, from, to1, false);
                        }
                    } else if MODE != GEN_CAPS {
                        list.push(Move::new(from, to1, FLAG_QUIET));
                        if (from >> 3) == 6 {
                            let to2 = from - 16;
                            if ((1u64 << to2) & empty & pin_ray) != 0 {
                                list.push(Move::new(from, to2, FLAG_DOUBLE_PUSH));
                            }
                        }
                    }
                }
                let mut caps = pawn_attacks(BLACK, from) & theirs & pin_ray;
                while caps != 0 {
                    let to = pop_lsb(&mut caps);
                    if to < 8 {
                        if MODE == GEN_CAPS {
                            list.push(Move::new(from, to, FLAG_PROMO_CAP_Q));
                        } else if MODE == GEN_QUIETS {
                            list.push(Move::new(from, to, FLAG_PROMO_CAP_R));
                            list.push(Move::new(from, to, FLAG_PROMO_CAP_B));
                            list.push(Move::new(from, to, FLAG_PROMO_CAP_N));
                        } else {
                            push_promos(list, from, to, true);
                        }
                    } else if MODE != GEN_QUIETS {
                        list.push(Move::new(from, to, FLAG_CAPTURE));
                    }
                }
            }
        }
    }

    if MODE != GEN_QUIETS && b.ep_sq < 64 {
        gen_ep::<US>(b, list, ksq, occ, theirs, my_pawns, 0, !0u64);
    }

    let dest_mask = if MODE == GEN_CAPS {
        theirs
    } else if MODE == GEN_QUIETS {
        empty
    } else {
        !ours
    };

    // 4. Knights
    let mut knights = b.pieces[KNIGHT as usize] & ours & !pinned;
    while knights != 0 {
        let from = pop_lsb(&mut knights);
        let targets = knight_attacks(from) & dest_mask;
        emit_piece_moves::<MODE>(list, from, targets, theirs);
    }

    // 5. Diagonal sliders (Bishops + Queens)
    let bq = (b.pieces[BISHOP as usize] | b.pieces[QUEEN as usize]) & ours;
    let mut free_bq = bq & !pinned;
    while free_bq != 0 {
        let from = pop_lsb(&mut free_bq);
        let targets = bishop_attacks(from, occ) & dest_mask;
        emit_piece_moves::<MODE>(list, from, targets, theirs);
    }
    let mut pin_bq = bq & pinned;
    if pin_bq != 0 {
        while pin_bq != 0 {
            let from = pop_lsb(&mut pin_bq);
            let targets = bishop_attacks(from, occ) & dest_mask & line_bb(ksq, from);
            emit_piece_moves::<MODE>(list, from, targets, theirs);
        }
    }

    // 6. Orthogonal sliders (Rooks + Queens)
    let rq = (b.pieces[ROOK as usize] | b.pieces[QUEEN as usize]) & ours;
    let mut free_rq = rq & !pinned;
    while free_rq != 0 {
        let from = pop_lsb(&mut free_rq);
        let targets = rook_attacks(from, occ) & dest_mask;
        emit_piece_moves::<MODE>(list, from, targets, theirs);
    }
    let mut pin_rq = rq & pinned;
    if pin_rq != 0 {
        while pin_rq != 0 {
            let from = pop_lsb(&mut pin_rq);
            let targets = rook_attacks(from, occ) & dest_mask & line_bb(ksq, from);
            emit_piece_moves::<MODE>(list, from, targets, theirs);
        }
    }
}

#[inline(always)]
pub fn gen_legal_side<const US: usize, const CAPS_ONLY: bool>(b: &Board, list: &mut MoveList) {
    let ksq = (b.pieces[KING as usize] & b.colors[US]).trailing_zeros() as usize;
    let (checkers, pinned) = checkers_and_pinned::<US>(b, ksq);
    if CAPS_ONLY {
        gen_legal_side_cp::<US, GEN_CAPS>(b, list, checkers, pinned);
    } else {
        gen_legal_side_cp::<US, GEN_ALL>(b, list, checkers, pinned);
    }
}

#[inline(always)]
pub fn gen_legal(b: &Board, list: &mut MoveList) {
    if b.stm == WHITE as u8 {
        gen_legal_side::<WHITE, false>(b, list);
    } else {
        gen_legal_side::<BLACK, false>(b, list);
    }
}

/// Generates strictly legal captures + queen promotions (or all evasions if in check).
#[inline(always)]
pub fn gen_captures(b: &Board, list: &mut MoveList) {
    if b.stm == WHITE as u8 {
        gen_legal_side::<WHITE, true>(b, list);
    } else {
        gen_legal_side::<BLACK, true>(b, list);
    }
}

/// Precomputed (checkers, pinned) variant: zero redundant slider attack lookups.
#[inline(always)]
pub fn gen_captures_cp(b: &Board, list: &mut MoveList, checkers: u64, pinned: u64) {
    if b.stm == WHITE as u8 {
        gen_legal_side_cp::<WHITE, GEN_CAPS>(b, list, checkers, pinned);
    } else {
        gen_legal_side_cp::<BLACK, GEN_CAPS>(b, list, checkers, pinned);
    }
}

/// Generates strictly legal quiet moves + underpromotions (caller guarantees checkers == 0).
#[inline(always)]
pub fn gen_quiets_cp(b: &Board, list: &mut MoveList, pinned: u64) {
    if b.stm == WHITE as u8 {
        gen_legal_side_cp::<WHITE, GEN_QUIETS>(b, list, 0, pinned);
    } else {
        gen_legal_side_cp::<BLACK, GEN_QUIETS>(b, list, 0, pinned);
    }
}
