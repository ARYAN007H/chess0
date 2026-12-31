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

#[inline(always)]
fn checkers_and_pinned(b: &Board, us: usize, ksq: usize) -> (u64, u64) {
    let them = us ^ 1;
    let ours = b.colors[us];
    let theirs = b.colors[them];

    let e_pawns = b.pieces[PAWN as usize] & theirs;
    let e_knights = b.pieces[KNIGHT as usize] & theirs;
    let e_bq = (b.pieces[BISHOP as usize] | b.pieces[QUEEN as usize]) & theirs;
    let e_rq = (b.pieces[ROOK as usize] | b.pieces[QUEEN as usize]) & theirs;

    let mut checkers = (pawn_attacks(us, ksq) & e_pawns) | (knight_attacks(ksq) & e_knights);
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
fn emit_piece_moves(list: &mut MoveList, from: usize, targets: u64, theirs: u64) {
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

pub fn gen_legal(b: &Board, list: &mut MoveList) {
    list.len = 0;
    let us = b.stm;
    let them = us ^ 1;
    let ours = b.colors[us];
    let theirs = b.colors[them];
    let occ = ours | theirs;
    let empty = !occ;
    let ksq = (b.pieces[KING as usize] & ours).trailing_zeros() as usize;

    let (checkers, pinned) = checkers_and_pinned(b, us, ksq);

    // 1. King moves (always legal-checked with king removed from occ)
    let occ_no_king = occ ^ (1u64 << ksq);
    let mut kmoves = king_attacks(ksq) & !ours;
    while kmoves != 0 {
        let to = pop_lsb(&mut kmoves);
        if !b.is_attacked_by(to, them, occ_no_king) {
            let flag = if (theirs & (1u64 << to)) != 0 {
                FLAG_CAPTURE
            } else {
                FLAG_QUIET
            };
            list.push(Move::new(ksq, to, flag));
        }
    }

    // Double check: only king moves can be legal
    if (checkers & checkers.wrapping_sub(1)) != 0 {
        return;
    }

    let check_mask = if checkers != 0 {
        let csq = checkers.trailing_zeros() as usize;
        checkers | between_bb(ksq, csq)
    } else {
        !0u64
    };

    // 2. Castling (only when not in check)
    if checkers == 0 {
        if us == WHITE {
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
        } else {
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
    let free_pawns = my_pawns & !pinned;
    let pinned_pawns = if checkers == 0 { my_pawns & pinned } else { 0 };

    if us == WHITE {
        // Unpinned pawns (bitboard parallel)
        let push1 = (free_pawns << 8) & empty;
        let mut push2 = ((push1 & RANK_3) << 8) & empty & check_mask;
        let push1_valid = push1 & check_mask;

        let mut p1_promos = push1_valid & RANK_8;
        while p1_promos != 0 {
            let to = pop_lsb(&mut p1_promos);
            push_promos(list, to - 8, to, false);
        }
        let mut p1_quiets = push1_valid & !RANK_8;
        while p1_quiets != 0 {
            let to = pop_lsb(&mut p1_quiets);
            list.push(Move::new(to - 8, to, FLAG_QUIET));
        }
        while push2 != 0 {
            let to = pop_lsb(&mut push2);
            list.push(Move::new(to - 16, to, FLAG_DOUBLE_PUSH));
        }

        let cap_l = ((free_pawns & !FILE_A) << 7) & theirs & check_mask;
        let mut cl_promos = cap_l & RANK_8;
        while cl_promos != 0 {
            let to = pop_lsb(&mut cl_promos);
            push_promos(list, to - 7, to, true);
        }
        let mut cl_norm = cap_l & !RANK_8;
        while cl_norm != 0 {
            let to = pop_lsb(&mut cl_norm);
            list.push(Move::new(to - 7, to, FLAG_CAPTURE));
        }

        let cap_r = ((free_pawns & !FILE_H) << 9) & theirs & check_mask;
        let mut cr_promos = cap_r & RANK_8;
        while cr_promos != 0 {
            let to = pop_lsb(&mut cr_promos);
            push_promos(list, to - 9, to, true);
        }
        let mut cr_norm = cap_r & !RANK_8;
        while cr_norm != 0 {
            let to = pop_lsb(&mut cr_norm);
            list.push(Move::new(to - 9, to, FLAG_CAPTURE));
        }

        // Pinned pawns (only when not in check)
        let mut pp = pinned_pawns;
        while pp != 0 {
            let from = pop_lsb(&mut pp);
            let pin_ray = line_bb(ksq, from);
            let to1 = from + 8;
            if ((1u64 << to1) & empty & pin_ray) != 0 {
                if to1 >= 56 {
                    push_promos(list, from, to1, false);
                } else {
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
                    push_promos(list, from, to, true);
                } else {
                    list.push(Move::new(from, to, FLAG_CAPTURE));
                }
            }
        }
    } else {
        // Black unpinned pawns (bitboard parallel)
        let push1 = (free_pawns >> 8) & empty;
        let mut push2 = ((push1 & RANK_6) >> 8) & empty & check_mask;
        let push1_valid = push1 & check_mask;

        let mut p1_promos = push1_valid & RANK_1;
        while p1_promos != 0 {
            let to = pop_lsb(&mut p1_promos);
            push_promos(list, to + 8, to, false);
        }
        let mut p1_quiets = push1_valid & !RANK_1;
        while p1_quiets != 0 {
            let to = pop_lsb(&mut p1_quiets);
            list.push(Move::new(to + 8, to, FLAG_QUIET));
        }
        while push2 != 0 {
            let to = pop_lsb(&mut push2);
            list.push(Move::new(to + 16, to, FLAG_DOUBLE_PUSH));
        }

        let cap_r = ((free_pawns & !FILE_H) >> 7) & theirs & check_mask;
        let mut cr_promos = cap_r & RANK_1;
        while cr_promos != 0 {
            let to = pop_lsb(&mut cr_promos);
            push_promos(list, to + 7, to, true);
        }
        let mut cr_norm = cap_r & !RANK_1;
        while cr_norm != 0 {
            let to = pop_lsb(&mut cr_norm);
            list.push(Move::new(to + 7, to, FLAG_CAPTURE));
        }

        let cap_l = ((free_pawns & !FILE_A) >> 9) & theirs & check_mask;
        let mut cl_promos = cap_l & RANK_1;
        while cl_promos != 0 {
            let to = pop_lsb(&mut cl_promos);
            push_promos(list, to + 9, to, true);
        }
        let mut cl_norm = cap_l & !RANK_1;
        while cl_norm != 0 {
            let to = pop_lsb(&mut cl_norm);
            list.push(Move::new(to + 9, to, FLAG_CAPTURE));
        }

        // Black pinned pawns (only when not in check)
        let mut pp = pinned_pawns;
        while pp != 0 {
            let from = pop_lsb(&mut pp);
            let pin_ray = line_bb(ksq, from);
            let to1 = from - 8;
            if ((1u64 << to1) & empty & pin_ray) != 0 {
                if to1 < 8 {
                    push_promos(list, from, to1, false);
                } else {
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
                    push_promos(list, from, to, true);
                } else {
                    list.push(Move::new(from, to, FLAG_CAPTURE));
                }
            }
        }
    }

    // 4. En Passant (exact check & horizontal/diagonal pin verification)
    if b.ep_sq < 64 {
        let ep = b.ep_sq as usize;
        let cap_sq = if us == WHITE { ep - 8 } else { ep + 8 };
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

    // 5. Knights (pinned knights can never move)
    let mut knights = b.pieces[KNIGHT as usize] & ours & !pinned;
    let valid_dest = !ours & check_mask;
    while knights != 0 {
        let from = pop_lsb(&mut knights);
        let targets = knight_attacks(from) & valid_dest;
        emit_piece_moves(list, from, targets, theirs);
    }

    // 6. Diagonal sliders (Bishops + Queens)
    let bq = (b.pieces[BISHOP as usize] | b.pieces[QUEEN as usize]) & ours;
    let mut free_bq = bq & !pinned;
    while free_bq != 0 {
        let from = pop_lsb(&mut free_bq);
        let targets = bishop_attacks(from, occ) & valid_dest;
        emit_piece_moves(list, from, targets, theirs);
    }
    if checkers == 0 {
        let mut pin_bq = bq & pinned;
        while pin_bq != 0 {
            let from = pop_lsb(&mut pin_bq);
            let targets = bishop_attacks(from, occ) & !ours & line_bb(ksq, from);
            emit_piece_moves(list, from, targets, theirs);
        }
    }

    // 7. Orthogonal sliders (Rooks + Queens)
    let rq = (b.pieces[ROOK as usize] | b.pieces[QUEEN as usize]) & ours;
    let mut free_rq = rq & !pinned;
    while free_rq != 0 {
        let from = pop_lsb(&mut free_rq);
        let targets = rook_attacks(from, occ) & valid_dest;
        emit_piece_moves(list, from, targets, theirs);
    }
    if checkers == 0 {
        let mut pin_rq = rq & pinned;
        while pin_rq != 0 {
            let from = pop_lsb(&mut pin_rq);
            let targets = rook_attacks(from, occ) & !ours & line_bb(ksq, from);
            emit_piece_moves(list, from, targets, theirs);
        }
    }
}
