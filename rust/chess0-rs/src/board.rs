use crate::attacks::{
    between_bb, bishop_attacks, king_attacks, knight_attacks, line_bb, pawn_attacks, rook_attacks,
};
use crate::types::*;
use crate::zobrist::ZOBRIST;

const CASTLING_MASK: [u8; 64] = {
    let mut m = [0x0Fu8; 64];
    m[0] &= !2;   // a1: WQ
    m[4] &= !3;   // e1: WK | WQ
    m[7] &= !1;   // h1: WK
    m[56] &= !8;  // a8: BQ
    m[60] &= !12; // e8: BK | BQ
    m[63] &= !4;  // h8: BK
    m
};

pub const SEE_VAL: [i32; 7] = [100, 320, 330, 500, 900, 20000, 0];

/// Compact NNUE accumulator delta emitted by make_undo (zero allocation, register-friendly).
#[derive(Copy, Clone, Default)]
pub struct NnueDelta {
    pub rem: [(u8, u8, u8); 2], // (color, piece, sq)
    pub add: [(u8, u8, u8); 2], // (color, piece, sq)
    pub rem_len: u8,
    pub add_len: u8,
    pub king_moved: u8, // bit 0 = white king moved, bit 1 = black king moved
}

#[derive(Copy, Clone, Default)]
pub struct Undo {
    pub hash: u64,
    pub pawn_hash: u64,
    pub non_pawn_hash: [u64; 2],
    pub minor_hash: u64,
    pub major_hash: u64,
    pub castling: u8,
    pub ep_sq: u8,
    pub captured: u8,
    pub halfmove: u16,
}

#[derive(Copy, Clone)]
#[repr(C, align(16))]
pub struct Board {
    pub pieces: [u64; 6],
    pub colors: [u64; 2],
    pub mailbox: [u8; 64],
    pub hash: u64,
    pub pawn_hash: u64,
    pub non_pawn_hash: [u64; 2],
    pub minor_hash: u64,
    pub major_hash: u64,
    pub stm: u8,
    pub castling: u8,
    pub ep_sq: u8,
    pub _pad: u8,
    pub halfmove: u16,
    pub _pad2: u16,
}

fn parse_u16_ascii(s: &str, default: u16) -> u16 {
    let mut val = 0u16;
    let mut any = false;
    for b in s.bytes() {
        if b.is_ascii_digit() {
            val = val.wrapping_mul(10).wrapping_add((b - b'0') as u16);
            any = true;
        }
    }
    if any { val } else { default }
}

impl Board {
    pub const STARTPOS_FEN: &'static str =
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

    pub fn from_fen(fen: &str) -> Self {
        let mut b = Self {
            pieces: [0; 6],
            colors: [0; 2],
            mailbox: [NONE; 64],
            hash: 0,
            pawn_hash: 0,
            non_pawn_hash: [0; 2],
            minor_hash: 0,
            major_hash: 0,
            stm: WHITE as u8,
            castling: 0,
            ep_sq: NO_SQ,
            _pad: 0,
            halfmove: 0,
            _pad2: 0,
        };

        let mut parts = fen.split_whitespace();
        let placement = match parts.next() {
            Some(p) => p,
            None => return b,
        };
        let mut rank = 7i32;
        let mut file = 0i32;
        for byte in placement.bytes() {
            match byte {
                b'/' => {
                    rank -= 1;
                    file = 0;
                }
                b'1'..=b'8' => {
                    file += (byte - b'0') as i32;
                }
                _ => {
                    let color = if byte.is_ascii_uppercase() { WHITE } else { BLACK };
                    let pc = match byte.to_ascii_lowercase() {
                        b'p' => PAWN,
                        b'n' => KNIGHT,
                        b'b' => BISHOP,
                        b'r' => ROOK,
                        b'q' => QUEEN,
                        b'k' => KING,
                        _ => continue,
                    };
                    if rank < 0 || rank >= 8 || file < 0 || file >= 8 {
                        continue;
                    }
                    let sq = (rank * 8 + file) as usize;
                    let bit = 1u64 << sq;
                    b.pieces[pc as usize] |= bit;
                    b.colors[color] |= bit;
                    b.mailbox[sq] = pc;
                    let k = ZOBRIST.piece[color][pc as usize][sq];
                    b.hash ^= k;
                    if pc == PAWN {
                        b.pawn_hash ^= k;
                    } else {
                        b.non_pawn_hash[color] ^= k;
                    }
                    if pc == KNIGHT || pc == BISHOP || pc == KING {
                        b.minor_hash ^= k;
                    }
                    if pc == ROOK || pc == QUEEN || pc == KING {
                        b.major_hash ^= k;
                    }
                    file += 1;
                }
            }
        }

        if let Some(side) = parts.next() {
            if side == "b" {
                b.stm = BLACK as u8;
                b.hash ^= ZOBRIST.side;
            }
        }

        if let Some(castle) = parts.next() {
            for byte in castle.bytes() {
                match byte {
                    b'K' => b.castling |= 1,
                    b'Q' => b.castling |= 2,
                    b'k' => b.castling |= 4,
                    b'q' => b.castling |= 8,
                    _ => {}
                }
            }
        }
        b.hash ^= ZOBRIST.castling[b.castling as usize];

        if let Some(ep) = parts.next() {
            let bytes = ep.as_bytes();
            if bytes.len() == 2
                && bytes[0] >= b'a'
                && bytes[0] <= b'h'
                && (bytes[1] == b'3' || bytes[1] == b'6')
            {
                let f = (bytes[0] - b'a') as usize;
                let r = (bytes[1] - b'1') as usize;
                b.ep_sq = (r * 8 + f) as u8;
                b.hash ^= ZOBRIST.ep[f];
            }
        }

        if let Some(hm) = parts.next() {
            b.halfmove = parse_u16_ascii(hm, 0);
        }
        if ((b.pieces[KING as usize] & b.colors[WHITE]) == 0
            || (b.pieces[KING as usize] & b.colors[BLACK]) == 0)
            && fen != Self::STARTPOS_FEN
        {
            return Self::from_fen(Self::STARTPOS_FEN);
        }
        b
    }

    #[inline(always)]
    pub fn occ(&self) -> u64 {
        self.colors[WHITE] | self.colors[BLACK]
    }

    /// Bitboard of all squares attacked by `color`'s pawns (1-cycle bitboard op).
    #[inline(always)]
    pub fn pawn_attacks_bb(&self, color: usize) -> u64 {
        let pawns = self.pieces[PAWN as usize] & self.colors[color];
        if color == WHITE {
            ((pawns & !0x0101_0101_0101_0101u64) << 7) | ((pawns & !0x8080_8080_8080_8080u64) << 9)
        } else {
            ((pawns & !0x0101_0101_0101_0101u64) >> 9) | ((pawns & !0x8080_8080_8080_8080u64) >> 7)
        }
    }

    /// Full bitboard of all squares attacked by `color` (pawns, king, knights, sliders).
    #[inline(always)]
    pub fn attacks_bb(&self, color: usize) -> u64 {
        let occ = self.colors[WHITE] | self.colors[BLACK];
        let ours = self.colors[color];
        let mut atk = self.pawn_attacks_bb(color);
        let k = self.pieces[KING as usize] & ours;
        if k != 0 {
            atk |= king_attacks(k.trailing_zeros() as usize);
        }
        let mut n = self.pieces[KNIGHT as usize] & ours;
        while n != 0 {
            atk |= knight_attacks(pop_lsb(&mut n));
        }
        let mut bq = (self.pieces[BISHOP as usize] | self.pieces[QUEEN as usize]) & ours;
        while bq != 0 {
            atk |= bishop_attacks(pop_lsb(&mut bq), occ);
        }
        let mut rq = (self.pieces[ROOK as usize] | self.pieces[QUEEN as usize]) & ours;
        while rq != 0 {
            atk |= rook_attacks(pop_lsb(&mut rq), occ);
        }
        atk
    }

    #[inline(always)]
    pub fn king_sq(&self, color: usize) -> usize {
        (self.pieces[KING as usize] & self.colors[color]).trailing_zeros() as usize
    }

    #[inline(always)]
    pub fn has_non_pawn_material(&self, color: usize) -> bool {
        let non_pawn = self.pieces[KNIGHT as usize]
            | self.pieces[BISHOP as usize]
            | self.pieces[ROOK as usize]
            | self.pieces[QUEEN as usize];
        (non_pawn & self.colors[color]) != 0
    }

    #[inline(always)]
    pub fn is_insufficient_material(&self) -> bool {
        if (self.pieces[PAWN as usize] | self.pieces[ROOK as usize] | self.pieces[QUEEN as usize]) != 0 {
            return false;
        }
        let minors = self.pieces[KNIGHT as usize] | self.pieces[BISHOP as usize];
        let cnt = minors.count_ones();
        if cnt <= 1 {
            return true;
        }
        if cnt == 2 && self.pieces[KNIGHT as usize] == 0 {
            const LIGHT_SQ: u64 = 0x55AA_55AA_55AA_55AA;
            let bishops = self.pieces[BISHOP as usize];
            return (bishops & LIGHT_SQ) == 0 || (bishops & !LIGHT_SQ) == 0;
        }
        false
    }

    #[inline(always)]
    pub fn is_attacked_by_masked(&self, sq: usize, by_color: usize, occ: u64, enemy_mask: u64) -> bool {
        let enemy = unsafe { *self.colors.get_unchecked(by_color) } & enemy_mask;
        if (pawn_attacks(by_color ^ 1, sq) & self.pieces[PAWN as usize] & enemy) != 0 {
            return true;
        }
        if (knight_attacks(sq) & self.pieces[KNIGHT as usize] & enemy) != 0 {
            return true;
        }
        if (king_attacks(sq) & self.pieces[KING as usize] & enemy) != 0 {
            return true;
        }
        let bq = (self.pieces[BISHOP as usize] | self.pieces[QUEEN as usize]) & enemy;
        if bq != 0 && (bishop_attacks(sq, occ) & bq) != 0 {
            return true;
        }
        let rq = (self.pieces[ROOK as usize] | self.pieces[QUEEN as usize]) & enemy;
        rq != 0 && (rook_attacks(sq, occ) & rq) != 0
    }

    #[inline(always)]
    pub fn is_attacked_by(&self, sq: usize, by_color: usize, occ: u64) -> bool {
        self.is_attacked_by_masked(sq, by_color, occ, !0u64)
    }

    #[inline(always)]
    pub fn in_check(&self) -> bool {
        let us = self.stm as usize;
        self.is_attacked_by(self.king_sq(us), us ^ 1, self.occ())
    }

    #[inline(always)]
    pub fn gives_check(&self, mv: Move) -> bool {
        let us = self.stm as usize;
        let them = us ^ 1;
        let ksq = self.king_sq(them);
        if ksq >= 64 {
            return false;
        }
        let from = mv.from();
        let to = mv.to();
        let from_bit = 1u64 << from;
        let to_bit = 1u64 << to;
        let pc = unsafe { *self.mailbox.get_unchecked(from) };
        let flags = mv.flags();
        let placed = if mv.is_promo() { mv.promo_piece() } else { pc };

        let mut occ = (self.occ() ^ from_bit) | to_bit;
        let mut our_bq = (self.pieces[BISHOP as usize] | self.pieces[QUEEN as usize]) & self.colors[us];
        let mut our_rq = (self.pieces[ROOK as usize] | self.pieces[QUEEN as usize]) & self.colors[us];

        our_bq &= !from_bit;
        our_rq &= !from_bit;

        if flags == FLAG_EP {
            let cap_sq = if us == WHITE { to - 8 } else { to + 8 };
            occ ^= 1u64 << cap_sq;
        } else if flags == FLAG_KCASTLE {
            let (rf, rt) = if us == WHITE { (7usize, 5usize) } else { (63usize, 61usize) };
            let r_mask = (1u64 << rf) | (1u64 << rt);
            occ ^= r_mask;
            our_rq ^= r_mask;
        } else if flags == FLAG_QCASTLE {
            let (rf, rt) = if us == WHITE { (0usize, 3usize) } else { (56usize, 59usize) };
            let r_mask = (1u64 << rf) | (1u64 << rt);
            occ ^= r_mask;
            our_rq ^= r_mask;
        }

        match placed {
            PAWN => {
                if (pawn_attacks(them, ksq) & to_bit) != 0 {
                    return true;
                }
            }
            KNIGHT => {
                if (knight_attacks(ksq) & to_bit) != 0 {
                    return true;
                }
            }
            BISHOP => {
                our_bq |= to_bit;
            }
            ROOK => {
                our_rq |= to_bit;
            }
            QUEEN => {
                our_bq |= to_bit;
                our_rq |= to_bit;
            }
            _ => {}
        }

        (our_bq != 0 && (bishop_attacks(ksq, occ) & our_bq) != 0)
            || (our_rq != 0 && (rook_attacks(ksq, occ) & our_rq) != 0)
    }

    #[inline(always)]
    pub fn attackers_to(&self, sq: usize, occ: u64) -> u64 {
        let bq = self.pieces[BISHOP as usize] | self.pieces[QUEEN as usize];
        let rq = self.pieces[ROOK as usize] | self.pieces[QUEEN as usize];
        (pawn_attacks(BLACK, sq) & self.pieces[PAWN as usize] & self.colors[WHITE])
            | (pawn_attacks(WHITE, sq) & self.pieces[PAWN as usize] & self.colors[BLACK])
            | (knight_attacks(sq) & self.pieces[KNIGHT as usize])
            | (king_attacks(sq) & self.pieces[KING as usize])
            | (bishop_attacks(sq, occ) & bq)
            | (rook_attacks(sq, occ) & rq)
    }

    /// Fast exact bitboard Static Exchange Evaluation (Stockfish threshold algorithm).
    /// Returns true iff SEE(mv) >= threshold.
    pub fn see_ge(&self, mv: Move, threshold: i32) -> bool {
        let from = mv.from();
        let to = mv.to();
        let flags = mv.flags();
        if flags == FLAG_KCASTLE || flags == FLAG_QCASTLE {
            return 0 >= threshold;
        }

        let next_victim = if mv.is_promo() {
            mv.promo_piece()
        } else {
            unsafe { *self.mailbox.get_unchecked(from) }
        };

        let cap_val = if flags == FLAG_EP {
            SEE_VAL[PAWN as usize]
        } else if mv.is_capture() {
            SEE_VAL[unsafe { *self.mailbox.get_unchecked(to) } as usize]
        } else {
            0
        };
        let promo_bonus = if mv.is_promo() {
            SEE_VAL[mv.promo_piece() as usize] - SEE_VAL[PAWN as usize]
        } else {
            0
        };

        let mut balance = cap_val + promo_bonus - threshold;
        if balance < 0 {
            return false;
        }
        balance -= SEE_VAL[next_victim as usize];
        if balance >= 0 {
            return true;
        }

        let mut occ = (self.occ() ^ (1u64 << from)) | (1u64 << to);
        if flags == FLAG_EP {
            let cap_sq = if self.stm as usize == WHITE { to - 8 } else { to + 8 };
            occ ^= 1u64 << cap_sq;
        }

        let diag = self.pieces[BISHOP as usize] | self.pieces[QUEEN as usize];
        let ortho = self.pieces[ROOK as usize] | self.pieces[QUEEN as usize];
        let mut attackers = self.attackers_to(to, occ) & occ;
        let mut stm = (self.stm as usize) ^ 1;

        loop {
            let my_atk = attackers & self.colors[stm];
            if my_atk == 0 {
                break;
            }

            // Pick least valuable attacker
            let mut lva_pc = KING;
            let mut lva_bb = 0u64;
            for pc in 0..6u8 {
                let bb = my_atk & self.pieces[pc as usize];
                if bb != 0 {
                    lva_pc = pc;
                    lva_bb = bb & bb.wrapping_neg();
                    break;
                }
            }

            stm ^= 1;
            balance = -balance - 1 - SEE_VAL[lva_pc as usize];
            if balance >= 0 {
                // If king captures while opponent still has attackers, opponent wins
                if lva_pc == KING && (attackers & self.colors[stm]) != 0 {
                    stm ^= 1;
                }
                break;
            }

            occ ^= lva_bb;
            if lva_pc == PAWN || lva_pc == BISHOP || lva_pc == QUEEN {
                attackers |= bishop_attacks(to, occ) & diag;
            }
            if lva_pc == ROOK || lva_pc == QUEEN {
                attackers |= rook_attacks(to, occ) & ortho;
            }
            attackers &= occ;
        }

        stm != (self.stm as usize)
    }

    /// Strict legality check for a TT move so MovePicker can try it WITHOUT calling gen_legal!
    pub fn is_legal_tt_move(&self, mv: Move) -> bool {
        if mv == Move::NULL {
            return false;
        }
        let us = self.stm as usize;
        let them = us ^ 1;
        let from = mv.from();
        let to = mv.to();
        if from == to {
            return false;
        }
        let from_bit = 1u64 << from;
        let to_bit = 1u64 << to;
        let ours = self.colors[us];
        let theirs = self.colors[them];
        if (ours & from_bit) == 0 || (ours & to_bit) != 0 {
            return false;
        }

        let pc = unsafe { *self.mailbox.get_unchecked(from) };
        let flags = mv.flags();
        let occ = ours | theirs;

        // Validate capture & promo flags against board
        if flags == FLAG_EP {
            if pc != PAWN || self.ep_sq as usize != to || (occ & to_bit) != 0 {
                return false;
            }
            if (pawn_attacks(them, to) & from_bit) == 0 {
                return false;
            }
            let cap_sq = if us == WHITE { to - 8 } else { to + 8 };
            let cap_bit = 1u64 << cap_sq;
            if (self.pieces[PAWN as usize] & theirs & cap_bit) == 0 {
                return false;
            }
            let ksq = self.king_sq(us);
            let occ_after = (occ ^ from_bit ^ cap_bit) | to_bit;
            return !self.is_attacked_by_masked(ksq, them, occ_after, !cap_bit);
        }

        if flags == FLAG_KCASTLE || flags == FLAG_QCASTLE {
            if pc != KING || self.in_check() {
                return false;
            }
            if us == WHITE {
                if flags == FLAG_KCASTLE {
                    return from == 4
                        && to == 6
                        && (self.castling & 1) != 0
                        && (occ & 0x0000_0000_0000_0060) == 0
                        && !self.is_attacked_by(5, BLACK, occ)
                        && !self.is_attacked_by(6, BLACK, occ);
                } else {
                    return from == 4
                        && to == 2
                        && (self.castling & 2) != 0
                        && (occ & 0x0000_0000_0000_000E) == 0
                        && !self.is_attacked_by(3, BLACK, occ)
                        && !self.is_attacked_by(2, BLACK, occ);
                }
            } else if flags == FLAG_KCASTLE {
                return from == 60
                    && to == 62
                    && (self.castling & 4) != 0
                    && (occ & 0x6000_0000_0000_0000) == 0
                    && !self.is_attacked_by(61, WHITE, occ)
                    && !self.is_attacked_by(62, WHITE, occ);
            } else {
                return from == 60
                    && to == 58
                    && (self.castling & 8) != 0
                    && (occ & 0x0E00_0000_0000_0000) == 0
                    && !self.is_attacked_by(59, WHITE, occ)
                    && !self.is_attacked_by(58, WHITE, occ);
            }
        }

        let target_occupied = (theirs & to_bit) != 0;
        if mv.is_capture() != target_occupied {
            return false;
        }
        if target_occupied && unsafe { *self.mailbox.get_unchecked(to) } == KING {
            return false;
        }

        // Piece movement rules
        match pc {
            PAWN => {
                let to_rank = to >> 3;
                let is_promo_rank = if us == WHITE { to_rank == 7 } else { to_rank == 0 };
                if mv.is_promo() != is_promo_rank {
                    return false;
                }
                if flags == FLAG_DOUBLE_PUSH {
                    if mv.is_capture() || mv.is_promo() {
                        return false;
                    }
                    if us == WHITE {
                        if (from >> 3) != 1 || to != from + 16 || (occ & (1u64 << (from + 8))) != 0 {
                            return false;
                        }
                    } else if (from >> 3) != 6 || to != from - 16 || (occ & (1u64 << (from - 8))) != 0 {
                        return false;
                    }
                } else if mv.is_capture() {
                    if (pawn_attacks(us, from) & to_bit) == 0 {
                        return false;
                    }
                } else {
                    let expected_to = if us == WHITE { from + 8 } else { from.wrapping_sub(8) };
                    if to != expected_to {
                        return false;
                    }
                }
            }
            KNIGHT => {
                if mv.is_promo() || flags == FLAG_DOUBLE_PUSH || (knight_attacks(from) & to_bit) == 0 {
                    return false;
                }
            }
            BISHOP => {
                if mv.is_promo()
                    || flags == FLAG_DOUBLE_PUSH
                    || (bishop_attacks(from, occ) & to_bit) == 0
                {
                    return false;
                }
            }
            ROOK => {
                if mv.is_promo()
                    || flags == FLAG_DOUBLE_PUSH
                    || (rook_attacks(from, occ) & to_bit) == 0
                {
                    return false;
                }
            }
            QUEEN => {
                if mv.is_promo()
                    || flags == FLAG_DOUBLE_PUSH
                    || ((bishop_attacks(from, occ) | rook_attacks(from, occ)) & to_bit) == 0
                {
                    return false;
                }
            }
            KING => {
                if mv.is_promo() || flags == FLAG_DOUBLE_PUSH || (king_attacks(from) & to_bit) == 0 {
                    return false;
                }
                return !self.is_attacked_by(to, them, occ ^ from_bit);
            }
            _ => return false,
        }

        // Verify king is not left in check (including pins and evasions)
        let ksq = self.king_sq(us);
        let occ_after = (occ ^ from_bit) | to_bit;
        let theirs_after = theirs & !to_bit;
        if (pawn_attacks(us, ksq) & self.pieces[PAWN as usize] & theirs_after) != 0 {
            return false;
        }
        if (knight_attacks(ksq) & self.pieces[KNIGHT as usize] & theirs_after) != 0 {
            return false;
        }
        let bq = (self.pieces[BISHOP as usize] | self.pieces[QUEEN as usize]) & theirs_after;
        if (bishop_attacks(ksq, occ_after) & bq) != 0 {
            return false;
        }
        let rq = (self.pieces[ROOK as usize] | self.pieces[QUEEN as usize]) & theirs_after;
        if (rook_attacks(ksq, occ_after) & rq) != 0 {
            return false;
        }
        let _ = (between_bb(0, 0), line_bb(0, 0));
        true
    }

    /// Core in-place make with dedicated quiet-move fast path + optional NNUE delta recording.
    #[inline(always)]
    pub fn make_undo_delta(&mut self, mv: Move, delta: Option<&mut NnueDelta>) -> Undo {
        let us = self.stm as usize;
        let them = us ^ 1;
        let from = mv.from();
        let to = mv.to();
        let flags = mv.flags();
        let pc = unsafe { *self.mailbox.get_unchecked(from) };
        let from_bit = 1u64 << from;
        let to_bit = 1u64 << to;

        let mut undo = Undo {
            hash: self.hash,
            pawn_hash: self.pawn_hash,
            non_pawn_hash: self.non_pawn_hash,
            minor_hash: self.minor_hash,
            major_hash: self.major_hash,
            castling: self.castling,
            ep_sq: self.ep_sq,
            captured: NONE,
            halfmove: self.halfmove,
        };

        if self.ep_sq < 64 {
            self.hash ^= unsafe { *ZOBRIST.ep.get_unchecked((self.ep_sq as usize) & 7) };
            self.ep_sq = NO_SQ;
        }

        if flags == FLAG_QUIET {
            self.halfmove = if pc == PAWN { 0 } else { self.halfmove.wrapping_add(1) };
            let move_bb = from_bit | to_bit;
            unsafe {
                *self.pieces.get_unchecked_mut(pc as usize) ^= move_bb;
                *self.colors.get_unchecked_mut(us) ^= move_bb;
                *self.mailbox.get_unchecked_mut(from) = NONE;
                *self.mailbox.get_unchecked_mut(to) = pc;
            }
            let kf = unsafe {
                *ZOBRIST.piece.get_unchecked(us).get_unchecked(pc as usize).get_unchecked(from)
            };
            let kt = unsafe {
                *ZOBRIST.piece.get_unchecked(us).get_unchecked(pc as usize).get_unchecked(to)
            };
            self.hash ^= kf ^ kt;
            if pc == PAWN {
                self.pawn_hash ^= kf ^ kt;
            } else {
                self.non_pawn_hash[us] ^= kf ^ kt;
            }
            if pc == KNIGHT || pc == BISHOP || pc == KING {
                self.minor_hash ^= kf ^ kt;
            }
            if pc == ROOK || pc == QUEEN || pc == KING {
                self.major_hash ^= kf ^ kt;
            }
            if let Some(d) = delta {
                d.rem[0] = (us as u8, pc, from as u8);
                d.add[0] = (us as u8, pc, to as u8);
                d.rem_len = 1;
                d.add_len = 1;
                d.king_moved = if pc == KING { 1u8 << us } else { 0 };
            }
        } else {
            let mut rem_len = 1u8;
            let mut add_len = 1u8;
            let rem0 = (us as u8, pc, from as u8);
            let mut rem1 = (0u8, 0u8, NO_SQ);
            let mut add1 = (0u8, 0u8, NO_SQ);

            if pc == PAWN || mv.is_capture() {
                self.halfmove = 0;
            } else {
                self.halfmove = self.halfmove.wrapping_add(1);
            }

            if flags == FLAG_EP {
                let cap_sq = if us == WHITE { to - 8 } else { to + 8 };
                let cap_bit = 1u64 << cap_sq;
                self.pieces[PAWN as usize] ^= cap_bit;
                self.colors[them] ^= cap_bit;
                unsafe { *self.mailbox.get_unchecked_mut(cap_sq) = NONE; }
                let k = unsafe {
                    *ZOBRIST.piece.get_unchecked(them).get_unchecked(PAWN as usize).get_unchecked(cap_sq)
                };
                self.hash ^= k;
                self.pawn_hash ^= k;
                undo.captured = PAWN;
                rem1 = (them as u8, PAWN, cap_sq as u8);
                rem_len = 2;
            } else if mv.is_capture() {
                let cap = unsafe { *self.mailbox.get_unchecked(to) };
                unsafe {
                    *self.pieces.get_unchecked_mut(cap as usize) ^= to_bit;
                    *self.colors.get_unchecked_mut(them) ^= to_bit;
                }
                let k = unsafe {
                    *ZOBRIST.piece.get_unchecked(them).get_unchecked(cap as usize).get_unchecked(to)
                };
                self.hash ^= k;
                if cap == PAWN {
                    self.pawn_hash ^= k;
                } else {
                    self.non_pawn_hash[them] ^= k;
                }
                if cap == KNIGHT || cap == BISHOP || cap == KING { self.minor_hash ^= k; }
                if cap == ROOK || cap == QUEEN || cap == KING { self.major_hash ^= k; }
                undo.captured = cap;
                rem1 = (them as u8, cap, to as u8);
                rem_len = 2;
            }

            let placed = if mv.is_promo() { mv.promo_piece() } else { pc };
            let add0 = (us as u8, placed, to as u8);
            unsafe {
                *self.pieces.get_unchecked_mut(pc as usize) ^= from_bit;
                *self.pieces.get_unchecked_mut(placed as usize) ^= to_bit;
                *self.colors.get_unchecked_mut(us) ^= from_bit | to_bit;
                *self.mailbox.get_unchecked_mut(from) = NONE;
                *self.mailbox.get_unchecked_mut(to) = placed;
            }

            let kf = unsafe {
                *ZOBRIST.piece.get_unchecked(us).get_unchecked(pc as usize).get_unchecked(from)
            };
            let kt = unsafe {
                *ZOBRIST.piece.get_unchecked(us).get_unchecked(placed as usize).get_unchecked(to)
            };
            self.hash ^= kf ^ kt;
            if pc == PAWN {
                self.pawn_hash ^= kf;
                if placed == PAWN {
                    self.pawn_hash ^= kt;
                } else {
                    self.non_pawn_hash[us] ^= kt;
                }
            } else {
                self.non_pawn_hash[us] ^= kf ^ kt;
            }
            if pc == KNIGHT || pc == BISHOP || pc == KING { self.minor_hash ^= kf; }
            if placed == KNIGHT || placed == BISHOP || placed == KING { self.minor_hash ^= kt; }
            if pc == ROOK || pc == QUEEN || pc == KING { self.major_hash ^= kf; }
            if placed == ROOK || placed == QUEEN || placed == KING { self.major_hash ^= kt; }

            if flags == FLAG_DOUBLE_PUSH {
                let ep = if us == WHITE { from + 8 } else { from - 8 };
                self.ep_sq = ep as u8;
                self.hash ^= unsafe { *ZOBRIST.ep.get_unchecked(ep & 7) };
            } else if flags == FLAG_KCASTLE {
                let (rf, rt) = if us == WHITE { (7usize, 5usize) } else { (63usize, 61usize) };
                let rbits = (1u64 << rf) | (1u64 << rt);
                self.pieces[ROOK as usize] ^= rbits;
                self.colors[us] ^= rbits;
                unsafe {
                    *self.mailbox.get_unchecked_mut(rf) = NONE;
                    *self.mailbox.get_unchecked_mut(rt) = ROOK;
                }
                let rk = ZOBRIST.piece[us][ROOK as usize][rf]
                    ^ ZOBRIST.piece[us][ROOK as usize][rt];
                self.hash ^= rk;
                self.non_pawn_hash[us] ^= rk;
                self.major_hash ^= rk;
                rem1 = (us as u8, ROOK, rf as u8);
                add1 = (us as u8, ROOK, rt as u8);
                rem_len = 2;
                add_len = 2;
            } else if flags == FLAG_QCASTLE {
                let (rf, rt) = if us == WHITE { (0usize, 3usize) } else { (56usize, 59usize) };
                let rbits = (1u64 << rf) | (1u64 << rt);
                self.pieces[ROOK as usize] ^= rbits;
                self.colors[us] ^= rbits;
                unsafe {
                    *self.mailbox.get_unchecked_mut(rf) = NONE;
                    *self.mailbox.get_unchecked_mut(rt) = ROOK;
                }
                let rk = ZOBRIST.piece[us][ROOK as usize][rf]
                    ^ ZOBRIST.piece[us][ROOK as usize][rt];
                self.hash ^= rk;
                self.non_pawn_hash[us] ^= rk;
                self.major_hash ^= rk;
                rem1 = (us as u8, ROOK, rf as u8);
                add1 = (us as u8, ROOK, rt as u8);
                rem_len = 2;
                add_len = 2;
            }

            if let Some(d) = delta {
                d.rem = [rem0, rem1];
                d.add = [add0, add1];
                d.rem_len = rem_len;
                d.add_len = add_len;
                d.king_moved = if pc == KING { 1u8 << us } else { 0 };
            }
        }

        let old_c = self.castling;
        let new_c = old_c & unsafe {
            *CASTLING_MASK.get_unchecked(from) & *CASTLING_MASK.get_unchecked(to)
        };
        if new_c != old_c {
            self.castling = new_c;
            self.hash ^= unsafe {
                *ZOBRIST.castling.get_unchecked(old_c as usize)
                    ^ *ZOBRIST.castling.get_unchecked(new_c as usize)
            };
        }

        self.stm = them as u8;
        self.hash ^= ZOBRIST.side;
        undo
    }

    #[inline(always)]
    pub fn make_undo(&mut self, mv: Move) -> Undo {
        self.make_undo_delta(mv, None)
    }

    #[inline(always)]
    pub fn unmake_undo(&mut self, mv: Move, u: Undo) {
        self.stm ^= 1;
        let us = self.stm as usize;
        let them = us ^ 1;
        self.hash = u.hash;
        self.pawn_hash = u.pawn_hash;
        self.non_pawn_hash = u.non_pawn_hash;
        self.minor_hash = u.minor_hash;
        self.major_hash = u.major_hash;
        self.castling = u.castling;
        self.ep_sq = u.ep_sq;
        self.halfmove = u.halfmove;

        let from = mv.from();
        let to = mv.to();
        let flags = mv.flags();
        let from_bit = 1u64 << from;
        let to_bit = 1u64 << to;

        if flags == FLAG_QUIET {
            let pc = unsafe { *self.mailbox.get_unchecked(to) };
            let move_bb = from_bit | to_bit;
            unsafe {
                *self.pieces.get_unchecked_mut(pc as usize) ^= move_bb;
                *self.colors.get_unchecked_mut(us) ^= move_bb;
                *self.mailbox.get_unchecked_mut(to) = NONE;
                *self.mailbox.get_unchecked_mut(from) = pc;
            }
            return;
        }

        if flags == FLAG_KCASTLE {
            let (rf, rt) = if us == WHITE { (7usize, 5usize) } else { (63usize, 61usize) };
            let rbits = (1u64 << rf) | (1u64 << rt);
            self.pieces[ROOK as usize] ^= rbits;
            self.colors[us] ^= rbits;
            unsafe {
                *self.mailbox.get_unchecked_mut(rt) = NONE;
                *self.mailbox.get_unchecked_mut(rf) = ROOK;
            }
        } else if flags == FLAG_QCASTLE {
            let (rf, rt) = if us == WHITE { (0usize, 3usize) } else { (56usize, 59usize) };
            let rbits = (1u64 << rf) | (1u64 << rt);
            self.pieces[ROOK as usize] ^= rbits;
            self.colors[us] ^= rbits;
            unsafe {
                *self.mailbox.get_unchecked_mut(rt) = NONE;
                *self.mailbox.get_unchecked_mut(rf) = ROOK;
            }
        }

        let placed = unsafe { *self.mailbox.get_unchecked(to) };
        let orig = if mv.is_promo() { PAWN } else { placed };
        unsafe {
            *self.pieces.get_unchecked_mut(placed as usize) ^= to_bit;
            *self.pieces.get_unchecked_mut(orig as usize) ^= from_bit;
            *self.colors.get_unchecked_mut(us) ^= from_bit | to_bit;
            *self.mailbox.get_unchecked_mut(to) = NONE;
            *self.mailbox.get_unchecked_mut(from) = orig;
        }

        if flags == FLAG_EP {
            let cap_sq = if us == WHITE { to - 8 } else { to + 8 };
            let cap_bit = 1u64 << cap_sq;
            self.pieces[PAWN as usize] ^= cap_bit;
            self.colors[them] ^= cap_bit;
            unsafe { *self.mailbox.get_unchecked_mut(cap_sq) = PAWN; }
        } else if u.captured != NONE {
            unsafe {
                *self.pieces.get_unchecked_mut(u.captured as usize) ^= to_bit;
                *self.colors.get_unchecked_mut(them) ^= to_bit;
                *self.mailbox.get_unchecked_mut(to) = u.captured;
            }
        }
    }

    #[inline(always)]
    pub fn make_null(&mut self) -> (u64, u8) {
        let old_hash = self.hash;
        let old_ep = self.ep_sq;
        if self.ep_sq < 64 {
            self.hash ^= unsafe { *ZOBRIST.ep.get_unchecked((self.ep_sq as usize) & 7) };
            self.ep_sq = NO_SQ;
        }
        self.stm ^= 1;
        self.hash ^= ZOBRIST.side;
        (old_hash, old_ep)
    }

    #[inline(always)]
    pub fn unmake_null(&mut self, old_hash: u64, old_ep: u8) {
        self.stm ^= 1;
        self.hash = old_hash;
        self.ep_sq = old_ep;
    }
}
