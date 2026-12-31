use crate::attacks::{bishop_attacks, king_attacks, knight_attacks, pawn_attacks, rook_attacks};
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

#[derive(Copy, Clone, Default)]
pub struct Undo {
    pub hash: u64,
    pub pawn_hash: u64,
    pub castling: u8,
    pub ep_sq: u8,
    pub captured: u8,
    pub halfmove: u16,
}

/// Cache-aligned 160-byte Board:
/// - Bytes   0..64: all 8 bitboards (exact 1 L1 cache line)
/// - Bytes  64..128: 64-byte piece mailbox (exact 1 L1 cache line)
/// - Bytes 128..152: hashes & compact metadata (padded to 160B for SIMD copy-make)
#[derive(Copy, Clone)]
#[repr(C, align(16))]
pub struct Board {
    pub pieces: [u64; 6],
    pub colors: [u64; 2],
    pub mailbox: [u8; 64],
    pub hash: u64,
    pub pawn_hash: u64,
    pub stm: u8,
    pub castling: u8,
    pub ep_sq: u8,
    pub _pad: u8,
    pub halfmove: u16,
    pub fullmove: u16,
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
            stm: WHITE as u8,
            castling: 0,
            ep_sq: NO_SQ,
            _pad: 0,
            halfmove: 0,
            fullmove: 1,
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
                    let sq = (rank * 8 + file) as usize;
                    let bit = 1u64 << sq;
                    b.pieces[pc as usize] |= bit;
                    b.colors[color] |= bit;
                    b.mailbox[sq] = pc;
                    b.hash ^= ZOBRIST.piece[color][pc as usize][sq];
                    if pc == PAWN {
                        b.pawn_hash ^= ZOBRIST.piece[color][PAWN as usize][sq];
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
            if bytes.len() == 2 && bytes[0] >= b'a' && bytes[0] <= b'h' {
                let f = (bytes[0] - b'a') as usize;
                let r = (bytes[1] - b'1') as usize;
                b.ep_sq = (r * 8 + f) as u8;
                b.hash ^= ZOBRIST.ep[f];
            }
        }

        if let Some(hm) = parts.next() {
            b.halfmove = parse_u16_ascii(hm, 0);
        }
        if let Some(fm) = parts.next() {
            b.fullmove = parse_u16_ascii(fm, 1);
        }
        b
    }

    #[inline(always)]
    pub fn is_attacked_by(&self, sq: usize, by_color: usize, occ: u64) -> bool {
        let enemy = unsafe { *self.colors.get_unchecked(by_color) };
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
        if (bishop_attacks(sq, occ) & bq) != 0 {
            return true;
        }
        let rq = (self.pieces[ROOK as usize] | self.pieces[QUEEN as usize]) & enemy;
        (rook_attacks(sq, occ) & rq) != 0
    }

    /// Core state transition with dedicated quiet-move fast path.
    /// Returns captured piece type (NONE if non-capture).
    #[inline(always)]
    pub fn apply_move(&mut self, mv: Move) -> u8 {
        let us = self.stm as usize;
        let them = us ^ 1;
        let from = mv.from();
        let to = mv.to();
        let flags = mv.flags();
        let pc = unsafe { *self.mailbox.get_unchecked(from) };
        let from_bit = 1u64 << from;
        let to_bit = 1u64 << to;

        if self.ep_sq < 64 {
            self.hash ^= unsafe { *ZOBRIST.ep.get_unchecked((self.ep_sq as usize) & 7) };
            self.ep_sq = NO_SQ;
        }

        let mut captured = NONE;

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
            }
        } else {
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
                captured = PAWN;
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
                }
                captured = cap;
            }

            let placed = if mv.is_promo() { mv.promo_piece() } else { pc };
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
                }
            }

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
                self.hash ^= ZOBRIST.piece[us][ROOK as usize][rf]
                    ^ ZOBRIST.piece[us][ROOK as usize][rt];
            } else if flags == FLAG_QCASTLE {
                let (rf, rt) = if us == WHITE { (0usize, 3usize) } else { (56usize, 59usize) };
                let rbits = (1u64 << rf) | (1u64 << rt);
                self.pieces[ROOK as usize] ^= rbits;
                self.colors[us] ^= rbits;
                unsafe {
                    *self.mailbox.get_unchecked_mut(rf) = NONE;
                    *self.mailbox.get_unchecked_mut(rt) = ROOK;
                }
                self.hash ^= ZOBRIST.piece[us][ROOK as usize][rf]
                    ^ ZOBRIST.piece[us][ROOK as usize][rt];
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
        self.fullmove = self.fullmove.wrapping_add(us as u16);
        captured
    }

    /// Copy-Make: copies 160-byte Board in L1 registers, applies move, zero unmake.
    #[inline(always)]
    pub fn make_copy(&self, mv: Move) -> Board {
        let mut next = *self;
        next.apply_move(mv);
        next
    }

    /// In-place Make returning a compact stack Undo.
    #[inline(always)]
    pub fn make_undo(&mut self, mv: Move) -> Undo {
        let mut undo = Undo {
            hash: self.hash,
            pawn_hash: self.pawn_hash,
            castling: self.castling,
            ep_sq: self.ep_sq,
            captured: NONE,
            halfmove: self.halfmove,
        };
        undo.captured = self.apply_move(mv);
        undo
    }

    /// In-place Unmake with dedicated quiet-move fast path.
    #[inline(always)]
    pub fn unmake_undo(&mut self, mv: Move, u: Undo) {
        self.stm ^= 1;
        let us = self.stm as usize;
        let them = us ^ 1;
        self.fullmove = self.fullmove.wrapping_sub(us as u16);
        self.hash = u.hash;
        self.pawn_hash = u.pawn_hash;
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
}
