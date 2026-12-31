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

#[derive(Clone)]
pub struct Board {
    pub pieces: [u64; 6],
    pub colors: [u64; 2],
    pub mailbox: [u8; 64],
    pub stm: usize,
    pub castling: u8,
    pub ep_sq: u8,
    pub halfmove: u16,
    pub fullmove: u16,
    pub hash: u64,
    pub pawn_hash: u64,
    pub ply: usize,
    pub history: [Undo; 1024],
}

impl Board {
    pub const STARTPOS_FEN: &'static str =
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

    pub fn from_fen(fen: &str) -> Self {
        let mut b = Self {
            pieces: [0; 6],
            colors: [0; 2],
            mailbox: [NONE; 64],
            stm: WHITE,
            castling: 0,
            ep_sq: NO_SQ,
            halfmove: 0,
            fullmove: 1,
            hash: 0,
            pawn_hash: 0,
            ply: 0,
            history: [Undo::default(); 1024],
        };

        let mut parts = fen.split_whitespace();
        let placement = parts.next().expect("missing placement");
        let mut rank = 7i32;
        let mut file = 0i32;
        for ch in placement.chars() {
            match ch {
                '/' => {
                    rank -= 1;
                    file = 0;
                }
                '1'..='8' => {
                    file += (ch as u8 - b'0') as i32;
                }
                _ => {
                    let color = if ch.is_ascii_uppercase() { WHITE } else { BLACK };
                    let pc = match ch.to_ascii_lowercase() {
                        'p' => PAWN,
                        'n' => KNIGHT,
                        'b' => BISHOP,
                        'r' => ROOK,
                        'q' => QUEEN,
                        'k' => KING,
                        _ => panic!("invalid FEN piece: {}", ch),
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
                b.stm = BLACK;
                b.hash ^= ZOBRIST.side;
            }
        }

        if let Some(castle) = parts.next() {
            for ch in castle.chars() {
                match ch {
                    'K' => b.castling |= 1,
                    'Q' => b.castling |= 2,
                    'k' => b.castling |= 4,
                    'q' => b.castling |= 8,
                    _ => {}
                }
            }
        }
        b.hash ^= ZOBRIST.castling[b.castling as usize];

        if let Some(ep) = parts.next() {
            if ep != "-" && ep.len() == 2 {
                let bytes = ep.as_bytes();
                let f = (bytes[0] - b'a') as usize;
                let r = (bytes[1] - b'1') as usize;
                b.ep_sq = (r * 8 + f) as u8;
                b.hash ^= ZOBRIST.ep[f];
            }
        }

        if let Some(hm) = parts.next() {
            b.halfmove = hm.parse().unwrap_or(0);
        }
        if let Some(fm) = parts.next() {
            b.fullmove = fm.parse().unwrap_or(1);
        }
        b
    }

    #[inline(always)]
    pub fn occ(&self) -> u64 {
        self.colors[WHITE] | self.colors[BLACK]
    }

    #[inline(always)]
    pub fn is_attacked_by(&self, sq: usize, by_color: usize, occ: u64) -> bool {
        let enemy = self.colors[by_color];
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

    #[inline(always)]
    pub fn make_move(&mut self, mv: Move) {
        let us = self.stm;
        let them = us ^ 1;
        let from = mv.from();
        let to = mv.to();
        let flags = mv.flags();
        let pc = unsafe { *self.mailbox.get_unchecked(from) };

        let mut undo = Undo {
            hash: self.hash,
            pawn_hash: self.pawn_hash,
            castling: self.castling,
            ep_sq: self.ep_sq,
            captured: NONE,
            halfmove: self.halfmove,
        };

        if self.ep_sq < 64 {
            self.hash ^= ZOBRIST.ep[(self.ep_sq as usize) & 7];
            self.ep_sq = NO_SQ;
        }

        if pc == PAWN || mv.is_capture() {
            self.halfmove = 0;
        } else {
            self.halfmove += 1;
        }

        // Handle capture
        if flags == FLAG_EP {
            let cap_sq = if us == WHITE { to - 8 } else { to + 8 };
            let cap_bit = 1u64 << cap_sq;
            self.pieces[PAWN as usize] ^= cap_bit;
            self.colors[them] ^= cap_bit;
            unsafe { *self.mailbox.get_unchecked_mut(cap_sq) = NONE; }
            let k = ZOBRIST.piece[them][PAWN as usize][cap_sq];
            self.hash ^= k;
            self.pawn_hash ^= k;
            undo.captured = PAWN;
        } else if mv.is_capture() {
            let cap = unsafe { *self.mailbox.get_unchecked(to) };
            let to_bit = 1u64 << to;
            self.pieces[cap as usize] ^= to_bit;
            self.colors[them] ^= to_bit;
            let k = ZOBRIST.piece[them][cap as usize][to];
            self.hash ^= k;
            if cap == PAWN {
                self.pawn_hash ^= k;
            }
            undo.captured = cap;
        }

        unsafe {
            *self.history.get_unchecked_mut(self.ply) = undo;
        }
        self.ply += 1;

        // Move piece from -> to
        let from_bit = 1u64 << from;
        let to_bit = 1u64 << to;
        let placed = if mv.is_promo() { mv.promo_piece() } else { pc };

        self.pieces[pc as usize] ^= from_bit;
        self.pieces[placed as usize] ^= to_bit;
        self.colors[us] ^= from_bit | to_bit;
        unsafe {
            *self.mailbox.get_unchecked_mut(from) = NONE;
            *self.mailbox.get_unchecked_mut(to) = placed;
        }

        let kf = ZOBRIST.piece[us][pc as usize][from];
        let kt = ZOBRIST.piece[us][placed as usize][to];
        self.hash ^= kf ^ kt;
        if pc == PAWN {
            self.pawn_hash ^= kf;
            if placed == PAWN {
                self.pawn_hash ^= kt;
            }
        }

        // Special moves
        if flags == FLAG_DOUBLE_PUSH {
            let ep = if us == WHITE { from + 8 } else { from - 8 };
            self.ep_sq = ep as u8;
            self.hash ^= ZOBRIST.ep[ep & 7];
        } else if flags == FLAG_KCASTLE {
            let (rf, rt) = if us == WHITE { (7usize, 5usize) } else { (63usize, 61usize) };
            let rbits = (1u64 << rf) | (1u64 << rt);
            self.pieces[ROOK as usize] ^= rbits;
            self.colors[us] ^= rbits;
            unsafe {
                *self.mailbox.get_unchecked_mut(rf) = NONE;
                *self.mailbox.get_unchecked_mut(rt) = ROOK;
            }
            self.hash ^= ZOBRIST.piece[us][ROOK as usize][rf] ^ ZOBRIST.piece[us][ROOK as usize][rt];
        } else if flags == FLAG_QCASTLE {
            let (rf, rt) = if us == WHITE { (0usize, 3usize) } else { (56usize, 59usize) };
            let rbits = (1u64 << rf) | (1u64 << rt);
            self.pieces[ROOK as usize] ^= rbits;
            self.colors[us] ^= rbits;
            unsafe {
                *self.mailbox.get_unchecked_mut(rf) = NONE;
                *self.mailbox.get_unchecked_mut(rt) = ROOK;
            }
            self.hash ^= ZOBRIST.piece[us][ROOK as usize][rf] ^ ZOBRIST.piece[us][ROOK as usize][rt];
        }

        let old_c = self.castling;
        self.castling &= unsafe {
            *CASTLING_MASK.get_unchecked(from) & *CASTLING_MASK.get_unchecked(to)
        };
        if self.castling != old_c {
            self.hash ^= ZOBRIST.castling[old_c as usize] ^ ZOBRIST.castling[self.castling as usize];
        }

        self.stm = them;
        self.hash ^= ZOBRIST.side;
        if us == BLACK {
            self.fullmove += 1;
        }
    }

    #[inline(always)]
    pub fn unmake_move(&mut self, mv: Move) {
        self.ply -= 1;
        let u = unsafe { *self.history.get_unchecked(self.ply) };

        self.stm ^= 1;
        let us = self.stm;
        let them = us ^ 1;
        if us == BLACK {
            self.fullmove -= 1;
        }

        self.hash = u.hash;
        self.pawn_hash = u.pawn_hash;
        self.castling = u.castling;
        self.ep_sq = u.ep_sq;
        self.halfmove = u.halfmove;

        let from = mv.from();
        let to = mv.to();
        let flags = mv.flags();

        // Undo castling rook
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
        let from_bit = 1u64 << from;
        let to_bit = 1u64 << to;

        self.pieces[placed as usize] ^= to_bit;
        self.pieces[orig as usize] ^= from_bit;
        self.colors[us] ^= from_bit | to_bit;
        unsafe {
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
            self.pieces[u.captured as usize] ^= to_bit;
            self.colors[them] ^= to_bit;
            unsafe { *self.mailbox.get_unchecked_mut(to) = u.captured; }
        }
    }
}
