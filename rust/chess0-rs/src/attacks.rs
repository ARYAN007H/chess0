use crate::types::{BLACK, WHITE};

#[derive(Copy, Clone)]
pub struct Magic {
    pub mask: u64,
    pub magic: u64,
    pub offset: usize,
    pub shift: u32,
}

include!(concat!(env!("OUT_DIR"), "/magics.rs"));

pub static mut ATTACK_TABLE: [u64; ATTACK_TABLE_SIZE] = [0; ATTACK_TABLE_SIZE];
pub static mut KNIGHT_ATK: [u64; 64] = [0; 64];
pub static mut KING_ATK: [u64; 64] = [0; 64];
pub static mut PAWN_ATK: [[u64; 64]; 2] = [[0; 64]; 2];
pub static mut BETWEEN: [[u64; 64]; 64] = [[0; 64]; 64];
pub static mut LINE: [[u64; 64]; 64] = [[0; 64]; 64];

static mut INITIALIZED: bool = false;

fn rook_attacks_slow(sq: usize, occ: u64) -> u64 {
    let r = (sq / 8) as i32;
    let f = (sq % 8) as i32;
    let mut atk = 0u64;
    for (dr, df) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
        let mut rr = r + dr;
        let mut ff = f + df;
        while (0..8).contains(&rr) && (0..8).contains(&ff) {
            let b = 1u64 << (rr * 8 + ff);
            atk |= b;
            if (occ & b) != 0 {
                break;
            }
            rr += dr;
            ff += df;
        }
    }
    atk
}

fn bishop_attacks_slow(sq: usize, occ: u64) -> u64 {
    let r = (sq / 8) as i32;
    let f = (sq % 8) as i32;
    let mut atk = 0u64;
    for (dr, df) in [(1, 1), (1, -1), (-1, 1), (-1, -1)] {
        let mut rr = r + dr;
        let mut ff = f + df;
        while (0..8).contains(&rr) && (0..8).contains(&ff) {
            let b = 1u64 << (rr * 8 + ff);
            atk |= b;
            if (occ & b) != 0 {
                break;
            }
            rr += dr;
            ff += df;
        }
    }
    atk
}

pub fn init_attacks() {
    unsafe {
        if INITIALIZED {
            return;
        }
        for sq in 0..64 {
            let r = (sq / 8) as i32;
            let f = (sq % 8) as i32;

            // Knight
            let mut n = 0u64;
            for (dr, df) in [
                (2, 1), (2, -1), (-2, 1), (-2, -1),
                (1, 2), (1, -2), (-1, 2), (-1, -2),
            ] {
                let (rr, ff) = (r + dr, f + df);
                if (0..8).contains(&rr) && (0..8).contains(&ff) {
                    n |= 1u64 << (rr * 8 + ff);
                }
            }
            KNIGHT_ATK[sq] = n;

            // King
            let mut k = 0u64;
            for dr in -1..=1 {
                for df in -1..=1 {
                    if dr == 0 && df == 0 {
                        continue;
                    }
                    let (rr, ff) = (r + dr, f + df);
                    if (0..8).contains(&rr) && (0..8).contains(&ff) {
                        k |= 1u64 << (rr * 8 + ff);
                    }
                }
            }
            KING_ATK[sq] = k;

            // Pawns
            let mut wp = 0u64;
            if r < 7 {
                if f > 0 { wp |= 1u64 << ((r + 1) * 8 + (f - 1)); }
                if f < 7 { wp |= 1u64 << ((r + 1) * 8 + (f + 1)); }
            }
            PAWN_ATK[WHITE][sq] = wp;

            let mut bp = 0u64;
            if r > 0 {
                if f > 0 { bp |= 1u64 << ((r - 1) * 8 + (f - 1)); }
                if f < 7 { bp |= 1u64 << ((r - 1) * 8 + (f + 1)); }
            }
            PAWN_ATK[BLACK][sq] = bp;

            // Rook magics
            let rm = ROOK_MAGICS[sq];
            let mut sub = 0u64;
            loop {
                let idx = (sub.wrapping_mul(rm.magic) >> rm.shift) as usize;
                ATTACK_TABLE[rm.offset + idx] = rook_attacks_slow(sq, sub);
                sub = sub.wrapping_sub(rm.mask) & rm.mask;
                if sub == 0 {
                    break;
                }
            }

            // Bishop magics
            let bm = BISHOP_MAGICS[sq];
            let mut sub = 0u64;
            loop {
                let idx = (sub.wrapping_mul(bm.magic) >> bm.shift) as usize;
                ATTACK_TABLE[bm.offset + idx] = bishop_attacks_slow(sq, sub);
                sub = sub.wrapping_sub(bm.mask) & bm.mask;
                if sub == 0 {
                    break;
                }
            }
        }

        // Between & Line tables
        for s1 in 0..64 {
            let r1 = rook_attacks(s1, 0);
            let b1 = bishop_attacks(s1, 0);
            for s2 in 0..64 {
                if s1 == s2 {
                    continue;
                }
                let bit2 = 1u64 << s2;
                let bit1 = 1u64 << s1;
                if (r1 & bit2) != 0 {
                    LINE[s1][s2] = (r1 & rook_attacks(s2, 0)) | bit1 | bit2;
                    BETWEEN[s1][s2] = rook_attacks(s1, bit2) & rook_attacks(s2, bit1);
                } else if (b1 & bit2) != 0 {
                    LINE[s1][s2] = (b1 & bishop_attacks(s2, 0)) | bit1 | bit2;
                    BETWEEN[s1][s2] = bishop_attacks(s1, bit2) & bishop_attacks(s2, bit1);
                }
            }
        }
        INITIALIZED = true;
    }
}

#[inline(always)]
pub fn rook_attacks(sq: usize, occ: u64) -> u64 {
    unsafe {
        let m = ROOK_MAGICS.get_unchecked(sq);
        let idx = ((occ & m.mask).wrapping_mul(m.magic) >> m.shift) as usize;
        *ATTACK_TABLE.get_unchecked(m.offset + idx)
    }
}

#[inline(always)]
pub fn bishop_attacks(sq: usize, occ: u64) -> u64 {
    unsafe {
        let m = BISHOP_MAGICS.get_unchecked(sq);
        let idx = ((occ & m.mask).wrapping_mul(m.magic) >> m.shift) as usize;
        *ATTACK_TABLE.get_unchecked(m.offset + idx)
    }
}

#[inline(always)]
pub fn queen_attacks(sq: usize, occ: u64) -> u64 {
    rook_attacks(sq, occ) | bishop_attacks(sq, occ)
}

#[inline(always)]
pub fn knight_attacks(sq: usize) -> u64 {
    unsafe { *KNIGHT_ATK.get_unchecked(sq) }
}

#[inline(always)]
pub fn king_attacks(sq: usize) -> u64 {
    unsafe { *KING_ATK.get_unchecked(sq) }
}

#[inline(always)]
pub fn pawn_attacks(color: usize, sq: usize) -> u64 {
    unsafe { *PAWN_ATK.get_unchecked(color).get_unchecked(sq) }
}

#[inline(always)]
pub fn between_bb(s1: usize, s2: usize) -> u64 {
    unsafe { *BETWEEN.get_unchecked(s1).get_unchecked(s2) }
}

#[inline(always)]
pub fn line_bb(s1: usize, s2: usize) -> u64 {
    unsafe { *LINE.get_unchecked(s1).get_unchecked(s2) }
}
