use crate::types::{BLACK, WHITE};
use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicU8, Ordering};

#[derive(Copy, Clone)]
pub struct Magic {
    pub mask: u64,
    #[allow(dead_code)]
    pub magic: u64,
    pub offset: usize,
    #[allow(dead_code)]
    pub shift: u32,
}

include!(concat!(env!("OUT_DIR"), "/magics.rs"));

struct SyncCell<T>(UnsafeCell<T>);
unsafe impl<T> Sync for SyncCell<T> {}

impl<T> SyncCell<T> {
    const fn new(v: T) -> Self {
        Self(UnsafeCell::new(v))
    }
    #[inline(always)]
    fn get(&self) -> *mut T {
        self.0.get()
    }
}

static ATTACK_TABLE: SyncCell<[u64; ATTACK_TABLE_SIZE]> = SyncCell::new([0; ATTACK_TABLE_SIZE]);
static KNIGHT_ATK: SyncCell<[u64; 64]> = SyncCell::new([0; 64]);
static KING_ATK: SyncCell<[u64; 64]> = SyncCell::new([0; 64]);
static PAWN_ATK: SyncCell<[[u64; 64]; 2]> = SyncCell::new([[0; 64]; 2]);
static BETWEEN: SyncCell<[[u64; 64]; 64]> = SyncCell::new([[0; 64]; 64]);
static LINE: SyncCell<[[u64; 64]; 64]> = SyncCell::new([[0; 64]; 64]);
static INIT_STATE: AtomicU8 = AtomicU8::new(0);

#[inline(always)]
fn slider_index(occ: u64, m: &Magic) -> usize {
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    unsafe {
        core::arch::x86_64::_pext_u64(occ, m.mask) as usize
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
    {
        ((occ & m.mask).wrapping_mul(m.magic) >> m.shift) as usize
    }
}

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
    if INIT_STATE.load(Ordering::Acquire) == 2 {
        return;
    }
    if INIT_STATE
        .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        while INIT_STATE.load(Ordering::Acquire) != 2 {
            core::hint::spin_loop();
        }
        return;
    }
    unsafe {
        let atk_tbl = &mut *ATTACK_TABLE.get();
        let knight_tbl = &mut *KNIGHT_ATK.get();
        let king_tbl = &mut *KING_ATK.get();
        let pawn_tbl = &mut *PAWN_ATK.get();
        let between_tbl = &mut *BETWEEN.get();
        let line_tbl = &mut *LINE.get();

        for sq in 0..64 {
            let r = (sq / 8) as i32;
            let f = (sq % 8) as i32;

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
            knight_tbl[sq] = n;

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
            king_tbl[sq] = k;

            let mut wp = 0u64;
            if r < 7 {
                if f > 0 { wp |= 1u64 << ((r + 1) * 8 + (f - 1)); }
                if f < 7 { wp |= 1u64 << ((r + 1) * 8 + (f + 1)); }
            }
            pawn_tbl[WHITE][sq] = wp;

            let mut bp = 0u64;
            if r > 0 {
                if f > 0 { bp |= 1u64 << ((r - 1) * 8 + (f - 1)); }
                if f < 7 { bp |= 1u64 << ((r - 1) * 8 + (f + 1)); }
            }
            pawn_tbl[BLACK][sq] = bp;

            let rm = ROOK_MAGICS[sq];
            let mut sub = 0u64;
            loop {
                let idx = slider_index(sub, &rm);
                atk_tbl[rm.offset + idx] = rook_attacks_slow(sq, sub);
                sub = sub.wrapping_sub(rm.mask) & rm.mask;
                if sub == 0 {
                    break;
                }
            }

            let bm = BISHOP_MAGICS[sq];
            let mut sub = 0u64;
            loop {
                let idx = slider_index(sub, &bm);
                atk_tbl[bm.offset + idx] = bishop_attacks_slow(sq, sub);
                sub = sub.wrapping_sub(bm.mask) & bm.mask;
                if sub == 0 {
                    break;
                }
            }
        }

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
                    line_tbl[s1][s2] = (r1 & rook_attacks(s2, 0)) | bit1 | bit2;
                    between_tbl[s1][s2] = rook_attacks(s1, bit2) & rook_attacks(s2, bit1);
                } else if (b1 & bit2) != 0 {
                    line_tbl[s1][s2] = (b1 & bishop_attacks(s2, 0)) | bit1 | bit2;
                    between_tbl[s1][s2] = bishop_attacks(s1, bit2) & bishop_attacks(s2, bit1);
                }
            }
        }
        INIT_STATE.store(2, Ordering::Release);
    }
}

#[inline(always)]
pub fn rook_attacks(sq: usize, occ: u64) -> u64 {
    unsafe {
        let m = ROOK_MAGICS.get_unchecked(sq);
        let idx = slider_index(occ, m);
        *(*ATTACK_TABLE.get()).get_unchecked(m.offset + idx)
    }
}

#[inline(always)]
pub fn bishop_attacks(sq: usize, occ: u64) -> u64 {
    unsafe {
        let m = BISHOP_MAGICS.get_unchecked(sq);
        let idx = slider_index(occ, m);
        *(*ATTACK_TABLE.get()).get_unchecked(m.offset + idx)
    }
}

#[inline(always)]
pub fn knight_attacks(sq: usize) -> u64 {
    unsafe { *(*KNIGHT_ATK.get()).get_unchecked(sq) }
}

#[inline(always)]
pub fn king_attacks(sq: usize) -> u64 {
    unsafe { *(*KING_ATK.get()).get_unchecked(sq) }
}

#[inline(always)]
pub fn pawn_attacks(color: usize, sq: usize) -> u64 {
    unsafe { *(*PAWN_ATK.get()).get_unchecked(color).get_unchecked(sq) }
}

#[inline(always)]
pub fn between_bb(s1: usize, s2: usize) -> u64 {
    unsafe { *(*BETWEEN.get()).get_unchecked(s1).get_unchecked(s2) }
}

#[inline(always)]
pub fn line_bb(s1: usize, s2: usize) -> u64 {
    unsafe { *(*LINE.get()).get_unchecked(s1).get_unchecked(s2) }
}
