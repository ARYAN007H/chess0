use core::mem::MaybeUninit;

pub const WHITE: usize = 0;
pub const BLACK: usize = 1;

pub const PAWN: u8 = 0;
pub const KNIGHT: u8 = 1;
pub const BISHOP: u8 = 2;
pub const ROOK: u8 = 3;
pub const QUEEN: u8 = 4;
pub const KING: u8 = 5;
pub const NONE: u8 = 6;

pub const NO_SQ: u8 = 64;

pub const FILE_A: u64 = 0x0101_0101_0101_0101;
pub const FILE_H: u64 = 0x8080_8080_8080_8080;
pub const RANK_1: u64 = 0x0000_0000_0000_00FF;
pub const RANK_2: u64 = 0x0000_0000_0000_FF00;
pub const RANK_3: u64 = 0x0000_0000_00FF_0000;
pub const RANK_6: u64 = 0x0000_FF00_0000_0000;
pub const RANK_7: u64 = 0x00FF_0000_0000_0000;
pub const RANK_8: u64 = 0xFF00_0000_0000_0000;

pub const FLAG_QUIET: u16 = 0;
pub const FLAG_DOUBLE_PUSH: u16 = 1;
pub const FLAG_KCASTLE: u16 = 2;
pub const FLAG_QCASTLE: u16 = 3;
pub const FLAG_CAPTURE: u16 = 4;
pub const FLAG_EP: u16 = 5;
pub const FLAG_PROMO_N: u16 = 8;
pub const FLAG_PROMO_B: u16 = 9;
pub const FLAG_PROMO_R: u16 = 10;
pub const FLAG_PROMO_Q: u16 = 11;
pub const FLAG_PROMO_CAP_N: u16 = 12;
pub const FLAG_PROMO_CAP_B: u16 = 13;
pub const FLAG_PROMO_CAP_R: u16 = 14;
pub const FLAG_PROMO_CAP_Q: u16 = 15;

#[derive(Copy, Clone, Eq, PartialEq, Debug, Default)]
#[repr(transparent)]
pub struct Move(pub u16);

impl Move {
    pub const NULL: Move = Move(0);

    #[inline(always)]
    pub const fn new(from: usize, to: usize, flags: u16) -> Self {
        Move((from as u16) | ((to as u16) << 6) | (flags << 12))
    }

    #[inline(always)]
    pub const fn from(self) -> usize {
        (self.0 & 0x3F) as usize
    }

    #[inline(always)]
    pub const fn to(self) -> usize {
        ((self.0 >> 6) & 0x3F) as usize
    }

    #[inline(always)]
    pub const fn flags(self) -> u16 {
        self.0 >> 12
    }

    #[inline(always)]
    pub const fn is_capture(self) -> bool {
        (self.0 & (4 << 12)) != 0
    }

    #[inline(always)]
    pub const fn is_promo(self) -> bool {
        (self.0 & (8 << 12)) != 0
    }

    #[inline(always)]
    pub const fn promo_piece(self) -> u8 {
        (((self.0 >> 12) & 3) + 1) as u8
    }

    pub fn to_uci_bytes(self) -> ([u8; 5], usize) {
        let f = self.from();
        let t = self.to();
        let mut buf = [0u8; 5];
        buf[0] = b'a' + (f & 7) as u8;
        buf[1] = b'1' + (f >> 3) as u8;
        buf[2] = b'a' + (t & 7) as u8;
        buf[3] = b'1' + (t >> 3) as u8;
        if self.is_promo() {
            buf[4] = match self.promo_piece() {
                KNIGHT => b'n',
                BISHOP => b'b',
                ROOK => b'r',
                _ => b'q',
            };
            (buf, 5)
        } else {
            (buf, 4)
        }
    }
}

/// Zero-init-cost stack move list using MaybeUninit (eliminates 512-byte memset per node).
pub struct MoveList {
    pub moves: [MaybeUninit<Move>; 256],
    pub len: usize,
}

impl MoveList {
    #[inline(always)]
    pub const fn new() -> Self {
        Self {
            moves: [MaybeUninit::uninit(); 256],
            len: 0,
        }
    }

    #[inline(always)]
    pub fn push(&mut self, m: Move) {
        unsafe {
            self.moves.get_unchecked_mut(self.len).write(m);
        }
        self.len += 1;
    }

    #[inline(always)]
    pub fn get(&self, idx: usize) -> Move {
        unsafe { self.moves.get_unchecked(idx).assume_init() }
    }
}

#[inline(always)]
pub fn pop_lsb(bb: &mut u64) -> usize {
    let sq = bb.trailing_zeros() as usize;
    *bb &= bb.wrapping_sub(1);
    sq
}
