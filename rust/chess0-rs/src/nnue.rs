//! High-Throughput Lazy i16 SIMD NNUE Evaluator:
//! - Legacy C0NNUE01 (CReLU), C0NNUE02 (SCReLU), C0NNUE03 (HalfK8 SCReLU) — 100% bit-exact with TS
//! - Phase 3 C0NNUE04: Single-Layer Shared-Perspective SCReLU (QA=255, QB=64) + 8 Material Output Buckets
//!   - Shared w1 -> only 2 accumulators per ply (half L1 work, half RAM)
//!   - Per-perspective king-bucket refresh check for HalfK8
//!   - Exact 1-cycle fused dot product: `i16x8_mul + i32x4_dot_i16x8` (WASM SIMD128) &
//!     `_mm256_mullo_epi16 + _mm256_madd_epi16` (AVX2), 100% overflow-proof in i32 up to H1=512
//!   - 100% all-zero static NET -> lives in .bss (0 bytes in .wasm binary!)

use crate::board::{Board, NnueDelta};
use crate::types::*;
use core::cell::UnsafeCell;

pub const MAX_IN: usize = 24576;
pub const MAX_H1_LEGACY: usize = 256;
#[cfg(target_arch = "wasm32")]
pub const MAX_H1_V4: usize = 512;
#[cfg(not(target_arch = "wasm32"))]
pub const MAX_H1_V4: usize = 1536;
pub const MAX_ACC_V: usize = 2 * MAX_H1_V4;
pub const MAX_H2: usize = 64;
pub const MAX_BUCKETS: usize = 8;
pub const MAX_ACC_PLY: usize = 128;

#[cfg(target_arch = "wasm32")]
pub const MAX_W1_LEN: usize = MAX_IN * MAX_H1_V4;
pub const FLAG_V5_VOL_HEAD: u16 = 1;
pub const FLAG_V5_PSQT: u16 = 2;
pub const PSQT_Q: i64 = 16;
#[cfg(target_arch = "wasm32")]
pub const MAX_PSQT_LEN: usize = MAX_IN * MAX_BUCKETS;
pub const FLAG_V6_PSQT: u16 = 1;
pub const V6_L1_OUT: usize = 16;
pub const V6_L2_IN: usize = 32;
pub const V6_L2_OUT: usize = 32;
#[cfg(target_arch = "wasm32")]
pub const MAX_V6_WL1_LEN: usize = MAX_BUCKETS * MAX_H1_V4 * V6_L1_OUT;

#[repr(align(64))]
pub struct Aligned<T>(pub T);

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

pub struct NnueNet {
    pub loaded: bool,
    pub is_v4: bool,
    pub half_k: bool,
    pub king_buckets: usize,
    pub gen: u32,
    pub screlu: bool,
    pub input: usize,
    pub h1: usize,
    pub h2: usize, // legacy h2, or V4/V5 output bucket count (1..=8)
    pub qa: i32,
    pub qb: i32,
    pub scale: i32,
    pub is_v5: bool,
    pub has_vol: bool,
    pub has_psqt: bool,
    pub vol_scale: i32,
    #[cfg(target_arch = "wasm32")]
    pub w1: Aligned<[i16; MAX_W1_LEN]>,
    #[cfg(not(target_arch = "wasm32"))]
    pub w1: Aligned<Vec<i16>>,
    #[cfg(target_arch = "wasm32")]
    pub b1: Aligned<[i16; 2 * MAX_H1_LEGACY]>,
    #[cfg(not(target_arch = "wasm32"))]
    pub b1: Aligned<Vec<i16>>,
    pub w2: Aligned<[i8; 2 * MAX_H1_LEGACY * MAX_H2]>,
    pub w2_i32: Aligned<[i32; 2 * MAX_H1_LEGACY * MAX_H2]>,
    pub w3: Aligned<[i8; MAX_H2]>,
    #[cfg(target_arch = "wasm32")]
    pub w2_v4: Aligned<[i16; MAX_BUCKETS * 2 * MAX_H1_V4]>,
    #[cfg(not(target_arch = "wasm32"))]
    pub w2_v4: Aligned<Vec<i16>>,
    pub b2_v4: [i32; MAX_BUCKETS],
    #[cfg(target_arch = "wasm32")]
    pub psqt: Aligned<[i16; MAX_PSQT_LEN]>,
    #[cfg(not(target_arch = "wasm32"))]
    pub psqt: Aligned<Vec<i16>>,
    #[cfg(target_arch = "wasm32")]
    pub w2_vol: Aligned<[i16; MAX_BUCKETS * 2 * MAX_H1_V4]>,
    #[cfg(not(target_arch = "wasm32"))]
    pub w2_vol: Aligned<Vec<i16>>,
    pub b2_vol: [i32; MAX_BUCKETS],
    pub is_v6: bool,
    #[cfg(target_arch = "wasm32")]
    pub w_l1_v6: Aligned<[i8; MAX_V6_WL1_LEN]>,
    #[cfg(not(target_arch = "wasm32"))]
    pub w_l1_v6: Aligned<Vec<i8>>,
    pub b_l1_v6: Aligned<[i32; MAX_BUCKETS * V6_L1_OUT]>,
    pub w_l2_v6: Aligned<[i8; MAX_BUCKETS * V6_L2_OUT * V6_L2_IN]>,
    pub b_l2_v6: Aligned<[i32; MAX_BUCKETS * V6_L2_OUT]>,
    pub w_l3_v6: Aligned<[i8; MAX_BUCKETS * V6_L2_OUT]>,
    pub b_l3_v6: [i32; MAX_BUCKETS],
}

/// Strict all-zero initializer: static `.bss` on wasm32 (0 bytes in .wasm), heap Vec on native (H1 up to 1536).
static NET: SyncCell<NnueNet> = SyncCell::new(NnueNet {
    loaded: false,
    is_v4: false,
    half_k: false,
    king_buckets: 0,
    gen: 0,
    screlu: false,
    input: 0,
    h1: 0,
    h2: 0,
    qa: 0,
    qb: 0,
    scale: 0,
    is_v5: false,
    has_vol: false,
    has_psqt: false,
    vol_scale: 0,
    #[cfg(target_arch = "wasm32")]
    w1: Aligned([0; MAX_W1_LEN]),
    #[cfg(not(target_arch = "wasm32"))]
    w1: Aligned(Vec::new()),
    #[cfg(target_arch = "wasm32")]
    b1: Aligned([0; 2 * MAX_H1_LEGACY]),
    #[cfg(not(target_arch = "wasm32"))]
    b1: Aligned(Vec::new()),
    w2: Aligned([0; 2 * MAX_H1_LEGACY * MAX_H2]),
    w2_i32: Aligned([0; 2 * MAX_H1_LEGACY * MAX_H2]),
    w3: Aligned([0; MAX_H2]),
    #[cfg(target_arch = "wasm32")]
    w2_v4: Aligned([0; MAX_BUCKETS * 2 * MAX_H1_V4]),
    #[cfg(not(target_arch = "wasm32"))]
    w2_v4: Aligned(Vec::new()),
    b2_v4: [0; MAX_BUCKETS],
    #[cfg(target_arch = "wasm32")]
    psqt: Aligned([0; MAX_PSQT_LEN]),
    #[cfg(not(target_arch = "wasm32"))]
    psqt: Aligned(Vec::new()),
    #[cfg(target_arch = "wasm32")]
    w2_vol: Aligned([0; MAX_BUCKETS * 2 * MAX_H1_V4]),
    #[cfg(not(target_arch = "wasm32"))]
    w2_vol: Aligned(Vec::new()),
    b2_vol: [0; MAX_BUCKETS],
    is_v6: false,
    #[cfg(target_arch = "wasm32")]
    w_l1_v6: Aligned([0; MAX_V6_WL1_LEN]),
    #[cfg(not(target_arch = "wasm32"))]
    w_l1_v6: Aligned(Vec::new()),
    b_l1_v6: Aligned([0; MAX_BUCKETS * V6_L1_OUT]),
    w_l2_v6: Aligned([0; MAX_BUCKETS * V6_L2_OUT * V6_L2_IN]),
    b_l2_v6: Aligned([0; MAX_BUCKETS * V6_L2_OUT]),
    w_l3_v6: Aligned([0; MAX_BUCKETS * V6_L2_OUT]),
    b_l3_v6: [0; MAX_BUCKETS],
});

#[inline(always)]
pub fn nnue_loaded() -> bool {
    unsafe { (*NET.get()).loaded }
}

#[inline(always)]
pub fn clear_nnue() {
    unsafe {
        (*NET.get()).loaded = false;
    }
}

#[inline(always)]
pub fn nnue_has_volatility() -> bool {
    unsafe {
        let net = &*NET.get();
        net.loaded && net.has_vol
    }
}

fn read_u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

fn read_i16_le(b: &[u8], off: usize) -> i16 {
    i16::from_le_bytes([b[off], b[off + 1]])
}

fn read_i32_le(b: &[u8], off: usize) -> i32 {
    i32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

fn read_u16_le(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

/// Parses C0NNUE01 / C0NNUE02 / C0NNUE03 / C0NNUE04 binary directly into static aligned weights.
/// Returns 0 on success, negative error code on invalid file.
pub fn load_nnue_bytes(bytes: &[u8]) -> i32 {
    if bytes.len() < 26 {
        return -1;
    }
    if &bytes[0..7] != b"C0NNUE0" {
        return -2;
    }
    let tag = bytes[7];

    if tag == b'6' {
        if bytes.len() < 32 {
            return -1;
        }
        let inp = read_u32_le(bytes, 8) as usize;
        let h1 = read_u32_le(bytes, 12) as usize;
        let buckets = read_u32_le(bytes, 16) as usize;
        let qa = read_i16_le(bytes, 20) as i32;
        let qw = read_i16_le(bytes, 22) as i32;
        let scale = read_i16_le(bytes, 24) as i32;
        let flags = read_u16_le(bytes, 26);
        let l1_out = read_u16_le(bytes, 28) as usize;
        let l2_out = read_u16_le(bytes, 30) as usize;
        let has_psqt = (flags & FLAG_V6_PSQT) != 0;

        if (inp != 768 && inp != 6144 && inp != 12288 && inp != 24576)
            || h1 == 0
            || h1 > MAX_H1_V4
            || (h1 & 31) != 0
            || buckets == 0
            || buckets > MAX_BUCKETS
            || qa != 255
            || qw != 64
            || l1_out != V6_L1_OUT
            || l2_out != V6_L2_OUT
        {
            return -4;
        }
        let w1_len = inp * h1;
        let psqt_len = if has_psqt { inp * buckets } else { 0 };
        let wl1_len = buckets * h1 * V6_L1_OUT;
        let bl1_len = buckets * V6_L1_OUT;
        let wl2_len = buckets * V6_L2_OUT * V6_L2_IN;
        let bl2_len = buckets * V6_L2_OUT;
        let wl3_len = buckets * V6_L2_OUT;
        let expected_len = 32
            + w1_len * 2
            + h1 * 2
            + psqt_len * 2
            + wl1_len
            + bl1_len * 4
            + wl2_len
            + bl2_len * 4
            + wl3_len
            + buckets * 4;
        if bytes.len() != expected_len {
            return -5;
        }

        unsafe {
            let net = &mut *NET.get();
            net.loaded = false;
            net.is_v4 = true;
            net.is_v5 = false;
            net.is_v6 = true;
            net.has_vol = false;
            net.has_psqt = has_psqt;
            net.vol_scale = 0;
            net.half_k = inp > 768;
            net.king_buckets = inp / 768;
            net.screlu = true;
            net.input = inp;
            net.h1 = h1;
            net.h2 = buckets;
            net.qa = qa;
            net.qb = qw;
            net.scale = scale;

            #[cfg(not(target_arch = "wasm32"))]
            {
                net.w1.0.resize(w1_len, 0);
                net.b1.0.resize(h1, 0);
                net.psqt.0.resize(psqt_len, 0);
                net.w2_v4.0.clear();
                net.w2_vol.0.clear();
                net.w_l1_v6.0.resize(wl1_len, 0);
            }
            let mut off = 32usize;
            for i in 0..w1_len {
                net.w1.0[i] = read_i16_le(bytes, off);
                off += 2;
            }
            for i in 0..h1 {
                net.b1.0[i] = read_i16_le(bytes, off);
                off += 2;
            }
            for i in 0..psqt_len {
                net.psqt.0[i] = read_i16_le(bytes, off);
                off += 2;
            }
            // Pack w_l1 from disk layout [bucket][in_idx (h1)][out_j (16)] into
            // NNZ-4 SIMD layout [bucket][chunk (h1/4)][out_j (16)][lane (4)].
            let chunks = h1 / 4;
            for bkt in 0..buckets {
                let src_bkt = off + bkt * h1 * V6_L1_OUT;
                let dst_bkt = bkt * h1 * V6_L1_OUT;
                for c in 0..chunks {
                    for lane in 0..4usize {
                        let in_idx = c * 4 + lane;
                        let row_off = src_bkt + in_idx * V6_L1_OUT;
                        for j in 0..V6_L1_OUT {
                            let dst = dst_bkt + c * (V6_L1_OUT * 4) + j * 4 + lane;
                            net.w_l1_v6.0[dst] = bytes[row_off + j] as i8;
                        }
                    }
                }
            }
            off += wl1_len;
            for i in 0..bl1_len {
                net.b_l1_v6.0[i] = read_i32_le(bytes, off);
                off += 4;
            }
            for i in 0..wl2_len {
                net.w_l2_v6.0[i] = bytes[off] as i8;
                off += 1;
            }
            for i in 0..bl2_len {
                net.b_l2_v6.0[i] = read_i32_le(bytes, off);
                off += 4;
            }
            for i in 0..wl3_len {
                net.w_l3_v6.0[i] = bytes[off] as i8;
                off += 1;
            }
            for i in 0..buckets {
                net.b_l3_v6[i] = read_i32_le(bytes, off);
                off += 4;
            }
            net.gen = net.gen.wrapping_add(1).max(1);
            net.loaded = true;
        }
        return 0;
    }

    if tag == b'5' {
        if bytes.len() < 32 {
            return -1;
        }
        let inp = read_u32_le(bytes, 8) as usize;
        let h1 = read_u32_le(bytes, 12) as usize;
        let buckets = read_u32_le(bytes, 16) as usize;
        let qa = read_i16_le(bytes, 20) as i32;
        let qb = read_i16_le(bytes, 22) as i32;
        let scale = read_i16_le(bytes, 24) as i32;
        let flags = read_u16_le(bytes, 26);
        let vol_scale = read_i32_le(bytes, 28);
        let has_vol = (flags & FLAG_V5_VOL_HEAD) != 0;
        let has_psqt = (flags & FLAG_V5_PSQT) != 0;

        if (inp != 768 && inp != 6144 && inp != 12288 && inp != 24576)
            || h1 == 0
            || h1 > MAX_H1_V4
            || (h1 & 15) != 0
            || buckets == 0
            || buckets > MAX_BUCKETS
            || qa <= 0
            || qa > 255
            || qb <= 0
        {
            return -4;
        }
        let w1_len = inp * h1;
        let psqt_len = if has_psqt { inp * buckets } else { 0 };
        let w2_len = buckets * 2 * h1;
        let vol_w2_len = if has_vol { w2_len } else { 0 };
        let vol_b2_len = if has_vol { buckets } else { 0 };
        let expected_len = 32
            + w1_len * 2
            + h1 * 2
            + psqt_len * 2
            + w2_len * 2
            + buckets * 4
            + vol_w2_len * 2
            + vol_b2_len * 4;
        if bytes.len() != expected_len {
            return -5;
        }

        unsafe {
            let net = &mut *NET.get();
            net.loaded = false;
            net.is_v4 = true;
            net.is_v5 = true;
            net.is_v6 = false;
            net.has_vol = has_vol;
            net.has_psqt = has_psqt;
            net.half_k = inp > 768;
            net.king_buckets = inp / 768;
            net.screlu = true;
            net.input = inp;
            net.h1 = h1;
            net.h2 = buckets;
            net.qa = qa;
            net.qb = qb;
            net.scale = scale;
            net.vol_scale = vol_scale;

            #[cfg(not(target_arch = "wasm32"))]
            {
                net.w1.0.resize(w1_len, 0);
                net.b1.0.resize(h1, 0);
                net.psqt.0.resize(psqt_len, 0);
                net.w2_v4.0.resize(w2_len, 0);
                net.w2_vol.0.resize(vol_w2_len, 0);
            }
            let mut off = 32usize;
            for i in 0..w1_len {
                net.w1.0[i] = read_i16_le(bytes, off);
                off += 2;
            }
            for i in 0..h1 {
                net.b1.0[i] = read_i16_le(bytes, off);
                off += 2;
            }
            for i in 0..psqt_len {
                net.psqt.0[i] = read_i16_le(bytes, off);
                off += 2;
            }
            for i in 0..w2_len {
                net.w2_v4.0[i] = read_i16_le(bytes, off);
                off += 2;
            }
            for i in 0..buckets {
                net.b2_v4[i] = read_i32_le(bytes, off);
                off += 4;
            }
            for i in 0..vol_w2_len {
                net.w2_vol.0[i] = read_i16_le(bytes, off);
                off += 2;
            }
            for i in 0..vol_b2_len {
                net.b2_vol[i] = read_i32_le(bytes, off);
                off += 4;
            }
            net.gen = net.gen.wrapping_add(1).max(1);
            net.loaded = true;
        }
        return 0;
    }

    if tag == b'4' {
        let inp = read_u32_le(bytes, 8) as usize;
        let h1 = read_u32_le(bytes, 12) as usize;
        let buckets = read_u32_le(bytes, 16) as usize;
        let qa = read_i16_le(bytes, 20) as i32;
        let qb = read_i16_le(bytes, 22) as i32;
        let scale = read_i16_le(bytes, 24) as i32;

        if (inp != 768 && inp != 6144 && inp != 12288 && inp != 24576)
            || h1 == 0
            || h1 > MAX_H1_V4
            || (h1 & 15) != 0
            || buckets == 0
            || buckets > MAX_BUCKETS
            || qa <= 0
            || qa > 255
            || qb <= 0
        {
            return -4;
        }
        let w1_len = inp * h1;
        let w2_len = buckets * 2 * h1;
        let expected_len = 26 + w1_len * 2 + h1 * 2 + w2_len * 2 + buckets * 4;
        if bytes.len() != expected_len {
            return -5;
        }

        unsafe {
            let net = &mut *NET.get();
            net.loaded = false;
            net.is_v4 = true;
            net.is_v5 = false;
            net.is_v6 = false;
            net.has_vol = false;
            net.has_psqt = false;
            net.vol_scale = 0;
            net.half_k = inp > 768;
            net.king_buckets = inp / 768;
            net.screlu = true;
            net.input = inp;
            net.h1 = h1;
            net.h2 = buckets;
            net.qa = qa;
            net.qb = qb;
            net.scale = scale;

            #[cfg(not(target_arch = "wasm32"))]
            {
                net.w1.0.resize(w1_len, 0);
                net.b1.0.resize(h1, 0);
                net.w2_v4.0.resize(w2_len, 0);
                net.psqt.0.clear();
                net.w2_vol.0.clear();
            }
            let mut off = 26usize;
            for i in 0..w1_len {
                net.w1.0[i] = read_i16_le(bytes, off);
                off += 2;
            }
            for i in 0..h1 {
                net.b1.0[i] = read_i16_le(bytes, off);
                off += 2;
            }
            for i in 0..w2_len {
                net.w2_v4.0[i] = read_i16_le(bytes, off);
                off += 2;
            }
            for i in 0..buckets {
                net.b2_v4[i] = read_i32_le(bytes, off);
                off += 4;
            }
            net.gen = net.gen.wrapping_add(1).max(1);
            net.loaded = true;
        }
        return 0;
    }

    if tag != b'1' && tag != b'2' && tag != b'3' {
        return -3;
    }
    let half_k = tag == b'3';
    let screlu = tag != b'1';
    let expect_in: usize = if half_k { 6144 } else { 768 };

    let inp = read_u32_le(bytes, 8) as usize;
    let h1 = read_u32_le(bytes, 12) as usize;
    let h2 = read_u32_le(bytes, 16) as usize;
    let qa = read_i16_le(bytes, 20) as i32;
    let qb = read_i16_le(bytes, 22) as i32;
    let scale = read_i16_le(bytes, 24) as i32;

    if inp != expect_in
        || h1 == 0
        || h1 > MAX_H1_LEGACY
        || h2 == 0
        || h2 > MAX_H2
        || (h1 & 7) != 0
        || qa <= 0
        || qb <= 0
        || (screlu && qa > 450)
    {
        return -4;
    }
    let expected_len = 26 + 2 * h1 * inp * 2 + 2 * h1 * 2 + 2 * h1 * h2 + h2;
    if bytes.len() != expected_len {
        return -5;
    }

    unsafe {
        let net = &mut *NET.get();
        net.loaded = false;
        net.is_v4 = false;
        net.is_v5 = false;
        net.is_v6 = false;
        net.has_vol = false;
        net.has_psqt = false;
        net.vol_scale = 0;
        net.half_k = half_k;
        net.king_buckets = if half_k { 8 } else { 1 };
        net.screlu = screlu;
        net.input = inp;
        net.h1 = h1;
        net.h2 = h2;
        net.qa = qa;
        net.qb = qb;
        net.scale = scale;

        #[cfg(not(target_arch = "wasm32"))]
        {
            net.w1.0.resize(2 * inp * h1, 0);
            net.b1.0.resize(2 * h1, 0);
        }
        let mut off = 26usize;
        let w1_len = 2 * inp * h1;
        for i in 0..w1_len {
            net.w1.0[i] = read_i16_le(bytes, off);
            off += 2;
        }
        for i in 0..(2 * h1) {
            net.b1.0[i] = read_i16_le(bytes, off);
            off += 2;
        }
        let w2_len = 2 * h1 * h2;
        for i in 0..w2_len {
            let v = bytes[off] as i8;
            net.w2.0[i] = v;
            net.w2_i32.0[i] = v as i32;
            off += 1;
        }
        for i in 0..h2 {
            net.w3.0[i] = bytes[off] as i8;
            off += 1;
        }
        net.gen = net.gen.wrapping_add(1).max(1);
        net.loaded = true;
    }
    0
}

#[inline(always)]
fn halfk_bucket_mirror(king_sq: usize, persp_white: bool, king_buckets: usize) -> (usize, bool) {
    let mut king = if persp_white { king_sq } else { king_sq ^ 56 };
    let mirror = (king & 7) >= 4;
    if mirror {
        king ^= 7;
    }
    let file = king & 7;
    let rank = king >> 3;
    let bucket = match king_buckets {
        32 => rank * 4 + file,
        16 => (rank >> 1) * 4 + file,
        _ => (if rank >= 4 { 4 } else { 0 }) + file,
    };
    (bucket, mirror)
}

#[inline(always)]
fn halfk_feat(color: usize, pc: usize, sq: usize, persp_white: bool, king_sq: usize, king_buckets: usize) -> usize {
    let own = (color == WHITE) == persp_white;
    let mut oriented = if persp_white { sq } else { sq ^ 56 };
    let (bucket, mirror) = halfk_bucket_mirror(king_sq, persp_white, king_buckets);
    if mirror {
        oriented ^= 7;
    }
    bucket * 768 + (if own { pc } else { pc + 6 }) * 64 + oriented
}

#[inline(always)]
fn feat_for_persp(
    net: &NnueNet,
    b: &Board,
    color: usize,
    pc: usize,
    sq: usize,
    persp_white: bool,
) -> usize {
    if !net.half_k {
        let own = (color == WHITE) == persp_white;
        let oriented = if persp_white { sq } else { sq ^ 56 };
        (if own { pc } else { pc + 6 }) * 64 + oriented
    } else {
        let ksq = b.king_sq(if persp_white { WHITE } else { BLACK });
        halfk_feat(color, pc, sq, persp_white, ksq, net.king_buckets)
    }
}

#[inline(always)]
fn feature_pair(net: &NnueNet, b: &Board, color: usize, pc: usize, sq: usize) -> (usize, usize) {
    (
        feat_for_persp(net, b, color, pc, sq, true),
        feat_for_persp(net, b, color, pc, sq, false),
    )
}

/// Flat 1024-element i16 accumulator per ply:
/// - Legacy V1/V2/V3: 4 slots of 256 -> [0..256]=V0W, [256..512]=V0B, [512..768]=V1W, [768..1024]=V1B
/// - Phase 3 V4:      2 slots of 512 -> [0..512]=White persp, [512..1024]=Black persp
#[derive(Copy, Clone)]
#[repr(align(64))]
pub struct AccEntry {
    pub v: [i16; MAX_ACC_V],
    pub delta: NnueDelta,
    pub computed_pair: [bool; 2],
    pub psqt: [[i32; MAX_BUCKETS]; 2],
}

impl AccEntry {
    pub const fn zeroed() -> Self {
        Self {
            v: [0; MAX_ACC_V],
            delta: NnueDelta {
                rem: [(0, 0, 0); 2],
                add: [(0, 0, 0); 2],
                rem_len: 0,
                add_len: 0,
                king_moved: 0,
            },
            computed_pair: [false; 2],
            psqt: [[0; MAX_BUCKETS]; 2],
        }
    }
}

#[derive(Copy, Clone)]
#[repr(align(64))]
pub struct FinnyEntry {
    pub acc: [i16; MAX_H1_V4],
    pub pieces: [u64; 6],
    pub colors: [u64; 2],
    pub valid: bool,
    pub psqt: [i32; MAX_BUCKETS],
}

impl FinnyEntry {
    pub const fn zeroed() -> Self {
        Self { acc: [0; MAX_H1_V4], pieces: [0; 6], colors: [0; 2], valid: false, psqt: [0; MAX_BUCKETS] }
    }
}

#[inline(always)]
fn add_psqt_row(acc: &mut [i32; MAX_BUCKETS], psqt: &[i16], feat: usize, buckets: usize) {
    let base = feat * buckets;
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    if buckets == 8 {
        unsafe {
            use core::arch::x86_64::*;
            let a = _mm256_loadu_si256(acc.as_ptr() as *const __m256i);
            let p16 = _mm_loadu_si128(psqt.as_ptr().add(base) as *const __m128i);
            let p32 = _mm256_cvtepi16_epi32(p16);
            _mm256_storeu_si256(acc.as_mut_ptr() as *mut __m256i, _mm256_add_epi32(a, p32));
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if buckets == 8 {
        unsafe {
            use core::arch::wasm32::*;
            let p16 = v128_load(psqt.as_ptr().add(base) as *const v128);
            let a0 = v128_load(acc.as_ptr() as *const v128);
            let a1 = v128_load(acc.as_ptr().add(4) as *const v128);
            v128_store(acc.as_mut_ptr() as *mut v128, i32x4_add(a0, i32x4_extend_low_i16x8(p16)));
            v128_store(acc.as_mut_ptr().add(4) as *mut v128, i32x4_add(a1, i32x4_extend_high_i16x8(p16)));
            return;
        }
    }
    for k in 0..buckets {
        unsafe {
            *acc.get_unchecked_mut(k) += *psqt.get_unchecked(base + k) as i32;
        }
    }
}

#[inline(always)]
fn sub_psqt_row(acc: &mut [i32; MAX_BUCKETS], psqt: &[i16], feat: usize, buckets: usize) {
    let base = feat * buckets;
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    if buckets == 8 {
        unsafe {
            use core::arch::x86_64::*;
            let a = _mm256_loadu_si256(acc.as_ptr() as *const __m256i);
            let p16 = _mm_loadu_si128(psqt.as_ptr().add(base) as *const __m128i);
            let p32 = _mm256_cvtepi16_epi32(p16);
            _mm256_storeu_si256(acc.as_mut_ptr() as *mut __m256i, _mm256_sub_epi32(a, p32));
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if buckets == 8 {
        unsafe {
            use core::arch::wasm32::*;
            let p16 = v128_load(psqt.as_ptr().add(base) as *const v128);
            let a0 = v128_load(acc.as_ptr() as *const v128);
            let a1 = v128_load(acc.as_ptr().add(4) as *const v128);
            v128_store(acc.as_mut_ptr() as *mut v128, i32x4_sub(a0, i32x4_extend_low_i16x8(p16)));
            v128_store(acc.as_mut_ptr().add(4) as *mut v128, i32x4_sub(a1, i32x4_extend_high_i16x8(p16)));
            return;
        }
    }
    for k in 0..buckets {
        unsafe {
            *acc.get_unchecked_mut(k) -= *psqt.get_unchecked(base + k) as i32;
        }
    }
}

pub struct AccStack {
    pub entries: [AccEntry; MAX_ACC_PLY],
    pub finny: [[FinnyEntry; 64]; 2],
    pub finny_gen: u32,
}

impl AccStack {
    pub const fn zeroed() -> Self {
        Self {
            entries: [AccEntry::zeroed(); MAX_ACC_PLY],
            finny: [[FinnyEntry::zeroed(); 64]; 2],
            finny_gen: 0,
        }
    }

    pub fn reset_root(&mut self, b: &Board) {
        if !nnue_loaded() {
            return;
        }
        let net = unsafe { &*NET.get() };
        if net.is_v4 {
            self.refresh_v4_persp(0, b, 0);
            self.refresh_v4_persp(0, b, 1);
        } else {
            self.refresh_pair(0, b, 0);
            self.refresh_pair(0, b, 1);
        }
    }

    // -----------------------------------------------------------------------
    // Phase 3 C0NNUE04 Accumulator Management (2 shared perspectives)
    // -----------------------------------------------------------------------

    pub fn refresh_v4_persp(&mut self, ply: usize, b: &Board, persp: usize) {
        let net = unsafe { &*NET.get() };
        let h1 = net.h1;
        let base = persp * h1;
        let persp_white = persp == 0;
        let w1 = &net.w1.0;

        if self.finny_gen != net.gen {
            for side in 0..2 {
                for slot in 0..64 {
                    self.finny[side][slot].valid = false;
                }
            }
            self.finny_gen = net.gen;
        }

        let slot = if net.half_k {
            let ksq = b.king_sq(if persp_white { WHITE } else { BLACK });
            let (bkt, mir) = halfk_bucket_mirror(ksq, persp_white, net.king_buckets);
            (bkt << 1) | (mir as usize)
        } else {
            0usize
        };
        let fe = &mut self.finny[persp][slot];
        let dst = &mut self.entries[ply].v[base..base + h1];
        if !fe.valid {
            let mut add_feats = [0usize; 32];
            let mut add_n = 0usize;
            if net.has_psqt {
                fe.psqt = [0; MAX_BUCKETS];
            }
            for color in 0..2usize {
                let mut bb = b.colors[color];
                while bb != 0 {
                    let sq = pop_lsb(&mut bb);
                    let pc = b.mailbox[sq] as usize;
                    let f = feat_for_persp(net, b, color, pc, sq, persp_white);
                    add_feats[add_n] = f;
                    add_n += 1;
                    if net.has_psqt {
                        add_psqt_row(&mut fe.psqt, &net.psqt.0, f, net.h2);
                    }
                }
            }
            refresh_batch_i16(&net.b1.0[..h1], w1, &add_feats[..add_n], &mut fe.acc[..h1], dst);
            fe.pieces = b.pieces;
            fe.colors = b.colors;
            fe.valid = true;
        } else {
            let mut rem_feats = [0usize; 32];
            let mut rem_n = 0usize;
            let mut add_feats = [0usize; 32];
            let mut add_n = 0usize;
            for color in 0..2usize {
                for pc in 0..6usize {
                    let mut rem = fe.pieces[pc] & fe.colors[color] & !(b.pieces[pc] & b.colors[color]);
                    let mut add = (b.pieces[pc] & b.colors[color]) & !(fe.pieces[pc] & fe.colors[color]);
                    while rem != 0 {
                        let sq = pop_lsb(&mut rem);
                        let f = feat_for_persp(net, b, color, pc, sq, persp_white);
                        rem_feats[rem_n] = f;
                        rem_n += 1;
                        if net.has_psqt {
                            sub_psqt_row(&mut fe.psqt, &net.psqt.0, f, net.h2);
                        }
                    }
                    while add != 0 {
                        let sq = pop_lsb(&mut add);
                        let f = feat_for_persp(net, b, color, pc, sq, persp_white);
                        add_feats[add_n] = f;
                        add_n += 1;
                        if net.has_psqt {
                            add_psqt_row(&mut fe.psqt, &net.psqt.0, f, net.h2);
                        }
                    }
                }
            }
            update_batch_i16(
                &mut fe.acc[..h1],
                dst,
                w1,
                &rem_feats[..rem_n],
                &add_feats[..add_n],
            );
            fe.pieces = b.pieces;
            fe.colors = b.colors;
        }
        if net.has_psqt {
            self.entries[ply].psqt[persp] = fe.psqt;
        }
        self.entries[ply].computed_pair[persp] = true;
    }

    #[inline(always)]
    fn ensure_v4_persp(&mut self, ply: usize, b: &Board, persp: usize) {
        if unsafe { self.entries.get_unchecked(ply).computed_pair[persp] } {
            return;
        }
        let net = unsafe { &*NET.get() };
        let persp_white = persp == 0;
        let king_bit = 1u8 << persp;

        let mut p = ply;
        while p > 0 && !unsafe { self.entries.get_unchecked(p).computed_pair[persp] } {
            if net.half_k {
                let d = unsafe { self.entries.get_unchecked(p).delta };
                if (d.king_moved & king_bit) != 0 {
                    let from_sq = d.rem[0].2 as usize;
                    let to_sq = d.add[0].2 as usize;
                    if halfk_bucket_mirror(from_sq, persp_white, net.king_buckets)
                        != halfk_bucket_mirror(to_sq, persp_white, net.king_buckets)
                    {
                        self.refresh_v4_persp(ply, b, persp);
                        return;
                    }
                }
            }
            p -= 1;
        }
        if !unsafe { self.entries.get_unchecked(p).computed_pair[persp] } {
            self.refresh_v4_persp(ply, b, persp);
            return;
        }

        let h1 = net.h1;
        let w1 = &net.w1.0;
        let base = persp * h1;

        while p < ply {
            let next_p = p + 1;
            let d = unsafe { self.entries.get_unchecked(next_p).delta };
            let (left, right) = self.entries.split_at_mut(next_p);
            let src = &left[p].v[base..base + h1];
            let dst = &mut right[0].v[base..base + h1];

            if d.rem_len == 0 && d.add_len == 0 {
                dst.copy_from_slice(src);
                if net.has_psqt {
                    right[0].psqt[persp] = left[p].psqt[persp];
                }
            } else if d.rem_len == 1 && d.add_len == 1 {
                let (rc, rp, rs) = d.rem[0];
                let (ac, ap, asq) = d.add[0];
                let rf = feat_for_persp(net, b, rc as usize, rp as usize, rs as usize, persp_white);
                let af = feat_for_persp(net, b, ac as usize, ap as usize, asq as usize, persp_white);
                sub_add_i16(src, &w1[rf * h1..rf * h1 + h1], &w1[af * h1..af * h1 + h1], dst);
                if net.has_psqt {
                    let mut pq = left[p].psqt[persp];
                    sub_psqt_row(&mut pq, &net.psqt.0, rf, net.h2);
                    add_psqt_row(&mut pq, &net.psqt.0, af, net.h2);
                    right[0].psqt[persp] = pq;
                }
            } else if d.rem_len == 2 && d.add_len == 1 {
                let (r0c, r0p, r0s) = d.rem[0];
                let (r1c, r1p, r1s) = d.rem[1];
                let (ac, ap, asq) = d.add[0];
                let r0f = feat_for_persp(net, b, r0c as usize, r0p as usize, r0s as usize, persp_white);
                let r1f = feat_for_persp(net, b, r1c as usize, r1p as usize, r1s as usize, persp_white);
                let af = feat_for_persp(net, b, ac as usize, ap as usize, asq as usize, persp_white);
                sub_sub_add_i16(
                    src,
                    &w1[r0f * h1..r0f * h1 + h1],
                    &w1[r1f * h1..r1f * h1 + h1],
                    &w1[af * h1..af * h1 + h1],
                    dst,
                );
                if net.has_psqt {
                    let mut pq = left[p].psqt[persp];
                    sub_psqt_row(&mut pq, &net.psqt.0, r0f, net.h2);
                    sub_psqt_row(&mut pq, &net.psqt.0, r1f, net.h2);
                    add_psqt_row(&mut pq, &net.psqt.0, af, net.h2);
                    right[0].psqt[persp] = pq;
                }
            } else if d.rem_len == 2 && d.add_len == 2 {
                let (r0c, r0p, r0s) = d.rem[0];
                let (r1c, r1p, r1s) = d.rem[1];
                let (a0c, a0p, a0s) = d.add[0];
                let (a1c, a1p, a1s) = d.add[1];
                let r0f = feat_for_persp(net, b, r0c as usize, r0p as usize, r0s as usize, persp_white);
                let r1f = feat_for_persp(net, b, r1c as usize, r1p as usize, r1s as usize, persp_white);
                let a0f = feat_for_persp(net, b, a0c as usize, a0p as usize, a0s as usize, persp_white);
                let a1f = feat_for_persp(net, b, a1c as usize, a1p as usize, a1s as usize, persp_white);
                sub_sub_add_add_i16(
                    src,
                    &w1[r0f * h1..r0f * h1 + h1],
                    &w1[r1f * h1..r1f * h1 + h1],
                    &w1[a0f * h1..a0f * h1 + h1],
                    &w1[a1f * h1..a1f * h1 + h1],
                    dst,
                );
                if net.has_psqt {
                    let mut pq = left[p].psqt[persp];
                    sub_psqt_row(&mut pq, &net.psqt.0, r0f, net.h2);
                    sub_psqt_row(&mut pq, &net.psqt.0, r1f, net.h2);
                    add_psqt_row(&mut pq, &net.psqt.0, a0f, net.h2);
                    add_psqt_row(&mut pq, &net.psqt.0, a1f, net.h2);
                    right[0].psqt[persp] = pq;
                }
            } else {
                dst.copy_from_slice(src);
                if net.has_psqt {
                    let mut pq = left[p].psqt[persp];
                    for k in 0..(d.rem_len as usize) {
                        let (c, pc, sq) = d.rem[k];
                        let f = feat_for_persp(net, b, c as usize, pc as usize, sq as usize, persp_white);
                        sub_row_i16(dst, &w1[f * h1..f * h1 + h1]);
                        sub_psqt_row(&mut pq, &net.psqt.0, f, net.h2);
                    }
                    for k in 0..(d.add_len as usize) {
                        let (c, pc, sq) = d.add[k];
                        let f = feat_for_persp(net, b, c as usize, pc as usize, sq as usize, persp_white);
                        add_row_i16(dst, &w1[f * h1..f * h1 + h1]);
                        add_psqt_row(&mut pq, &net.psqt.0, f, net.h2);
                    }
                    right[0].psqt[persp] = pq;
                } else {
                    for k in 0..(d.rem_len as usize) {
                        let (c, pc, sq) = d.rem[k];
                        let f = feat_for_persp(net, b, c as usize, pc as usize, sq as usize, persp_white);
                        sub_row_i16(dst, &w1[f * h1..f * h1 + h1]);
                    }
                    for k in 0..(d.add_len as usize) {
                        let (c, pc, sq) = d.add[k];
                        let f = feat_for_persp(net, b, c as usize, pc as usize, sq as usize, persp_white);
                        add_row_i16(dst, &w1[f * h1..f * h1 + h1]);
                    }
                }
            }
            right[0].computed_pair[persp] = true;
            p = next_p;
        }
    }

    /// Fused single-walk lazy update for both perspectives simultaneously when both are dirty.
    /// Eliminates redundant ply-chain walks, delta loads, and keeps White [0..h1] + Black [h1..2*h1] hot in L1.
    #[inline(always)]
    fn ensure_v4_both(&mut self, ply: usize, b: &Board) {
        let cp = unsafe { self.entries.get_unchecked(ply).computed_pair };
        if cp[0] && cp[1] {
            return;
        }
        if cp[0] {
            self.ensure_v4_persp(ply, b, 1);
            return;
        }
        if cp[1] {
            self.ensure_v4_persp(ply, b, 0);
            return;
        }

        let net = unsafe { &*NET.get() };
        let mut p = ply;
        let mut need_refresh_w = false;
        let mut need_refresh_b = false;

        while p > 0 {
            let e = unsafe { self.entries.get_unchecked(p) };
            if e.computed_pair[0] && e.computed_pair[1] {
                break;
            }
            if e.computed_pair[0] || e.computed_pair[1] {
                self.ensure_v4_persp(ply, b, 0);
                self.ensure_v4_persp(ply, b, 1);
                return;
            }
            if net.half_k && e.delta.king_moved != 0 {
                let d = e.delta;
                let from_sq = d.rem[0].2 as usize;
                let to_sq = d.add[0].2 as usize;
                if (d.king_moved & 1) != 0
                    && halfk_bucket_mirror(from_sq, true, net.king_buckets)
                        != halfk_bucket_mirror(to_sq, true, net.king_buckets)
                {
                    need_refresh_w = true;
                }
                if (d.king_moved & 2) != 0
                    && halfk_bucket_mirror(from_sq, false, net.king_buckets)
                        != halfk_bucket_mirror(to_sq, false, net.king_buckets)
                {
                    need_refresh_b = true;
                }
                if need_refresh_w || need_refresh_b {
                    break;
                }
            }
            p -= 1;
        }

        if need_refresh_w || need_refresh_b {
            if need_refresh_w {
                self.refresh_v4_persp(ply, b, 0);
            } else {
                self.ensure_v4_persp(ply, b, 0);
            }
            if need_refresh_b {
                self.refresh_v4_persp(ply, b, 1);
            } else {
                self.ensure_v4_persp(ply, b, 1);
            }
            return;
        }

        let anc = unsafe { self.entries.get_unchecked(p).computed_pair };
        if !anc[0] || !anc[1] {
            self.ensure_v4_persp(ply, b, 0);
            self.ensure_v4_persp(ply, b, 1);
            return;
        }

        let h1 = net.h1;
        let w1 = &net.w1.0;
        let has_psqt = net.has_psqt;
        let nb = net.h2;

        while p < ply {
            let next_p = p + 1;
            let d = unsafe { self.entries.get_unchecked(next_p).delta };
            let (left, right) = self.entries.split_at_mut(next_p);
            let src_all = &left[p].v[..2 * h1];
            let dst_all = &mut right[0].v[..2 * h1];
            let (src_w, src_b) = src_all.split_at(h1);
            let (dst_w, dst_b) = dst_all.split_at_mut(h1);

            if d.rem_len == 0 && d.add_len == 0 {
                dst_w.copy_from_slice(src_w);
                dst_b.copy_from_slice(src_b);
                if has_psqt {
                    right[0].psqt = left[p].psqt;
                }
            } else if d.rem_len == 1 && d.add_len == 1 {
                let (rc, rp, rs) = d.rem[0];
                let (ac, ap, asq) = d.add[0];
                let (rfw, rfb) = feature_pair(net, b, rc as usize, rp as usize, rs as usize);
                let (afw, afb) = feature_pair(net, b, ac as usize, ap as usize, asq as usize);
                sub_add_i16(src_w, &w1[rfw * h1..rfw * h1 + h1], &w1[afw * h1..afw * h1 + h1], dst_w);
                sub_add_i16(src_b, &w1[rfb * h1..rfb * h1 + h1], &w1[afb * h1..afb * h1 + h1], dst_b);
                if has_psqt {
                    let mut pqw = left[p].psqt[0];
                    let mut pqb = left[p].psqt[1];
                    sub_psqt_row(&mut pqw, &net.psqt.0, rfw, nb);
                    add_psqt_row(&mut pqw, &net.psqt.0, afw, nb);
                    sub_psqt_row(&mut pqb, &net.psqt.0, rfb, nb);
                    add_psqt_row(&mut pqb, &net.psqt.0, afb, nb);
                    right[0].psqt = [pqw, pqb];
                }
            } else if d.rem_len == 2 && d.add_len == 1 {
                let (r0c, r0p, r0s) = d.rem[0];
                let (r1c, r1p, r1s) = d.rem[1];
                let (ac, ap, asq) = d.add[0];
                let (r0w, r0b) = feature_pair(net, b, r0c as usize, r0p as usize, r0s as usize);
                let (r1w, r1b) = feature_pair(net, b, r1c as usize, r1p as usize, r1s as usize);
                let (afw, afb) = feature_pair(net, b, ac as usize, ap as usize, asq as usize);
                sub_sub_add_i16(
                    src_w,
                    &w1[r0w * h1..r0w * h1 + h1],
                    &w1[r1w * h1..r1w * h1 + h1],
                    &w1[afw * h1..afw * h1 + h1],
                    dst_w,
                );
                sub_sub_add_i16(
                    src_b,
                    &w1[r0b * h1..r0b * h1 + h1],
                    &w1[r1b * h1..r1b * h1 + h1],
                    &w1[afb * h1..afb * h1 + h1],
                    dst_b,
                );
                if has_psqt {
                    let mut pqw = left[p].psqt[0];
                    let mut pqb = left[p].psqt[1];
                    sub_psqt_row(&mut pqw, &net.psqt.0, r0w, nb);
                    sub_psqt_row(&mut pqw, &net.psqt.0, r1w, nb);
                    add_psqt_row(&mut pqw, &net.psqt.0, afw, nb);
                    sub_psqt_row(&mut pqb, &net.psqt.0, r0b, nb);
                    sub_psqt_row(&mut pqb, &net.psqt.0, r1b, nb);
                    add_psqt_row(&mut pqb, &net.psqt.0, afb, nb);
                    right[0].psqt = [pqw, pqb];
                }
            } else if d.rem_len == 2 && d.add_len == 2 {
                let (r0c, r0p, r0s) = d.rem[0];
                let (r1c, r1p, r1s) = d.rem[1];
                let (a0c, a0p, a0s) = d.add[0];
                let (a1c, a1p, a1s) = d.add[1];
                let (r0w, r0b) = feature_pair(net, b, r0c as usize, r0p as usize, r0s as usize);
                let (r1w, r1b) = feature_pair(net, b, r1c as usize, r1p as usize, r1s as usize);
                let (a0w, a0b) = feature_pair(net, b, a0c as usize, a0p as usize, a0s as usize);
                let (a1w, a1b) = feature_pair(net, b, a1c as usize, a1p as usize, a1s as usize);
                sub_sub_add_add_i16(
                    src_w,
                    &w1[r0w * h1..r0w * h1 + h1],
                    &w1[r1w * h1..r1w * h1 + h1],
                    &w1[a0w * h1..a0w * h1 + h1],
                    &w1[a1w * h1..a1w * h1 + h1],
                    dst_w,
                );
                sub_sub_add_add_i16(
                    src_b,
                    &w1[r0b * h1..r0b * h1 + h1],
                    &w1[r1b * h1..r1b * h1 + h1],
                    &w1[a0b * h1..a0b * h1 + h1],
                    &w1[a1b * h1..a1b * h1 + h1],
                    dst_b,
                );
                if has_psqt {
                    let mut pqw = left[p].psqt[0];
                    let mut pqb = left[p].psqt[1];
                    sub_psqt_row(&mut pqw, &net.psqt.0, r0w, nb);
                    sub_psqt_row(&mut pqw, &net.psqt.0, r1w, nb);
                    add_psqt_row(&mut pqw, &net.psqt.0, a0w, nb);
                    add_psqt_row(&mut pqw, &net.psqt.0, a1w, nb);
                    sub_psqt_row(&mut pqb, &net.psqt.0, r0b, nb);
                    sub_psqt_row(&mut pqb, &net.psqt.0, r1b, nb);
                    add_psqt_row(&mut pqb, &net.psqt.0, a0b, nb);
                    add_psqt_row(&mut pqb, &net.psqt.0, a1b, nb);
                    right[0].psqt = [pqw, pqb];
                }
            } else {
                dst_w.copy_from_slice(src_w);
                dst_b.copy_from_slice(src_b);
                let mut pqw = left[p].psqt[0];
                let mut pqb = left[p].psqt[1];
                for k in 0..(d.rem_len as usize) {
                    let (c, pc, sq) = d.rem[k];
                    let (fw, fb) = feature_pair(net, b, c as usize, pc as usize, sq as usize);
                    sub_row_i16(dst_w, &w1[fw * h1..fw * h1 + h1]);
                    sub_row_i16(dst_b, &w1[fb * h1..fb * h1 + h1]);
                    if has_psqt {
                        sub_psqt_row(&mut pqw, &net.psqt.0, fw, nb);
                        sub_psqt_row(&mut pqb, &net.psqt.0, fb, nb);
                    }
                }
                for k in 0..(d.add_len as usize) {
                    let (c, pc, sq) = d.add[k];
                    let (fw, fb) = feature_pair(net, b, c as usize, pc as usize, sq as usize);
                    add_row_i16(dst_w, &w1[fw * h1..fw * h1 + h1]);
                    add_row_i16(dst_b, &w1[fb * h1..fb * h1 + h1]);
                    if has_psqt {
                        add_psqt_row(&mut pqw, &net.psqt.0, fw, nb);
                        add_psqt_row(&mut pqb, &net.psqt.0, fb, nb);
                    }
                }
                if has_psqt {
                    right[0].psqt = [pqw, pqb];
                }
            }
            right[0].computed_pair = [true, true];
            p = next_p;
        }
    }

    // -----------------------------------------------------------------------
    // Legacy C0NNUE01/02/03 Accumulator Management (4 accumulators / 2 pairs)
    // -----------------------------------------------------------------------

    pub fn refresh_pair(&mut self, ply: usize, b: &Board, pair: usize) {
        let net = unsafe { &*NET.get() };
        let h1 = net.h1;
        let inp = net.input;
        let e = &mut self.entries[ply];
        let (o0, o1) = if pair == 0 {
            (0usize, 3 * MAX_H1_LEGACY)
        } else {
            (MAX_H1_LEGACY, 2 * MAX_H1_LEGACY)
        };

        for i in 0..h1 {
            e.v[o0 + i] = net.b1.0[i];
            e.v[o1 + i] = net.b1.0[h1 + i];
        }

        let w1 = &net.w1.0;
        for color in 0..2usize {
            let mut bb = b.colors[color];
            while bb != 0 {
                let sq = pop_lsb(&mut bb);
                let pc = b.mailbox[sq] as usize;
                let (fw, fb) = feature_pair(net, b, color, pc, sq);
                let (i0, i1) = if pair == 0 { (fw, inp + fb) } else { (fb, inp + fw) };
                add_row_i16(&mut e.v[o0..o0 + h1], &w1[i0 * h1..i0 * h1 + h1]);
                add_row_i16(&mut e.v[o1..o1 + h1], &w1[i1 * h1..i1 * h1 + h1]);
            }
        }
        e.computed_pair[pair] = true;
    }

    #[inline(always)]
    pub fn ensure_pair(&mut self, ply: usize, b: &Board, pair: usize) {
        if unsafe { self.entries.get_unchecked(ply).computed_pair[pair] } {
            return;
        }
        let net = unsafe { &*NET.get() };
        let mut p = ply;
        while p > 0 && !unsafe { self.entries.get_unchecked(p).computed_pair[pair] } {
            if net.half_k && unsafe { self.entries.get_unchecked(p).delta.king_moved } != 0 {
                self.refresh_pair(ply, b, pair);
                return;
            }
            p -= 1;
        }
        if !unsafe { self.entries.get_unchecked(p).computed_pair[pair] } {
            self.refresh_pair(ply, b, pair);
            return;
        }

        let h1 = net.h1;
        let inp = net.input;
        let w1 = &net.w1.0;
        let (o0, o1) = if pair == 0 {
            (0usize, 3 * MAX_H1_LEGACY)
        } else {
            (MAX_H1_LEGACY, 2 * MAX_H1_LEGACY)
        };

        while p < ply {
            let next_p = p + 1;
            let d = unsafe { self.entries.get_unchecked(next_p).delta };
            let (left, right) = self.entries.split_at_mut(next_p);
            let src = &left[p].v;
            let dst = &mut right[0].v;

            if d.rem_len == 0 && d.add_len == 0 {
                dst[o0..o0 + h1].copy_from_slice(&src[o0..o0 + h1]);
                dst[o1..o1 + h1].copy_from_slice(&src[o1..o1 + h1]);
            } else if d.rem_len == 1 && d.add_len == 1 {
                let (rc, rp, rs) = d.rem[0];
                let (ac, ap, asq) = d.add[0];
                let (rfw, rfb) = feature_pair(net, b, rc as usize, rp as usize, rs as usize);
                let (afw, afb) = feature_pair(net, b, ac as usize, ap as usize, asq as usize);
                let (r0, r1, a0, a1) = if pair == 0 {
                    (rfw, inp + rfb, afw, inp + afb)
                } else {
                    (rfb, inp + rfw, afb, inp + afw)
                };
                sub_add_i16(&src[o0..o0 + h1], &w1[r0 * h1..r0 * h1 + h1], &w1[a0 * h1..a0 * h1 + h1], &mut dst[o0..o0 + h1]);
                sub_add_i16(&src[o1..o1 + h1], &w1[r1 * h1..r1 * h1 + h1], &w1[a1 * h1..a1 * h1 + h1], &mut dst[o1..o1 + h1]);
            } else if d.rem_len == 2 && d.add_len == 1 {
                let (r0c, r0p, r0s) = d.rem[0];
                let (r1c, r1p, r1s) = d.rem[1];
                let (ac, ap, asq) = d.add[0];
                let (r0fw, r0fb) = feature_pair(net, b, r0c as usize, r0p as usize, r0s as usize);
                let (r1fw, r1fb) = feature_pair(net, b, r1c as usize, r1p as usize, r1s as usize);
                let (afw, afb) = feature_pair(net, b, ac as usize, ap as usize, asq as usize);
                let (ra0, rb0, a0, ra1, rb1, a1) = if pair == 0 {
                    (r0fw, r1fw, afw, inp + r0fb, inp + r1fb, inp + afb)
                } else {
                    (r0fb, r1fb, afb, inp + r0fw, inp + r1fw, inp + afw)
                };
                sub_sub_add_i16(
                    &src[o0..o0 + h1],
                    &w1[ra0 * h1..ra0 * h1 + h1],
                    &w1[rb0 * h1..rb0 * h1 + h1],
                    &w1[a0 * h1..a0 * h1 + h1],
                    &mut dst[o0..o0 + h1],
                );
                sub_sub_add_i16(
                    &src[o1..o1 + h1],
                    &w1[ra1 * h1..ra1 * h1 + h1],
                    &w1[rb1 * h1..rb1 * h1 + h1],
                    &w1[a1 * h1..a1 * h1 + h1],
                    &mut dst[o1..o1 + h1],
                );
            } else {
                dst[o0..o0 + h1].copy_from_slice(&src[o0..o0 + h1]);
                dst[o1..o1 + h1].copy_from_slice(&src[o1..o1 + h1]);
                for k in 0..(d.rem_len as usize) {
                    let (c, pc, sq) = d.rem[k];
                    let (fw, fb) = feature_pair(net, b, c as usize, pc as usize, sq as usize);
                    let (i0, i1) = if pair == 0 { (fw, inp + fb) } else { (fb, inp + fw) };
                    sub_row_i16(&mut dst[o0..o0 + h1], &w1[i0 * h1..i0 * h1 + h1]);
                    sub_row_i16(&mut dst[o1..o1 + h1], &w1[i1 * h1..i1 * h1 + h1]);
                }
                for k in 0..(d.add_len as usize) {
                    let (c, pc, sq) = d.add[k];
                    let (fw, fb) = feature_pair(net, b, c as usize, pc as usize, sq as usize);
                    let (i0, i1) = if pair == 0 { (fw, inp + fb) } else { (fb, inp + fw) };
                    add_row_i16(&mut dst[o0..o0 + h1], &w1[i0 * h1..i0 * h1 + h1]);
                    add_row_i16(&mut dst[o1..o1 + h1], &w1[i1 * h1..i1 * h1 + h1]);
                }
            }
            right[0].computed_pair[pair] = true;
            p = next_p;
        }
    }

    #[inline(always)]
    pub fn eval_stm(&mut self, ply: usize, b: &Board) -> i32 {
        let net = unsafe { &*NET.get() };
        if net.is_v4 {
            self.ensure_v4_both(ply, b);
            let e = unsafe { self.entries.get_unchecked(ply) };
            let h1 = net.h1;
            let (us, them, pq_us, pq_them) = if b.stm as usize == WHITE {
                (&e.v[0..h1], &e.v[h1..2 * h1], &e.psqt[0], &e.psqt[1])
            } else {
                (&e.v[h1..2 * h1], &e.v[0..h1], &e.psqt[1], &e.psqt[0])
            };
            let pcs = b.occ().count_ones() as usize;
            let bucket = (pcs.saturating_sub(2) / 4).min(net.h2 - 1);
            if net.is_v6 {
                return eval_v6_bucket(net, us, them, pq_us, pq_them, bucket);
            }
            if net.is_v5 {
                return eval_v5_eval_only(net, us, them, pq_us, pq_them, bucket);
            }
            return eval_v4_bucket(net, us, them, bucket);
        }
        let pair = b.stm as usize;
        self.ensure_pair(ply, b, pair);
        let e = unsafe { self.entries.get_unchecked(ply) };
        let h1 = net.h1;
        let (v0, v1) = if pair == 0 {
            (&e.v[0..h1], &e.v[3 * MAX_H1_LEGACY..3 * MAX_H1_LEGACY + h1])
        } else {
            (
                &e.v[MAX_H1_LEGACY..MAX_H1_LEGACY + h1],
                &e.v[2 * MAX_H1_LEGACY..2 * MAX_H1_LEGACY + h1],
            )
        };
        eval_l23_nnz(net, v0, v1)
    }

    #[inline(always)]
    pub fn eval_stm_with_vol(&mut self, ply: usize, b: &Board) -> (i32, i32) {
        let net = unsafe { &*NET.get() };
        if net.is_v4 {
            self.ensure_v4_both(ply, b);
            let e = unsafe { self.entries.get_unchecked(ply) };
            let h1 = net.h1;
            let (us, them, pq_us, pq_them) = if b.stm as usize == WHITE {
                (&e.v[0..h1], &e.v[h1..2 * h1], &e.psqt[0], &e.psqt[1])
            } else {
                (&e.v[h1..2 * h1], &e.v[0..h1], &e.psqt[1], &e.psqt[0])
            };
            let pcs = b.occ().count_ones() as usize;
            let bucket = (pcs.saturating_sub(2) / 4).min(net.h2 - 1);
            if net.is_v6 {
                return (eval_v6_bucket(net, us, them, pq_us, pq_them, bucket), -1);
            }
            if net.is_v5 {
                return eval_v5_bucket(net, us, them, pq_us, pq_them, bucket);
            }
            return (eval_v4_bucket(net, us, them, bucket), -1);
        }

        let pair = b.stm as usize;
        self.ensure_pair(ply, b, pair);
        let e = unsafe { self.entries.get_unchecked(ply) };
        let h1 = net.h1;
        let (v0, v1) = if pair == 0 {
            (&e.v[0..h1], &e.v[3 * MAX_H1_LEGACY..3 * MAX_H1_LEGACY + h1])
        } else {
            (
                &e.v[MAX_H1_LEGACY..MAX_H1_LEGACY + h1],
                &e.v[2 * MAX_H1_LEGACY..2 * MAX_H1_LEGACY + h1],
            )
        };
        (eval_l23_nnz(net, v0, v1), -1)
    }
}

pub fn eval_nnue_white_pov(b: &Board) -> i32 {
    eval_nnue_white_pov_with_vol(b).0
}

pub fn eval_nnue_white_pov_with_vol(b: &Board) -> (i32, i32) {
    if !nnue_loaded() {
        return (0, -1);
    }
    let net = unsafe { &*NET.get() };
    let (cp_stm, vol_cp) = if net.is_v4 {
        let mut us = [0i16; MAX_H1_V4];
        let mut them = [0i16; MAX_H1_V4];
        let mut pq_us = [0i32; MAX_BUCKETS];
        let mut pq_them = [0i32; MAX_BUCKETS];
        let h1 = net.h1;
        us[..h1].copy_from_slice(&net.b1.0[..h1]);
        them[..h1].copy_from_slice(&net.b1.0[..h1]);
        for color in 0..2usize {
            let mut bb = b.colors[color];
            while bb != 0 {
                let sq = pop_lsb(&mut bb);
                let pc = b.mailbox[sq] as usize;
                let fu = feat_for_persp(net, b, color, pc, sq, b.stm as usize == WHITE);
                let ft = feat_for_persp(net, b, color, pc, sq, b.stm as usize != WHITE);
                add_row_i16(&mut us[..h1], &net.w1.0[fu * h1..fu * h1 + h1]);
                add_row_i16(&mut them[..h1], &net.w1.0[ft * h1..ft * h1 + h1]);
                if net.has_psqt {
                    add_psqt_row(&mut pq_us, &net.psqt.0, fu, net.h2);
                    add_psqt_row(&mut pq_them, &net.psqt.0, ft, net.h2);
                }
            }
        }
        let bucket = (b.occ().count_ones() as usize).saturating_sub(2).checked_div(4).unwrap_or(0).min(net.h2 - 1);
        if net.is_v6 {
            (eval_v6_bucket(net, &us[..h1], &them[..h1], &pq_us, &pq_them, bucket), -1)
        } else
        if net.is_v5 {
            eval_v5_bucket(net, &us[..h1], &them[..h1], &pq_us, &pq_them, bucket)
        } else {
            (eval_v4_bucket(net, &us[..h1], &them[..h1], bucket), -1)
        }
    } else {
        let mut v0 = [0i16; MAX_H1_LEGACY];
        let mut v1 = [0i16; MAX_H1_LEGACY];
        let h1 = net.h1;
        let pair = b.stm as usize;
        v0[..h1].copy_from_slice(&net.b1.0[..h1]);
        v1[..h1].copy_from_slice(&net.b1.0[h1..2 * h1]);
        for color in 0..2usize {
            let mut bb = b.colors[color];
            while bb != 0 {
                let sq = pop_lsb(&mut bb);
                let pc = b.mailbox[sq] as usize;
                let (fw, fb) = feature_pair(net, b, color, pc, sq);
                let (i0, i1) = if pair == 0 { (fw, net.input + fb) } else { (fb, net.input + fw) };
                add_row_i16(&mut v0[..h1], &net.w1.0[i0 * h1..i0 * h1 + h1]);
                add_row_i16(&mut v1[..h1], &net.w1.0[i1 * h1..i1 * h1 + h1]);
            }
        }
        (eval_l23_nnz(net, &v0[..h1], &v1[..h1]), -1)
    };
    let cp_white = if b.stm as usize == WHITE { cp_stm } else { -cp_stm };
    (cp_white, vol_cp)
}

// ---------------------------------------------------------------------------
// Phase 3 C0NNUE04 Exact SIMD SCReLU Dot Product (WASM SIMD128 + AVX2 + Scalar)
// ---------------------------------------------------------------------------

#[inline(always)]
fn dot_screlu_v4(acc: &[i16], w: &[i16], qa: i32) -> i64 {
    let n = acc.len();

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::*;
        let zero = i16x8_splat(0);
        let qav = i16x8_splat(qa as i16);
        let mut s0 = i32x4_splat(0);
        let mut s1 = i32x4_splat(0);
        let mut s2 = i32x4_splat(0);
        let mut s3 = i32x4_splat(0);
        let ap = acc.as_ptr();
        let wp = w.as_ptr();
        let mut i = 0usize;
        while i + 32 <= n {
            let a0 = v128_load(ap.add(i) as *const v128);
            let c0 = i16x8_min(i16x8_max(a0, zero), qav);
            let w0 = v128_load(wp.add(i) as *const v128);
            s0 = i32x4_add(s0, i32x4_dot_i16x8(i16x8_mul(c0, w0), c0));

            let a1 = v128_load(ap.add(i + 8) as *const v128);
            let c1 = i16x8_min(i16x8_max(a1, zero), qav);
            let w1 = v128_load(wp.add(i + 8) as *const v128);
            s1 = i32x4_add(s1, i32x4_dot_i16x8(i16x8_mul(c1, w1), c1));

            let a2 = v128_load(ap.add(i + 16) as *const v128);
            let c2 = i16x8_min(i16x8_max(a2, zero), qav);
            let w2 = v128_load(wp.add(i + 16) as *const v128);
            s2 = i32x4_add(s2, i32x4_dot_i16x8(i16x8_mul(c2, w2), c2));

            let a3 = v128_load(ap.add(i + 24) as *const v128);
            let c3 = i16x8_min(i16x8_max(a3, zero), qav);
            let w3 = v128_load(wp.add(i + 24) as *const v128);
            s3 = i32x4_add(s3, i32x4_dot_i16x8(i16x8_mul(c3, w3), c3));
            i += 32;
        }
        while i + 16 <= n {
            let a0 = v128_load(ap.add(i) as *const v128);
            let c0 = i16x8_min(i16x8_max(a0, zero), qav);
            let w0 = v128_load(wp.add(i) as *const v128);
            s0 = i32x4_add(s0, i32x4_dot_i16x8(i16x8_mul(c0, w0), c0));

            let a1 = v128_load(ap.add(i + 8) as *const v128);
            let c1 = i16x8_min(i16x8_max(a1, zero), qav);
            let w1 = v128_load(wp.add(i + 8) as *const v128);
            s1 = i32x4_add(s1, i32x4_dot_i16x8(i16x8_mul(c1, w1), c1));
            i += 16;
        }
        let s = i32x4_add(i32x4_add(s0, s1), i32x4_add(s2, s3));
        return (i32x4_extract_lane::<0>(s) as i64)
            + (i32x4_extract_lane::<1>(s) as i64)
            + (i32x4_extract_lane::<2>(s) as i64)
            + (i32x4_extract_lane::<3>(s) as i64);
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw"))]
    unsafe {
        use core::arch::x86_64::*;
        use core::ptr::read_unaligned;
        let zero = _mm512_setzero_si512();
        let qav = _mm512_set1_epi16(qa as i16);
        let mut s0 = _mm512_setzero_si512();
        let mut s1 = _mm512_setzero_si512();
        let mut s2 = _mm512_setzero_si512();
        let mut s3 = _mm512_setzero_si512();
        let ap = acc.as_ptr();
        let wp = w.as_ptr();
        let mut i = 0usize;
        while i + 128 <= n {
            let a0 = read_unaligned(ap.add(i) as *const __m512i);
            let c0 = _mm512_min_epi16(_mm512_max_epi16(a0, zero), qav);
            let w0 = read_unaligned(wp.add(i) as *const __m512i);
            s0 = _mm512_add_epi32(s0, _mm512_madd_epi16(_mm512_mullo_epi16(c0, w0), c0));

            let a1 = read_unaligned(ap.add(i + 32) as *const __m512i);
            let c1 = _mm512_min_epi16(_mm512_max_epi16(a1, zero), qav);
            let w1 = read_unaligned(wp.add(i + 32) as *const __m512i);
            s1 = _mm512_add_epi32(s1, _mm512_madd_epi16(_mm512_mullo_epi16(c1, w1), c1));

            let a2 = read_unaligned(ap.add(i + 64) as *const __m512i);
            let c2 = _mm512_min_epi16(_mm512_max_epi16(a2, zero), qav);
            let w2 = read_unaligned(wp.add(i + 64) as *const __m512i);
            s2 = _mm512_add_epi32(s2, _mm512_madd_epi16(_mm512_mullo_epi16(c2, w2), c2));

            let a3 = read_unaligned(ap.add(i + 96) as *const __m512i);
            let c3 = _mm512_min_epi16(_mm512_max_epi16(a3, zero), qav);
            let w3 = read_unaligned(wp.add(i + 96) as *const __m512i);
            s3 = _mm512_add_epi32(s3, _mm512_madd_epi16(_mm512_mullo_epi16(c3, w3), c3));
            i += 128;
        }
        while i + 32 <= n {
            let a0 = read_unaligned(ap.add(i) as *const __m512i);
            let c0 = _mm512_min_epi16(_mm512_max_epi16(a0, zero), qav);
            let w0 = read_unaligned(wp.add(i) as *const __m512i);
            s0 = _mm512_add_epi32(s0, _mm512_madd_epi16(_mm512_mullo_epi16(c0, w0), c0));
            i += 32;
        }
        let s = _mm512_add_epi32(_mm512_add_epi32(s0, s1), _mm512_add_epi32(s2, s3));
        let lanes: [i32; 16] = core::mem::transmute(s);
        let mut total = 0i64;
        for j in 0..16 {
            total += lanes[j] as i64;
        }
        while i < n {
            let raw = *ap.add(i) as i32;
            let c = raw.clamp(0, qa);
            let wv = *wp.add(i) as i32;
            total += ((c * wv) * c) as i64;
            i += 1;
        }
        return total;
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", not(all(target_feature = "avx512f", target_feature = "avx512bw"))))]
    unsafe {
        use core::arch::x86_64::*;
        let zero = _mm256_setzero_si256();
        let qav = _mm256_set1_epi16(qa as i16);
        let mut s0 = _mm256_setzero_si256();
        let mut s1 = _mm256_setzero_si256();
        let mut s2 = _mm256_setzero_si256();
        let mut s3 = _mm256_setzero_si256();
        let ap = acc.as_ptr();
        let wp = w.as_ptr();
        let mut i = 0usize;
        while i + 64 <= n {
            let a0 = _mm256_loadu_si256(ap.add(i) as *const __m256i);
            let c0 = _mm256_min_epi16(_mm256_max_epi16(a0, zero), qav);
            let w0 = _mm256_loadu_si256(wp.add(i) as *const __m256i);
            s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(_mm256_mullo_epi16(c0, w0), c0));

            let a1 = _mm256_loadu_si256(ap.add(i + 16) as *const __m256i);
            let c1 = _mm256_min_epi16(_mm256_max_epi16(a1, zero), qav);
            let w1 = _mm256_loadu_si256(wp.add(i + 16) as *const __m256i);
            s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(_mm256_mullo_epi16(c1, w1), c1));

            let a2 = _mm256_loadu_si256(ap.add(i + 32) as *const __m256i);
            let c2 = _mm256_min_epi16(_mm256_max_epi16(a2, zero), qav);
            let w2 = _mm256_loadu_si256(wp.add(i + 32) as *const __m256i);
            s2 = _mm256_add_epi32(s2, _mm256_madd_epi16(_mm256_mullo_epi16(c2, w2), c2));

            let a3 = _mm256_loadu_si256(ap.add(i + 48) as *const __m256i);
            let c3 = _mm256_min_epi16(_mm256_max_epi16(a3, zero), qav);
            let w3 = _mm256_loadu_si256(wp.add(i + 48) as *const __m256i);
            s3 = _mm256_add_epi32(s3, _mm256_madd_epi16(_mm256_mullo_epi16(c3, w3), c3));
            i += 64;
        }
        while i + 16 <= n {
            let a0 = _mm256_loadu_si256(ap.add(i) as *const __m256i);
            let c0 = _mm256_min_epi16(_mm256_max_epi16(a0, zero), qav);
            let w0 = _mm256_loadu_si256(wp.add(i) as *const __m256i);
            s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(_mm256_mullo_epi16(c0, w0), c0));
            i += 16;
        }
        let s = _mm256_add_epi32(_mm256_add_epi32(s0, s1), _mm256_add_epi32(s2, s3));
        let mut lanes = [0i32; 8];
        _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, s);
        let mut total = 0i64;
        for j in 0..8 {
            total += lanes[j] as i64;
        }
        return total;
    }

    #[cfg(not(any(
        all(target_arch = "wasm32", target_feature = "simd128"),
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw")
    )))]
    {
        let mut total = 0i64;
        for i in 0..n {
            let raw = unsafe { *acc.get_unchecked(i) } as i32;
            let c = if raw <= 0 {
                0
            } else if raw > qa {
                qa
            } else {
                raw
            };
            let wv = unsafe { *w.get_unchecked(i) } as i32;
            total += ((c * wv) * c) as i64;
        }
        total
    }
}

#[inline(always)]
fn div_round_const_v4(total: i64) -> i32 {
    // Bit-exact specialization for qa=255, qb=64, scale=400 (den = 4_161_600, two_den = 8_323_200).
    // Compile-time constant divisor allows LLVM to lower i64 division to magic multiply-shift.
    const DEN: i64 = 255 * 255 * 64;
    const TWO_DEN: i64 = DEN << 1;
    let adj = ((total * 400) << 1) + DEN;
    if adj >= 0 {
        (adj / TWO_DEN) as i32
    } else {
        ((adj - TWO_DEN + 1) / TWO_DEN) as i32
    }
}

#[inline(always)]
fn div_round_psqt(pq_diff: i64) -> i32 {
    // Bit-exact identity for 2 * PSQT_Q == 32: div_round_i64(x, 32) == (x + 16) >> 5 for all i64.
    ((pq_diff + PSQT_Q) >> 5) as i32
}

#[inline(always)]
fn eval_v4_bucket(net: &NnueNet, us: &[i16], them: &[i16], bucket: usize) -> i32 {
    let h1 = net.h1;
    let qa = net.qa;
    let w_base = bucket * 2 * h1;
    let w_us = &net.w2_v4.0[w_base..w_base + h1];
    let w_them = &net.w2_v4.0[w_base + h1..w_base + 2 * h1];

    let sum_us = dot_screlu_v4(us, w_us, qa);
    let sum_them = dot_screlu_v4(them, w_them, qa);

    let total = sum_us + sum_them + (net.b2_v4[bucket] as i64) * (qa as i64);
    if qa == 255 && net.qb == 64 && net.scale == 400 {
        return div_round_const_v4(total);
    }
    let den = (qa as i64) * (qa as i64) * (net.qb as i64);
    div_round_i64(total * (net.scale as i64), den)
}

#[inline(always)]
fn div_round_i64(num: i64, den: i64) -> i32 {
    let two_den = den << 1;
    let adj = (num << 1) + den;
    if adj >= 0 {
        (adj / two_den) as i32
    } else {
        ((adj - two_den + 1) / two_den) as i32
    }
}

#[inline(always)]
fn dot_screlu_v5_dual(acc: &[i16], w_ev: &[i16], w_vol: &[i16], qa: i32) -> (i64, i64) {
    let n = acc.len();

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::*;
        let zero = i16x8_splat(0);
        let qav = i16x8_splat(qa as i16);
        let mut e0 = i32x4_splat(0);
        let mut e1 = i32x4_splat(0);
        let mut v0 = i32x4_splat(0);
        let mut v1 = i32x4_splat(0);
        let ap = acc.as_ptr();
        let ep = w_ev.as_ptr();
        let vp = w_vol.as_ptr();
        let mut i = 0usize;
        while i + 16 <= n {
            let a0 = v128_load(ap.add(i) as *const v128);
            let c0 = i16x8_min(i16x8_max(a0, zero), qav);
            let we0 = v128_load(ep.add(i) as *const v128);
            let wv0 = v128_load(vp.add(i) as *const v128);
            e0 = i32x4_add(e0, i32x4_dot_i16x8(i16x8_mul(c0, we0), c0));
            v0 = i32x4_add(v0, i32x4_dot_i16x8(i16x8_mul(c0, wv0), c0));

            let a1 = v128_load(ap.add(i + 8) as *const v128);
            let c1 = i16x8_min(i16x8_max(a1, zero), qav);
            let we1 = v128_load(ep.add(i + 8) as *const v128);
            let wv1 = v128_load(vp.add(i + 8) as *const v128);
            e1 = i32x4_add(e1, i32x4_dot_i16x8(i16x8_mul(c1, we1), c1));
            v1 = i32x4_add(v1, i32x4_dot_i16x8(i16x8_mul(c1, wv1), c1));
            i += 16;
        }
        let es = i32x4_add(e0, e1);
        let vs = i32x4_add(v0, v1);
        let ev_tot = (i32x4_extract_lane::<0>(es) as i64)
            + (i32x4_extract_lane::<1>(es) as i64)
            + (i32x4_extract_lane::<2>(es) as i64)
            + (i32x4_extract_lane::<3>(es) as i64);
        let vol_tot = (i32x4_extract_lane::<0>(vs) as i64)
            + (i32x4_extract_lane::<1>(vs) as i64)
            + (i32x4_extract_lane::<2>(vs) as i64)
            + (i32x4_extract_lane::<3>(vs) as i64);
        return (ev_tot, vol_tot);
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw"))]
    unsafe {
        use core::arch::x86_64::*;
        use core::ptr::read_unaligned;
        let zero = _mm512_setzero_si512();
        let qav = _mm512_set1_epi16(qa as i16);
        let mut e0 = _mm512_setzero_si512();
        let mut e1 = _mm512_setzero_si512();
        let mut v0 = _mm512_setzero_si512();
        let mut v1 = _mm512_setzero_si512();
        let ap = acc.as_ptr();
        let ep = w_ev.as_ptr();
        let vp = w_vol.as_ptr();
        let mut i = 0usize;
        while i + 64 <= n {
            let a0 = read_unaligned(ap.add(i) as *const __m512i);
            let c0 = _mm512_min_epi16(_mm512_max_epi16(a0, zero), qav);
            let we0 = read_unaligned(ep.add(i) as *const __m512i);
            let wv0 = read_unaligned(vp.add(i) as *const __m512i);
            e0 = _mm512_add_epi32(e0, _mm512_madd_epi16(_mm512_mullo_epi16(c0, we0), c0));
            v0 = _mm512_add_epi32(v0, _mm512_madd_epi16(_mm512_mullo_epi16(c0, wv0), c0));

            let a1 = read_unaligned(ap.add(i + 32) as *const __m512i);
            let c1 = _mm512_min_epi16(_mm512_max_epi16(a1, zero), qav);
            let we1 = read_unaligned(ep.add(i + 32) as *const __m512i);
            let wv1 = read_unaligned(vp.add(i + 32) as *const __m512i);
            e1 = _mm512_add_epi32(e1, _mm512_madd_epi16(_mm512_mullo_epi16(c1, we1), c1));
            v1 = _mm512_add_epi32(v1, _mm512_madd_epi16(_mm512_mullo_epi16(c1, wv1), c1));
            i += 64;
        }
        while i + 32 <= n {
            let a0 = read_unaligned(ap.add(i) as *const __m512i);
            let c0 = _mm512_min_epi16(_mm512_max_epi16(a0, zero), qav);
            let we0 = read_unaligned(ep.add(i) as *const __m512i);
            let wv0 = read_unaligned(vp.add(i) as *const __m512i);
            e0 = _mm512_add_epi32(e0, _mm512_madd_epi16(_mm512_mullo_epi16(c0, we0), c0));
            v0 = _mm512_add_epi32(v0, _mm512_madd_epi16(_mm512_mullo_epi16(c0, wv0), c0));
            i += 32;
        }
        let el: [i32; 16] = core::mem::transmute(_mm512_add_epi32(e0, e1));
        let vl: [i32; 16] = core::mem::transmute(_mm512_add_epi32(v0, v1));
        let mut ev_tot = 0i64;
        let mut vol_tot = 0i64;
        for j in 0..16 {
            ev_tot += el[j] as i64;
            vol_tot += vl[j] as i64;
        }
        while i < n {
            let raw = *ap.add(i) as i32;
            let c = raw.clamp(0, qa);
            ev_tot += ((c * (*ep.add(i) as i32)) * c) as i64;
            vol_tot += ((c * (*vp.add(i) as i32)) * c) as i64;
            i += 1;
        }
        return (ev_tot, vol_tot);
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", not(all(target_feature = "avx512f", target_feature = "avx512bw"))))]
    unsafe {
        use core::arch::x86_64::*;
        let zero = _mm256_setzero_si256();
        let qav = _mm256_set1_epi16(qa as i16);
        let mut e0 = _mm256_setzero_si256();
        let mut e1 = _mm256_setzero_si256();
        let mut v0 = _mm256_setzero_si256();
        let mut v1 = _mm256_setzero_si256();
        let ap = acc.as_ptr();
        let ep = w_ev.as_ptr();
        let vp = w_vol.as_ptr();
        let mut i = 0usize;
        while i + 32 <= n {
            let a0 = _mm256_loadu_si256(ap.add(i) as *const __m256i);
            let c0 = _mm256_min_epi16(_mm256_max_epi16(a0, zero), qav);
            let we0 = _mm256_loadu_si256(ep.add(i) as *const __m256i);
            let wv0 = _mm256_loadu_si256(vp.add(i) as *const __m256i);
            e0 = _mm256_add_epi32(e0, _mm256_madd_epi16(_mm256_mullo_epi16(c0, we0), c0));
            v0 = _mm256_add_epi32(v0, _mm256_madd_epi16(_mm256_mullo_epi16(c0, wv0), c0));

            let a1 = _mm256_loadu_si256(ap.add(i + 16) as *const __m256i);
            let c1 = _mm256_min_epi16(_mm256_max_epi16(a1, zero), qav);
            let we1 = _mm256_loadu_si256(ep.add(i + 16) as *const __m256i);
            let wv1 = _mm256_loadu_si256(vp.add(i + 16) as *const __m256i);
            e1 = _mm256_add_epi32(e1, _mm256_madd_epi16(_mm256_mullo_epi16(c1, we1), c1));
            v1 = _mm256_add_epi32(v1, _mm256_madd_epi16(_mm256_mullo_epi16(c1, wv1), c1));
            i += 32;
        }
        while i + 16 <= n {
            let a0 = _mm256_loadu_si256(ap.add(i) as *const __m256i);
            let c0 = _mm256_min_epi16(_mm256_max_epi16(a0, zero), qav);
            let we0 = _mm256_loadu_si256(ep.add(i) as *const __m256i);
            let wv0 = _mm256_loadu_si256(vp.add(i) as *const __m256i);
            e0 = _mm256_add_epi32(e0, _mm256_madd_epi16(_mm256_mullo_epi16(c0, we0), c0));
            v0 = _mm256_add_epi32(v0, _mm256_madd_epi16(_mm256_mullo_epi16(c0, wv0), c0));
            i += 16;
        }
        let es = _mm256_add_epi32(e0, e1);
        let vs = _mm256_add_epi32(v0, v1);
        let mut el = [0i32; 8];
        let mut vl = [0i32; 8];
        _mm256_storeu_si256(el.as_mut_ptr() as *mut __m256i, es);
        _mm256_storeu_si256(vl.as_mut_ptr() as *mut __m256i, vs);
        let mut ev_tot = 0i64;
        let mut vol_tot = 0i64;
        for j in 0..8 {
            ev_tot += el[j] as i64;
            vol_tot += vl[j] as i64;
        }
        return (ev_tot, vol_tot);
    }

    #[cfg(not(any(
        all(target_arch = "wasm32", target_feature = "simd128"),
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw")
    )))]
    {
        let mut ev_tot = 0i64;
        let mut vol_tot = 0i64;
        for i in 0..n {
            let raw = unsafe { *acc.get_unchecked(i) } as i32;
            let c = if raw <= 0 {
                0
            } else if raw > qa {
                qa
            } else {
                raw
            };
            let we = unsafe { *w_ev.get_unchecked(i) } as i32;
            let wv = unsafe { *w_vol.get_unchecked(i) } as i32;
            ev_tot += ((c * we) * c) as i64;
            vol_tot += ((c * wv) * c) as i64;
        }
        (ev_tot, vol_tot)
    }
}

#[inline(always)]
fn eval_v5_eval_only(
    net: &NnueNet,
    us: &[i16],
    them: &[i16],
    pq_us: &[i32; MAX_BUCKETS],
    pq_them: &[i32; MAX_BUCKETS],
    bucket: usize,
) -> i32 {
    let h1 = net.h1;
    let qa = net.qa;
    let w_base = bucket * 2 * h1;
    let we_us = &net.w2_v4.0[w_base..w_base + h1];
    let we_th = &net.w2_v4.0[w_base + h1..w_base + 2 * h1];
    let den = (qa as i64) * (qa as i64) * (net.qb as i64);
    let sum_ev = dot_screlu_v4(us, we_us, qa) + dot_screlu_v4(them, we_th, qa);
    let ev_tot = sum_ev + (net.b2_v4[bucket] as i64) * (qa as i64);
    let mut ev_cp = if qa == 255 && net.qb == 64 && net.scale == 400 { div_round_const_v4(ev_tot) } else { div_round_i64(ev_tot * (net.scale as i64), den) };
    if net.has_psqt {
        let pq_diff = (pq_us[bucket] as i64) - (pq_them[bucket] as i64);
        ev_cp += div_round_psqt(pq_diff);
    }
    ev_cp
}

#[inline(always)]
fn eval_v5_bucket(
    net: &NnueNet,
    us: &[i16],
    them: &[i16],
    pq_us: &[i32; MAX_BUCKETS],
    pq_them: &[i32; MAX_BUCKETS],
    bucket: usize,
) -> (i32, i32) {
    let h1 = net.h1;
    let qa = net.qa;
    let w_base = bucket * 2 * h1;
    let we_us = &net.w2_v4.0[w_base..w_base + h1];
    let we_th = &net.w2_v4.0[w_base + h1..w_base + 2 * h1];
    let den = (qa as i64) * (qa as i64) * (net.qb as i64);

    let (sum_ev, vol_cp) = if net.has_vol {
        let wv_us = &net.w2_vol.0[w_base..w_base + h1];
        let wv_th = &net.w2_vol.0[w_base + h1..w_base + 2 * h1];
        let (eu, vu) = dot_screlu_v5_dual(us, we_us, wv_us, qa);
        let (et, vt) = dot_screlu_v5_dual(them, we_th, wv_th, qa);
        let v_tot = vu + vt + (net.b2_vol[bucket] as i64) * (qa as i64);
        let v_cp = div_round_i64(v_tot * (net.vol_scale as i64), den).clamp(0, 250);
        (eu + et, v_cp)
    } else {
        (dot_screlu_v4(us, we_us, qa) + dot_screlu_v4(them, we_th, qa), -1)
    };

    let ev_tot = sum_ev + (net.b2_v4[bucket] as i64) * (qa as i64);
    let mut ev_cp = if qa == 255 && net.qb == 64 && net.scale == 400 { div_round_const_v4(ev_tot) } else { div_round_i64(ev_tot * (net.scale as i64), den) };
    if net.has_psqt {
        let pq_diff = (pq_us[bucket] as i64) - (pq_them[bucket] as i64);
        ev_cp += div_round_psqt(pq_diff);
    }
    (ev_cp, vol_cp)
}

// ---------------------------------------------------------------------------
// Phase 6 C0NNUE06: Stockfish SFNNv9-Class Deep 3-Layer Stack
//   Pairwise CReLU FT -> Sparse NNZ-4 L1 (H1 -> 16 w/ skip) -> L2 (32 -> 32) -> L3 (32 -> 1) + PSQT
//   100% overflow-proof & bit-exact across AVX2, WASM SIMD128, Scalar, and Python!
// ---------------------------------------------------------------------------

#[inline(always)]
fn pairwise_crelu_u8(acc: &[i16], dst: &mut [u8], half: usize) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        use core::arch::x86_64::*;
        let zero = _mm256_setzero_si256();
        let qav = _mm256_set1_epi16(255);
        let ap = acc.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut i = 0usize;
        while i + 16 <= half {
            let a0 = _mm256_loadu_si256(ap.add(i) as *const __m256i);
            let a1 = _mm256_loadu_si256(ap.add(half + i) as *const __m256i);
            let c0 = _mm256_min_epi16(_mm256_max_epi16(a0, zero), qav);
            let c1 = _mm256_min_epi16(_mm256_max_epi16(a1, zero), qav);
            let prod = _mm256_srli_epi16(_mm256_mullo_epi16(c0, c1), 9);
            let packed = _mm256_packus_epi16(prod, zero);
            let ordered = _mm256_permute4x64_epi64::<0xD8>(packed);
            _mm_storeu_si128(dp.add(i) as *mut __m128i, _mm256_castsi256_si128(ordered));
            i += 16;
        }
        return;
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::*;
        let zero = i16x8_splat(0);
        let qav = i16x8_splat(255);
        let ap = acc.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut i = 0usize;
        while i + 16 <= half {
            let a0 = v128_load(ap.add(i) as *const v128);
            let b0 = v128_load(ap.add(half + i) as *const v128);
            let c0 = i16x8_min(i16x8_max(a0, zero), qav);
            let d0 = i16x8_min(i16x8_max(b0, zero), qav);
            let p0 = u16x8_shr(i16x8_mul(c0, d0), 9);

            let a1 = v128_load(ap.add(i + 8) as *const v128);
            let b1 = v128_load(ap.add(half + i + 8) as *const v128);
            let c1 = i16x8_min(i16x8_max(a1, zero), qav);
            let d1 = i16x8_min(i16x8_max(b1, zero), qav);
            let p1 = u16x8_shr(i16x8_mul(c1, d1), 9);

            v128_store(dp.add(i) as *mut v128, u8x16_narrow_i16x8(p0, p1));
            i += 16;
        }
        return;
    }

    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        for i in 0..half {
            let a0 = unsafe { *acc.get_unchecked(i) }.clamp(0, 255) as u32;
            let a1 = unsafe { *acc.get_unchecked(half + i) }.clamp(0, 255) as u32;
            unsafe {
                *dst.get_unchecked_mut(i) = ((a0 * a1) >> 9) as u8;
            }
        }
    }
}

#[inline(always)]
fn dot_u8_i8_32(x: &[u8; 32], w: &[i8]) -> i32 {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        use core::arch::x86_64::*;
        let xv = _mm256_loadu_si256(x.as_ptr() as *const __m256i);
        let wv = _mm256_loadu_si256(w.as_ptr() as *const __m256i);
        let ones = _mm256_set1_epi16(1);
        let p16 = _mm256_maddubs_epi16(xv, wv);
        let s32 = _mm256_madd_epi16(p16, ones);
        let hi = _mm256_extracti128_si256::<1>(s32);
        let lo = _mm256_castsi256_si128(s32);
        let sum4 = _mm_add_epi32(lo, hi);
        let sum2 = _mm_add_epi32(sum4, _mm_srli_si128::<8>(sum4));
        let sum1 = _mm_add_epi32(sum2, _mm_srli_si128::<4>(sum2));
        return _mm_cvtsi128_si32(sum1);
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::*;
        let x0 = v128_load(x.as_ptr() as *const v128);
        let x1 = v128_load(x.as_ptr().add(16) as *const v128);
        let w0 = v128_load(w.as_ptr() as *const v128);
        let w1 = v128_load(w.as_ptr().add(16) as *const v128);
        let d0 = i32x4_dot_i16x8(i16x8_extend_low_u8x16(x0), i16x8_extend_low_i8x16(w0));
        let d1 = i32x4_dot_i16x8(i16x8_extend_high_u8x16(x0), i16x8_extend_high_i8x16(w0));
        let d2 = i32x4_dot_i16x8(i16x8_extend_low_u8x16(x1), i16x8_extend_low_i8x16(w1));
        let d3 = i32x4_dot_i16x8(i16x8_extend_high_u8x16(x1), i16x8_extend_high_i8x16(w1));
        let s = i32x4_add(i32x4_add(d0, d1), i32x4_add(d2, d3));
        return i32x4_extract_lane::<0>(s)
            + i32x4_extract_lane::<1>(s)
            + i32x4_extract_lane::<2>(s)
            + i32x4_extract_lane::<3>(s);
    }

    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        let mut sum = 0i32;
        for i in 0..32 {
            sum += (unsafe { *x.get_unchecked(i) } as i32) * (unsafe { *w.get_unchecked(i) } as i32);
        }
        sum
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
const fn build_nnz8_offsets() -> [[u16; 8]; 256] {
    let mut lut = [[0u16; 8]; 256];
    let mut mask = 0usize;
    while mask < 256 {
        let mut cnt = 0usize;
        let mut bit = 0usize;
        while bit < 8 {
            if (mask & (1 << bit)) != 0 {
                lut[mask][cnt] = bit as u16;
                cnt += 1;
            }
            bit += 1;
        }
        mask += 1;
    }
    lut
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
static NNZ8_OFFSETS: [[u16; 8]; 256] = build_nnz8_offsets();

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
const fn build_nnz4_offsets() -> [[u16; 4]; 16] {
    let mut lut = [[0u16; 4]; 16];
    let mut mask = 0usize;
    while mask < 16 {
        let mut cnt = 0usize;
        let mut bit = 0usize;
        while bit < 4 {
            if (mask & (1 << bit)) != 0 {
                lut[mask][cnt] = bit as u16;
                cnt += 1;
            }
            bit += 1;
        }
        mask += 1;
    }
    lut
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
static NNZ4_OFFSETS: [[u16; 4]; 16] = build_nnz4_offsets();

#[inline(always)]
fn eval_v6_bucket(
    net: &NnueNet,
    us: &[i16],
    them: &[i16],
    pq_us: &[i32; MAX_BUCKETS],
    pq_them: &[i32; MAX_BUCKETS],
    bucket: usize,
) -> i32 {
    let h1 = net.h1;
    let half = h1 >> 1;
    let mut ft_out = Aligned([0u8; MAX_H1_V4]);
    pairwise_crelu_u8(us, &mut ft_out.0[..half], half);
    pairwise_crelu_u8(them, &mut ft_out.0[half..h1], half);

    let b1_base = bucket * V6_L1_OUT;
    let wl1_base = bucket * h1 * V6_L1_OUT;
    let mut l1_raw = [0i32; V6_L1_OUT];
    l1_raw.copy_from_slice(&net.b_l1_v6.0[b1_base..b1_base + V6_L1_OUT]);

    let chunks = h1 >> 2;
    let wp_l1 = unsafe { net.w_l1_v6.0.as_ptr().add(wl1_base) };
    let xp_u32 = ft_out.0.as_ptr() as *const u32;

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        use core::arch::x86_64::*;
        let zero = _mm256_setzero_si256();
        let mut nnz_buf = [0u16; (MAX_H1_V4 / 4) + 8];
        let mut nnz_len = 0usize;
        let mut base = 0usize;
        while base + 8 <= chunks {
            let v = _mm256_loadu_si256(xp_u32.add(base) as *const __m256i);
            let is_zero = _mm256_cmpeq_epi32(v, zero);
            let nz_mask = ((!_mm256_movemask_ps(_mm256_castsi256_ps(is_zero))) as usize) & 0xFF;
            let offs = _mm_loadu_si128(NNZ8_OFFSETS.get_unchecked(nz_mask).as_ptr() as *const __m128i);
            let idxs = _mm_add_epi16(offs, _mm_set1_epi16(base as i16));
            _mm_storeu_si128(nnz_buf.as_mut_ptr().add(nnz_len) as *mut __m128i, idxs);
            nnz_len += (nz_mask as u32).count_ones() as usize;
            base += 8;
        }
        while base < chunks {
            if core::ptr::read_unaligned(xp_u32.add(base)) != 0 {
                *nnz_buf.get_unchecked_mut(nnz_len) = base as u16;
                nnz_len += 1;
            }
            base += 1;
        }

        let ones = _mm256_set1_epi16(1);
        let mut acc0 = _mm256_loadu_si256(l1_raw.as_ptr() as *const __m256i);
        let mut acc1 = _mm256_loadu_si256(l1_raw.as_ptr().add(8) as *const __m256i);
        for k in 0..nnz_len {
            let c = *nnz_buf.get_unchecked(k) as usize;
            let x4 = core::ptr::read_unaligned(xp_u32.add(c));
            let xv = _mm256_set1_epi32(x4 as i32);
            let col = wp_l1.add(c * 64);
            let w0 = _mm256_loadu_si256(col as *const __m256i);
            let w1 = _mm256_loadu_si256(col.add(32) as *const __m256i);
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, w0), ones));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, w1), ones));
        }
        _mm256_storeu_si256(l1_raw.as_mut_ptr() as *mut __m256i, acc0);
        _mm256_storeu_si256(l1_raw.as_mut_ptr().add(8) as *mut __m256i, acc1);
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::*;
        let zero = i32x4_splat(0);
        let mut nnz_buf = [0u16; (MAX_H1_V4 / 4) + 8];
        let mut nnz_len = 0usize;
        let mut base = 0usize;
        while base + 4 <= chunks {
            let v = v128_load(xp_u32.add(base) as *const v128);
            let nz_mask = ((!i32x4_bitmask(i32x4_eq(v, zero))) as usize) & 0xF;
            let offs = NNZ4_OFFSETS.get_unchecked(nz_mask);
            let base16 = base as u16;
            *nnz_buf.get_unchecked_mut(nnz_len) = base16 + offs[0];
            *nnz_buf.get_unchecked_mut(nnz_len + 1) = base16 + offs[1];
            *nnz_buf.get_unchecked_mut(nnz_len + 2) = base16 + offs[2];
            *nnz_buf.get_unchecked_mut(nnz_len + 3) = base16 + offs[3];
            nnz_len += (nz_mask as u32).count_ones() as usize;
            base += 4;
        }
        while base < chunks {
            if core::ptr::read_unaligned(xp_u32.add(base)) != 0 {
                *nnz_buf.get_unchecked_mut(nnz_len) = base as u16;
                nnz_len += 1;
            }
            base += 1;
        }

        let mut s00 = i32x4_splat(0);
        let mut s01 = i32x4_splat(0);
        let mut s10 = i32x4_splat(0);
        let mut s11 = i32x4_splat(0);
        let mut s20 = i32x4_splat(0);
        let mut s21 = i32x4_splat(0);
        let mut s30 = i32x4_splat(0);
        let mut s31 = i32x4_splat(0);
        for k in 0..nnz_len {
            let c = *nnz_buf.get_unchecked(k) as usize;
            let x4 = core::ptr::read_unaligned(xp_u32.add(c));
            let xv8 = u32x4_splat(x4);
            let xv16 = i16x8_extend_low_u8x16(xv8);
            let col = wp_l1.add(c * 64);

            let w0 = v128_load(col as *const v128);
            s00 = i32x4_add(s00, i32x4_dot_i16x8(xv16, i16x8_extend_low_i8x16(w0)));
            s01 = i32x4_add(s01, i32x4_dot_i16x8(xv16, i16x8_extend_high_i8x16(w0)));

            let w1 = v128_load(col.add(16) as *const v128);
            s10 = i32x4_add(s10, i32x4_dot_i16x8(xv16, i16x8_extend_low_i8x16(w1)));
            s11 = i32x4_add(s11, i32x4_dot_i16x8(xv16, i16x8_extend_high_i8x16(w1)));

            let w2 = v128_load(col.add(32) as *const v128);
            s20 = i32x4_add(s20, i32x4_dot_i16x8(xv16, i16x8_extend_low_i8x16(w2)));
            s21 = i32x4_add(s21, i32x4_dot_i16x8(xv16, i16x8_extend_high_i8x16(w2)));

            let w3 = v128_load(col.add(48) as *const v128);
            s30 = i32x4_add(s30, i32x4_dot_i16x8(xv16, i16x8_extend_low_i8x16(w3)));
            s31 = i32x4_add(s31, i32x4_dot_i16x8(xv16, i16x8_extend_high_i8x16(w3)));
        }

        let a0 = i32x4_add(
            v128_load(l1_raw.as_ptr() as *const v128),
            i32x4_add(
                i32x4_shuffle::<0, 2, 4, 6>(s00, s01),
                i32x4_shuffle::<1, 3, 5, 7>(s00, s01),
            ),
        );
        let a1 = i32x4_add(
            v128_load(l1_raw.as_ptr().add(4) as *const v128),
            i32x4_add(
                i32x4_shuffle::<0, 2, 4, 6>(s10, s11),
                i32x4_shuffle::<1, 3, 5, 7>(s10, s11),
            ),
        );
        let a2 = i32x4_add(
            v128_load(l1_raw.as_ptr().add(8) as *const v128),
            i32x4_add(
                i32x4_shuffle::<0, 2, 4, 6>(s20, s21),
                i32x4_shuffle::<1, 3, 5, 7>(s20, s21),
            ),
        );
        let a3 = i32x4_add(
            v128_load(l1_raw.as_ptr().add(12) as *const v128),
            i32x4_add(
                i32x4_shuffle::<0, 2, 4, 6>(s30, s31),
                i32x4_shuffle::<1, 3, 5, 7>(s30, s31),
            ),
        );
        v128_store(l1_raw.as_mut_ptr() as *mut v128, a0);
        v128_store(l1_raw.as_mut_ptr().add(4) as *mut v128, a1);
        v128_store(l1_raw.as_mut_ptr().add(8) as *mut v128, a2);
        v128_store(l1_raw.as_mut_ptr().add(12) as *mut v128, a3);
    }

    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    unsafe {
        for c in 0..chunks {
            let x4 = core::ptr::read_unaligned(xp_u32.add(c));
            if x4 == 0 {
                continue;
            }
            let x0 = (x4 & 0xFF) as i32;
            let x1 = ((x4 >> 8) & 0xFF) as i32;
            let x2 = ((x4 >> 16) & 0xFF) as i32;
            let x3 = (x4 >> 24) as i32;
            let col = wp_l1.add(c * 64);
            for j in 0..V6_L1_OUT {
                let w = col.add(j * 4);
                l1_raw[j] += x0 * (*w as i32)
                    + x1 * (*w.add(1) as i32)
                    + x2 * (*w.add(2) as i32)
                    + x3 * (*w.add(3) as i32);
            }
        }
    }

    // Split L1 output: neuron 15 = linear skip; neurons 0..15 -> dual SCReLU + CReLU (32 u8s)
    let fwd_skip = l1_raw[15] as i64;
    let mut l1_act = [0u8; V6_L2_IN];
    for j in 0..15usize {
        let c = (l1_raw[j] >> 6).clamp(0, 127);
        l1_act[j] = ((c * c) >> 7) as u8;
        l1_act[16 + j] = c as u8;
    }

    // Layer 2: 32 -> 32 (SCReLU)
    let wl2_base = bucket * V6_L2_OUT * V6_L2_IN;
    let bl2_base = bucket * V6_L2_OUT;
    let mut l2_act = [0u8; V6_L2_OUT];
    for k in 0..V6_L2_OUT {
        let row = &net.w_l2_v6.0[wl2_base + k * V6_L2_IN..wl2_base + (k + 1) * V6_L2_IN];
        let sum = net.b_l2_v6.0[bl2_base + k] + dot_u8_i8_32(&l1_act, row);
        let c = (sum >> 6).clamp(0, 127);
        l2_act[k] = ((c * c) >> 7) as u8;
    }

    // Layer 3: 32 -> 1 + linear skip + PSQT bypass
    let wl3_base = bucket * V6_L2_OUT;
    let l3_sum = net.b_l3_v6[bucket]
        + dot_u8_i8_32(&l2_act, &net.w_l3_v6.0[wl3_base..wl3_base + V6_L2_OUT]);
    let pos_val = (l3_sum as i64) + fwd_skip;
    let mut cp = div_round_i64(pos_val * (net.scale as i64), 8192);
    if net.has_psqt {
        let pq_diff = (pq_us[bucket] as i64) - (pq_them[bucket] as i64);
        cp += div_round_i64(pq_diff, 2 * PSQT_Q);
    }
    cp
}

// ---------------------------------------------------------------------------
// SIMD Accumulator Kernels (WASM SIMD128 + Native AVX2 + Scalar Fallback)
// ---------------------------------------------------------------------------

#[inline(always)]
fn add_row_i16(acc: &mut [i16], w: &[i16]) {
    let n = acc.len();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::*;
        let ap = acc.as_mut_ptr();
        let wp = w.as_ptr();
        let mut i = 0;
        while i + 32 <= n {
            let a0 = v128_load(ap.add(i) as *const v128);
            let a1 = v128_load(ap.add(i + 8) as *const v128);
            let a2 = v128_load(ap.add(i + 16) as *const v128);
            let a3 = v128_load(ap.add(i + 24) as *const v128);
            v128_store(ap.add(i) as *mut v128, i16x8_add(a0, v128_load(wp.add(i) as *const v128)));
            v128_store(ap.add(i + 8) as *mut v128, i16x8_add(a1, v128_load(wp.add(i + 8) as *const v128)));
            v128_store(ap.add(i + 16) as *mut v128, i16x8_add(a2, v128_load(wp.add(i + 16) as *const v128)));
            v128_store(ap.add(i + 24) as *mut v128, i16x8_add(a3, v128_load(wp.add(i + 24) as *const v128)));
            i += 32;
        }
        while i + 8 <= n {
            let a = v128_load(ap.add(i) as *const v128);
            let b = v128_load(wp.add(i) as *const v128);
            v128_store(ap.add(i) as *mut v128, i16x8_add(a, b));
            i += 8;
        }
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw"))]
    unsafe {
        use core::arch::x86_64::*;
        use core::ptr::{read_unaligned, write_unaligned};
        let ap = acc.as_mut_ptr();
        let wp = w.as_ptr();
        let mut i = 0usize;
        while i + 128 <= n {
            for k in [0usize, 32, 64, 96] {
                let a = read_unaligned(ap.add(i + k) as *const __m512i);
                let b = read_unaligned(wp.add(i + k) as *const __m512i);
                write_unaligned(ap.add(i + k) as *mut __m512i, _mm512_add_epi16(a, b));
            }
            i += 128;
        }
        while i + 32 <= n {
            let a = read_unaligned(ap.add(i) as *const __m512i);
            let b = read_unaligned(wp.add(i) as *const __m512i);
            write_unaligned(ap.add(i) as *mut __m512i, _mm512_add_epi16(a, b));
            i += 32;
        }
        while i < n {
            *ap.add(i) = (*ap.add(i)).wrapping_add(*wp.add(i));
            i += 1;
        }
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", not(all(target_feature = "avx512f", target_feature = "avx512bw"))))]
    unsafe {
        use core::arch::x86_64::*;
        let ap = acc.as_mut_ptr();
        let wp = w.as_ptr();
        let mut i = 0;
        while i + 64 <= n {
            let a0 = _mm256_loadu_si256(ap.add(i) as *const __m256i);
            let a1 = _mm256_loadu_si256(ap.add(i + 16) as *const __m256i);
            let a2 = _mm256_loadu_si256(ap.add(i + 32) as *const __m256i);
            let a3 = _mm256_loadu_si256(ap.add(i + 48) as *const __m256i);
            _mm256_storeu_si256(ap.add(i) as *mut __m256i, _mm256_add_epi16(a0, _mm256_loadu_si256(wp.add(i) as *const __m256i)));
            _mm256_storeu_si256(ap.add(i + 16) as *mut __m256i, _mm256_add_epi16(a1, _mm256_loadu_si256(wp.add(i + 16) as *const __m256i)));
            _mm256_storeu_si256(ap.add(i + 32) as *mut __m256i, _mm256_add_epi16(a2, _mm256_loadu_si256(wp.add(i + 32) as *const __m256i)));
            _mm256_storeu_si256(ap.add(i + 48) as *mut __m256i, _mm256_add_epi16(a3, _mm256_loadu_si256(wp.add(i + 48) as *const __m256i)));
            i += 64;
        }
        while i + 16 <= n {
            let a = _mm256_loadu_si256(ap.add(i) as *const __m256i);
            let b = _mm256_loadu_si256(wp.add(i) as *const __m256i);
            _mm256_storeu_si256(ap.add(i) as *mut __m256i, _mm256_add_epi16(a, b));
            i += 16;
        }
        while i < n {
            *ap.add(i) = (*ap.add(i)).wrapping_add(*wp.add(i));
            i += 1;
        }
        return;
    }
    #[cfg(not(any(
        all(target_arch = "wasm32", target_feature = "simd128"),
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw")
    )))]
    {
        for i in 0..n {
            unsafe {
                *acc.get_unchecked_mut(i) =
                    acc.get_unchecked(i).wrapping_add(*w.get_unchecked(i));
            }
        }
    }
}

#[inline(always)]
fn sub_row_i16(acc: &mut [i16], w: &[i16]) {
    let n = acc.len();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::*;
        let ap = acc.as_mut_ptr();
        let wp = w.as_ptr();
        let mut i = 0;
        while i + 32 <= n {
            let a0 = v128_load(ap.add(i) as *const v128);
            let a1 = v128_load(ap.add(i + 8) as *const v128);
            let a2 = v128_load(ap.add(i + 16) as *const v128);
            let a3 = v128_load(ap.add(i + 24) as *const v128);
            v128_store(ap.add(i) as *mut v128, i16x8_sub(a0, v128_load(wp.add(i) as *const v128)));
            v128_store(ap.add(i + 8) as *mut v128, i16x8_sub(a1, v128_load(wp.add(i + 8) as *const v128)));
            v128_store(ap.add(i + 16) as *mut v128, i16x8_sub(a2, v128_load(wp.add(i + 16) as *const v128)));
            v128_store(ap.add(i + 24) as *mut v128, i16x8_sub(a3, v128_load(wp.add(i + 24) as *const v128)));
            i += 32;
        }
        while i + 8 <= n {
            let a = v128_load(ap.add(i) as *const v128);
            let b = v128_load(wp.add(i) as *const v128);
            v128_store(ap.add(i) as *mut v128, i16x8_sub(a, b));
            i += 8;
        }
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw"))]
    unsafe {
        use core::arch::x86_64::*;
        use core::ptr::{read_unaligned, write_unaligned};
        let ap = acc.as_mut_ptr();
        let wp = w.as_ptr();
        let mut i = 0usize;
        while i + 128 <= n {
            for k in [0usize, 32, 64, 96] {
                let a = read_unaligned(ap.add(i + k) as *const __m512i);
                let b = read_unaligned(wp.add(i + k) as *const __m512i);
                write_unaligned(ap.add(i + k) as *mut __m512i, _mm512_sub_epi16(a, b));
            }
            i += 128;
        }
        while i + 32 <= n {
            let a = read_unaligned(ap.add(i) as *const __m512i);
            let b = read_unaligned(wp.add(i) as *const __m512i);
            write_unaligned(ap.add(i) as *mut __m512i, _mm512_sub_epi16(a, b));
            i += 32;
        }
        while i < n {
            *ap.add(i) = (*ap.add(i)).wrapping_sub(*wp.add(i));
            i += 1;
        }
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", not(all(target_feature = "avx512f", target_feature = "avx512bw"))))]
    unsafe {
        use core::arch::x86_64::*;
        let ap = acc.as_mut_ptr();
        let wp = w.as_ptr();
        let mut i = 0;
        while i + 64 <= n {
            let a0 = _mm256_loadu_si256(ap.add(i) as *const __m256i);
            let a1 = _mm256_loadu_si256(ap.add(i + 16) as *const __m256i);
            let a2 = _mm256_loadu_si256(ap.add(i + 32) as *const __m256i);
            let a3 = _mm256_loadu_si256(ap.add(i + 48) as *const __m256i);
            _mm256_storeu_si256(ap.add(i) as *mut __m256i, _mm256_sub_epi16(a0, _mm256_loadu_si256(wp.add(i) as *const __m256i)));
            _mm256_storeu_si256(ap.add(i + 16) as *mut __m256i, _mm256_sub_epi16(a1, _mm256_loadu_si256(wp.add(i + 16) as *const __m256i)));
            _mm256_storeu_si256(ap.add(i + 32) as *mut __m256i, _mm256_sub_epi16(a2, _mm256_loadu_si256(wp.add(i + 32) as *const __m256i)));
            _mm256_storeu_si256(ap.add(i + 48) as *mut __m256i, _mm256_sub_epi16(a3, _mm256_loadu_si256(wp.add(i + 48) as *const __m256i)));
            i += 64;
        }
        while i + 16 <= n {
            let a = _mm256_loadu_si256(ap.add(i) as *const __m256i);
            let b = _mm256_loadu_si256(wp.add(i) as *const __m256i);
            _mm256_storeu_si256(ap.add(i) as *mut __m256i, _mm256_sub_epi16(a, b));
            i += 16;
        }
        while i < n {
            *ap.add(i) = (*ap.add(i)).wrapping_sub(*wp.add(i));
            i += 1;
        }
        return;
    }
    #[cfg(not(any(
        all(target_arch = "wasm32", target_feature = "simd128"),
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw")
    )))]
    {
        for i in 0..n {
            unsafe {
                *acc.get_unchecked_mut(i) =
                    acc.get_unchecked(i).wrapping_sub(*w.get_unchecked(i));
            }
        }
    }
}

#[inline(always)]
fn sub_add_i16(src: &[i16], w_rem: &[i16], w_add: &[i16], dst: &mut [i16]) {
    let n = dst.len();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::*;
        let sp = src.as_ptr();
        let rp = w_rem.as_ptr();
        let ap = w_add.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut i = 0;
        while i + 32 <= n {
            let s0 = v128_load(sp.add(i) as *const v128);
            let r0 = v128_load(rp.add(i) as *const v128);
            let a0 = v128_load(ap.add(i) as *const v128);
            v128_store(dp.add(i) as *mut v128, i16x8_add(i16x8_sub(s0, r0), a0));

            let s1 = v128_load(sp.add(i + 8) as *const v128);
            let r1 = v128_load(rp.add(i + 8) as *const v128);
            let a1 = v128_load(ap.add(i + 8) as *const v128);
            v128_store(dp.add(i + 8) as *mut v128, i16x8_add(i16x8_sub(s1, r1), a1));

            let s2 = v128_load(sp.add(i + 16) as *const v128);
            let r2 = v128_load(rp.add(i + 16) as *const v128);
            let a2 = v128_load(ap.add(i + 16) as *const v128);
            v128_store(dp.add(i + 16) as *mut v128, i16x8_add(i16x8_sub(s2, r2), a2));

            let s3 = v128_load(sp.add(i + 24) as *const v128);
            let r3 = v128_load(rp.add(i + 24) as *const v128);
            let a3 = v128_load(ap.add(i + 24) as *const v128);
            v128_store(dp.add(i + 24) as *mut v128, i16x8_add(i16x8_sub(s3, r3), a3));
            i += 32;
        }
        while i + 8 <= n {
            let s = v128_load(sp.add(i) as *const v128);
            let r = v128_load(rp.add(i) as *const v128);
            let a = v128_load(ap.add(i) as *const v128);
            v128_store(dp.add(i) as *mut v128, i16x8_add(i16x8_sub(s, r), a));
            i += 8;
        }
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw"))]
    unsafe {
        use core::arch::x86_64::*;
        use core::ptr::{read_unaligned, write_unaligned};
        let sp = src.as_ptr();
        let rp = w_rem.as_ptr();
        let ap = w_add.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut i = 0usize;
        while i + 128 <= n {
            for k in [0usize, 32, 64, 96] {
                let s = read_unaligned(sp.add(i + k) as *const __m512i);
                let r = read_unaligned(rp.add(i + k) as *const __m512i);
                let a = read_unaligned(ap.add(i + k) as *const __m512i);
                write_unaligned(dp.add(i + k) as *mut __m512i, _mm512_add_epi16(_mm512_sub_epi16(s, r), a));
            }
            i += 128;
        }
        while i + 32 <= n {
            let s = read_unaligned(sp.add(i) as *const __m512i);
            let r = read_unaligned(rp.add(i) as *const __m512i);
            let a = read_unaligned(ap.add(i) as *const __m512i);
            write_unaligned(dp.add(i) as *mut __m512i, _mm512_add_epi16(_mm512_sub_epi16(s, r), a));
            i += 32;
        }
        while i < n {
            *dp.add(i) = (*sp.add(i)).wrapping_sub(*rp.add(i)).wrapping_add(*ap.add(i));
            i += 1;
        }
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", not(all(target_feature = "avx512f", target_feature = "avx512bw"))))]
    unsafe {
        use core::arch::x86_64::*;
        let sp = src.as_ptr();
        let rp = w_rem.as_ptr();
        let ap = w_add.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut i = 0;
        while i + 64 <= n {
            let v0 = _mm256_add_epi16(
                _mm256_sub_epi16(_mm256_loadu_si256(sp.add(i) as *const __m256i), _mm256_loadu_si256(rp.add(i) as *const __m256i)),
                _mm256_loadu_si256(ap.add(i) as *const __m256i),
            );
            let v1 = _mm256_add_epi16(
                _mm256_sub_epi16(_mm256_loadu_si256(sp.add(i + 16) as *const __m256i), _mm256_loadu_si256(rp.add(i + 16) as *const __m256i)),
                _mm256_loadu_si256(ap.add(i + 16) as *const __m256i),
            );
            let v2 = _mm256_add_epi16(
                _mm256_sub_epi16(_mm256_loadu_si256(sp.add(i + 32) as *const __m256i), _mm256_loadu_si256(rp.add(i + 32) as *const __m256i)),
                _mm256_loadu_si256(ap.add(i + 32) as *const __m256i),
            );
            let v3 = _mm256_add_epi16(
                _mm256_sub_epi16(_mm256_loadu_si256(sp.add(i + 48) as *const __m256i), _mm256_loadu_si256(rp.add(i + 48) as *const __m256i)),
                _mm256_loadu_si256(ap.add(i + 48) as *const __m256i),
            );
            _mm256_storeu_si256(dp.add(i) as *mut __m256i, v0);
            _mm256_storeu_si256(dp.add(i + 16) as *mut __m256i, v1);
            _mm256_storeu_si256(dp.add(i + 32) as *mut __m256i, v2);
            _mm256_storeu_si256(dp.add(i + 48) as *mut __m256i, v3);
            i += 64;
        }
        while i + 16 <= n {
            let s = _mm256_loadu_si256(sp.add(i) as *const __m256i);
            let r = _mm256_loadu_si256(rp.add(i) as *const __m256i);
            let a = _mm256_loadu_si256(ap.add(i) as *const __m256i);
            let v = _mm256_add_epi16(_mm256_sub_epi16(s, r), a);
            _mm256_storeu_si256(dp.add(i) as *mut __m256i, v);
            i += 16;
        }
        while i < n {
            *dp.add(i) = (*sp.add(i)).wrapping_sub(*rp.add(i)).wrapping_add(*ap.add(i));
            i += 1;
        }
        return;
    }
    #[cfg(not(any(
        all(target_arch = "wasm32", target_feature = "simd128"),
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw")
    )))]
    {
        for i in 0..n {
            unsafe {
                *dst.get_unchecked_mut(i) = src
                    .get_unchecked(i)
                    .wrapping_sub(*w_rem.get_unchecked(i))
                    .wrapping_add(*w_add.get_unchecked(i));
            }
        }
    }
}

#[inline(always)]
fn sub_sub_add_i16(src: &[i16], r0: &[i16], r1: &[i16], a0: &[i16], dst: &mut [i16]) {
    let n = dst.len();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::*;
        let sp = src.as_ptr();
        let r0p = r0.as_ptr();
        let r1p = r1.as_ptr();
        let a0p = a0.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut i = 0;
        while i + 32 <= n {
            let mut v0 = v128_load(sp.add(i) as *const v128);
            let mut v1 = v128_load(sp.add(i + 8) as *const v128);
            let mut v2 = v128_load(sp.add(i + 16) as *const v128);
            let mut v3 = v128_load(sp.add(i + 24) as *const v128);
            v0 = i16x8_sub(v0, v128_load(r0p.add(i) as *const v128));
            v1 = i16x8_sub(v1, v128_load(r0p.add(i + 8) as *const v128));
            v2 = i16x8_sub(v2, v128_load(r0p.add(i + 16) as *const v128));
            v3 = i16x8_sub(v3, v128_load(r0p.add(i + 24) as *const v128));
            v0 = i16x8_sub(v0, v128_load(r1p.add(i) as *const v128));
            v1 = i16x8_sub(v1, v128_load(r1p.add(i + 8) as *const v128));
            v2 = i16x8_sub(v2, v128_load(r1p.add(i + 16) as *const v128));
            v3 = i16x8_sub(v3, v128_load(r1p.add(i + 24) as *const v128));
            v0 = i16x8_add(v0, v128_load(a0p.add(i) as *const v128));
            v1 = i16x8_add(v1, v128_load(a0p.add(i + 8) as *const v128));
            v2 = i16x8_add(v2, v128_load(a0p.add(i + 16) as *const v128));
            v3 = i16x8_add(v3, v128_load(a0p.add(i + 24) as *const v128));
            v128_store(dp.add(i) as *mut v128, v0);
            v128_store(dp.add(i + 8) as *mut v128, v1);
            v128_store(dp.add(i + 16) as *mut v128, v2);
            v128_store(dp.add(i + 24) as *mut v128, v3);
            i += 32;
        }
        while i + 8 <= n {
            let s = v128_load(sp.add(i) as *const v128);
            let x = i16x8_sub(s, v128_load(r0p.add(i) as *const v128));
            let y = i16x8_sub(x, v128_load(r1p.add(i) as *const v128));
            let z = i16x8_add(y, v128_load(a0p.add(i) as *const v128));
            v128_store(dp.add(i) as *mut v128, z);
            i += 8;
        }
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw"))]
    unsafe {
        use core::arch::x86_64::*;
        use core::ptr::{read_unaligned, write_unaligned};
        let sp = src.as_ptr();
        let r0p = r0.as_ptr();
        let r1p = r1.as_ptr();
        let a0p = a0.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut i = 0usize;
        while i + 128 <= n {
            for k in [0usize, 32, 64, 96] {
                let s = read_unaligned(sp.add(i + k) as *const __m512i);
                let x = _mm512_sub_epi16(s, read_unaligned(r0p.add(i + k) as *const __m512i));
                let y = _mm512_sub_epi16(x, read_unaligned(r1p.add(i + k) as *const __m512i));
                let z = _mm512_add_epi16(y, read_unaligned(a0p.add(i + k) as *const __m512i));
                write_unaligned(dp.add(i + k) as *mut __m512i, z);
            }
            i += 128;
        }
        while i + 32 <= n {
            let s = read_unaligned(sp.add(i) as *const __m512i);
            let x = _mm512_sub_epi16(s, read_unaligned(r0p.add(i) as *const __m512i));
            let y = _mm512_sub_epi16(x, read_unaligned(r1p.add(i) as *const __m512i));
            let z = _mm512_add_epi16(y, read_unaligned(a0p.add(i) as *const __m512i));
            write_unaligned(dp.add(i) as *mut __m512i, z);
            i += 32;
        }
        while i < n {
            *dp.add(i) = (*sp.add(i))
                .wrapping_sub(*r0p.add(i))
                .wrapping_sub(*r1p.add(i))
                .wrapping_add(*a0p.add(i));
            i += 1;
        }
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", not(all(target_feature = "avx512f", target_feature = "avx512bw"))))]
    unsafe {
        use core::arch::x86_64::*;
        let sp = src.as_ptr();
        let r0p = r0.as_ptr();
        let r1p = r1.as_ptr();
        let a0p = a0.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut i = 0;
        while i + 64 <= n {
            let mut v0 = _mm256_loadu_si256(sp.add(i) as *const __m256i);
            let mut v1 = _mm256_loadu_si256(sp.add(i + 16) as *const __m256i);
            let mut v2 = _mm256_loadu_si256(sp.add(i + 32) as *const __m256i);
            let mut v3 = _mm256_loadu_si256(sp.add(i + 48) as *const __m256i);
            v0 = _mm256_sub_epi16(v0, _mm256_loadu_si256(r0p.add(i) as *const __m256i));
            v1 = _mm256_sub_epi16(v1, _mm256_loadu_si256(r0p.add(i + 16) as *const __m256i));
            v2 = _mm256_sub_epi16(v2, _mm256_loadu_si256(r0p.add(i + 32) as *const __m256i));
            v3 = _mm256_sub_epi16(v3, _mm256_loadu_si256(r0p.add(i + 48) as *const __m256i));
            v0 = _mm256_sub_epi16(v0, _mm256_loadu_si256(r1p.add(i) as *const __m256i));
            v1 = _mm256_sub_epi16(v1, _mm256_loadu_si256(r1p.add(i + 16) as *const __m256i));
            v2 = _mm256_sub_epi16(v2, _mm256_loadu_si256(r1p.add(i + 32) as *const __m256i));
            v3 = _mm256_sub_epi16(v3, _mm256_loadu_si256(r1p.add(i + 48) as *const __m256i));
            v0 = _mm256_add_epi16(v0, _mm256_loadu_si256(a0p.add(i) as *const __m256i));
            v1 = _mm256_add_epi16(v1, _mm256_loadu_si256(a0p.add(i + 16) as *const __m256i));
            v2 = _mm256_add_epi16(v2, _mm256_loadu_si256(a0p.add(i + 32) as *const __m256i));
            v3 = _mm256_add_epi16(v3, _mm256_loadu_si256(a0p.add(i + 48) as *const __m256i));
            _mm256_storeu_si256(dp.add(i) as *mut __m256i, v0);
            _mm256_storeu_si256(dp.add(i + 16) as *mut __m256i, v1);
            _mm256_storeu_si256(dp.add(i + 32) as *mut __m256i, v2);
            _mm256_storeu_si256(dp.add(i + 48) as *mut __m256i, v3);
            i += 64;
        }
        while i + 16 <= n {
            let s = _mm256_loadu_si256(sp.add(i) as *const __m256i);
            let x = _mm256_sub_epi16(s, _mm256_loadu_si256(r0p.add(i) as *const __m256i));
            let y = _mm256_sub_epi16(x, _mm256_loadu_si256(r1p.add(i) as *const __m256i));
            let z = _mm256_add_epi16(y, _mm256_loadu_si256(a0p.add(i) as *const __m256i));
            _mm256_storeu_si256(dp.add(i) as *mut __m256i, z);
            i += 16;
        }
        while i < n {
            *dp.add(i) = (*sp.add(i))
                .wrapping_sub(*r0p.add(i))
                .wrapping_sub(*r1p.add(i))
                .wrapping_add(*a0p.add(i));
            i += 1;
        }
        return;
    }
    #[cfg(not(any(
        all(target_arch = "wasm32", target_feature = "simd128"),
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw")
    )))]
    {
        for i in 0..n {
            unsafe {
                *dst.get_unchecked_mut(i) = src
                    .get_unchecked(i)
                    .wrapping_sub(*r0.get_unchecked(i))
                    .wrapping_sub(*r1.get_unchecked(i))
                    .wrapping_add(*a0.get_unchecked(i));
            }
        }
    }
}

#[inline(always)]
fn sub_sub_add_add_i16(
    src: &[i16],
    r0: &[i16],
    r1: &[i16],
    a0: &[i16],
    a1: &[i16],
    dst: &mut [i16],
) {
    let n = dst.len();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::*;
        let sp = src.as_ptr();
        let r0p = r0.as_ptr();
        let r1p = r1.as_ptr();
        let a0p = a0.as_ptr();
        let a1p = a1.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut i = 0;
        while i + 32 <= n {
            let mut v0 = v128_load(sp.add(i) as *const v128);
            let mut v1 = v128_load(sp.add(i + 8) as *const v128);
            let mut v2 = v128_load(sp.add(i + 16) as *const v128);
            let mut v3 = v128_load(sp.add(i + 24) as *const v128);
            v0 = i16x8_sub(v0, v128_load(r0p.add(i) as *const v128));
            v1 = i16x8_sub(v1, v128_load(r0p.add(i + 8) as *const v128));
            v2 = i16x8_sub(v2, v128_load(r0p.add(i + 16) as *const v128));
            v3 = i16x8_sub(v3, v128_load(r0p.add(i + 24) as *const v128));
            v0 = i16x8_sub(v0, v128_load(r1p.add(i) as *const v128));
            v1 = i16x8_sub(v1, v128_load(r1p.add(i + 8) as *const v128));
            v2 = i16x8_sub(v2, v128_load(r1p.add(i + 16) as *const v128));
            v3 = i16x8_sub(v3, v128_load(r1p.add(i + 24) as *const v128));
            v0 = i16x8_add(v0, v128_load(a0p.add(i) as *const v128));
            v1 = i16x8_add(v1, v128_load(a0p.add(i + 8) as *const v128));
            v2 = i16x8_add(v2, v128_load(a0p.add(i + 16) as *const v128));
            v3 = i16x8_add(v3, v128_load(a0p.add(i + 24) as *const v128));
            v0 = i16x8_add(v0, v128_load(a1p.add(i) as *const v128));
            v1 = i16x8_add(v1, v128_load(a1p.add(i + 8) as *const v128));
            v2 = i16x8_add(v2, v128_load(a1p.add(i + 16) as *const v128));
            v3 = i16x8_add(v3, v128_load(a1p.add(i + 24) as *const v128));
            v128_store(dp.add(i) as *mut v128, v0);
            v128_store(dp.add(i + 8) as *mut v128, v1);
            v128_store(dp.add(i + 16) as *mut v128, v2);
            v128_store(dp.add(i + 24) as *mut v128, v3);
            i += 32;
        }
        while i + 8 <= n {
            let s = v128_load(sp.add(i) as *const v128);
            let x = i16x8_sub(s, v128_load(r0p.add(i) as *const v128));
            let y = i16x8_sub(x, v128_load(r1p.add(i) as *const v128));
            let z = i16x8_add(y, v128_load(a0p.add(i) as *const v128));
            let w = i16x8_add(z, v128_load(a1p.add(i) as *const v128));
            v128_store(dp.add(i) as *mut v128, w);
            i += 8;
        }
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        use core::arch::x86_64::*;
        let sp = src.as_ptr();
        let r0p = r0.as_ptr();
        let r1p = r1.as_ptr();
        let a0p = a0.as_ptr();
        let a1p = a1.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut i = 0;
        while i + 64 <= n {
            let mut v0 = _mm256_loadu_si256(sp.add(i) as *const __m256i);
            let mut v1 = _mm256_loadu_si256(sp.add(i + 16) as *const __m256i);
            let mut v2 = _mm256_loadu_si256(sp.add(i + 32) as *const __m256i);
            let mut v3 = _mm256_loadu_si256(sp.add(i + 48) as *const __m256i);
            v0 = _mm256_sub_epi16(v0, _mm256_loadu_si256(r0p.add(i) as *const __m256i));
            v1 = _mm256_sub_epi16(v1, _mm256_loadu_si256(r0p.add(i + 16) as *const __m256i));
            v2 = _mm256_sub_epi16(v2, _mm256_loadu_si256(r0p.add(i + 32) as *const __m256i));
            v3 = _mm256_sub_epi16(v3, _mm256_loadu_si256(r0p.add(i + 48) as *const __m256i));
            v0 = _mm256_sub_epi16(v0, _mm256_loadu_si256(r1p.add(i) as *const __m256i));
            v1 = _mm256_sub_epi16(v1, _mm256_loadu_si256(r1p.add(i + 16) as *const __m256i));
            v2 = _mm256_sub_epi16(v2, _mm256_loadu_si256(r1p.add(i + 32) as *const __m256i));
            v3 = _mm256_sub_epi16(v3, _mm256_loadu_si256(r1p.add(i + 48) as *const __m256i));
            v0 = _mm256_add_epi16(v0, _mm256_loadu_si256(a0p.add(i) as *const __m256i));
            v1 = _mm256_add_epi16(v1, _mm256_loadu_si256(a0p.add(i + 16) as *const __m256i));
            v2 = _mm256_add_epi16(v2, _mm256_loadu_si256(a0p.add(i + 32) as *const __m256i));
            v3 = _mm256_add_epi16(v3, _mm256_loadu_si256(a0p.add(i + 48) as *const __m256i));
            v0 = _mm256_add_epi16(v0, _mm256_loadu_si256(a1p.add(i) as *const __m256i));
            v1 = _mm256_add_epi16(v1, _mm256_loadu_si256(a1p.add(i + 16) as *const __m256i));
            v2 = _mm256_add_epi16(v2, _mm256_loadu_si256(a1p.add(i + 32) as *const __m256i));
            v3 = _mm256_add_epi16(v3, _mm256_loadu_si256(a1p.add(i + 48) as *const __m256i));
            _mm256_storeu_si256(dp.add(i) as *mut __m256i, v0);
            _mm256_storeu_si256(dp.add(i + 16) as *mut __m256i, v1);
            _mm256_storeu_si256(dp.add(i + 32) as *mut __m256i, v2);
            _mm256_storeu_si256(dp.add(i + 48) as *mut __m256i, v3);
            i += 64;
        }
        while i + 16 <= n {
            let s = _mm256_loadu_si256(sp.add(i) as *const __m256i);
            let x = _mm256_sub_epi16(s, _mm256_loadu_si256(r0p.add(i) as *const __m256i));
            let y = _mm256_sub_epi16(x, _mm256_loadu_si256(r1p.add(i) as *const __m256i));
            let z = _mm256_add_epi16(y, _mm256_loadu_si256(a0p.add(i) as *const __m256i));
            let w = _mm256_add_epi16(z, _mm256_loadu_si256(a1p.add(i) as *const __m256i));
            _mm256_storeu_si256(dp.add(i) as *mut __m256i, w);
            i += 16;
        }
        while i < n {
            *dp.add(i) = (*sp.add(i))
                .wrapping_sub(*r0p.add(i))
                .wrapping_sub(*r1p.add(i))
                .wrapping_add(*a0p.add(i))
                .wrapping_add(*a1p.add(i));
            i += 1;
        }
        return;
    }
    #[cfg(not(any(
        all(target_arch = "wasm32", target_feature = "simd128"),
        all(target_arch = "x86_64", target_feature = "avx2")
    )))]
    {
        for i in 0..n {
            unsafe {
                *dst.get_unchecked_mut(i) = src
                    .get_unchecked(i)
                    .wrapping_sub(*r0.get_unchecked(i))
                    .wrapping_sub(*r1.get_unchecked(i))
                    .wrapping_add(*a0.get_unchecked(i))
                    .wrapping_add(*a1.get_unchecked(i));
            }
        }
    }
}

/// Register-blocked full accumulator refresh: sweeps `b1 + sum(w1[f])` in 4-vector register tiles
/// and writes both the Finny cache entry (`fe_acc`) and active ply accumulator (`dst`) in ONE pass.
#[inline(always)]
fn refresh_batch_i16(
    b1: &[i16],
    w1: &[i16],
    add_feats: &[usize],
    fe_acc: &mut [i16],
    dst: &mut [i16],
) {
    let h1 = b1.len();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::*;
        let bp = b1.as_ptr();
        let wp = w1.as_ptr();
        let fp = fe_acc.as_mut_ptr();
        let dp = dst.as_mut_ptr();
        let mut i = 0usize;
        while i + 32 <= h1 {
            let mut v0 = v128_load(bp.add(i) as *const v128);
            let mut v1 = v128_load(bp.add(i + 8) as *const v128);
            let mut v2 = v128_load(bp.add(i + 16) as *const v128);
            let mut v3 = v128_load(bp.add(i + 24) as *const v128);
            for &f in add_feats {
                let rp = wp.add(f * h1 + i);
                v0 = i16x8_add(v0, v128_load(rp as *const v128));
                v1 = i16x8_add(v1, v128_load(rp.add(8) as *const v128));
                v2 = i16x8_add(v2, v128_load(rp.add(16) as *const v128));
                v3 = i16x8_add(v3, v128_load(rp.add(24) as *const v128));
            }
            v128_store(fp.add(i) as *mut v128, v0);
            v128_store(fp.add(i + 8) as *mut v128, v1);
            v128_store(fp.add(i + 16) as *mut v128, v2);
            v128_store(fp.add(i + 24) as *mut v128, v3);
            v128_store(dp.add(i) as *mut v128, v0);
            v128_store(dp.add(i + 8) as *mut v128, v1);
            v128_store(dp.add(i + 16) as *mut v128, v2);
            v128_store(dp.add(i + 24) as *mut v128, v3);
            i += 32;
        }
        while i + 8 <= h1 {
            let mut v = v128_load(bp.add(i) as *const v128);
            for &f in add_feats {
                v = i16x8_add(v, v128_load(wp.add(f * h1 + i) as *const v128));
            }
            v128_store(fp.add(i) as *mut v128, v);
            v128_store(dp.add(i) as *mut v128, v);
            i += 8;
        }
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        use core::arch::x86_64::*;
        let bp = b1.as_ptr();
        let wp = w1.as_ptr();
        let fp = fe_acc.as_mut_ptr();
        let dp = dst.as_mut_ptr();
        let mut i = 0usize;
        while i + 64 <= h1 {
            let mut v0 = _mm256_loadu_si256(bp.add(i) as *const __m256i);
            let mut v1 = _mm256_loadu_si256(bp.add(i + 16) as *const __m256i);
            let mut v2 = _mm256_loadu_si256(bp.add(i + 32) as *const __m256i);
            let mut v3 = _mm256_loadu_si256(bp.add(i + 48) as *const __m256i);
            for &f in add_feats {
                let rp = wp.add(f * h1 + i);
                v0 = _mm256_add_epi16(v0, _mm256_loadu_si256(rp as *const __m256i));
                v1 = _mm256_add_epi16(v1, _mm256_loadu_si256(rp.add(16) as *const __m256i));
                v2 = _mm256_add_epi16(v2, _mm256_loadu_si256(rp.add(32) as *const __m256i));
                v3 = _mm256_add_epi16(v3, _mm256_loadu_si256(rp.add(48) as *const __m256i));
            }
            _mm256_storeu_si256(fp.add(i) as *mut __m256i, v0);
            _mm256_storeu_si256(fp.add(i + 16) as *mut __m256i, v1);
            _mm256_storeu_si256(fp.add(i + 32) as *mut __m256i, v2);
            _mm256_storeu_si256(fp.add(i + 48) as *mut __m256i, v3);
            _mm256_storeu_si256(dp.add(i) as *mut __m256i, v0);
            _mm256_storeu_si256(dp.add(i + 16) as *mut __m256i, v1);
            _mm256_storeu_si256(dp.add(i + 32) as *mut __m256i, v2);
            _mm256_storeu_si256(dp.add(i + 48) as *mut __m256i, v3);
            i += 64;
        }
        while i + 16 <= h1 {
            let mut v = _mm256_loadu_si256(bp.add(i) as *const __m256i);
            for &f in add_feats {
                v = _mm256_add_epi16(v, _mm256_loadu_si256(wp.add(f * h1 + i) as *const __m256i));
            }
            _mm256_storeu_si256(fp.add(i) as *mut __m256i, v);
            _mm256_storeu_si256(dp.add(i) as *mut __m256i, v);
            i += 16;
        }
        while i < h1 {
            let mut v = *bp.add(i);
            for &f in add_feats {
                v = v.wrapping_add(*wp.add(f * h1 + i));
            }
            *fp.add(i) = v;
            *dp.add(i) = v;
            i += 1;
        }
        return;
    }
    #[cfg(not(any(
        all(target_arch = "wasm32", target_feature = "simd128"),
        all(target_arch = "x86_64", target_feature = "avx2")
    )))]
    {
        for i in 0..h1 {
            let mut v = unsafe { *b1.get_unchecked(i) };
            for &f in add_feats {
                v = v.wrapping_add(unsafe { *w1.get_unchecked(f * h1 + i) });
            }
            unsafe {
                *fe_acc.get_unchecked_mut(i) = v;
                *dst.get_unchecked_mut(i) = v;
            }
        }
    }
}

/// Register-blocked Finny delta update: applies all `rem_feats` and `add_feats` in registers
/// and writes both `fe_acc` and `dst` in ONE single pass.
#[inline(always)]
fn update_batch_i16(
    fe_acc: &mut [i16],
    dst: &mut [i16],
    w1: &[i16],
    rem_feats: &[usize],
    add_feats: &[usize],
) {
    let h1 = fe_acc.len();
    if rem_feats.is_empty() && add_feats.is_empty() {
        dst.copy_from_slice(fe_acc);
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::*;
        let wp = w1.as_ptr();
        let fp = fe_acc.as_mut_ptr();
        let dp = dst.as_mut_ptr();
        let mut i = 0usize;
        while i + 32 <= h1 {
            let mut v0 = v128_load(fp.add(i) as *const v128);
            let mut v1 = v128_load(fp.add(i + 8) as *const v128);
            let mut v2 = v128_load(fp.add(i + 16) as *const v128);
            let mut v3 = v128_load(fp.add(i + 24) as *const v128);
            for &f in rem_feats {
                let rp = wp.add(f * h1 + i);
                v0 = i16x8_sub(v0, v128_load(rp as *const v128));
                v1 = i16x8_sub(v1, v128_load(rp.add(8) as *const v128));
                v2 = i16x8_sub(v2, v128_load(rp.add(16) as *const v128));
                v3 = i16x8_sub(v3, v128_load(rp.add(24) as *const v128));
            }
            for &f in add_feats {
                let rp = wp.add(f * h1 + i);
                v0 = i16x8_add(v0, v128_load(rp as *const v128));
                v1 = i16x8_add(v1, v128_load(rp.add(8) as *const v128));
                v2 = i16x8_add(v2, v128_load(rp.add(16) as *const v128));
                v3 = i16x8_add(v3, v128_load(rp.add(24) as *const v128));
            }
            v128_store(fp.add(i) as *mut v128, v0);
            v128_store(fp.add(i + 8) as *mut v128, v1);
            v128_store(fp.add(i + 16) as *mut v128, v2);
            v128_store(fp.add(i + 24) as *mut v128, v3);
            v128_store(dp.add(i) as *mut v128, v0);
            v128_store(dp.add(i + 8) as *mut v128, v1);
            v128_store(dp.add(i + 16) as *mut v128, v2);
            v128_store(dp.add(i + 24) as *mut v128, v3);
            i += 32;
        }
        while i + 8 <= h1 {
            let mut v = v128_load(fp.add(i) as *const v128);
            for &f in rem_feats {
                v = i16x8_sub(v, v128_load(wp.add(f * h1 + i) as *const v128));
            }
            for &f in add_feats {
                v = i16x8_add(v, v128_load(wp.add(f * h1 + i) as *const v128));
            }
            v128_store(fp.add(i) as *mut v128, v);
            v128_store(dp.add(i) as *mut v128, v);
            i += 8;
        }
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        use core::arch::x86_64::*;
        let wp = w1.as_ptr();
        let fp = fe_acc.as_mut_ptr();
        let dp = dst.as_mut_ptr();
        let mut i = 0usize;
        while i + 64 <= h1 {
            let mut v0 = _mm256_loadu_si256(fp.add(i) as *const __m256i);
            let mut v1 = _mm256_loadu_si256(fp.add(i + 16) as *const __m256i);
            let mut v2 = _mm256_loadu_si256(fp.add(i + 32) as *const __m256i);
            let mut v3 = _mm256_loadu_si256(fp.add(i + 48) as *const __m256i);
            for &f in rem_feats {
                let rp = wp.add(f * h1 + i);
                v0 = _mm256_sub_epi16(v0, _mm256_loadu_si256(rp as *const __m256i));
                v1 = _mm256_sub_epi16(v1, _mm256_loadu_si256(rp.add(16) as *const __m256i));
                v2 = _mm256_sub_epi16(v2, _mm256_loadu_si256(rp.add(32) as *const __m256i));
                v3 = _mm256_sub_epi16(v3, _mm256_loadu_si256(rp.add(48) as *const __m256i));
            }
            for &f in add_feats {
                let rp = wp.add(f * h1 + i);
                v0 = _mm256_add_epi16(v0, _mm256_loadu_si256(rp as *const __m256i));
                v1 = _mm256_add_epi16(v1, _mm256_loadu_si256(rp.add(16) as *const __m256i));
                v2 = _mm256_add_epi16(v2, _mm256_loadu_si256(rp.add(32) as *const __m256i));
                v3 = _mm256_add_epi16(v3, _mm256_loadu_si256(rp.add(48) as *const __m256i));
            }
            _mm256_storeu_si256(fp.add(i) as *mut __m256i, v0);
            _mm256_storeu_si256(fp.add(i + 16) as *mut __m256i, v1);
            _mm256_storeu_si256(fp.add(i + 32) as *mut __m256i, v2);
            _mm256_storeu_si256(fp.add(i + 48) as *mut __m256i, v3);
            _mm256_storeu_si256(dp.add(i) as *mut __m256i, v0);
            _mm256_storeu_si256(dp.add(i + 16) as *mut __m256i, v1);
            _mm256_storeu_si256(dp.add(i + 32) as *mut __m256i, v2);
            _mm256_storeu_si256(dp.add(i + 48) as *mut __m256i, v3);
            i += 64;
        }
        while i + 16 <= h1 {
            let mut v = _mm256_loadu_si256(fp.add(i) as *const __m256i);
            for &f in rem_feats {
                v = _mm256_sub_epi16(v, _mm256_loadu_si256(wp.add(f * h1 + i) as *const __m256i));
            }
            for &f in add_feats {
                v = _mm256_add_epi16(v, _mm256_loadu_si256(wp.add(f * h1 + i) as *const __m256i));
            }
            _mm256_storeu_si256(fp.add(i) as *mut __m256i, v);
            _mm256_storeu_si256(dp.add(i) as *mut __m256i, v);
            i += 16;
        }
        while i < h1 {
            let mut v = *fp.add(i);
            for &f in rem_feats {
                v = v.wrapping_sub(*wp.add(f * h1 + i));
            }
            for &f in add_feats {
                v = v.wrapping_add(*wp.add(f * h1 + i));
            }
            *fp.add(i) = v;
            *dp.add(i) = v;
            i += 1;
        }
        return;
    }
    #[cfg(not(any(
        all(target_arch = "wasm32", target_feature = "simd128"),
        all(target_arch = "x86_64", target_feature = "avx2")
    )))]
    {
        for i in 0..h1 {
            let mut v = unsafe { *fe_acc.get_unchecked(i) };
            for &f in rem_feats {
                v = v.wrapping_sub(unsafe { *w1.get_unchecked(f * h1 + i) });
            }
            for &f in add_feats {
                v = v.wrapping_add(unsafe { *w1.get_unchecked(f * h1 + i) });
            }
            unsafe {
                *fe_acc.get_unchecked_mut(i) = v;
                *dst.get_unchecked_mut(i) = v;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Legacy C0NNUE01/02/03 Branchless NNZ L2+L3 Pass
// ---------------------------------------------------------------------------

#[inline(always)]
fn extract_nnz_mask_64(chunk: &[i16]) -> u64 {
    let len = chunk.len();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::*;
        let zero = i16x8_splat(0);
        let p = chunk.as_ptr();
        let mut mask = 0u64;
        let mut i = 0usize;
        while i + 8 <= len {
            let v = v128_load(p.add(i) as *const v128);
            let m = i16x8_bitmask(i16x8_gt(v, zero)) as u64;
            mask |= m << i;
            i += 8;
        }
        mask
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        unsafe {
            use core::arch::x86_64::*;
            if len == 64 {
                let p = chunk.as_ptr();
                let zero = _mm256_setzero_si256();
                let c0 = _mm256_cmpgt_epi16(_mm256_loadu_si256(p.add(0) as *const __m256i), zero);
                let c1 = _mm256_cmpgt_epi16(_mm256_loadu_si256(p.add(16) as *const __m256i), zero);
                let c2 = _mm256_cmpgt_epi16(_mm256_loadu_si256(p.add(32) as *const __m256i), zero);
                let c3 = _mm256_cmpgt_epi16(_mm256_loadu_si256(p.add(48) as *const __m256i), zero);
                let p01 = _mm256_permute4x64_epi64(_mm256_packs_epi16(c0, c1), 0xD8);
                let p23 = _mm256_permute4x64_epi64(_mm256_packs_epi16(c2, c3), 0xD8);
                let lo = _mm256_movemask_epi8(p01) as u32 as u64;
                let hi = _mm256_movemask_epi8(p23) as u32 as u64;
                return lo | (hi << 32);
            }
        }
        let mut mask = 0u64;
        for i in 0..len {
            let v = unsafe { *chunk.get_unchecked(i) };
            mask |= ((v > 0) as u64) << i;
        }
        mask
    }
}

#[inline(always)]
fn eval_l23_nnz(net: &NnueNet, v0: &[i16], v1: &[i16]) -> i32 {
    let h1 = net.h1;
    let h2 = net.h2;
    let qa = net.qa;
    let qb = net.qb;
    let screlu = net.screlu;

    let mut l2_total = [0i64; MAX_H2];

    if h2 == 32 {
        accumulate_view_32_nnz(v0, &net.w2_i32.0[0..h1 * 32], qa, screlu, &mut l2_total);
        accumulate_view_32_nnz(v1, &net.w2_i32.0[h1 * 32..2 * h1 * 32], qa, screlu, &mut l2_total);
    } else {
        for (view_idx, v) in [v0, v1].iter().enumerate() {
            let base = view_idx * h1 * h2;
            for i in 0..h1 {
                let raw = unsafe { *v.get_unchecked(i) } as i32;
                if raw <= 0 {
                    continue;
                }
                let c = if raw > qa { qa } else { raw };
                let a = if screlu { (c * c) as i64 } else { c as i64 };
                let row = base + i * h2;
                for j in 0..h2 {
                    unsafe {
                        *l2_total.get_unchecked_mut(j) +=
                            (*net.w2.0.get_unchecked(row + j) as i64) * a;
                    }
                }
            }
        }
    }

    let mut y_raw = 0i32;
    if screlu {
        let den = (qb as i64) * (qa as i64);
        let qa64 = qa as i64;
        for j in 0..h2 {
            let q = unsafe { *l2_total.get_unchecked(j) } / den;
            let act = if q <= 0 {
                0
            } else if q > qa64 {
                qa
            } else {
                q as i32
            };
            y_raw += (unsafe { *net.w3.0.get_unchecked(j) } as i32) * act;
        }
    } else {
        for j in 0..h2 {
            let q = (unsafe { *l2_total.get_unchecked(j) } >> 6) as i32;
            let act = if q <= 0 {
                0
            } else if q > qa {
                qa
            } else {
                q
            };
            y_raw += (unsafe { *net.w3.0.get_unchecked(j) } as i32) * act;
        }
    }

    let num = (y_raw as i64) * (net.scale as i64);
    let den = (qb as i64) * (qa as i64);
    let two_den = den << 1;
    let adj = (num << 1) + den;
    if adj >= 0 {
        (adj / two_den) as i32
    } else {
        ((adj - two_den + 1) / two_den) as i32
    }
}

#[inline(always)]
fn accumulate_view_32_nnz(v: &[i16], w2_i32: &[i32], qa: i32, screlu: bool, out: &mut [i64; MAX_H2]) {
    let h1 = v.len();
    let mut chunk_start = 0usize;

    while chunk_start < h1 {
        let chunk_end = if chunk_start + 64 < h1 { chunk_start + 64 } else { h1 };
        let mut nnz = extract_nnz_mask_64(&v[chunk_start..chunk_end]);
        if nnz == 0 {
            chunk_start = chunk_end;
            continue;
        }

        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        unsafe {
            use core::arch::wasm32::*;
            let mut s0 = i32x4_splat(0);
            let mut s1 = i32x4_splat(0);
            let mut s2 = i32x4_splat(0);
            let mut s3 = i32x4_splat(0);
            let mut s4 = i32x4_splat(0);
            let mut s5 = i32x4_splat(0);
            let mut s6 = i32x4_splat(0);
            let mut s7 = i32x4_splat(0);
            let wp = w2_i32.as_ptr();

            while nnz != 0 {
                let bit = pop_lsb(&mut nnz);
                let i = chunk_start + bit;
                let raw = *v.get_unchecked(i) as i32;
                let c = if raw > qa { qa } else { raw };
                let a = if screlu { c * c } else { c };
                let av = i32x4_splat(a);
                let row = wp.add(i * 32);

                s0 = i32x4_add(s0, i32x4_mul(v128_load(row.add(0) as *const v128), av));
                s1 = i32x4_add(s1, i32x4_mul(v128_load(row.add(4) as *const v128), av));
                s2 = i32x4_add(s2, i32x4_mul(v128_load(row.add(8) as *const v128), av));
                s3 = i32x4_add(s3, i32x4_mul(v128_load(row.add(12) as *const v128), av));
                s4 = i32x4_add(s4, i32x4_mul(v128_load(row.add(16) as *const v128), av));
                s5 = i32x4_add(s5, i32x4_mul(v128_load(row.add(20) as *const v128), av));
                s6 = i32x4_add(s6, i32x4_mul(v128_load(row.add(24) as *const v128), av));
                s7 = i32x4_add(s7, i32x4_mul(v128_load(row.add(28) as *const v128), av));
            }

            let mut tmp = [0i32; 32];
            let tp = tmp.as_mut_ptr();
            v128_store(tp.add(0) as *mut v128, s0);
            v128_store(tp.add(4) as *mut v128, s1);
            v128_store(tp.add(8) as *mut v128, s2);
            v128_store(tp.add(12) as *mut v128, s3);
            v128_store(tp.add(16) as *mut v128, s4);
            v128_store(tp.add(20) as *mut v128, s5);
            v128_store(tp.add(24) as *mut v128, s6);
            v128_store(tp.add(28) as *mut v128, s7);
            for j in 0..32 {
                *out.get_unchecked_mut(j) += *tmp.get_unchecked(j) as i64;
            }
        }

        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        unsafe {
            use core::arch::x86_64::*;
            let mut s0 = _mm256_setzero_si256();
            let mut s1 = _mm256_setzero_si256();
            let mut s2 = _mm256_setzero_si256();
            let mut s3 = _mm256_setzero_si256();
            let wp = w2_i32.as_ptr();

            while nnz != 0 {
                let bit = pop_lsb(&mut nnz);
                let i = chunk_start + bit;
                let raw = *v.get_unchecked(i) as i32;
                let c = if raw > qa { qa } else { raw };
                let a = if screlu { c * c } else { c };
                let av = _mm256_set1_epi32(a);
                let row = wp.add(i * 32);

                s0 = _mm256_add_epi32(s0, _mm256_mullo_epi32(_mm256_loadu_si256(row.add(0) as *const __m256i), av));
                s1 = _mm256_add_epi32(s1, _mm256_mullo_epi32(_mm256_loadu_si256(row.add(8) as *const __m256i), av));
                s2 = _mm256_add_epi32(s2, _mm256_mullo_epi32(_mm256_loadu_si256(row.add(16) as *const __m256i), av));
                s3 = _mm256_add_epi32(s3, _mm256_mullo_epi32(_mm256_loadu_si256(row.add(24) as *const __m256i), av));
            }

            let mut tmp = [0i32; 32];
            let tp = tmp.as_mut_ptr();
            _mm256_storeu_si256(tp.add(0) as *mut __m256i, s0);
            _mm256_storeu_si256(tp.add(8) as *mut __m256i, s1);
            _mm256_storeu_si256(tp.add(16) as *mut __m256i, s2);
            _mm256_storeu_si256(tp.add(24) as *mut __m256i, s3);
            for j in 0..32 {
                *out.get_unchecked_mut(j) += *tmp.get_unchecked(j) as i64;
            }
        }

        #[cfg(not(any(
            all(target_arch = "wasm32", target_feature = "simd128"),
            all(target_arch = "x86_64", target_feature = "avx2")
        )))]
        {
            let mut acc = [0i32; 32];
            while nnz != 0 {
                let bit = pop_lsb(&mut nnz);
                let i = chunk_start + bit;
                let raw = unsafe { *v.get_unchecked(i) } as i32;
                let c = if raw > qa { qa } else { raw };
                let a = if screlu { c * c } else { c };
                let row = i * 32;
                for j in 0..32 {
                    unsafe {
                        *acc.get_unchecked_mut(j) += *w2_i32.get_unchecked(row + j) * a;
                    }
                }
            }
            for j in 0..32 {
                unsafe {
                    *out.get_unchecked_mut(j) += *acc.get_unchecked(j) as i64;
                }
            }
        }

        chunk_start = chunk_end;
    }
}
