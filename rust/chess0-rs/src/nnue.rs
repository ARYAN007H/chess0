//! High-Throughput Lazy Per-Pair i16 SIMD NNUE Evaluator (C0NNUE01/02/03)
//! Bit-exact (0 cp diff) with src/engine/nnue.ts.
//!
//! Silicon-level optimizations:
//! 1. 100% all-zero static NET -> lives in .bss (0 bytes in .wasm binary).
//! 2. Per-perspective lazy accumulator stack (`computed_pair: [bool; 2]`):
//!    leaf nodes only update the 2 active accumulators for STM, skipping 50% of L1 work.
//! 3. Branchless SIMD NNZ bitmask extraction (`i16x8_bitmask` on WASM SIMD128,
//!    `_mm256_packs_epi16` + `_mm256_permute4x64_epi64(0xD8)` + `_mm256_movemask_epi8` on AVX2):
//!    eliminates ~128 unpredictable ReLU branches per evaluation.
//! 4. Pre-widened L1-resident `w2_i32` (16 KiB for 64w×32): eliminates 12 i8->i16->i32 unpack
//!    instructions per active neuron on WASM SIMD and enables 4-wide AVX2 `vpmulld` + `vpaddd`.

use crate::board::{Board, NnueDelta};
use crate::types::*;
use core::cell::UnsafeCell;

pub const MAX_IN: usize = 6144;
pub const MAX_H1: usize = 256;
pub const MAX_H2: usize = 64;
pub const MAX_ACC_PLY: usize = 128;

#[repr(align(32))]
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
    pub half_k: bool,
    pub screlu: bool,
    pub input: usize,
    pub h1: usize,
    pub h2: usize,
    pub qa: i32,
    pub qb: i32,
    pub scale: i32,
    pub w1: Aligned<[i16; 2 * MAX_IN * MAX_H1]>,
    pub b1: Aligned<[i16; 2 * MAX_H1]>,
    pub w2: Aligned<[i8; 2 * MAX_H1 * MAX_H2]>,
    pub w2_i32: Aligned<[i32; 2 * MAX_H1 * MAX_H2]>,
    pub w3: Aligned<[i8; MAX_H2]>,
}

/// Strict all-zero initializer so the entire 12+ MiB static lives in .bss (0B in .wasm).
static NET: SyncCell<NnueNet> = SyncCell::new(NnueNet {
    loaded: false,
    half_k: false,
    screlu: false,
    input: 0,
    h1: 0,
    h2: 0,
    qa: 0,
    qb: 0,
    scale: 0,
    w1: Aligned([0; 2 * MAX_IN * MAX_H1]),
    b1: Aligned([0; 2 * MAX_H1]),
    w2: Aligned([0; 2 * MAX_H1 * MAX_H2]),
    w2_i32: Aligned([0; 2 * MAX_H1 * MAX_H2]),
    w3: Aligned([0; MAX_H2]),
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

fn read_u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

fn read_i16_le(b: &[u8], off: usize) -> i16 {
    i16::from_le_bytes([b[off], b[off + 1]])
}

pub fn load_nnue_bytes(bytes: &[u8]) -> i32 {
    if bytes.len() < 26 {
        return -1;
    }
    if &bytes[0..7] != b"C0NNUE0" {
        return -2;
    }
    let tag = bytes[7];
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

    if inp != expect_in || h1 == 0 || h1 > MAX_H1 || h2 == 0 || h2 > MAX_H2 || (h1 & 7) != 0 {
        return -4;
    }
    let expected_len = 26 + 2 * h1 * inp * 2 + 2 * h1 * 2 + 2 * h1 * h2 + h2;
    if bytes.len() != expected_len {
        return -5;
    }

    unsafe {
        let net = &mut *NET.get();
        net.loaded = false;
        net.half_k = half_k;
        net.screlu = screlu;
        net.input = inp;
        net.h1 = h1;
        net.h2 = h2;
        net.qa = qa;
        net.qb = qb;
        net.scale = scale;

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
        net.loaded = true;
    }
    0
}

#[inline(always)]
fn halfk_feat(color: usize, pc: usize, sq: usize, persp_white: bool, king_sq: usize) -> usize {
    let own = (color == WHITE) == persp_white;
    let mut oriented = if persp_white { sq } else { sq ^ 56 };
    let mut king = if persp_white { king_sq } else { king_sq ^ 56 };
    if (king & 7) >= 4 {
        oriented ^= 7;
        king ^= 7;
    }
    let bucket = (if (king >> 3) >= 4 { 4 } else { 0 }) + (king & 7);
    bucket * 768 + (if own { pc } else { pc + 6 }) * 64 + oriented
}

#[inline(always)]
fn feature_pair(net: &NnueNet, b: &Board, color: usize, pc: usize, sq: usize) -> (usize, usize) {
    if !net.half_k {
        let fw = (if color == WHITE { pc } else { pc + 6 }) * 64 + sq;
        let fb = (if color == BLACK { pc } else { pc + 6 }) * 64 + (sq ^ 56);
        (fw, fb)
    } else {
        let wk = b.king_sq(WHITE);
        let bk = b.king_sq(BLACK);
        (
            halfk_feat(color, pc, sq, true, wk),
            halfk_feat(color, pc, sq, false, bk),
        )
    }
}

/// 4 accumulators per ply:
/// - Pair 0 (White STM): slot 0 = V0W (fw), slot 3 = V1B (inp + fb)
/// - Pair 1 (Black STM): slot 1 = V0B (fb), slot 2 = V1W (inp + fw)
#[derive(Copy, Clone)]
#[repr(align(32))]
pub struct AccEntry {
    pub v: [[i16; MAX_H1]; 4],
    pub delta: NnueDelta,
    pub computed_pair: [bool; 2],
}

impl AccEntry {
    pub const fn zeroed() -> Self {
        Self {
            v: [[0; MAX_H1]; 4],
            delta: NnueDelta {
                rem: [(0, 0, 0); 2],
                add: [(0, 0, 0); 2],
                rem_len: 0,
                add_len: 0,
                king_moved: 0,
            },
            computed_pair: [false, false],
        }
    }
}

pub struct AccStack {
    pub entries: [AccEntry; MAX_ACC_PLY],
}

impl AccStack {
    pub const fn zeroed() -> Self {
        Self {
            entries: [AccEntry::zeroed(); MAX_ACC_PLY],
        }
    }

    pub fn reset_root(&mut self, b: &Board) {
        if !nnue_loaded() {
            return;
        }
        self.refresh_slot(0, b);
    }

    pub fn refresh_slot(&mut self, ply: usize, b: &Board) {
        self.refresh_pair(ply, b, 0);
        self.refresh_pair(ply, b, 1);
    }

    pub fn refresh_pair(&mut self, ply: usize, b: &Board, pair: usize) {
        let net = unsafe { &*NET.get() };
        let h1 = net.h1;
        let inp = net.input;
        let e = &mut self.entries[ply];
        let (s0, s1) = if pair == 0 { (0usize, 3usize) } else { (1usize, 2usize) };

        for i in 0..h1 {
            e.v[s0][i] = net.b1.0[i];
            e.v[s1][i] = net.b1.0[h1 + i];
        }

        let w1 = &net.w1.0;
        for color in 0..2usize {
            let mut bb = b.colors[color];
            while bb != 0 {
                let sq = pop_lsb(&mut bb);
                let pc = b.mailbox[sq] as usize;
                if net.half_k && pc == KING as usize {
                    continue;
                }
                let (fw, fb) = feature_pair(net, b, color, pc, sq);
                let (i0, i1) = if pair == 0 { (fw, inp + fb) } else { (fb, inp + fw) };
                add_row_i16(&mut e.v[s0][..h1], &w1[i0 * h1..i0 * h1 + h1]);
                add_row_i16(&mut e.v[s1][..h1], &w1[i1 * h1..i1 * h1 + h1]);
            }
        }
        e.computed_pair[pair] = true;
    }

    /// Lazily resolves ONLY the 2 accumulators required for `pair` (0=White STM, 1=Black STM).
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
        let (s0, s1) = if pair == 0 { (0usize, 3usize) } else { (1usize, 2usize) };

        while p < ply {
            let next_p = p + 1;
            let d = unsafe { self.entries.get_unchecked(next_p).delta };
            let (left, right) = self.entries.split_at_mut(next_p);
            let src = &left[p].v;
            let dst = &mut right[0].v;

            if d.rem_len == 0 && d.add_len == 0 {
                dst[s0][..h1].copy_from_slice(&src[s0][..h1]);
                dst[s1][..h1].copy_from_slice(&src[s1][..h1]);
            } else if d.rem_len == 1 && d.add_len == 1 {
                let (rc, rp, rs) = d.rem[0];
                let (ac, ap, asq) = d.add[0];
                if net.half_k && rp == KING && ap == KING {
                    dst[s0][..h1].copy_from_slice(&src[s0][..h1]);
                    dst[s1][..h1].copy_from_slice(&src[s1][..h1]);
                } else {
                    let (rfw, rfb) = feature_pair(net, b, rc as usize, rp as usize, rs as usize);
                    let (afw, afb) = feature_pair(net, b, ac as usize, ap as usize, asq as usize);
                    let (r0, r1, a0, a1) = if pair == 0 {
                        (rfw, inp + rfb, afw, inp + afb)
                    } else {
                        (rfb, inp + rfw, afb, inp + afw)
                    };
                    sub_add_i16(&src[s0][..h1], &w1[r0 * h1..r0 * h1 + h1], &w1[a0 * h1..a0 * h1 + h1], &mut dst[s0][..h1]);
                    sub_add_i16(&src[s1][..h1], &w1[r1 * h1..r1 * h1 + h1], &w1[a1 * h1..a1 * h1 + h1], &mut dst[s1][..h1]);
                }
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
                    &src[s0][..h1],
                    &w1[ra0 * h1..ra0 * h1 + h1],
                    &w1[rb0 * h1..rb0 * h1 + h1],
                    &w1[a0 * h1..a0 * h1 + h1],
                    &mut dst[s0][..h1],
                );
                sub_sub_add_i16(
                    &src[s1][..h1],
                    &w1[ra1 * h1..ra1 * h1 + h1],
                    &w1[rb1 * h1..rb1 * h1 + h1],
                    &w1[a1 * h1..a1 * h1 + h1],
                    &mut dst[s1][..h1],
                );
            } else {
                // Castling (2 removes + 2 adds)
                dst[s0][..h1].copy_from_slice(&src[s0][..h1]);
                dst[s1][..h1].copy_from_slice(&src[s1][..h1]);
                for k in 0..(d.rem_len as usize) {
                    let (c, pc, sq) = d.rem[k];
                    if net.half_k && pc == KING {
                        continue;
                    }
                    let (fw, fb) = feature_pair(net, b, c as usize, pc as usize, sq as usize);
                    let (i0, i1) = if pair == 0 { (fw, inp + fb) } else { (fb, inp + fw) };
                    sub_row_i16(&mut dst[s0][..h1], &w1[i0 * h1..i0 * h1 + h1]);
                    sub_row_i16(&mut dst[s1][..h1], &w1[i1 * h1..i1 * h1 + h1]);
                }
                for k in 0..(d.add_len as usize) {
                    let (c, pc, sq) = d.add[k];
                    if net.half_k && pc == KING {
                        continue;
                    }
                    let (fw, fb) = feature_pair(net, b, c as usize, pc as usize, sq as usize);
                    let (i0, i1) = if pair == 0 { (fw, inp + fb) } else { (fb, inp + fw) };
                    add_row_i16(&mut dst[s0][..h1], &w1[i0 * h1..i0 * h1 + h1]);
                    add_row_i16(&mut dst[s1][..h1], &w1[i1 * h1..i1 * h1 + h1]);
                }
            }
            right[0].computed_pair[pair] = true;
            p = next_p;
        }
    }

    #[inline(always)]
    pub fn eval_stm(&mut self, ply: usize, b: &Board) -> i32 {
        let pair = b.stm as usize;
        self.ensure_pair(ply, b, pair);
        let net = unsafe { &*NET.get() };
        let e = unsafe { self.entries.get_unchecked(ply) };
        let (v0, v1) = if pair == 0 {
            (&e.v[0][..net.h1], &e.v[3][..net.h1])
        } else {
            (&e.v[1][..net.h1], &e.v[2][..net.h1])
        };
        eval_l23_nnz(net, v0, v1)
    }
}

pub fn eval_nnue_white_pov(b: &Board) -> i32 {
    if !nnue_loaded() {
        return 0;
    }
    let mut stack = AccStack::zeroed();
    let pair = b.stm as usize;
    stack.refresh_pair(0, b, pair);
    let cp_stm = stack.eval_stm(0, b);
    if pair == WHITE { cp_stm } else { -cp_stm }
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
        while i < n {
            let a = v128_load(ap.add(i) as *const v128);
            let b = v128_load(wp.add(i) as *const v128);
            v128_store(ap.add(i) as *mut v128, i16x8_add(a, b));
            i += 8;
        }
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        use core::arch::x86_64::*;
        let ap = acc.as_mut_ptr();
        let wp = w.as_ptr();
        let mut i = 0;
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
        all(target_arch = "x86_64", target_feature = "avx2")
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
        while i < n {
            let a = v128_load(ap.add(i) as *const v128);
            let b = v128_load(wp.add(i) as *const v128);
            v128_store(ap.add(i) as *mut v128, i16x8_sub(a, b));
            i += 8;
        }
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        use core::arch::x86_64::*;
        let ap = acc.as_mut_ptr();
        let wp = w.as_ptr();
        let mut i = 0;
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
        all(target_arch = "x86_64", target_feature = "avx2")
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
        while i < n {
            let s = v128_load(sp.add(i) as *const v128);
            let r = v128_load(rp.add(i) as *const v128);
            let a = v128_load(ap.add(i) as *const v128);
            v128_store(dp.add(i) as *mut v128, i16x8_add(i16x8_sub(s, r), a));
            i += 8;
        }
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        use core::arch::x86_64::*;
        let sp = src.as_ptr();
        let rp = w_rem.as_ptr();
        let ap = w_add.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut i = 0;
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
        all(target_arch = "x86_64", target_feature = "avx2")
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
        while i < n {
            let s = v128_load(sp.add(i) as *const v128);
            let x = i16x8_sub(s, v128_load(r0p.add(i) as *const v128));
            let y = i16x8_sub(x, v128_load(r1p.add(i) as *const v128));
            let z = i16x8_add(y, v128_load(a0p.add(i) as *const v128));
            v128_store(dp.add(i) as *mut v128, z);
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
        let dp = dst.as_mut_ptr();
        let mut i = 0;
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
        all(target_arch = "x86_64", target_feature = "avx2")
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

// ---------------------------------------------------------------------------
// Branchless SIMD NNZ Bitmask Extraction + Register-Tiled L2 + L3 Pass
// ---------------------------------------------------------------------------

/// Extracts a 64-bit mask where bit `k` is 1 iff `chunk[k] > 0` (len <= 64).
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

/// Branchless NNZ-indexed, pre-widened i32 L2 GEMV into 32 outputs in 64-input chunks.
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
