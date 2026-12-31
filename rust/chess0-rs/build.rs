use std::env;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn sparse(&mut self) -> u64 {
        self.next() & self.next() & self.next()
    }
}

fn rook_mask(sq: usize) -> u64 {
    let r = (sq / 8) as i32;
    let f = (sq % 8) as i32;
    let mut m = 0u64;
    for rr in (r + 1)..7 { m |= 1u64 << (rr * 8 + f); }
    for rr in 1..r { m |= 1u64 << (rr * 8 + f); }
    for ff in (f + 1)..7 { m |= 1u64 << (r * 8 + ff); }
    for ff in 1..f { m |= 1u64 << (r * 8 + ff); }
    m
}

fn bishop_mask(sq: usize) -> u64 {
    let r = (sq / 8) as i32;
    let f = (sq % 8) as i32;
    let mut m = 0u64;
    for (dr, df) in [(1, 1), (1, -1), (-1, 1), (-1, -1)] {
        let mut rr = r + dr;
        let mut ff = f + df;
        while rr > 0 && rr < 7 && ff > 0 && ff < 7 {
            m |= 1u64 << (rr * 8 + ff);
            rr += dr;
            ff += df;
        }
    }
    m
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

fn find_magic(sq: usize, is_rook: bool, rng: &mut SplitMix64) -> (u64, u64, u32, usize) {
    let mask = if is_rook { rook_mask(sq) } else { bishop_mask(sq) };
    let bits = mask.count_ones();
    let shift = 64 - bits;
    let n = 1usize << bits;

    let mut occs = vec![0u64; n];
    let mut atks = vec![0u64; n];
    let mut sub = 0u64;
    for i in 0..n {
        occs[i] = sub;
        atks[i] = if is_rook {
            rook_attacks_slow(sq, sub)
        } else {
            bishop_attacks_slow(sq, sub)
        };
        sub = sub.wrapping_sub(mask) & mask;
    }

    let mut used = vec![0u64; n];
    let mut epoch = vec![0u32; n];
    let mut cur_epoch = 0u32;

    loop {
        let magic = rng.sparse();
        if bits >= 7 && (mask.wrapping_mul(magic) & 0xFF00_0000_0000_0000).count_ones() < 6 {
            continue;
        }
        cur_epoch = cur_epoch.wrapping_add(1);
        if cur_epoch == 0 {
            epoch.fill(0);
            cur_epoch = 1;
        }
        let mut ok = true;
        for i in 0..n {
            let idx = (occs[i].wrapping_mul(magic) >> shift) as usize;
            if epoch[idx] != cur_epoch {
                epoch[idx] = cur_epoch;
                used[idx] = atks[i];
            } else if used[idx] != atks[i] {
                ok = false;
                break;
            }
        }
        if ok {
            return (mask, magic, shift, n);
        }
    }
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let out_dir = env::var("OUT_DIR").unwrap();
    let path = Path::new(&out_dir).join("magics.rs");
    let mut out = BufWriter::new(File::create(path).unwrap());

    let mut rng = SplitMix64(0xC0DE_5EED_2026_1231);
    let mut offset = 0usize;

    let mut rook_entries = Vec::with_capacity(64);
    for sq in 0..64 {
        let (mask, magic, shift, size) = find_magic(sq, true, &mut rng);
        rook_entries.push((mask, magic, offset, shift));
        offset += size;
    }

    let mut bishop_entries = Vec::with_capacity(64);
    for sq in 0..64 {
        let (mask, magic, shift, size) = find_magic(sq, false, &mut rng);
        bishop_entries.push((mask, magic, offset, shift));
        offset += size;
    }

    writeln!(out, "pub const ATTACK_TABLE_SIZE: usize = {};", offset).unwrap();
    writeln!(out, "pub const ROOK_MAGICS: [Magic; 64] = [").unwrap();
    for (mask, magic, off, shift) in rook_entries {
        writeln!(
            out,
            "    Magic {{ mask: 0x{:016X}, magic: 0x{:016X}, offset: {}, shift: {} }},",
            mask, magic, off, shift
        )
        .unwrap();
    }
    writeln!(out, "];").unwrap();

    writeln!(out, "pub const BISHOP_MAGICS: [Magic; 64] = [").unwrap();
    for (mask, magic, off, shift) in bishop_entries {
        writeln!(
            out,
            "    Magic {{ mask: 0x{:016X}, magic: 0x{:016X}, offset: {}, shift: {} }},",
            mask, magic, off, shift
        )
        .unwrap();
    }
    writeln!(out, "];").unwrap();
}
