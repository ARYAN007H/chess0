pub struct ZobristKeys {
    pub piece: [[[u64; 64]; 6]; 2],
    pub castling: [u64; 16],
    pub ep: [u64; 8],
    pub side: u64,
}

const fn splitmix64(mut x: u64) -> (u64, u64) {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (x, z ^ (z >> 31))
}

const fn build_zobrist() -> ZobristKeys {
    let mut state = 0x5A17_C0DE_BEEF_CAFEu64;
    let mut piece = [[[0u64; 64]; 6]; 2];
    let mut c = 0;
    while c < 2 {
        let mut p = 0;
        while p < 6 {
            let mut s = 0;
            while s < 64 {
                let (ns, v) = splitmix64(state);
                state = ns;
                piece[c][p][s] = v;
                s += 1;
            }
            p += 1;
        }
        c += 1;
    }
    let mut castling = [0u64; 16];
    let mut i = 0;
    while i < 16 {
        let (ns, v) = splitmix64(state);
        state = ns;
        castling[i] = v;
        i += 1;
    }
    let mut ep = [0u64; 8];
    let mut f = 0;
    while f < 8 {
        let (ns, v) = splitmix64(state);
        state = ns;
        ep[f] = v;
        f += 1;
    }
    let (_, side) = splitmix64(state);
    ZobristKeys {
        piece,
        castling,
        ep,
        side,
    }
}

pub static ZOBRIST: ZobristKeys = build_zobrist();
