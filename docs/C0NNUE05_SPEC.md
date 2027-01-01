# C0NNUE05 — Volatility-Guided Dual-Head NNUE & Dual-Net Cascade Specification

## Motivation: Out-Engineering Instead of Cloning

Standard NNUE engines (including Stockfish) predict a single static centipawn scalar $v(s)$ and apply identical search pruning, LMR, and time-management curves to every position, relying on noisy proxies (`improving`, `cutNode`, `tt_pv`).

`C0NNUE05` exploits Chess0's ~2× per-core throughput advantage (`4.46 M/s` native AVX2 / `2.03–2.41 M/s` WASM SIMD128) by adding **three tightly coupled architectural innovations**:

1. **Learned Volatility / Sharpness Head ($\sigma(s)$):** A second output neuron per material bucket trained directly on Chess0's own deep-search swing $|v_{\text{deep}}(s) - v_{\text{static}}(s)|$, computed in the **same L1 register pass** as $v(s)$ (`<6%` SIMD overhead).
2. **Direct Linear PSQT Bypass:** Per-feature `i16` Piece-Square Table weights summed incrementally into 8 phase buckets (`psqt_acc[2][8]`), capturing coarse material/piece-placement linearly so the SCReLU hidden layer (`H1 = 512..1024`) spends 100% of its capacity on king safety, pawn chains, and tactical coordination.
3. **Volatility-Gated Dual-Net Cascade (`Small 128` + `Big 1024`):** Instead of gating Big-Net evaluation purely on `|eval_small| < T` (which misses tactical sacrifices at `+350 cp`), `C0NNUE05` escalates whenever:
   $$|v_{\text{small}}(s)| < T_{\text{eval}} \quad \text{OR} \quad \sigma_{\text{small}}(s) > T_{\text{vol}}$$
   Quiet `+350 cp` endgames run at `>6 M/s` (`Small 128`), while sharp `+350 cp` attacks get full `1024`-wide positional evaluation.

---

## 1. Binary Format (`C0NNUE05`, 32-Byte Header)

All integers are little-endian. Alignment is strictly preserved for 32-byte AVX2 and 16-byte WASM SIMD128 loads.

| Offset | Type | Field | Description |
| :---: | :---: | :--- | :--- |
| `0..8` | `[u8; 8]` | `magic` | `b"C0NNUE05"` |
| `8..12` | `u32` | `inp` | Feature count (`24576` for HalfK32; `25344` for HalfK32 + 768 threat features) |
| `12..16` | `u32` | `h1` | L1 accumulator width (`128` small net, `512`–`1024` big net, multiple of 64) |
| `16..20` | `u32` | `buckets` | Material output buckets (`8`) |
| `20..22` | `i16` | `qa` | L1 quantization (`255`) |
| `22..24` | `i16` | `qb` | Output weight quantization (`64`) |
| `24..26` | `i16` | `scale` | Centipawn output scale (`400`) |
| `26..28` | `u16` | `flags` | Bit 0: `HAS_VOL_HEAD` (`1`), Bit 1: `HAS_PSQT` (`1`), Bit 2: `HAS_THREATS` |
| `28..32` | `u32` | `vol_scale` | Volatility output scale in cp (`200`) |

### Tensor Payload Order
1. `w1`: `[inp, h1]` of `i16` (clamped `|w1| <= 3.9 * QA`, zero `i16` accumulator wraparound).
2. `b1`: `[h1]` of `i16`.
3. `psqt` *(if `HAS_PSQT`)*: `[inp, buckets]` of `i16` (summed incrementally alongside `acc` in 1 SIMD vector per feature!).
4. `w2_eval`: `[buckets, 2 * h1]` of `i16` (`|w2| <= 127`, exact `i16` SCReLU dot product).
5. `b2_eval`: `[buckets]` of `i32`.
6. `w2_vol` *(if `HAS_VOL_HEAD`)*: `[buckets, 2 * h1]` of `i16` (`|w2_vol| <= 127`).
7. `b2_vol` *(if `HAS_VOL_HEAD`)*: `[buckets]` of `i32`.

---

## 2. Fused Single-Pass Dual-Head SIMD Kernel

Because `acc_us[0..h1]` and `acc_them[0..h1]` are already loaded and clamped to `c = clamp(acc, 0, QA)` in YMM / v128 registers, computing the volatility dot product reuses `c` with zero extra memory loads for `acc`:

```text
for i in (0..h1).step_by(64):
    c = min(max(load(acc + i), 0), QA)          // loaded once
    ev_sum  += madd_i16(mullo_i16(c, w_eval), c) // Head 0: centipawn eval
    vol_sum += madd_i16(mullo_i16(c, w_vol),  c) // Head 1: tactical sharpness
```

Output conversion (STM POV):
- `eval_cp = round(((ev_sum + b2_eval * QA) * scale) / (QA * QA * QB)) + psqt_diff[bucket]`
- `vol_cp  = clamp(round(((vol_sum + b2_vol * QA) * vol_scale) / (QA * QA * QB)), 0, 250)`

---

## 3. Search Modulation Hooks (`rust/chess0-rs/src/search.rs`)

Let `vol_norm = ((vol_cp - 35) / 10).clamp(-3, 5)` (negative in dead quiet positions, positive in sharp tactical storms). All three modulation weights are SPSA-tunable via `params.rs`:

1. **Reverse Futility Pruning (RFP):**
   `rfp_margin += vol_norm * params::rfp_vol_w()`
   - Quiet structure (`vol_norm = -3`): tighter margin → faster cutoffs, +2–3 plies deeper search.
   - Sharp tactics (`vol_norm = +4`): wider margin → prevents pruning winning sacrifices.
2. **Fixed-Point `1/1024`-Ply LMR:**
   `r -= vol_norm * params::lmr_vol_w()`
   - Quiet structure: extra reduction (`+0.5..+1.0` ply) on late quiet moves.
   - Sharp tactics: protects critical forcing continuations from premature reduction.
3. **Root Dynamic Time Management:**
   `vol_scale = (1.0 + (root_vol_cp - 30) * 0.003).clamp(0.85, 1.35)`
   - Automatically spends less time on quiet theoretical positions and banks extra seconds for volatile middlegame turning points.

---

## 4. Training Data (`NDD2` 40-Byte Self-Play Format) & Multi-Task Loss

Extend `chess0-cli datagen` with `--format ndd2` (40 bytes/record):
- Bytes `0..35`: Exact `NDD1` layout (`stm`, 64-nibble board, `i16 deep_cp`, `u8 wdl`).
- Bytes `36..37`: `i16 static_eval` (raw NNUE eval before search).
- Bytes `38..39`: `u16 swing_cp = (deep_cp - static_eval).abs().min(2000)`.

Joint multi-task training objective:
$$\mathcal{L} = \underbrace{\mathbb{E}\!\left[\left|\sigma\!\left(\frac{\hat{v}}{K}\right) - \left(\lambda\,\sigma\!\left(\frac{v_{\text{deep}}}{K}\right) + (1-\lambda)\,y_{\text{wdl}}\right)\right|^{2.6}\right]}_{\text{WDL-Blended Value Loss}} + \lambda_{\sigma} \cdot \underbrace{\text{SmoothL1}\!\left(\hat{\sigma}_{\text{cp}},\, \min(\text{swing\_cp},\, 250)\right)}_{\text{Auxiliary Volatility Loss}}$$

Because `w1` is shared across both heads, the volatility gradient acts as a **tactical representation regularizer** on the feature transformer—forcing L1 neurons to encode king exposure, hanging pieces, and passed-pawn races cleanly even on single-head inference.

---

## 5. Browser (`wasm32`) Dual-Net Deployment Target

- **Default Browser Net (`C0NNUE05-Small`, `HalfK32-128 + PSQT`, `~6.4 MiB`):** Fits comfortably in IndexedDB and hits **`~3.5–4.0 M/s` in WASM SIMD128** on consumer laptops.
- **Desktop / CCRL Tournament Binary (`C0NNUE05-Cascade`, `Small 128` + `Big 1024`, embedded via `--features embed-nnue`):** Targets **`3550–3650+` CCRL Blitz** (overall World Top 10–20 trajectory).
