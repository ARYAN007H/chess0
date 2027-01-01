//! Zero-overhead tunable search parameters (`#[cfg(feature = "tune")]`).
//! - Production / CCRL / WASM builds (`!tune`): every getter compiles to a `const fn` returning
//!   an immediate constant — 0 runtime overhead, 0 bytes in `.bss`, 100% LLVM constant-folded.
//! - SPSA tuning builds (`--features tune`): exposes every parameter as an atomic UCI spin option
//!   (`setoption name Tune_<name> value <val>`) and dumps an exact JSON manifest via
//!   `chess0-cli spsa-params` for `training/spsa_tune.py`.

#[cfg(feature = "tune")]
use core::sync::atomic::{AtomicU32, Ordering};

#[cfg(feature = "tune")]
static LMR_EPOCH: AtomicU32 = AtomicU32::new(1);

#[inline(always)]
pub fn lmr_epoch() -> u32 {
    #[cfg(feature = "tune")]
    {
        LMR_EPOCH.load(Ordering::Relaxed)
    }
    #[cfg(not(feature = "tune"))]
    {
        1
    }
}

macro_rules! define_tunable_params {
    (
        $(
            $fn_name:ident, $uci_name:literal, $default:expr, $min:expr, $max:expr, $c_end:expr, $is_lmr:expr
        );* $(;)?
    ) => {
        $(
            #[cfg(feature = "tune")]
            mod $fn_name {
                use core::sync::atomic::AtomicI32;
                pub static VAL: AtomicI32 = AtomicI32::new($default);
            }

            #[inline(always)]
            pub fn $fn_name() -> i32 {
                #[cfg(feature = "tune")]
                {
                    $fn_name::VAL.load(Ordering::Relaxed)
                }
                #[cfg(not(feature = "tune"))]
                {
                    $default
                }
            }
        )*

        #[cfg(all(feature = "tune", not(target_arch = "wasm32")))]
        pub fn set_param(name_lower: &str, val: i32) -> bool {
            let trimmed = name_lower.strip_prefix("tune_").unwrap_or(name_lower);
            $(
                if trimmed == $uci_name {
                    let clamped = val.clamp($min, $max);
                    $fn_name::VAL.store(clamped, Ordering::Relaxed);
                    if $is_lmr {
                        LMR_EPOCH.fetch_add(1, Ordering::Relaxed);
                    }
                    return true;
                }
            )*
            false
        }

        #[cfg(all(feature = "tune", not(target_arch = "wasm32")))]
        pub fn uci_options_lines() -> Vec<String> {
            vec![
                $(
                    format!(
                        "option name Tune_{} type spin default {} min {} max {}",
                        $uci_name, $default, $min, $max
                    ),
                )*
            ]
        }

        #[cfg(all(feature = "tune", not(target_arch = "wasm32")))]
        pub fn spsa_manifest_json() -> String {
            let entries: Vec<String> = vec![
                $(
                    format!(
                        "  {{\"name\": \"{}\", \"uci\": \"Tune_{}\", \"default\": {}, \"min\": {}, \"max\": {}, \"c_end\": {}}}",
                        $uci_name, $uci_name, $default, $min, $max, $c_end
                    ),
                )*
            ];
            format!("[\n{}\n]", entries.join(",\n"))
        }
    };
}

define_tunable_params! {
    rfp_imp,            "rfp_imp",            54,   30,   120,   8,   false;
    rfp_nonimp,         "rfp_nonimp",        100,   40,   150,  10,   false;
    rfp_ttpv,           "rfp_ttpv",           31,    0,    80,   8,   false;
    razor_mult,         "razor_mult",        192,   80,   320,  20,   false;
    nmp_eval_div,       "nmp_eval_div",      168,   80,   350,  20,   false;
    probcut_margin,     "probcut_margin",    196,   90,   320,  20,   false;
    sing_beta_mult_x10, "sing_beta_mult_x10", 19,   10,    45,   3,   false;
    sing_dext_margin,   "sing_dext_margin",   27,    5,    80,   8,   false;
    fut_base,           "fut_base",           22,  -80,   120,  15,   false;
    fut_lin,            "fut_lin",           114,   55,   170,  12,   false;
    fut_quad,           "fut_quad",            3,    0,    30,   4,   false;
    hist_prune_mult,    "hist_prune_mult",  1898,  512,  5000, 250,   false;
    see_quiet_mult,     "see_quiet_mult",     22,    5,    45,   4,   false;
    lmr_base,           "lmr_base",          786,  200,  1400,  60,   true;
    lmr_div,            "lmr_div",          2500, 1400,  3400, 120,   true;
    lmr_ttpv,           "lmr_ttpv",         1061,    0,  1600, 100,   false;
    lmr_pv,             "lmr_pv",            130,    0,  1200, 100,   false;
    lmr_cut,            "lmr_cut",          1039,  256,  2048, 120,   false;
    lmr_nonimp,         "lmr_nonimp",       1126,    0,  1600, 100,   false;
    lmr_ttcap,          "lmr_ttcap",        1159,    0,  1600, 100,   false;
    lmr_hist_div,       "lmr_hist_div",     6740, 2500, 14000, 600,   false;
    lmr_cap_hist_div,   "lmr_cap_hist_div", 4719, 2000, 12000, 600,   false;
    lmr_deeper_margin,  "lmr_deeper_margin",  56,   15,   120,  10,   false;
    corr_pawn_w,        "corr_pawn_w",        96,   32,   256,  16,   false;
    corr_np_w,          "corr_np_w",          76,   16,   192,  12,   false;
    corr_minor_w,       "corr_minor_w",       61,   16,   192,  12,   false;
    corr_major_w,       "corr_major_w",       66,   16,   192,  12,   false;
    corr_cont_w,        "corr_cont_w",        62,   16,   192,  12,   false;
    tm_node_base,       "tm_node_base",      165,  110,   220,  10,   false;
    tm_node_slope,      "tm_node_slope",     113,   40,   160,  10,   false;
    tm_drop_scale,      "tm_drop_scale",      39,   10,   100,   6,   false;
    asp_delta,          "asp_delta",          20,    8,    40,   3,   false;
    rfp_vol_w,          "rfp_vol_w",          10,    0,    40,   4,   false;
    lmr_vol_w,          "lmr_vol_w",         128,    0,   512,  32,   false;
    tm_vol_w,           "tm_vol_w",           30,    0,   100,   8,   false;
}
