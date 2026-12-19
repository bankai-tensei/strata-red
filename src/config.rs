//! Model hyperparameters read from GGUF metadata, plus the per-architecture table.

use crate::gguf::Gguf;
use anyhow::{Context, bail, ensure};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerKind { Delta, Attn }

/// The FFN half of a layer. Models with per-layer FFN arrays (nemochonk) can have layers without one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FfnKind { None, Dense, Moe }

/// Where the router's selection bias (`exp_probs_b.bias`) is added before the top-k: to the gate activations
/// (`score`, e.g. sigmoid outputs) or to the raw router logits (`logit`). The weights always use the unbiased scores.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouterBias { None, Score, Logit }

/// Standalone EAGLE3 1-layer draft head parameters.
#[derive(Clone, Debug)]
pub struct Eagle3Config {
    pub extract_layers: [usize; 3],
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_rot: usize,
    pub rope_base: f32,
    pub eps: f32,
    pub draft_vocab: usize,
    pub norm_before_residual: bool,
    pub rope_neox: bool,
    pub d2t: Vec<i32>,
}

/// Standalone DFlash parallel block-diffusion draft model parameters.
#[derive(Clone, Debug)]
pub struct DFlashConfig {
    pub target_layer_ids: Vec<usize>,
    pub block_size: usize,
    pub mask_token_id: u32,
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_rot: usize,
    pub rope_base: f32,
    pub eps: f32,
    pub sliding_window: usize,
    pub layer_swa: Vec<bool>,
    pub input_embedding_scale: f32,
    pub output_multiplier: f32,
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub sample_from_anchor: bool,
}

impl DFlashConfig {
    pub fn is_dflash2(&self) -> bool { self.selector_rank > 0 }
}

/// What differs between the supported architectures; everything else comes from GGUF metadata.
struct Arch {
    /// DeltaNet layers with full attention every `full_attention_interval` layers; otherwise all attention.
    hybrid: bool,
    /// `attn_q` is [query | sigmoid output gate] per head (2 * head_dim wide).
    q_gate: bool,
    /// DeltaNet value head h reads key head h / (nv / nk) (llama.cpp qwen3next), not h % nk.
    k_interleave: bool,
    /// Canonical tensor suffix to this architecture's suffix.
    aliases: &'static [(&'static str, &'static str)],
    /// `attention.head_count_kv`, `feed_forward_length`, `expert_feed_forward_length` and `expert_used_count` may
    /// be per-layer arrays (elsewhere they must be scalars: an array reads as 0, as before).
    per_layer: bool,
}

fn arch(name: &str) -> Option<Arch> {
    const FFN_NORM: &[(&str, &str)] = &[("post_attention_norm.weight", "ffn_norm.weight")];
    // NemoChonk names its DeltaProduct out projection like attention's and keeps `.weight` on `ssm_a`.
    const NEMOCHONK: &[(&str, &str)] = &[("ssm_out.weight", "attn_output.weight"), ("ssm_a", "ssm_a.weight")];
    const SENSENOVA_LOOP: &[(&str, &str)] = &[
        ("mhc_attn.weight", "hc_attn_fn.weight"),
        ("mhc_attn.bias", "hc_attn_fn.bias"),
        ("mhc_ffn.weight", "hc_ffn_fn.weight"),
        ("mhc_ffn.bias", "hc_ffn_fn.bias"),
    ];
    Some(match name {
        "qwen35" | "qwen35moe" => Arch { hybrid: true, q_gate: true, k_interleave: false, aliases: &[], per_layer: false },
        // SenseNova-Loop: Qwen3.5 hybrid DeltaNet/Attn with shared-weight looped middle layers and mHC Sinkhorn routing.
        "sensenova_loop" => Arch { hybrid: true, q_gate: true, k_interleave: false, aliases: SENSENOVA_LOOP, per_layer: false },
        // Qwen3.8-Flash-Next: qwen35-style DeltaNet pairing, plus hyper-connections and PLE read from metadata.
        "qwen4exp" => Arch { hybrid: true, q_gate: true, k_interleave: false, aliases: &[], per_layer: false },
        "qwen3next" => Arch { hybrid: true, q_gate: true, k_interleave: true, aliases: &[], per_layer: false },
        // Mistral NemoChonk: Gated DeltaProduct / NoPE MQA + DSA hybrid with static hyper-connections and a latent
        // shortcut MoE; the layer map comes from the per-layer head_count_kv / FFN arrays.
        "nemochonk" => Arch { hybrid: true, q_gate: false, k_interleave: false, aliases: NEMOCHONK, per_layer: true },
        // Recursive Flint: Qwen-style attention with sliding windows, per-head QK norms and attention sinks.
        "flint" => Arch { hybrid: false, q_gate: false, k_interleave: false, aliases: FFN_NORM, per_layer: false },
        "qwen3" | "qwen3moe" | "minicpm5_moe" => Arch { hybrid: false, q_gate: false, k_interleave: false, aliases: FFN_NORM, per_layer: false },
        _ => return None,
    })
}

/// `prism.hadamard.*`: matrices stored as `W diag(s) H^T` over blocks of `block` input columns (H the normalized
/// Sylvester-Walsh-Hadamard matrix, s a vector of +1 and -1), so their input x has to become `H (s x)` first.
/// agentionai's Gyro files rotate only the routed experts: the layer input before gate and up, the SwiGLU output
/// before down; the router and the shared expert see the unrotated values. PrismML's Ternary Bonsai files (`dense`)
/// rotate every matrix but `ssm_alpha` / `ssm_beta` and the output head (tied or not), and store the token embedding
/// rotated (a looked-up row z becomes `s (H z)`); with `gdn_v_grouped` the input of `ssm_out` is first reordered from
/// the tiled value-head order [hd, nk, rep] to the grouped one [hd, rep, nk].
#[derive(Clone)]
pub struct Hadamard { pub block: usize, signs: Vec<Vec<f32>>, pub dense: bool, gdn_v_grouped: bool }

impl std::fmt::Debug for Hadamard {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "Hadamard {{ block: {}, widths: {:?}, dense: {} }}", self.block, self.signs.iter().map(|s| s.len()).collect::<Vec<_>>(), self.dense)
    }
}

impl Hadamard {
    fn from_gguf(g: &Gguf) -> anyhow::Result<Option<Hadamard>> {
        use crate::gguf::Value;
        let key = |k: &str| g.meta.get(&format!("prism.hadamard.{k}"));
        let Some(version) = key("version") else { return Ok(None) };
        let text = |k: &str| key(k).and_then(|v| v.as_str()).unwrap_or("");
        let arr = |k: &str| key(k).and_then(|v| v.as_arr()).unwrap_or(&[]);
        let flag = |k: &str| key(k).is_some_and(|v| matches!(v, Value::Bool(true)));
        let block = key("block_size").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let tied = flag("tied_output");
        anyhow::ensure!(matches!(version.as_u64(), Some(1 | 2)) && (version.as_u64() == Some(2)) == tied
            && text("transform") == "normalized-sylvester-walsh-hadamard" && text("axis") == "input-last-dimension"
            && block > 1 && block.is_power_of_two(),
            "unsupported prism.hadamard metadata (version {version:?}, tied_output {tied}, transform {:?}, axis {:?}, block_size {block})", text("transform"), text("axis"));
        let mut named: Vec<&str> = arr("weight_names").iter().filter_map(|v| v.as_str()).collect();
        named.sort_unstable();
        let inverse: Vec<&str> = arr("inverse_weight_names").iter().filter_map(|v| v.as_str()).collect();
        let routed = |n: &str| ["gate", "up", "down"].iter().any(|r| n.ends_with(&format!(".ffn_{r}_exps.weight")));
        // Every matrix that llama.cpp's loader lets a file rotate (it only rotates inputs of the plain matmul path).
        const KINDS: [&str; 10] = ["attn_q", "attn_k", "attn_v", "attn_qkv", "attn_gate", "attn_output", "ffn_gate", "ffn_up", "ffn_down", "ssm_out"];
        let foldable = |n: &str| n == "output.weight" || n.starts_with("blk.") && KINDS.iter().any(|k| n.ends_with(&format!(".{k}.weight")));
        let mut want: Vec<&str> = g.tensors.keys().map(|n| n.as_str()).filter(|n| routed(n)).collect();
        let dense = !inverse.is_empty();
        if dense {
            // ponytail: all of a dense file rotated or none (true for the Bonsai files); a per-tensor table if a file
            // ever mixes, and the MoE shared expert / router rules if a rotated dense file has experts. The one
            // exception is the MTP draft block (the last nextn_predict_layers blocks): Ternary Bonsai 2.5's -mtp files
            // store it plain (Q4_0 beside the ternary trunk), and the forward runs it without the rotation.
            anyhow::ensure!(inverse == ["token_embd.weight"] && want.is_empty(), "unsupported prism.hadamard.inverse_weight_names {inverse:?} (only token_embd.weight of a dense model)");
            let arch = g.meta.get("general.architecture").and_then(|v| v.as_str()).unwrap_or("");
            let meta_n = |k: &str| g.meta.get(&format!("{arch}.{k}")).and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let nextn = meta_n("nextn_predict_layers");
            let first_draft = if nextn > 0 { meta_n("block_count").saturating_sub(nextn) } else { usize::MAX };
            let draft = |n: &str| n.strip_prefix("blk.").and_then(|r| r.split('.').next()?.parse::<usize>().ok()).is_some_and(|b| b >= first_draft);
            anyhow::ensure!(!named.iter().any(|n| draft(n)), "prism.hadamard.weight_names lists matrices of the MTP draft block: only a plain draft block is supported");
            want = g.tensors.keys().map(|n| n.as_str()).filter(|n| foldable(n) && !draft(n)).collect();
        } else {
            anyhow::ensure!(!tied, "prism.hadamard.tied_output needs a rotated token_embd.weight");
        }
        want.sort_unstable();
        anyhow::ensure!(named == want, "prism.hadamard.weight_names lists {} tensors, the file has {} {}: only files with all of them rotated are supported",
            named.len(), want.len(), if dense { "rotatable matrices" } else { "routed expert tensors" });
        anyhow::ensure!(!tied || !g.tensors.contains_key("output.weight"), "prism.hadamard.tied_output with an output.weight");
        let mut widths: Vec<usize> = want.iter().chain(&inverse).map(|n| g.tensors[*n].dims[0] as usize).collect();
        widths.sort_unstable();
        widths.dedup();
        anyhow::ensure!(widths.iter().all(|w| w % block == 0), "prism.hadamard.block_size {block} does not divide the input widths {widths:?}");
        let signs = match text("sign_mode") {
            "identity" => widths.iter().map(|&w| vec![1f32; w]).collect(),
            "explicit" => {
                let sw: Vec<usize> = arr("sign_widths").iter().filter_map(|v| v.as_u64()).map(|v| v as usize).collect();
                let sv: Vec<f32> = arr("sign_values").iter().map(|v| match *v {
                    Value::I8(v) => v as f32, Value::I16(v) => v as f32, Value::I32(v) => v as f32, Value::I64(v) => v as f32,
                    _ => v.as_f32().unwrap_or(0.0),
                }).collect();
                anyhow::ensure!(sw.iter().sum::<usize>() == sv.len() && sv.iter().all(|v| v.abs() == 1.0), "prism.hadamard sign_widths / sign_values are inconsistent");
                let mut at = 0;
                let all: Vec<Vec<f32>> = sw.iter().map(|&w| { at += w; sv[at - w..at].to_vec() }).collect();
                anyhow::ensure!(widths.iter().all(|w| all.iter().any(|s| s.len() == *w)), "prism.hadamard has no sign vector for one of the widths {widths:?}");
                all
            }
            mode => bail!("unsupported prism.hadamard.sign_mode {mode:?}"),
        };
        Ok(Some(Hadamard { block, signs, dense, gdn_v_grouped: flag("gdn_v_grouped") }))
    }

    /// The input of `ssm_out` (value heads in the tiled order of `nk` key heads, `nv` value heads of `hd` values)
    /// becomes `H (s x)`, first regrouped when the file says so.
    pub fn rotate_ssm_out(&self, x: &mut [f32], nk: usize, nv: usize) {
        if let Some(p) = self.ssm_out_perm(x.len(), nk, nv) {
            let y = x.to_vec();
            for (o, &i) in x.iter_mut().zip(&p) { *o = y[i as usize]; }
        }
        self.rotate(x);
    }

    /// Where entry j of the regrouped `ssm_out` input comes from (`None`: no reorder). The tiled order has entry
    /// h + hd (k + nk r), the grouped one h + hd (r + rep k).
    pub fn ssm_out_perm(&self, n: usize, nk: usize, nv: usize) -> Option<Vec<u32>> {
        let rep = nv / nk;
        if !self.gdn_v_grouped || rep <= 1 { return None; }
        let hd = n / nv;
        Some((0..n).map(|j| { let (h, r, k) = (j % hd, j / hd % rep, j / hd / rep); (h + hd * (k + nk * r)) as u32 }).collect())
    }

    /// The signs for an input of `n` values.
    pub fn signs(&self, n: usize) -> &[f32] {
        self.signs.iter().find(|s| s.len() == n).unwrap_or_else(|| panic!("no prism.hadamard signs for width {n}"))
    }

    /// `x` becomes `H (s x)`, block by block.
    pub fn rotate(&self, x: &mut [f32]) {
        let signs = self.signs(x.len());
        for (v, s) in x.iter_mut().zip(signs) { *v *= s; }
        Self::fwht(x, self.block);
    }

    /// `x` becomes `H x` per `block` values: the fast Walsh-Hadamard transform in natural (Sylvester) order, where
    /// entry (r, c) of H is (-1)^popcount(r & c) / sqrt(block).
    fn fwht(x: &mut [f32], block: usize) {
        let scale = 1.0 / (block as f32).sqrt();
        for v in x.chunks_exact_mut(block) {
            let mut len = 1;
            while len < block {
                for i in (0..block).step_by(2 * len) {
                    for j in i..i + len { let (a, c) = (v[j], v[j + len]); v[j] = a + c; v[j + len] = a - c; }
                }
                len *= 2;
            }
            for a in v { *a *= scale; }
        }
    }

    pub fn rotated(&self, x: &[f32]) -> Vec<f32> { let mut y = x.to_vec(); self.rotate(&mut y); y }

    /// The inverse of `rotate`: H is its own inverse, so `x` becomes `s (H x)`.
    pub fn unrotate(&self, x: &mut [f32]) {
        let signs = self.signs(x.len());
        Self::fwht(x, self.block);
        for (v, s) in x.iter_mut().zip(signs) { *v *= s; }
    }
}

#[test]
fn hadamard_rotation_is_the_matrix_product() {
    let h = Hadamard { block: 8, signs: vec![(0..16).map(|i| if i % 3 == 0 { -1.0 } else { 1.0 }).collect()], dense: true, gdn_v_grouped: true };
    let x: Vec<f32> = (0..16).map(|i| (i * i) as f32 - 20.0).collect();
    let y = h.rotated(&x);
    for r in 0..16 {
        let want: f32 = (0..8).map(|c| { let i: usize = r / 8 * 8 + c; (if (r % 8 & c as usize).count_ones() % 2 == 1 { -1.0 } else { 1.0 }) * h.signs(16)[i] * x[i] }).sum::<f32>() / 8f32.sqrt();
        assert!((y[r] - want).abs() < 1e-4, "{r}: {} vs {want}", y[r]);
    }
    let mut back = y;
    h.unrotate(&mut back);
    assert!(back.iter().zip(&x).all(|(a, b)| (a - b).abs() < 1e-4), "unrotate: {back:?} vs {x:?}");
}

#[test]
fn hadamard_ssm_out_regroups_the_value_heads() {
    // 2 key heads, 4 value heads of 2 values: tiled order is (k, r) = (0,0) (1,0) (0,1) (1,1), grouped (0,0) (0,1) (1,0) (1,1).
    let h = Hadamard { block: 8, signs: vec![vec![1.0; 8]], dense: true, gdn_v_grouped: true };
    assert_eq!(h.ssm_out_perm(8, 2, 4).unwrap(), [0, 1, 4, 5, 2, 3, 6, 7]);
    assert!(h.ssm_out_perm(8, 4, 4).is_none());
}

/// A dense rotated file with an MTP draft block (Ternary Bonsai 2.5 `-mtp`): the trunk's matrices are listed, the
/// draft block's are not. Without `nextn_predict_layers` that block is trunk and the list is short; a list that names
/// the draft block is refused, since the forward runs it plain.
#[test]
fn hadamard_dense_draft_block_is_plain() {
    let mats = ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"];
    let write = |tag: &str, nextn: u32, listed: &[String]| -> std::path::PathBuf {
        let s = |b: &mut Vec<u8>, v: &str| { b.extend((v.len() as u64).to_le_bytes()); b.extend(v.as_bytes()); };
        let st = |v: &str| { let mut p = Vec::new(); s(&mut p, v); p };
        let strs = |vs: &[String]| { let mut p = 8u32.to_le_bytes().to_vec(); p.extend((vs.len() as u64).to_le_bytes()); for v in vs { s(&mut p, v); } p };
        let (mut kv, mut n_kv) = (Vec::new(), 0u64);
        let mut put = |k: &str, t: u32, p: Vec<u8>| { s(&mut kv, k); kv.extend(t.to_le_bytes()); kv.extend(p); n_kv += 1; };
        put("general.architecture", 8, st("qwen3"));
        put("qwen3.block_count", 4, 2u32.to_le_bytes().to_vec());
        put("qwen3.nextn_predict_layers", 4, nextn.to_le_bytes().to_vec());
        put("prism.hadamard.version", 4, 1u32.to_le_bytes().to_vec());
        put("prism.hadamard.transform", 8, st("normalized-sylvester-walsh-hadamard"));
        put("prism.hadamard.axis", 8, st("input-last-dimension"));
        put("prism.hadamard.block_size", 4, 8u32.to_le_bytes().to_vec());
        put("prism.hadamard.sign_mode", 8, st("identity"));
        put("prism.hadamard.weight_names", 9, strs(listed));
        put("prism.hadamard.inverse_weight_names", 9, strs(&["token_embd.weight".to_string()]));
        let names: Vec<String> = ["token_embd.weight", "output.weight"].map(String::from).into_iter()
            .chain((0..2).flat_map(|b| mats.map(|m| format!("blk.{b}.{m}.weight")))).collect();
        let mut g = b"GGUF".to_vec();
        g.extend(3u32.to_le_bytes());
        g.extend((names.len() as u64).to_le_bytes());
        g.extend(n_kv.to_le_bytes());
        g.extend(kv);
        for (i, n) in names.iter().enumerate() {
            s(&mut g, n);
            g.extend(2u32.to_le_bytes());
            for d in [16u64, 16] { g.extend(d.to_le_bytes()); }
            g.extend(0u32.to_le_bytes());
            g.extend((i as u64 * 1024).to_le_bytes());
        }
        while g.len() % 32 != 0 { g.push(0); }
        g.resize(g.len() + names.len() * 1024, 0);
        let p = std::env::temp_dir().join(format!("strata-hadamard-draft-{tag}-{}.gguf", std::process::id()));
        std::fs::write(&p, g).unwrap();
        p
    };
    let check = |p: std::path::PathBuf| { let r = Hadamard::from_gguf(&crate::gguf::Gguf::open(&p).unwrap()).map(|h| h.is_some()); std::fs::remove_file(&p).ok(); r };
    let trunk: Vec<String> = std::iter::once("output.weight".to_string()).chain(mats.map(|m| format!("blk.0.{m}.weight"))).collect();
    assert!(check(write("plain", 1, &trunk)).unwrap());
    let e = check(write("no-nextn", 0, &trunk)).unwrap_err().to_string();
    assert!(e.contains("lists 8 tensors, the file has 15"), "{e}");
    let all: Vec<String> = trunk.iter().cloned().chain(mats.map(|m| format!("blk.1.{m}.weight"))).collect();
    let e = check(write("listed", 1, &all)).unwrap_err().to_string();
    assert!(e.contains("MTP draft block"), "{e}");
}

#[derive(Clone, Debug)]
pub struct ModelConfig {
    pub arch: String,
    pub n_layer: usize,
    pub n_nextn: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_rot: usize,
    /// Qwen3-VL/3.5 M-RoPE section sizes (sum = `n_rot/2`); `None` uses 1-D RoPE.
    pub mrope_sections: Option<[usize; 4]>,
    pub rope_base: f32,
    pub eps: f32,
    pub n_vocab: usize,
    /// Dense FFN size (0 for MoE).
    pub n_ff: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff_exp: usize,
    pub n_ff_shexp: usize,
    /// Leading layers with a dense FFN; the rest are MoE (0 when the whole model is MoE).
    pub n_dense: usize,
    /// 0 = no extra scale.
    pub expert_weights_scale: f32,
    /// Router activation is sigmoid (Flint) instead of softmax.
    pub router_sigmoid: bool,
    /// The rotation of the routed experts' inputs (Gyro files), if the file asks for one.
    pub hadamard: Option<Hadamard>,
    /// Sliding-window width for the layers flagged in `swa` (0 = all layers are dense).
    pub n_swa: usize,
    /// Per-layer sliding-window attention (Flint). Empty for architectures without it.
    pub swa: Vec<bool>,
    /// Per-layer RoPE; Flint's full-attention layers use no positional encoding.
    pub rope_layer: Vec<bool>,
    /// Per-head learned attention sinks (`blk.N.attn_sinks.weight`).
    pub attn_sinks: bool,
    /// DeltaNet sizes, 0 without DeltaNet layers.
    pub ssm_d_inner: usize,
    pub ssm_d_state: usize,
    pub ssm_n_group: usize,
    pub ssm_dt_rank: usize,
    pub ssm_conv: usize,
    /// Hyper-connection residual streams and their low rank (qwen4exp; 0 = plain residual).
    pub hc_n: usize,
    pub hc_rank: usize,
    /// SenseNova-Loop manifold-constrained hyper-connection (mHC) stream count (0 = none) and per-layer phase flags
    /// (`0` = plain, `1` = enter, `4` = carry, `2` = leave, `3` = enter+leave).
    pub mhc_streams: usize,
    pub mhc_layer_kinds: Vec<u8>,
    /// Physical weight layer index for each virtual execution layer `0..n_layer` (`phys_layer[il] == il` unless looped).
    pub phys_layer: Vec<usize>,
    /// Per-layer (n-gram) embedding width (qwen4exp; 0 = none).
    pub n_embd_ple: usize,
    /// QSA sparse attention indexer (qwen4exp): heads, head size, and the number of cells kept per row
    /// (0 = dense attention).
    pub idx_n_head: usize,
    pub idx_head_dim: usize,
    pub idx_top_k: usize,
    /// Mixer of each main layer (MTP layers are attention).
    pub layers: Vec<LayerKind>,
    /// Per-layer values of keys that may be arrays (`attention.head_count_kv`, `feed_forward_length`,
    /// `expert_feed_forward_length`, `expert_used_count`), one entry per block including MTP blocks. Empty when the
    /// key is a scalar; the scalar fields (`n_head_kv`, `n_ff`, ...) then hold the value, else the largest entry.
    pub n_head_kv_layer: Vec<usize>,
    pub n_ff_layer: Vec<usize>,
    pub n_ff_exp_layer: Vec<usize>,
    pub n_expert_used_layer: Vec<usize>,
    /// FFN kind of each block, from the per-layer FFN arrays (empty: dense before `n_dense`, MoE after).
    pub ffn_kinds: Vec<FfnKind>,
    /// Ungated FFNs with the clamped squared ReLU `relu(c tanh(x / c))^2` (c = this; nemochonk 16) for the dense
    /// FFN, the routed and the shared experts; 0 = SwiGLU with a gate matrix.
    pub relu2_clamp: f32,
    /// DeltaNet updates per token (Gated DeltaProduct's Householder count; 1 = Gated DeltaNet). With more than one,
    /// the k / v / beta rows are step-major ([step][head][dim]), the decay is applied once before the first update
    /// and the query is read once after the last.
    pub ssm_steps: usize,
    /// q, k and v of the DeltaNet layers are separate matrices (`attn_q`, `attn_k`, `attn_v`) instead of
    /// `attn_qkv`; their outputs are concatenated in that order before the conv.
    pub ssm_split_qkv: bool,
    /// The DeltaNet output is gated before the per-head RMSNorm (`rmsnorm(o * silu(z)) * w`, with one weight per
    /// value channel of every head, `ssm_norm` d_inner wide) instead of `rmsnorm(o) * w[dv] * act(z)`.
    pub ssm_gate_first: bool,
    /// Epsilon of the DeltaNet q / k L2 norms.
    pub ssm_l2_eps: f32,
    /// Static hyper-connections (nemochonk): `hc_n` residual streams mixed with fixed, already activated
    /// `hc_{attn,ffn}_{read,write,mix}` weights; `hc_head_read` before `output_norm`. The dynamic qwen4exp kind
    /// (`hc_rank`, `*_down` / `*_up` matrices) is the other meaning of `hc_n > 0`.
    pub hc_static: bool,
    /// Latent MoE width: the routed experts run in a `moe_latent`-wide space between `ffn_latent_down` and
    /// `ffn_latent_up`, with `ffn_routed_norm` on their weighted sum (0 = experts read and write `n_embd`).
    pub moe_latent: usize,
    /// The router and `ffn_latent_down` read the shortcut `rmsnorm(read(hc_moe_read); ffn_pre_exp_norm)`, taken
    /// from the streams before the mixer wrote; the shared expert reads the usual post-mixer FFN input.
    pub moe_shortcut: bool,
    /// Selection bias of the router (MiniCPM5 keeps its own path and leaves this `None`).
    pub router_bias: RouterBias,
    /// Attention q / k RMSNorms (`attn_q_norm`, `attn_k_norm`); MiniCPM5 and nemochonk have none.
    pub attn_qk_norm: bool,
    /// DeepSeek-style lightning indexer (nemochonk DSA): per-token LayerNormed keys, `idx_n_head` relu scores
    /// weighted by `indexer.proj`, top `idx_top_k` cells. Dense while a row sees at most `idx_top_k` cells.
    pub idx_dsa: bool,
    /// LayerNorm epsilon (`attention.layer_norm_epsilon`; the DSA indexer norms), 0 when absent.
    pub ln_eps: f32,
    pub q_gate: bool,
    pub k_interleave: bool,
    pub aliases: &'static [(&'static str, &'static str)],
    pub eagle3: Option<Eagle3Config>,
    pub dflash: Option<DFlashConfig>,
}

/// Architectures with their own forward and server outside `ModelConfig` (`src/main.rs` dispatches on them).
pub const OWN_ARCHS: [&str; 9] = ["gemma4", "glm5-next", "deepseek41", crate::hy4::ARCH, crate::kolibri::ARCH, crate::gigachat4::ARCH, crate::inkling2::ARCH, crate::inkling2::ARCH_RUNS, crate::raon::ARCH];

impl ModelConfig {
    pub fn from_gguf(g: &Gguf) -> anyhow::Result<ModelConfig> {
        let arch = g.get("general.architecture")?.as_str().context("general.architecture")?.to_string();
        let Some(a) = self::arch(&arch) else {
            ensure!(!OWN_ARCHS.contains(&arch.as_str()), "'{arch}' models run with chat, generate, bench and serve only");
            bail!("unsupported architecture '{arch}' (supported: qwen3, qwen3moe, qwen3next, qwen35, qwen35moe, qwen4exp, flint, sensenova_loop, minicpm5_moe)")
        };
        let opt = |k: &str| g.meta.get(&format!("{arch}.{k}")).and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let req = |k: &str| -> anyhow::Result<usize> {
            let key = format!("{arch}.{k}");
            Ok(g.get(&key)?.as_u64().with_context(|| format!("{key}: not an integer"))? as usize)
        };
        let f = |k: &str| g.meta.get(&format!("{arch}.{k}")).and_then(|v| v.as_f32());
        let n_nextn = opt("nextn_predict_layers");
        let n_layer = req("block_count")? - n_nextn;
        let flags = |k: &str| -> anyhow::Result<Option<Vec<bool>>> {
            let key = format!("{arch}.{k}");
            let Some(v) = g.meta.get(&key) else { return Ok(None) };
            let a = v.as_arr().with_context(|| format!("{key}: not an array"))?;
            anyhow::ensure!(a.len() >= n_layer, "{key} has {} entries for {n_layer} layers", a.len());
            Ok(Some(a[..n_layer].iter().map(|v| match v {
                crate::gguf::Value::Bool(b) => *b,
                _ => v.as_u64().unwrap_or(0) != 0,
            }).collect()))
        };
        // A key that is an integer per block (llama.cpp `get_key_or_arr`): None for a scalar or a missing key.
        let per_layer = |k: &str| -> anyhow::Result<Option<Vec<usize>>> {
            if !a.per_layer { return Ok(None); }
            let key = format!("{arch}.{k}");
            let Some(a) = g.meta.get(&key).and_then(|v| v.as_arr()) else { return Ok(None) };
            anyhow::ensure!(a.len() >= n_layer, "{key} has {} entries for {n_layer} layers", a.len());
            a.iter().map(|v| v.as_u64().map(|v| v as usize).with_context(|| format!("{key}: not an integer"))).collect::<anyhow::Result<Vec<_>>>().map(Some)
        };
        let n_head_kv_layer = per_layer("attention.head_count_kv")?.unwrap_or_default();
        let n_ff_layer = per_layer("feed_forward_length")?.unwrap_or_default();
        let n_ff_exp_layer = per_layer("expert_feed_forward_length")?.unwrap_or_default();
        let n_expert_used_layer = per_layer("expert_used_count")?.unwrap_or_default();
        // The scalar value of a key that may be an array: its largest entry (the buffer size every layer fits in).
        let scalar_or_max = |k: &str, arr: &[usize]| if arr.is_empty() { opt(k) } else { arr.iter().copied().max().unwrap_or(0) };
        let layers: Vec<LayerKind> = if let Some(rec) = flags("attention.recurrent_layers")? {
            rec.into_iter().map(|r| if r { LayerKind::Delta } else { LayerKind::Attn }).collect()
        } else if a.hybrid && !n_head_kv_layer.is_empty() {
            // llama.cpp nemochonk: a block without KV heads is recurrent.
            n_head_kv_layer[..n_layer].iter().map(|&n| if n == 0 { LayerKind::Delta } else { LayerKind::Attn }).collect()
        } else if a.hybrid {
            let every = match opt("full_attention_interval") { 0 => 4, v => v };
            (0..n_layer).map(|il| if (il + 1) % every == 0 { LayerKind::Attn } else { LayerKind::Delta }).collect()
        } else {
            vec![LayerKind::Attn; n_layer]
        };
        let has_delta = layers.contains(&LayerKind::Delta);
        let ssm = |k: &str| if has_delta { req(k) } else { Ok(opt(k)) };
        let (n_embd, n_head) = (req("embedding_length")?, req("attention.head_count")?);
        let head_dim = match opt("attention.key_length") { 0 => n_embd / n_head, v => v };
        let n_expert = opt("expert_count");
        anyhow::ensure!(n_expert <= 512, "{n_expert} experts (at most 512 supported)");
        let n_dense = opt("leading_dense_block_count");
        anyhow::ensure!(n_dense <= n_layer, "{n_dense} leading dense blocks for {n_layer} layers");
        if arch == "minicpm5_moe" {
            anyhow::ensure!(opt("expert_gating_func") == 2, "MiniCPM5 requires sigmoid expert gating");
            anyhow::ensure!(opt("expert_count") > 0 && opt("expert_used_count") > 0, "MiniCPM5 requires routed experts");
            anyhow::ensure!(opt("expert_used_count") <= n_expert.min(32),
                "MiniCPM5 selects {} experts per token, at most {} supported", opt("expert_used_count"), n_expert.min(32));
            anyhow::ensure!(g.meta.get(&format!("{arch}.expert_weights_norm")).and_then(|v| v.as_u64()) == Some(1), "MiniCPM5 requires normalized expert weights");
            anyhow::ensure!(opt("attention.value_length") == 0 || opt("attention.value_length") == head_dim, "MiniCPM5 requires equal key and value head sizes");
            let gate_width = n_head.checked_mul(head_dim).context("MiniCPM5 attention gate width overflow")?;
            for il in 0..n_layer {
                let gate = g.tensors.get(&format!("blk.{il}.attn_gate.weight"))
                    .with_context(|| format!("MiniCPM5 layer {il} lacks its attention gate"))?;
                ensure!(gate.dims == [n_embd as u64, gate_width as u64],
                    "MiniCPM5 layer {il} attention gate has shape {:?}, expected [{n_embd}, {gate_width}]", gate.dims);
                if il < n_dense { continue; }
                let router = g.tensors.get(&format!("blk.{il}.ffn_gate_inp.weight"))
                    .with_context(|| format!("MiniCPM5 layer {il} lacks its expert router"))?;
                ensure!(router.dims == [n_embd as u64, n_expert as u64],
                    "MiniCPM5 layer {il} expert router has shape {:?}, expected [{n_embd}, {n_expert}]", router.dims);
                let bias = g.tensors.get(&format!("blk.{il}.exp_probs_b.bias"))
                    .with_context(|| format!("MiniCPM5 layer {il} lacks its expert selection bias"))?;
                ensure!(bias.dims == [n_expert as u64],
                    "MiniCPM5 layer {il} expert selection bias has shape {:?}, expected [{n_expert}]", bias.dims);
                use crate::quant::GgmlType::{F16, F32, self};
                ensure!(matches!(GgmlType::from_u32(bias.ty)?, F32 | F16),
                    "MiniCPM5 layer {il} expert selection bias must be F32 or F16");
            }
        }
        let mhc_streams = opt("mhc.streams");
        let loop_start = opt("loop.start");
        let loop_end = opt("loop.end");
        let loop_count = opt("loop.count").max(1);
        let mhc_layer_kinds: Vec<u8> = match g.meta.get(&format!("{arch}.mhc.layer_kinds")).and_then(|v| v.as_arr()) {
            Some(arr) if arr.len() >= n_layer => arr[..n_layer].iter().map(|v| v.as_u64().unwrap_or(0) as u8).collect(),
            _ if mhc_streams > 0 && opt("mhc.end") > opt("mhc.start") => {
                let (ms, me) = (opt("mhc.start"), opt("mhc.end"));
                let total_mhc = (ms + (me - ms) * loop_count).min(n_layer);
                (0..n_layer).map(|il| {
                    if il < ms || il >= total_mhc { 0 }
                    else if il == ms { 1 }
                    else if il + 1 == total_mhc { 2 }
                    else { 4 }
                }).collect()
            }
            _ => Vec::new(),
        };
        anyhow::ensure!(mhc_streams == 0 || matches!(mhc_streams, 2 | 4), "unsupported mhc.streams {mhc_streams} (expected 2 or 4)");
        let has_blk = |il: usize| {
            g.tensors.contains_key(&format!("blk.{il}.attn_norm.weight"))
                || g.tensors.contains_key(&format!("blk.{il}.hc_attn_norm.weight"))
        };
        let loop_span = if loop_end > loop_start {
            Some((loop_start, loop_end))
        } else if !mhc_layer_kinds.is_empty() {
            let s = mhc_layer_kinds.iter().position(|&k| k & 1 != 0);
            let e = s.and_then(|st| mhc_layer_kinds[st..].iter().position(|&k| k & 2 != 0).map(|o| st + o + 1));
            s.zip(e).filter(|&(st, en)| en > st)
        } else {
            None
        };
        let first_missing = (0..n_layer).find(|&il| !has_blk(il));
        let phys_layer: Vec<usize> = (0..n_layer).map(|il| {
            if has_blk(il) {
                il
            } else if let Some((st, en)) = loop_span {
                st + (il.saturating_sub(st)) % (en - st)
            } else if let Some(fm) = first_missing.filter(|&fm| fm > 0) {
                let miss_end = (fm..n_layer).find(|&j| has_blk(j)).unwrap_or(n_layer);
                let span = (miss_end - fm).min(fm).max(1);
                (fm - span) + (il - fm) % span
            } else {
                il
            }
        }).collect();
        let swa = flags("attention.sliding_window_pattern")?.unwrap_or_else(|| vec![false; n_layer]);
        // NemoChonk (static hyper-connections, DSA, latent shortcut MoE, DeltaProduct, NoPE attention).
        let nemochonk = arch == "nemochonk";
        // NemoChonk writes `rope.freq_base`, but neither its attention nor its indexer rotates (NoPE).
        let rope_layer = if nemochonk { vec![false; n_layer] } else { flags("attention.rope_pattern")?.unwrap_or_else(|| vec![true; n_layer]) };
        let ffn_kinds: Vec<FfnKind> = if n_ff_layer.is_empty() && n_ff_exp_layer.is_empty() { Vec::new() } else {
            let len = n_ff_layer.len().max(n_ff_exp_layer.len());
            (0..len).map(|il| {
                if n_ff_exp_layer.get(il).copied().unwrap_or(0) > 0 { FfnKind::Moe }
                else if n_ff_layer.get(il).copied().unwrap_or(0) > 0 { FfnKind::Dense }
                else { FfnKind::None }
            }).collect()
        };
        let router_bias = if !nemochonk { RouterBias::None } else {
            match g.meta.get(&format!("{arch}.router_bias_space")).and_then(|v| v.as_str()) {
                Some("score") => RouterBias::Score,
                Some("logit") => RouterBias::Logit,
                v => bail!("unsupported {arch}.router_bias_space {v:?} (expected 'score' or 'logit')"),
            }
        };
        let n_swa = opt("attention.sliding_window");
        anyhow::ensure!(!swa.contains(&true) || n_swa > 0, "sliding-window layers without attention.sliding_window");
        let emb = g.tensors.get("token_embd.weight").context("missing tensor token_embd.weight")?;
        let c = ModelConfig {
            n_layer,
            n_nextn,
            n_embd,
            n_head,
            n_head_kv: if n_head_kv_layer.is_empty() { req("attention.head_count_kv")? } else { scalar_or_max("attention.head_count_kv", &n_head_kv_layer) },
            head_dim,
            n_rot: match opt("rope.dimension_count") { 0 => head_dim, v => v },
            mrope_sections: g.meta.get(&format!("{arch}.rope.dimension_sections")).and_then(|v| v.as_arr()).and_then(|a| {
                if a.len() < 4 { return None; }
                let mut s = [0usize; 4];
                for (o, v) in s.iter_mut().zip(a) { *o = v.as_u64()? as usize; }
                Some(s)
            }),
            rope_base: f("rope.freq_base").unwrap_or(10000.0),
            eps: f("attention.layer_norm_rms_epsilon").context("missing rms epsilon")?,
            n_vocab: emb.dims[1] as usize,
            n_ff: scalar_or_max("feed_forward_length", &n_ff_layer),
            n_expert,
            n_expert_used: scalar_or_max("expert_used_count", &n_expert_used_layer),
            n_ff_exp: scalar_or_max("expert_feed_forward_length", &n_ff_exp_layer),
            n_ff_shexp: if arch == "minicpm5_moe" { opt("expert_feed_forward_length") * opt("expert_shared_count") } else { opt("expert_shared_feed_forward_length") },
            n_dense,
            expert_weights_scale: f("expert_weights_scale").unwrap_or(0.0),
            router_sigmoid: matches!(arch.as_str(), "flint" | "minicpm5_moe" | "nemochonk") && opt("expert_gating_func") == 2,
            hadamard: Hadamard::from_gguf(g)?,
            n_swa,
            swa,
            rope_layer,
            attn_sinks: g.tensors.contains_key("blk.0.attn_sinks.weight"),
            ssm_d_inner: ssm("ssm.inner_size")?,
            ssm_d_state: ssm("ssm.state_size")?,
            ssm_n_group: ssm("ssm.group_count")?,
            ssm_dt_rank: ssm("ssm.time_step_rank")?,
            ssm_conv: ssm("ssm.conv_kernel")?,
            hc_n: opt("hyper_connection.count"),
            hc_rank: opt("hyper_connection.low_rank"),
            mhc_streams,
            mhc_layer_kinds,
            phys_layer,
            n_embd_ple: opt("embedding_length_per_layer_input"),
            idx_n_head: opt("attention.indexer.head_count"),
            idx_head_dim: opt("attention.indexer.key_length"),
            idx_top_k: opt("attention.indexer.top_k"),
            layers,
            n_head_kv_layer,
            n_ff_layer,
            n_ff_exp_layer,
            n_expert_used_layer,
            ffn_kinds,
            relu2_clamp: if nemochonk { 16.0 } else { 0.0 },
            // llama.cpp hard-codes NemoChonk's 3 Householder updates (`ssm_householder_count`).
            ssm_steps: if nemochonk { match opt("ssm.householder_count") { 0 => 3, v => v } } else { 1 },
            ssm_split_qkv: nemochonk,
            ssm_gate_first: nemochonk,
            ssm_l2_eps: if nemochonk { 1e-6 } else { f("attention.layer_norm_rms_epsilon").unwrap_or(0.0) },
            hc_static: nemochonk,
            moe_latent: opt("moe_latent_size"),
            moe_shortcut: nemochonk,
            router_bias,
            attn_qk_norm: !matches!(arch.as_str(), "minicpm5_moe" | "nemochonk"),
            idx_dsa: nemochonk,
            ln_eps: f("attention.layer_norm_epsilon").unwrap_or(0.0),
            q_gate: a.q_gate,
            k_interleave: a.k_interleave,
            aliases: a.aliases,
            arch,
            eagle3: None,
            dflash: None,
        };
        // Kernels divide by these and index value heads by nv / nk key heads.
        let (nk, nv) = (c.ssm_n_group, c.ssm_dt_rank);
        anyhow::ensure!(!has_delta || (nk > 0 && nv > 0 && nv % nk == 0 && c.ssm_d_inner % nv == 0),
            "bad ssm dims: group_count {nk}, time_step_rank {nv}, inner_size {}", c.ssm_d_inner);
        if nemochonk { c.check_nemochonk(g)?; }
        Ok(c)
    }

    /// The shapes the static hyper-connection / DeltaProduct / DSA / latent MoE code assumes (llama.cpp
    /// `llama_model_nemochonk::load_arch_hparams` checks the same).
    fn check_nemochonk(&self, g: &Gguf) -> anyhow::Result<()> {
        let n = self.n_layer;
        ensure!((1..=4).contains(&self.hc_n), "nemochonk: {} hyper-connection streams (1 to 4 supported)", self.hc_n);
        ensure!(!self.n_head_kv_layer.is_empty(), "nemochonk: attention.head_count_kv must be an array (0 marks a DeltaProduct block)");
        ensure!(self.n_nextn == 0, "nemochonk: the MTP block is not supported yet");
        if self.layers.contains(&LayerKind::Delta) {
            ensure!(self.ssm_n_group == self.ssm_dt_rank && self.ssm_d_inner % self.ssm_dt_rank == 0 && self.ssm_conv >= 2 && self.ssm_steps >= 1,
                "nemochonk: DeltaProduct needs group_count == time_step_rank (got {} and {}), inner_size divisible by it and conv_kernel >= 2",
                self.ssm_n_group, self.ssm_dt_rank);
        }
        for il in 0..n {
            let kv = self.n_head_kv_layer[il];
            ensure!(kv == 0 || kv == self.n_head_kv, "nemochonk: layer {il} has {kv} KV heads, the attention layers {}", self.n_head_kv);
            if self.ffn_kind(il) == FfnKind::Moe {
                ensure!(self.n_expert > 0 && self.moe_latent > 0, "nemochonk: MoE layer {il} without experts or moe_latent_size");
                let used = self.n_expert_used_at(il);
                ensure!(used > 0 && used <= self.n_expert, "nemochonk: layer {il} selects {used} of {} experts", self.n_expert);
            }
        }
        if self.layers.contains(&LayerKind::Attn) {
            ensure!(self.idx_top_k > 0 && self.idx_n_head > 0 && self.idx_head_dim > 0 && self.ln_eps > 0.0,
                "nemochonk: the attention layers need attention.indexer.{{head_count,key_length,top_k}} and attention.layer_norm_epsilon");
        }
        ensure!(g.tensors.contains_key("hc_head_read.weight"), "nemochonk: missing tensor hc_head_read.weight");
        Ok(())
    }

    pub fn is_moe(&self) -> bool { self.n_expert > 0 }
    /// Layer `il` uses the MoE FFN (dense-lead architectures start with `n_dense` dense layers).
    pub fn is_moe_layer(&self, il: usize) -> bool { self.ffn_kind(il) == FfnKind::Moe }
    /// FFN kind of block `il`: from the per-layer FFN arrays, else dense before `n_dense` and MoE after.
    pub fn ffn_kind(&self, il: usize) -> FfnKind {
        match self.ffn_kinds.get(il) {
            Some(&k) => k,
            None if self.n_expert > 0 && il >= self.n_dense => FfnKind::Moe,
            None => FfnKind::Dense,
        }
    }
    /// Experts selected per token in block `il` (`expert_used_count` may be an array).
    pub fn n_expert_used_at(&self, il: usize) -> usize { self.n_expert_used_layer.get(il).copied().unwrap_or(self.n_expert_used) }
    /// KV heads of block `il` (0 on recurrent blocks of models with a per-layer `head_count_kv`).
    pub fn n_head_kv_at(&self, il: usize) -> usize { self.n_head_kv_layer.get(il).copied().unwrap_or(self.n_head_kv) }
    /// Channels of a DeltaNet layer's conv: q, then `ssm_steps` k's and v's (`d_inner + 2 nk dk` for one step).
    pub fn ssm_channels(&self) -> usize {
        let qk = self.ssm_n_group * self.ssm_d_state;
        qk + self.ssm_steps.max(1) * (qk + self.ssm_d_inner)
    }
    /// DeltaNet value head size (0 without DeltaNet layers).
    pub fn ssm_dv(&self) -> usize { self.ssm_d_inner / self.ssm_dt_rank.max(1) }
    /// Width of a routed expert's input and output: the latent space of a latent MoE, else n_embd (the CPU worker's
    /// mailbox rows).
    pub fn moe_io(&self) -> usize { if self.moe_latent > 0 { self.moe_latent } else { self.n_embd } }
}
