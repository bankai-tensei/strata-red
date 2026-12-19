//! Fixtures shared by the unit tests: a tiny GGUF that both the CPU reference and a GPU forward can run, so tests
//! that need a whole model build one in a temp file instead of needing `STRATA_MODEL`.

use std::path::Path;

/// Write a tiny dense qwen3 (1 block, 64 wide, 1 head, vocab 8) to `path`: the smallest model that loads through
/// `Model::load` and runs on a GPU backend. `seed_off` varies the weights, so two such files differ.
pub(crate) fn make_qwen3(path: &Path, seed_off: usize) {
    let mut kvs = Vec::new();
    let w_s = |b: &mut Vec<u8>, s: &str| { b.extend((s.len() as u64).to_le_bytes()); b.extend(s.as_bytes()); };
    let w_kv = |b: &mut Vec<u8>, k: &str, t: u32, p: &[u8]| { w_s(b, k); b.extend(t.to_le_bytes()); b.extend(p); };
    let s = |b: &mut Vec<u8>, k: &str, v: &str| { let mut p = Vec::new(); w_s(&mut p, v); w_kv(b, k, 8, &p); };
    s(&mut kvs, "general.architecture", "qwen3");
    w_kv(&mut kvs, "qwen3.block_count", 4, &1u32.to_le_bytes());
    w_kv(&mut kvs, "qwen3.embedding_length", 4, &64u32.to_le_bytes());
    w_kv(&mut kvs, "qwen3.feed_forward_length", 4, &64u32.to_le_bytes());
    w_kv(&mut kvs, "qwen3.attention.head_count", 4, &1u32.to_le_bytes());
    w_kv(&mut kvs, "qwen3.attention.head_count_kv", 4, &1u32.to_le_bytes());
    w_kv(&mut kvs, "qwen3.attention.key_length", 4, &64u32.to_le_bytes());
    w_kv(&mut kvs, "qwen3.attention.layer_norm_rms_epsilon", 6, &1e-6f32.to_le_bytes());

    let mut hdr = Vec::new();
    let mut body = Vec::new();
    let mut seed = 1 + seed_off;
    let mut add_t = |name: &str, dims: &[u64], scale: f32| {
        w_s(&mut hdr, name);
        hdr.extend((dims.len() as u32).to_le_bytes());
        for &d in dims { hdr.extend(d.to_le_bytes()); }
        hdr.extend(0u32.to_le_bytes());
        hdr.extend((body.len() as u64).to_le_bytes());
        let n: usize = dims.iter().product::<u64>() as usize;
        for i in 0..n {
            let v = if scale == 0.0 { 1.0f32 } else { (((seed * 29 + i * 13 + 3) % 89) as f32 - 44.0) * scale };
            body.extend_from_slice(&v.to_le_bytes());
        }
        seed += 1;
        while body.len() % 32 != 0 { body.push(0); }
    };
    add_t("token_embd.weight", &[64, 8], 0.02);
    add_t("output_norm.weight", &[64], 0.0);
    add_t("output.weight", &[64, 8], 0.02);
    add_t("blk.0.attn_norm.weight", &[64], 0.0);
    add_t("blk.0.ffn_norm.weight", &[64], 0.0);
    add_t("blk.0.attn_q_norm.weight", &[64], 0.0);
    add_t("blk.0.attn_k_norm.weight", &[64], 0.0);
    add_t("blk.0.attn_q.weight", &[64, 64], 0.01);
    add_t("blk.0.attn_k.weight", &[64, 64], 0.01);
    add_t("blk.0.attn_v.weight", &[64, 64], 0.01);
    add_t("blk.0.attn_output.weight", &[64, 64], 0.01);
    add_t("blk.0.ffn_gate.weight", &[64, 64], 0.01);
    add_t("blk.0.ffn_up.weight", &[64, 64], 0.01);
    add_t("blk.0.ffn_down.weight", &[64, 64], 0.01);
    let mut gg = Vec::new();
    gg.extend(b"GGUF");
    gg.extend(3u32.to_le_bytes());
    gg.extend(14u64.to_le_bytes());
    gg.extend(8u64.to_le_bytes());
    gg.extend(kvs);
    gg.extend(hdr);
    while gg.len() % 32 != 0 { gg.push(0); }
    gg.extend(body);
    std::fs::write(path, &gg).unwrap();
}

/// Write a tiny `qwen3moe` (1 block, 64 wide, 4 experts, every tensor F32) to `path`: the smallest MoE that loads
/// through `Model::load`, so the expert cache can be built over it without a device.
pub(crate) fn make_qwen3moe(path: &Path) {
    const N: usize = 64;
    const N_EXPERT: usize = 4;
    let mut kvs = Vec::new();
    let w_s = |b: &mut Vec<u8>, s: &str| { b.extend((s.len() as u64).to_le_bytes()); b.extend(s.as_bytes()); };
    let w_kv = |b: &mut Vec<u8>, k: &str, t: u32, p: &[u8]| { w_s(b, k); b.extend(t.to_le_bytes()); b.extend(p); };
    let s = |b: &mut Vec<u8>, k: &str, v: &str| { let mut p = Vec::new(); w_s(&mut p, v); w_kv(b, k, 8, &p); };
    let u = |b: &mut Vec<u8>, k: &str, v: u32| w_kv(b, k, 4, &v.to_le_bytes());
    s(&mut kvs, "general.architecture", "qwen3moe");
    s(&mut kvs, "tokenizer.ggml.model", "gpt2");
    u(&mut kvs, "qwen3moe.block_count", 1);
    u(&mut kvs, "qwen3moe.embedding_length", N as u32);
    u(&mut kvs, "qwen3moe.feed_forward_length", N as u32);
    u(&mut kvs, "qwen3moe.attention.head_count", 1);
    u(&mut kvs, "qwen3moe.attention.head_count_kv", 1);
    u(&mut kvs, "qwen3moe.attention.key_length", N as u32);
    w_kv(&mut kvs, "qwen3moe.attention.layer_norm_rms_epsilon", 6, &1e-6f32.to_le_bytes());
    u(&mut kvs, "qwen3moe.expert_count", N_EXPERT as u32);
    u(&mut kvs, "qwen3moe.expert_used_count", 2);
    u(&mut kvs, "qwen3moe.expert_feed_forward_length", N as u32);

    let mut hdr = Vec::new();
    let mut body = Vec::new();
    let mut seed = 5u32;
    let mut add_t = |name: &str, dims: &[u64], scale: f32| {
        let n: usize = dims.iter().map(|&d| d as usize).product();
        w_s(&mut hdr, name);
        hdr.extend((dims.len() as u32).to_le_bytes());
        for &d in dims { hdr.extend(d.to_le_bytes()); }
        hdr.extend(0u32.to_le_bytes());  // F32
        hdr.extend((body.len() as u64).to_le_bytes());
        for _ in 0..n {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let v = if scale == 0.0 { 1.0 } else { scale * ((seed >> 8) as f32 / 16777216.0 * 2.0 - 1.0) };
            body.extend_from_slice(&v.to_le_bytes());
        }
        while body.len() % 32 != 0 { body.push(0); }
    };
    let n = N as u64;
    add_t("token_embd.weight", &[n, 8], 0.02);
    add_t("output_norm.weight", &[n], 0.0);
    add_t("output.weight", &[n, 8], 0.02);
    add_t("blk.0.attn_norm.weight", &[n], 0.0);
    add_t("blk.0.ffn_norm.weight", &[n], 0.0);
    add_t("blk.0.attn_q.weight", &[n, n], 0.01);
    add_t("blk.0.attn_k.weight", &[n, n], 0.01);
    add_t("blk.0.attn_v.weight", &[n, n], 0.01);
    add_t("blk.0.attn_output.weight", &[n, n], 0.01);
    add_t("blk.0.ffn_gate_inp.weight", &[n, N_EXPERT as u64], 0.01);
    add_t("blk.0.ffn_gate_exps.weight", &[n, n, N_EXPERT as u64], 0.01);
    add_t("blk.0.ffn_up_exps.weight", &[n, n, N_EXPERT as u64], 0.01);
    // A dense tensor between the experts splits their mapped pages into three ranges, as a real file's do.
    add_t("blk.0.ffn_norm_dense.weight", &[n, n], 0.01);
    add_t("blk.0.ffn_down_exps.weight", &[n, n, N_EXPERT as u64], 0.01);
    let n_tensors = 14u64;
    let mut gg = Vec::new();
    gg.extend(b"GGUF");
    gg.extend(3u32.to_le_bytes());
    gg.extend(n_tensors.to_le_bytes());
    gg.extend(12u64.to_le_bytes());  // architecture, tokenizer, 10 numbers
    gg.extend(kvs);
    gg.extend(hdr);
    while gg.len() % 32 != 0 { gg.push(0); }
    gg.extend(body);
    std::fs::write(path, &gg).unwrap();
}

/// Write a tiny `nemochonk` (hidden 64, vocab 32, every tensor F32) to `path`: 4 blocks covering every kind,
/// DeltaProduct + dense FFN, attention with the DSA indexer + latent MoE, DeltaProduct without FFN, DeltaProduct +
/// MoE; 3 static hyper-connection streams with a general (non-diagonal) mix; indexer top_k `top_k`. The shapes are
/// smaller than llama.cpp accepts (ssm state 16, not 128); `strata/nemochonk/parity` checks against llama.cpp.
pub(crate) fn make_nemochonk(path: &Path, top_k: u32) {
    const N: u64 = 64;
    const VOCAB: u64 = 32;
    const H: u64 = 2;
    const DK: u64 = 16;
    const DV: u64 = 8;
    const STEPS: u64 = 3;
    const HEADS: u64 = 2;
    const HD: u64 = 16;
    const IDX_H: u64 = 2;
    const IDX_D: u64 = 8;
    const NE: u64 = 4;
    const LATENT: u64 = 16;
    const FF_EXP: u64 = 32;
    const FF: u64 = 64;
    let (mixers, ffns) = (["gdp", "attn", "gdp", "gdp"], ["dense", "moe", "none", "moe"]);
    let w_s = |b: &mut Vec<u8>, s: &str| { b.extend((s.len() as u64).to_le_bytes()); b.extend(s.as_bytes()); };
    let mut kvs = Vec::new();
    let mut n_kv = 0u64;
    let mut kv = |k: &str, t: u32, p: Vec<u8>| { w_s(&mut kvs, k); kvs.extend(t.to_le_bytes()); kvs.extend(p); n_kv += 1; };
    let str_p = |v: &str| { let mut p = Vec::new(); p.extend((v.len() as u64).to_le_bytes()); p.extend(v.as_bytes()); p };
    let u32_arr = |vs: &[u32]| { let mut p = 4u32.to_le_bytes().to_vec(); p.extend((vs.len() as u64).to_le_bytes()); for v in vs { p.extend(v.to_le_bytes()); } p };
    let a = "nemochonk";
    kv("general.architecture", 8, str_p(a));
    kv("tokenizer.ggml.model", 8, str_p("gpt2"));
    for (k, v) in [("block_count", 4u32), ("embedding_length", N as u32), ("attention.head_count", HEADS as u32),
        ("attention.key_length", HD as u32), ("attention.value_length", HD as u32), ("expert_count", NE as u32),
        ("expert_used_count", 2), ("expert_shared_count", 1), ("expert_gating_func", 2), ("moe_latent_size", LATENT as u32),
        ("attention.indexer.head_count", IDX_H as u32), ("attention.indexer.key_length", IDX_D as u32),
        ("attention.indexer.top_k", top_k), ("ssm.conv_kernel", 4), ("ssm.group_count", H as u32),
        ("ssm.state_size", DK as u32), ("ssm.time_step_rank", H as u32), ("ssm.inner_size", (H * DV) as u32),
        ("hyper_connection.count", 3)] {
        kv(&format!("{a}.{k}"), 4, v.to_le_bytes().to_vec());
    }
    kv(&format!("{a}.attention.head_count_kv"), 9, u32_arr(&mixers.map(|m| (m == "attn") as u32)));
    kv(&format!("{a}.feed_forward_length"), 9, u32_arr(&ffns.map(|f| if f == "dense" { FF as u32 } else { 0 })));
    kv(&format!("{a}.expert_feed_forward_length"), 9, u32_arr(&ffns.map(|f| if f == "moe" { FF_EXP as u32 } else { 0 })));
    kv(&format!("{a}.attention.layer_norm_rms_epsilon"), 6, 1e-5f32.to_le_bytes().to_vec());
    kv(&format!("{a}.attention.layer_norm_epsilon"), 6, 1e-6f32.to_le_bytes().to_vec());
    kv(&format!("{a}.expert_weights_scale"), 6, 3.16f32.to_le_bytes().to_vec());
    kv(&format!("{a}.router_bias_space"), 8, str_p("score"));

    let (mut hdr, mut body, mut n_t) = (Vec::new(), Vec::new(), 0u64);
    let mut seed = 99u32;
    // Values in mean +- scale.
    let mut add_t = |name: &str, dims: &[u64], mean: f32, scale: f32| {
        w_s(&mut hdr, name);
        hdr.extend((dims.len() as u32).to_le_bytes());
        for &d in dims { hdr.extend(d.to_le_bytes()); }
        hdr.extend(0u32.to_le_bytes());
        hdr.extend((body.len() as u64).to_le_bytes());
        for _ in 0..dims.iter().product::<u64>() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let v = mean + scale * ((seed >> 8) as f32 / 16777216.0 * 2.0 - 1.0);
            body.extend_from_slice(&v.to_le_bytes());
        }
        while body.len() % 32 != 0 { body.push(0); }
        n_t += 1;
    };
    let lin = |add: &mut dyn FnMut(&str, &[u64], f32, f32), name: &str, i: u64, o: u64, e: u64| {
        let dims: Vec<u64> = if e > 1 { vec![i, o, e] } else { vec![i, o] };
        add(name, &dims, 0.0, 1.7 / (i as f32).sqrt());
    };
    add_t("token_embd.weight", &[N, VOCAB], 0.0, 1.0);
    lin(&mut add_t, "output.weight", N, VOCAB, 1);
    add_t("output_norm.weight", &[N], 1.0, 0.1);
    add_t("hc_head_read.weight", &[3], 0.5, 0.3);
    for (il, (m, f)) in mixers.iter().zip(ffns).enumerate() {
        let p = format!("blk.{il}");
        add_t(&format!("{p}.attn_norm.weight"), &[N], 1.0, 0.1);
        let hc = |add: &mut dyn FnMut(&str, &[u64], f32, f32), q: &str| {
            add(&format!("{p}.{q}_read.weight"), &[3], 0.5, 0.3);
            add(&format!("{p}.{q}_write.weight"), &[3], 1.0, 0.5);
            add(&format!("{p}.{q}_mix.weight"), &[3, 3], 0.3, 0.3);
        };
        hc(&mut add_t, "hc_attn");
        if *m == "gdp" {
            let ch = H * DK + STEPS * (H * DK + H * DV);
            lin(&mut add_t, &format!("{p}.attn_q.weight"), N, H * DK, 1);
            lin(&mut add_t, &format!("{p}.attn_k.weight"), N, STEPS * H * DK, 1);
            lin(&mut add_t, &format!("{p}.attn_v.weight"), N, STEPS * H * DV, 1);
            lin(&mut add_t, &format!("{p}.attn_gate.weight"), N, H * DV, 1);
            lin(&mut add_t, &format!("{p}.attn_output.weight"), H * DV, N, 1);
            add_t(&format!("{p}.ssm_conv1d.weight"), &[4, ch], 0.0, 0.5);
            lin(&mut add_t, &format!("{p}.ssm_alpha.weight"), N, H, 1);
            lin(&mut add_t, &format!("{p}.ssm_beta.weight"), N, STEPS * H, 1);
            add_t(&format!("{p}.ssm_a.weight"), &[H], -1.0, 0.5);
            add_t(&format!("{p}.ssm_dt.bias"), &[H], 0.0, 0.5);
            add_t(&format!("{p}.ssm_norm.weight"), &[H * DV], 1.0, 0.1);
        } else {
            lin(&mut add_t, &format!("{p}.attn_q.weight"), N, HEADS * HD, 1);
            lin(&mut add_t, &format!("{p}.attn_k.weight"), N, HD, 1);
            lin(&mut add_t, &format!("{p}.attn_v.weight"), N, HD, 1);
            lin(&mut add_t, &format!("{p}.attn_output.weight"), HEADS * HD, N, 1);
            add_t(&format!("{p}.indexer.q_norm.weight"), &[N], 1.0, 0.1);
            add_t(&format!("{p}.indexer.q_norm.bias"), &[N], 0.0, 0.1);
            add_t(&format!("{p}.indexer.k_norm.weight"), &[IDX_D], 1.0, 0.1);
            add_t(&format!("{p}.indexer.k_norm.bias"), &[IDX_D], 0.0, 0.1);
            lin(&mut add_t, &format!("{p}.indexer.attn_q_b.weight"), N, IDX_D * IDX_H, 1);
            lin(&mut add_t, &format!("{p}.indexer.attn_k.weight"), N, IDX_D, 1);
            lin(&mut add_t, &format!("{p}.indexer.proj.weight"), N, IDX_H, 1);
        }
        if f == "none" { continue; }
        add_t(&format!("{p}.ffn_norm.weight"), &[N], 1.0, 0.1);
        hc(&mut add_t, "hc_ffn");
        if f == "dense" {
            lin(&mut add_t, &format!("{p}.ffn_up.weight"), N, FF, 1);
            lin(&mut add_t, &format!("{p}.ffn_down.weight"), FF, N, 1);
        } else {
            add_t(&format!("{p}.hc_moe_read.weight"), &[3], 0.5, 0.3);
            add_t(&format!("{p}.ffn_pre_exp_norm.weight"), &[N], 1.0, 0.1);
            lin(&mut add_t, &format!("{p}.ffn_gate_inp.weight"), N, NE, 1);
            add_t(&format!("{p}.exp_probs_b.bias"), &[NE], 0.0, 0.1);
            lin(&mut add_t, &format!("{p}.ffn_latent_down.weight"), N, LATENT, 1);
            lin(&mut add_t, &format!("{p}.ffn_latent_up.weight"), LATENT, N, 1);
            add_t(&format!("{p}.ffn_routed_norm.weight"), &[LATENT], 1.0, 0.1);
            lin(&mut add_t, &format!("{p}.ffn_up_exps.weight"), LATENT, FF_EXP, NE);
            lin(&mut add_t, &format!("{p}.ffn_down_exps.weight"), FF_EXP, LATENT, NE);
            lin(&mut add_t, &format!("{p}.ffn_up_shexp.weight"), N, FF_EXP, 1);
            lin(&mut add_t, &format!("{p}.ffn_down_shexp.weight"), FF_EXP, N, 1);
        }
    }
    let mut gg = Vec::new();
    gg.extend(b"GGUF");
    gg.extend(3u32.to_le_bytes());
    gg.extend(n_t.to_le_bytes());
    gg.extend(n_kv.to_le_bytes());
    gg.extend(kvs);
    gg.extend(hdr);
    while gg.len() % 32 != 0 { gg.push(0); }
    gg.extend(body);
    std::fs::write(path, &gg).unwrap();
}
