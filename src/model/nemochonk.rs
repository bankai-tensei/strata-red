//! CPU forward of the static hyper-connection models (`ModelConfig::hc_static`; Mistral NemoChonk), mirroring
//! llama.cpp `src/models/nemochonk.cpp`:
//!
//! - `hc_n` residual streams. Each half-layer reads them with fixed weights (`hcs_read`: weighted sum, RMSNorm) and
//!   writes back `r_i = sum_j mix_ij r_j + w_i u` (`hcs_write`). The file stores the weights already activated.
//! - Mixers: Gated DeltaProduct (`ssm_steps` delta-rule updates per token, `delta_product`) or NoPE attention with a
//!   DSA lightning indexer (`dsa_attention`).
//! - FFN: none, an ungated clamped relu² FFN, or the latent shortcut MoE (`latent_moe`), whose router and latent
//!   down projection read the streams from before the mixer wrote (`moe_shortcut`).
//!
//! Every choice here comes from a config field, so the GPU port can follow the same switches. `prefill_hcs` runs a
//! chunk of tokens layer by layer: matrices once per chunk, the recurrence, the indexer and attention token by token,
//! with the same per-token functions as `step_embed_hcs`, so both give the same state.

use super::*;
use crate::config::{FfnKind, RouterBias};
use rayon::prelude::*;

/// `relu(c tanh(x / c))^2` (llama.cpp `build_relu_clamp` + `ggml_sqr`); c = 0 is plain relu².
pub(crate) fn relu2_clamped(x: f32, c: f32) -> f32 {
    let t = if c > 0.0 { (x * (1.0 / c)).tanh() * c } else { x };
    let r = t.max(0.0);
    r * r
}

/// llama.cpp `build_gdn_l2_norm`: `x / sqrt(sum x^2 + eps)`, computed as an RMSNorm with eps / n scaled by
/// 1 / sqrt(n).
pub(crate) fn l2_norm_eps(x: &mut [f32], eps: f32) {
    let n = x.len() as f32;
    let ms = x.iter().map(|v| v * v).sum::<f32>() / n;
    let s = 1.0 / (ms + eps / n).sqrt();
    let inv_sqrt_n = 1.0 / n.sqrt();
    for v in x { *v = *v * s * inv_sqrt_n; }
}

/// The read of a static hyper-connection: `rmsnorm(sum_s w[s] r[s]; norm)` over the `w.len()` x n stream stack `r`.
pub(crate) fn hcs_read(r: &[f32], w: &[f32], norm: &[f32], eps: f32) -> Vec<f32> {
    let n = norm.len();
    debug_assert_eq!(r.len(), w.len() * n);
    let mut sum = vec![0f32; n];
    for (e, o) in sum.iter_mut().enumerate() {
        let mut acc = 0f32;
        for (s, &ws) in w.iter().enumerate() { acc += ws * r[s * n + e]; }
        *o = acc;
    }
    let mut out = vec![0f32; n];
    ops::rms_norm(&sum, norm, eps, &mut out);
    out
}

/// The write of a static hyper-connection: `r_i = sum_j mix[i][j] r_j + w[i] u` per element, `mix` row-major
/// (`ggml_mul_mat(mix, streams)` reads `mix[i * hc + j]`). Up to 4 streams.
pub(crate) fn hcs_write(r: &mut [f32], mix: &[f32], w: &[f32], u: &[f32]) {
    let (n, hc) = (u.len(), w.len());
    assert!(hc <= 4 && mix.len() == hc * hc && r.len() == hc * n);
    let mut old = [0f32; 4];
    for (e, &ue) in u.iter().enumerate() {
        for (s, o) in old[..hc].iter_mut().enumerate() { *o = r[s * n + e]; }
        for i in 0..hc {
            let mut acc = 0f32;
            for j in 0..hc { acc += mix[i * hc + j] * old[j]; }
            r[i * n + e] = acc + w[i] * ue;
        }
    }
}

/// One head of a Gated DeltaProduct token: the state `sm` (dv rows of dk, row j = value channel j) decays once by
/// `decay`, takes one delta-rule update per step p (`d = beta_p (v_p - S k_p)`, `S += d k_p^T`), and is read once
/// with `q`: `o = S q * scale`. `ks` / `vs` / `betas` hold the steps back to back.
pub(crate) fn delta_product_head(sm: &mut [f32], ks: &[&[f32]], vs: &[&[f32]], betas: &[f32], q: &[f32], decay: f32, scale: f32, o: &mut [f32]) {
    let (dk, dv) = (q.len(), o.len());
    debug_assert_eq!(sm.len(), dk * dv);
    for x in sm.iter_mut() { *x *= decay; }
    for ((kp, vp), &b) in ks.iter().zip(vs).zip(betas) {
        for j in 0..dv {
            let row = &mut sm[j * dk..(j + 1) * dk];
            let sk: f32 = row.iter().zip(kp.iter()).map(|(a, b)| a * b).sum();
            let d = b * (vp[j] - sk);
            for (r, kk) in row.iter_mut().zip(kp.iter()) { *r += d * kk; }
        }
    }
    for (j, oj) in o.iter_mut().enumerate() {
        *oj = sm[j * dk..(j + 1) * dk].iter().zip(q).map(|(a, b)| a * b).sum::<f32>() * scale;
    }
}

/// DSA lightning-indexer scores of cells `0..=pos` for one query: `sum_h w_h relu(q_h . k_j)` (ggml
/// `lightning_indexer`), then the `top` best cells in increasing order; ties go to the lower cell.
pub(crate) fn dsa_cells(iq: &[f32], wts: &[f32], ik: &[f32], d: usize, pos: usize, top: usize) -> Vec<usize> {
    let n = pos + 1;
    if n <= top { return (0..n).collect(); }
    let score: Vec<f32> = (0..n).into_par_iter().with_min_len(256).map(|j| {
        let kj = &ik[j * d..(j + 1) * d];
        let mut s = 0f32;
        for (h, &w) in wts.iter().enumerate() {
            let qk: f32 = iq[h * d..(h + 1) * d].iter().zip(kj).map(|(a, b)| a * b).sum();
            s += qk.max(0.0) * w;
        }
        s
    }).collect();
    let mut idx = heap_select_top(&score, top);
    idx.sort_unstable();
    idx
}

/// The `top` cells of `score` as llama.cpp's CPU `top_k` picks them: `std::partial_sort` over the cell indices in
/// order with `score[a] > score[b]`, whose set is that of libstdc++'s `__heap_select` (a heap of the first `top`
/// cells, each later cell that beats the heap's weakest replacing it). Ties are common (a cell where every head's
/// dot is negative scores exactly 0 after the ReLU), and among tied cells this picks the ones llama.cpp's CPU build
/// (GCC) picks, so the sparse attention matches it cell for cell. Unordered.
pub(crate) fn heap_select_top(score: &[f32], top: usize) -> Vec<usize> {
    let gt = |a: usize, b: usize| score[a] > score[b];
    // libstdc++ `__adjust_heap` + `__push_heap` on `h` (len `len`), placing `v` from hole `hole`.
    let adjust = |h: &mut [usize], mut hole: usize, len: usize, v: usize| {
        let top_i = hole;
        let mut child = hole;
        while child < len.saturating_sub(1) / 2 {
            child = 2 * (child + 1);
            if gt(h[child], h[child - 1]) { child -= 1; }
            h[hole] = h[child];
            hole = child;
        }
        if len & 1 == 0 && len >= 2 && child == (len - 2) / 2 {
            child = 2 * (child + 1);
            h[hole] = h[child - 1];
            hole = child - 1;
        }
        while hole > top_i {
            let parent = (hole - 1) / 2;
            if !gt(h[parent], v) { break; }
            h[hole] = h[parent];
            hole = parent;
        }
        h[hole] = v;
    };
    let n = score.len();
    let top = top.min(n);
    let mut h: Vec<usize> = (0..top).collect();
    if top >= 2 {
        let mut parent = (top - 2) / 2;
        loop {
            let v = h[parent];
            adjust(&mut h, parent, top, v);
            if parent == 0 { break; }
            parent -= 1;
        }
    }
    for i in top..n {
        if top > 0 && gt(i, h[0]) { adjust(&mut h, 0, top, i); }
    }
    h
}

/// Top-k experts of the router output `logits` with the gate `probs` (sigmoid or softmax of the logits): selected by
/// `probs + bias` (`Score`), `logits + bias` (`Logit`) or `probs` alone; weighted by the unbiased probs, normalized
/// (sum clamped at 2^-14, llama.cpp `build_moe_ffn`) and multiplied by `scale` (0 = none).
pub(crate) fn route_experts(logits: &[f32], probs: &[f32], bias: Option<&[f32]>, space: RouterBias, k: usize, scale: f32) -> Vec<(usize, f32)> {
    let top = match (space, bias) {
        (RouterBias::Score, Some(b)) => ops::top_k(&probs.iter().zip(b).map(|(p, b)| p + b).collect::<Vec<_>>(), k),
        (RouterBias::Logit, Some(b)) => ops::top_k(&logits.iter().zip(b).map(|(p, b)| p + b).collect::<Vec<_>>(), k),
        _ => ops::top_k(probs, k),
    };
    let sum = top.iter().map(|&e| probs[e]).sum::<f32>().max(6.103515625e-5);
    top.into_iter().map(|e| (e, if scale != 0.0 { probs[e] / sum * scale } else { probs[e] / sum })).collect()
}

impl<'a> Model<'a> {
    fn hc_weights(&self, il: usize, name: &str) -> std::borrow::Cow<'a, [f32]> { self.f(il, name) }

    /// `hcs_read` of block `il` with `{read}.weight` and the norm `{norm}.weight`.
    fn hcs_read_l(&self, il: usize, r: &[f32], read: &str, norm: &str) -> Vec<f32> {
        hcs_read(r, &self.hc_weights(il, read), &self.f(il, norm), self.cfg.eps)
    }

    /// The head: `output · rmsnorm(sum_s hc_head_read[s] r[s]; output_norm)` (untied, no scaling).
    fn hcs_head(&self, r: &[f32]) -> Vec<f32> {
        let read = self.w.get("hc_head_read.weight").unwrap().to_f32();
        let h = hcs_read(r, &read, &self.w.get("output_norm.weight").unwrap().to_f32(), self.cfg.eps);
        self.mv(&self.w.get("output.weight").unwrap(), &h)
    }

    /// One token through the static hyper-connection model. Returns the logits and the stream stack.
    pub(super) fn step_embed_hcs(&self, st: &mut State, x: Vec<f32>, rope_pos: [i32; 4]) -> (Vec<f32>, Vec<f32>) {
        let c = &self.cfg;
        let mut r = x.repeat(c.hc_n);
        let pos = st.pos;
        for il in 0..c.n_layer {
            let kind = c.ffn_kind(il);
            let xa = self.hcs_read_l(il, &r, "hc_attn_read.weight", "attn_norm.weight");
            let xsc = (kind == FfnKind::Moe && c.moe_shortcut).then(|| self.hcs_read_l(il, &r, "hc_moe_read.weight", "ffn_pre_exp_norm.weight"));
            let u = match &mut st.layers[il] {
                LayerState::Recurrent { conv, s } => self.delta_product(il, &xa, conv, s),
                LayerState::Attn { k, v, ik } => self.dsa_attention(il, &xa, k, v, ik, pos),
            };
            hcs_write(&mut r, &self.hc_weights(il, "hc_attn_mix.weight"), &self.hc_weights(il, "hc_attn_write.weight"), &u);
            if kind == FfnKind::None { continue; }
            let xf = self.hcs_read_l(il, &r, "hc_ffn_read.weight", "ffn_norm.weight");
            let u = match kind {
                FfnKind::Moe => self.latent_moe(il, &xf, xsc.as_deref().unwrap_or(&xf)),
                _ => self.hcs_dense(il, &xf),
            };
            hcs_write(&mut r, &self.hc_weights(il, "hc_ffn_mix.weight"), &self.hc_weights(il, "hc_ffn_write.weight"), &u);
        }
        st.pos += 1;
        st.rope_pos = [rope_pos[0] + 1; 4];
        (self.hcs_head(&r), r)
    }

    /// `prefill` of the static hyper-connection model: `step_embed_hcs` on `chunk` tokens at a time, layer by layer.
    pub(super) fn prefill_hcs(&self, st: &mut State, tokens: &[u32], chunk: usize, done: &mut dyn FnMut(usize)) -> Vec<f32> {
        let c = &self.cfg;
        let mut last = Vec::new();
        for ts in tokens.chunks(chunk) {
            let mut rs: Vec<Vec<f32>> = ts.iter().map(|&t| self.embed(t).repeat(c.hc_n)).collect();
            for il in 0..c.n_layer {
                let kind = c.ffn_kind(il);
                let read = |rs: &[Vec<f32>], w: &str, n: &str| {
                    let (w, n) = (self.hc_weights(il, w), self.f(il, n));
                    rs.iter().map(|r| hcs_read(r, &w, &n, c.eps)).collect::<Vec<_>>()
                };
                let xa = read(&rs, "hc_attn_read.weight", "attn_norm.weight");
                let xsc = (kind == FfnKind::Moe && c.moe_shortcut).then(|| read(&rs, "hc_moe_read.weight", "ffn_pre_exp_norm.weight"));
                let u = match &mut st.layers[il] {
                    LayerState::Recurrent { conv, s } => self.delta_product_batch(il, &xa, conv, s),
                    LayerState::Attn { k, v, ik } => self.dsa_attention_batch(il, &xa, k, v, ik, st.pos),
                };
                let (mix, w) = (self.hc_weights(il, "hc_attn_mix.weight"), self.hc_weights(il, "hc_attn_write.weight"));
                for (r, u) in rs.iter_mut().zip(&u) { hcs_write(r, &mix, &w, u); }
                if kind == FfnKind::None { continue; }
                let xf = read(&rs, "hc_ffn_read.weight", "ffn_norm.weight");
                let u = match kind {
                    FfnKind::Moe => self.latent_moe_batch(il, &xf, xsc.as_deref().unwrap_or(&xf)),
                    _ => self.hcs_dense_batch(il, &xf),
                };
                let (mix, w) = (self.hc_weights(il, "hc_ffn_mix.weight"), self.hc_weights(il, "hc_ffn_write.weight"));
                for (r, u) in rs.iter_mut().zip(&u) { hcs_write(r, &mix, &w, u); }
            }
            st.pos += ts.len();
            st.rope_pos = [st.rope_pos[0] + ts.len() as i32; 4];
            last = rs.pop().unwrap();
            done(ts.len());
        }
        self.hcs_head(&last)
    }

    /// The dense FFN of a static hyper-connection layer: ungated clamped relu² (`relu2_clamp > 0`) or SwiGLU.
    fn hcs_dense(&self, il: usize, x: &[f32]) -> Vec<f32> {
        if self.cfg.relu2_clamp <= 0.0 { return self.dense_ffn(il, x); }
        self.relu2_ffn(&self.t(il, "ffn_up.weight"), &self.t(il, "ffn_down.weight"), x)
    }

    fn hcs_dense_batch(&self, il: usize, xs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        if self.cfg.relu2_clamp <= 0.0 { return xs.iter().map(|x| self.dense_ffn(il, x)).collect(); }
        self.relu2_ffn_batch(&self.t(il, "ffn_up.weight"), &self.t(il, "ffn_down.weight"), xs)
    }

    /// `down · relu2_clamped(up · x)`: llama.cpp `build_ffn(LLM_FFN_RELU_SQR, LLM_FFN_PAR)` without a gate.
    fn relu2_ffn(&self, up: &Tensor, down: &Tensor, x: &[f32]) -> Vec<f32> {
        let clamp = self.cfg.relu2_clamp;
        let mut a = self.mv(up, x);
        for v in &mut a { *v = relu2_clamped(*v, clamp); }
        self.mv(down, &a)
    }

    fn relu2_ffn_batch(&self, up: &Tensor, down: &Tensor, xs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let clamp = self.cfg.relu2_clamp;
        let mut a = self.mm(up, xs, &OnceCell::new());
        for v in a.iter_mut().flatten() { *v = relu2_clamped(*v, clamp); }
        self.mm(down, &a, &OnceCell::new())
    }

    /// Router of block `il`: gate activation, selection bias (`router_bias`), top `n_expert_used_at(il)`.
    fn route_hcs(&self, il: usize, logits: &[f32]) -> Vec<(usize, f32)> {
        let c = &self.cfg;
        let mut probs = logits.to_vec();
        if c.router_sigmoid { for v in &mut probs { *v = ops::sigmoid(*v); } } else { ops::softmax(&mut probs); }
        let bias = (c.router_bias != RouterBias::None).then(|| self.f(il, "exp_probs_b.bias"));
        route_experts(logits, &probs, bias.as_deref(), c.router_bias, c.n_expert_used_at(il), c.expert_weights_scale)
    }

    /// The MoE of a static hyper-connection layer. With `moe_latent`, NemoChonk's latent shortcut MoE: the router and
    /// `ffn_latent_down` read `xsc`, the routed experts run in the latent space, their weighted sum goes through
    /// `ffn_routed_norm` and `ffn_latent_up`; the shared expert reads `x`. Otherwise the usual `moe` on `x`.
    fn latent_moe(&self, il: usize, x: &[f32], xsc: &[f32]) -> Vec<f32> {
        let c = &self.cfg;
        if c.moe_latent == 0 { return self.moe(il, x); }
        let q = OnceCell::new();
        let route = self.route_hcs(il, &self.mv_cached(&self.t(il, "ffn_gate_inp.weight"), xsc, &q));
        let zl = self.mv_cached(&self.t(il, "ffn_latent_down.weight"), xsc, &q);
        let routed = || {
            let (up, down, n) = (self.t(il, "ffn_up_exps.weight"), self.t(il, "ffn_down_exps.weight"), c.n_expert);
            let outs: Vec<Vec<f32>> = route.par_iter().map(|&(e, _)| self.relu2_ffn(&up.expert(e, n), &down.expert(e, n), &zl)).collect();
            self.latent_up(il, route.iter().map(|&(_, w)| w).zip(outs.iter().map(|o| &o[..])), zl.len())
        };
        let shared = || self.relu2_ffn(&self.t(il, "ffn_up_shexp.weight"), &self.t(il, "ffn_down_shexp.weight"), x);
        let (y, sh) = rayon::join(routed, shared);
        sh.into_iter().zip(y).map(|(s, y)| s + y).collect()
    }

    /// `ffn_latent_up · rmsnorm(sum_k w_k o_k; ffn_routed_norm)` of the weighted expert outputs, in route order.
    fn latent_up<'o>(&self, il: usize, outs: impl Iterator<Item = (f32, &'o [f32])>, width: usize) -> Vec<f32> {
        let mut y = vec![0f32; width];
        for (w, o) in outs { for (a, b) in y.iter_mut().zip(o) { *a += w * b; } }
        let mut yn = vec![0f32; width];
        ops::rms_norm(&y, &self.f(il, "ffn_routed_norm.weight"), self.cfg.eps, &mut yn);
        self.mv(&self.t(il, "ffn_latent_up.weight"), &yn)
    }

    /// `latent_moe` of each token: the router and the projections once for the chunk, each routed expert once for
    /// the tokens that chose it; every token's sum keeps its route order, so the bits are those of `latent_moe`.
    fn latent_moe_batch(&self, il: usize, xs: &[Vec<f32>], xscs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let c = &self.cfg;
        if c.moe_latent == 0 { return xs.iter().map(|x| self.moe(il, x)).collect(); }
        let q = OnceCell::new();
        let routes: Vec<Vec<(usize, f32)>> = self.mm(&self.t(il, "ffn_gate_inp.weight"), xscs, &q).iter().map(|l| self.route_hcs(il, l)).collect();
        let zls = self.mm(&self.t(il, "ffn_latent_down.weight"), xscs, &q);
        let n = c.n_expert;
        let mut by_expert = vec![Vec::new(); n];
        let rows: Vec<Vec<(usize, usize, f32)>> = routes.iter().enumerate().map(|(t, route)| {
            route.iter().map(|&(e, w)| { let row = by_expert[e].len(); by_expert[e].push(t); (e, row, w) }).collect()
        }).collect();
        let routed = || {
            let (up, down) = (self.t(il, "ffn_up_exps.weight"), self.t(il, "ffn_down_exps.weight"));
            let outs: Vec<Vec<Vec<f32>>> = by_expert.par_iter().enumerate().map(|(e, ts)| {
                if ts.is_empty() { return Vec::new(); }
                let zs: Vec<Vec<f32>> = ts.iter().map(|&t| zls[t].clone()).collect();
                if self.fast_matvec { self.relu2_ffn_batch(&up.expert(e, n), &down.expert(e, n), &zs) }
                else { zs.iter().map(|z| self.relu2_ffn(&up.expert(e, n), &down.expert(e, n), z)).collect() }
            }).collect();
            let width = zls.first().map_or(0, |z| z.len());
            let norm = self.f(il, "ffn_routed_norm.weight");
            let ys: Vec<Vec<f32>> = rows.iter().map(|route| {
                let mut y = vec![0f32; width];
                for &(e, row, w) in route { for (a, b) in y.iter_mut().zip(&outs[e][row]) { *a += w * b; } }
                let mut yn = vec![0f32; width];
                ops::rms_norm(&y, &norm, c.eps, &mut yn);
                yn
            }).collect();
            self.mm(&self.t(il, "ffn_latent_up.weight"), &ys, &OnceCell::new())
        };
        let shared = || self.relu2_ffn_batch(&self.t(il, "ffn_up_shexp.weight"), &self.t(il, "ffn_down_shexp.weight"), xs);
        let (ys, shs) = rayon::join(routed, shared);
        ys.into_iter().zip(shs).map(|(y, sh)| sh.into_iter().zip(y).map(|(s, y)| s + y).collect()).collect()
    }

    /// The pre-conv channels of a DeltaProduct layer for input `x`: `attn_q`, `attn_k`, `attn_v` concatenated
    /// (or `attn_qkv`).
    fn delta_qkv_tensors(&self, il: usize) -> Vec<Tensor<'a>> {
        if self.cfg.ssm_split_qkv { ["attn_q.weight", "attn_k.weight", "attn_v.weight"].map(|n| self.t(il, n)).to_vec() }
        else { vec![self.t(il, "attn_qkv.weight")] }
    }

    /// Gated DeltaProduct mixer of block `il` on the normed input `x` (llama.cpp nemochonk `build_gdp`).
    fn delta_product(&self, il: usize, x: &[f32], conv: &mut [f32], s: &mut [f32]) -> Vec<f32> {
        let q = OnceCell::new();
        let qkv: Vec<f32> = self.delta_qkv_tensors(il).iter().flat_map(|t| self.mv_cached(t, x, &q)).collect();
        let z = self.mv_cached(&self.t(il, "attn_gate.weight"), x, &q);
        let beta = self.mv_cached(&self.t(il, "ssm_beta.weight"), x, &q);
        let alpha = self.mv_cached(&self.t(il, "ssm_alpha.weight"), x, &q);
        let out = self.delta_product_mix(il, &qkv, &z, &beta, &alpha, conv, s);
        self.mv(&self.t(il, "ssm_out.weight"), &out)
    }

    fn delta_product_batch(&self, il: usize, xs: &[Vec<f32>], conv: &mut [f32], s: &mut [f32]) -> Vec<Vec<f32>> {
        let q = OnceCell::new();
        let parts: Vec<Vec<Vec<f32>>> = self.delta_qkv_tensors(il).iter().map(|t| self.mm(t, xs, &q)).collect();
        let z = self.mm(&self.t(il, "attn_gate.weight"), xs, &q);
        let beta = self.mm(&self.t(il, "ssm_beta.weight"), xs, &q);
        let alpha = self.mm(&self.t(il, "ssm_alpha.weight"), xs, &q);
        let outs: Vec<Vec<f32>> = (0..xs.len()).map(|t| {
            let qkv: Vec<f32> = parts.iter().flat_map(|p| p[t].iter().copied()).collect();
            self.delta_product_mix(il, &qkv, &z[t], &beta[t], &alpha[t], conv, s)
        }).collect();
        self.mm(&self.t(il, "ssm_out.weight"), &outs, &OnceCell::new())
    }

    /// The token's part of `delta_product` between its projections (`beta`, `alpha` raw) and `ssm_out`: the causal
    /// conv + SiLU over [q | k_0..k_r | v_0..v_r], the q / k L2 norms, the decay `g = softplus(alpha + dt_bias) * a`
    /// applied once, `ssm_steps` delta-rule updates with the step-major k, v and beta, the read with q, then the gate
    /// before the per-head RMSNorm: `rmsnorm(o * silu(z)) * ssm_norm`. Advances `conv` and `s`.
    fn delta_product_mix(&self, il: usize, qkv: &[f32], z: &[f32], beta: &[f32], alpha: &[f32], conv: &mut [f32], s: &mut [f32]) -> Vec<f32> {
        let c = &self.cfg;
        let (dk, nh, steps, kw) = (c.ssm_d_state, c.ssm_dt_rank, c.ssm_steps.max(1), c.ssm_conv);
        let dv = c.ssm_dv();
        let channels = c.ssm_channels();
        assert_eq!(qkv.len(), channels, "blk.{il}: DeltaProduct projections give {} channels, expected {channels}", qkv.len());
        assert_eq!(beta.len(), steps * nh, "blk.{il}: ssm_beta rows");

        let beta: Vec<f32> = beta.iter().map(|&b| ops::sigmoid(b)).collect();
        let (dt_bias, a) = (self.f(il, "ssm_dt.bias"), self.f(il, "ssm_a"));
        let decay: Vec<f32> = (0..nh).map(|h| (ops::softplus(alpha[h] + dt_bias[h]) * a[h]).exp()).collect();

        // Causal depthwise conv over [state..., current], then SiLU (independent per channel).
        let w = self.f(il, "ssm_conv1d.weight");
        let conv_ref: &[f32] = &*conv;
        let mut y = vec![0f32; channels];
        y.par_chunks_mut(1024).enumerate().for_each(|(ci, dst)| {
            let base = ci * 1024;
            for (off, yo) in dst.iter_mut().enumerate() {
                let ch = base + off;
                let mut acc = 0.0;
                for k in 0..kw - 1 { acc += conv_ref[k * channels + ch] * w[ch * kw + k]; }
                acc += qkv[ch] * w[ch * kw + kw - 1];
                *yo = ops::silu(acc);
            }
        });
        conv.copy_within(channels.., 0);
        conv[(kw - 2) * channels..].copy_from_slice(qkv);

        let qk = nh * dk * (1 + steps);
        for hd in y[..qk].chunks_exact_mut(dk) { l2_norm_eps(hd, c.ssm_l2_eps); }
        let (q, rest) = y.split_at(nh * dk);
        let (k, v) = rest.split_at(steps * nh * dk);

        let norm_w = self.f(il, "ssm_norm.weight");
        let per_head_norm = norm_w.len() == nh * dv;
        let scale = 1.0 / (dk as f32).sqrt();
        let mut out = vec![0f32; nh * dv];
        out.par_chunks_mut(dv).zip(s.par_chunks_mut(dv * dk)).enumerate().for_each(|(h, (oh, sm))| {
            let ks: Vec<&[f32]> = (0..steps).map(|p| &k[(p * nh + h) * dk..(p * nh + h + 1) * dk]).collect();
            let vs: Vec<&[f32]> = (0..steps).map(|p| &v[(p * nh + h) * dv..(p * nh + h + 1) * dv]).collect();
            let betas: Vec<f32> = (0..steps).map(|p| beta[p * nh + h]).collect();
            let mut o = vec![0f32; dv];
            delta_product_head(sm, &ks, &vs, &betas, &q[h * dk..(h + 1) * dk], decay[h], scale, &mut o);
            for (x, zz) in o.iter_mut().zip(&z[h * dv..(h + 1) * dv]) { *x *= ops::silu(*zz); }
            let nw = if per_head_norm { &norm_w[h * dv..(h + 1) * dv] } else { &norm_w[..dv] };
            ops::rms_norm(&o, nw, c.eps, oh);
        });
        out
    }

    /// The DSA indexer key of one token from its raw `indexer.attn_k` output: LayerNorm with bias.
    fn dsa_key(&self, il: usize, raw: &[f32]) -> Vec<f32> {
        let mut k = vec![0f32; raw.len()];
        ops::layer_norm(raw, &self.f(il, "indexer.k_norm.weight"), &self.f(il, "indexer.k_norm.bias"), self.cfg.ln_eps, &mut k);
        k
    }

    /// The indexer query input: LayerNorm (with bias) of the mixer input over n_embd.
    fn dsa_query_in(&self, il: usize, x: &[f32]) -> Vec<f32> {
        let mut qn = vec![0f32; x.len()];
        ops::layer_norm(x, &self.f(il, "indexer.q_norm.weight"), &self.f(il, "indexer.q_norm.bias"), self.cfg.ln_eps, &mut qn);
        qn
    }

    /// Whether row `pos` (seeing cells 0..=pos) runs the indexer. llama.cpp skips it while the padded cache window
    /// fits in top_k and otherwise masks the selection with the causal mask, which is the same set: every visible
    /// cell while at most top_k are visible.
    fn dsa_sparse(&self, pos: usize) -> bool { self.cfg.idx_dsa && self.cfg.idx_top_k > 0 && pos + 1 > self.cfg.idx_top_k }

    /// NoPE attention with the DSA indexer (llama.cpp nemochonk `build_mqa` + `build_indexer_mask`). The indexer key
    /// of every token is cached in `ik`, the selection runs only once the row sees more than top_k cells.
    fn dsa_attention(&self, il: usize, x: &[f32], kc: &mut Vec<f32>, vc: &mut Vec<f32>, ik: &mut Vec<f32>, pos: usize) -> Vec<f32> {
        let c = &self.cfg;
        let q = OnceCell::new();
        let qg = self.mv_cached(&self.t(il, "attn_q.weight"), x, &q);
        let kraw = self.mv_cached(&self.t(il, "attn_k.weight"), x, &q);
        let v = self.mv_cached(&self.t(il, "attn_v.weight"), x, &q);
        let cells = if c.idx_dsa {
            ik.extend(self.dsa_key(il, &self.mv_cached(&self.t(il, "indexer.attn_k.weight"), x, &q)));
            if self.dsa_sparse(pos) {
                let iq = self.mv(&self.t(il, "indexer.attn_q_b.weight"), &self.dsa_query_in(il, x));
                let wts = self.dsa_weights(self.mv_cached(&self.t(il, "indexer.proj.weight"), x, &q));
                dsa_cells(&iq, &wts, ik, c.idx_head_dim, pos, c.idx_top_k)
            } else { self.cells(il, pos) }
        } else { self.cells(il, pos) };
        let out = self.attn_mix(il, &qg, &kraw, &v, kc, vc, &cells, pos, [pos as i32; 4]);
        self.mv(&self.t(il, "attn_output.weight"), &out)
    }

    /// `indexer.proj · x / sqrt(head_dim * heads)`.
    fn dsa_weights(&self, mut w: Vec<f32>) -> Vec<f32> {
        let s = 1.0 / ((self.cfg.idx_head_dim * self.cfg.idx_n_head) as f32).sqrt();
        for v in &mut w { *v *= s; }
        w
    }

    fn dsa_attention_batch(&self, il: usize, xs: &[Vec<f32>], kc: &mut Vec<f32>, vc: &mut Vec<f32>, ik: &mut Vec<f32>, pos: usize) -> Vec<Vec<f32>> {
        let c = &self.cfg;
        let q = OnceCell::new();
        let qg = self.mm(&self.t(il, "attn_q.weight"), xs, &q);
        let kraw = self.mm(&self.t(il, "attn_k.weight"), xs, &q);
        let vv = self.mm(&self.t(il, "attn_v.weight"), xs, &q);
        let (keys, iq, wts) = if c.idx_dsa {
            let keys: Vec<Vec<f32>> = self.mm(&self.t(il, "indexer.attn_k.weight"), xs, &q).iter().map(|k| self.dsa_key(il, k)).collect();
            let sparse = (0..xs.len()).any(|t| self.dsa_sparse(pos + t));
            let (iq, wts) = if sparse {
                let qn: Vec<Vec<f32>> = xs.iter().map(|x| self.dsa_query_in(il, x)).collect();
                (self.mm(&self.t(il, "indexer.attn_q_b.weight"), &qn, &OnceCell::new()),
                 self.mm(&self.t(il, "indexer.proj.weight"), xs, &q).into_iter().map(|w| self.dsa_weights(w)).collect())
            } else { (Vec::new(), Vec::new()) };
            (keys, iq, wts)
        } else { (Vec::new(), Vec::new(), Vec::new()) };
        let outs: Vec<Vec<f32>> = (0..xs.len()).map(|t| {
            let cells = if c.idx_dsa {
                ik.extend_from_slice(&keys[t]);
                if self.dsa_sparse(pos + t) { dsa_cells(&iq[t], &wts[t], ik, c.idx_head_dim, pos + t, c.idx_top_k) } else { self.cells(il, pos + t) }
            } else { self.cells(il, pos + t) };
            self.attn_mix(il, &qg[t], &kraw[t], &vv[t], kc, vc, &cells, pos + t, [(pos + t) as i32; 4])
        }).collect();
        self.mm(&self.t(il, "attn_output.weight"), &outs, &OnceCell::new())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rand_vec(seed: &mut u32, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| {
            *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            scale * ((*seed >> 8) as f32 / 16777216.0 * 2.0 - 1.0)
        }).collect()
    }

    /// llama.cpp runs a DeltaProduct token as `steps` plain gated delta-rule tokens over a square state (v padded to
    /// dk with zeros): the decay only on the first, a zero query on all but the last, whose output is kept.
    #[test]
    fn delta_product_matches_the_pseudo_token_expansion() {
        let (dk, dv, steps) = (16usize, 8usize, 3usize);
        let mut seed = 7;
        let q = rand_vec(&mut seed, dk, 1.0);
        let ks: Vec<Vec<f32>> = (0..steps).map(|_| { let mut k = rand_vec(&mut seed, dk, 1.0); l2_norm_eps(&mut k, 1e-6); k }).collect();
        let vs: Vec<Vec<f32>> = (0..steps).map(|_| rand_vec(&mut seed, dv, 1.0)).collect();
        let betas: Vec<f32> = rand_vec(&mut seed, steps, 1.0).into_iter().map(ops::sigmoid).collect();
        let s0 = rand_vec(&mut seed, dv * dk, 0.5);
        let (decay, scale) = (0.83f32, 1.0 / (dk as f32).sqrt());

        let mut sm = s0.clone();
        let mut o = vec![0f32; dv];
        let kr: Vec<&[f32]> = ks.iter().map(|k| &k[..]).collect();
        let vr: Vec<&[f32]> = vs.iter().map(|v| &v[..]).collect();
        delta_product_head(&mut sm, &kr, &vr, &betas, &q, decay, scale, &mut o);

        // Reference: S[i][j] (key i, value j), dk x dk, the pseudo tokens of llama.cpp nemochonk `build_gdp`.
        let mut sr = vec![0f32; dk * dk];
        for j in 0..dv { for i in 0..dk { sr[i * dk + j] = s0[j * dk + i]; } }
        let mut out = vec![0f32; dk];
        for p in 0..steps {
            let g = if p == 0 { decay } else { 1.0 };
            let qp: Vec<f32> = if p + 1 == steps { q.clone() } else { vec![0.0; dk] };
            let mut vp = vs[p].clone();
            vp.resize(dk, 0.0);
            for x in sr.iter_mut() { *x *= g; }
            for j in 0..dk {
                let mem: f32 = (0..dk).map(|i| sr[i * dk + j] * ks[p][i]).sum();
                let d = betas[p] * (vp[j] - mem);
                for i in 0..dk { sr[i * dk + j] += ks[p][i] * d; }
            }
            for j in 0..dk { out[j] = (0..dk).map(|i| sr[i * dk + j] * qp[i]).sum::<f32>() * scale; }
        }
        for j in 0..dv {
            assert!((o[j] - out[j]).abs() < 1e-5, "o[{j}] {} vs {}", o[j], out[j]);
            for i in 0..dk { assert!((sm[j * dk + i] - sr[i * dk + j]).abs() < 1e-5, "state ({i},{j})"); }
        }
        // The padded value columns stay zero.
        for j in dv..dk { for i in 0..dk { assert!(sr[i * dk + j].abs() < 1e-6); } }
    }

    #[test]
    fn static_hyper_connection_read_and_write() {
        let n = 5;
        let mut seed = 3;
        let r = rand_vec(&mut seed, 3 * n, 2.0);
        let (w, norm) = ([0.2f32, 0.7, 0.4], rand_vec(&mut seed, n, 1.0));
        let x = hcs_read(&r, &w, &norm, 1e-5);
        let sum: Vec<f32> = (0..n).map(|e| (0..3).map(|s| w[s] * r[s * n + e]).sum()).collect();
        let rms = (sum.iter().map(|v| v * v).sum::<f32>() / n as f32 + 1e-5).sqrt();
        for e in 0..n { assert!((x[e] - sum[e] / rms * norm[e]).abs() < 1e-5); }

        let mix = [0.9f32, 0.01, -0.02, 0.03, 0.95, 0.0, 0.1, -0.1, 0.92];
        let (ww, u) = ([1.1f32, 0.3, 1.9], rand_vec(&mut seed, n, 1.0));
        let mut r2 = r.clone();
        hcs_write(&mut r2, &mix, &ww, &u);
        for i in 0..3 {
            for e in 0..n {
                let want = (0..3).map(|j| mix[i * 3 + j] * r[j * n + e]).sum::<f32>() + ww[i] * u[e];
                assert!((r2[i * n + e] - want).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn clamped_squared_relu() {
        assert_eq!(relu2_clamped(-3.0, 16.0), 0.0);
        let x = 2.0f32;
        assert!((relu2_clamped(x, 16.0) - (16.0 * (x / 16.0).tanh()).powi(2)).abs() < 1e-6);
        // Large pre-activations saturate at c^2 instead of growing like x^2.
        assert!(relu2_clamped(1000.0, 16.0) <= 256.0 + 1e-3 && relu2_clamped(1000.0, 16.0) > 255.0);
        assert_eq!(relu2_clamped(3.0, 0.0), 9.0);
    }

    #[test]
    fn l2_norm_matches_the_ggml_form() {
        let mut x = vec![3.0f32, 4.0];
        l2_norm_eps(&mut x, 1e-6);
        let s = (25.0f32 + 1e-6).sqrt();
        assert!((x[0] - 3.0 / s).abs() < 1e-6 && (x[1] - 4.0 / s).abs() < 1e-6);
    }

    #[test]
    fn dsa_selection_is_dense_then_top_k_of_the_relu_scores() {
        let (d, nh) = (4usize, 2usize);
        let mut seed = 11;
        let n = 40;
        let ik = rand_vec(&mut seed, n * d, 1.0);
        let iq = rand_vec(&mut seed, nh * d, 1.0);
        let wts = [0.7f32, -0.4];
        assert_eq!(dsa_cells(&iq, &wts, &ik, d, 5, 8), (0..6).collect::<Vec<_>>());
        assert_eq!(dsa_cells(&iq, &wts, &ik, d, 7, 8), (0..8).collect::<Vec<_>>());
        for pos in [8usize, 20, 39] {
            let got = dsa_cells(&iq, &wts, &ik, d, pos, 8);
            let score: Vec<f32> = (0..=pos).map(|j| (0..nh).map(|h| {
                let qk: f32 = (0..d).map(|i| iq[h * d + i] * ik[j * d + i]).sum();
                qk.max(0.0) * wts[h]
            }).sum()).collect();
            assert_eq!(got.len(), 8);
            let low = got.iter().map(|&j| score[j]).fold(f32::INFINITY, f32::min);
            assert!((0..=pos).filter(|j| !got.contains(j)).all(|j| score[j] <= low), "pos {pos}");
        }
        let zero = vec![0f32; n * d];
        assert_eq!(dsa_cells(&iq, &wts, &zero, d, 20, 3), vec![0, 1, 2]);
    }

    /// Among tied cells `heap_select_top` keeps the ones `std::partial_sort` (libstdc++ 13, what llama.cpp's CPU
    /// `top_k` runs) keeps; the expected sets were printed by a C++ program over the same scores.
    #[test]
    fn dsa_ties_follow_libstdcxx_partial_sort() {
        let sel = |s: &[f32], k: usize| { let mut v = heap_select_top(s, k); v.sort_unstable(); v };
        // Position 9 of layer 1 in the parity model: three cells at exactly 0 for two places.
        assert_eq!(sel(&[0.0, 0.29, 0.39, 0.0, 0.69, 1.5, -0.06, 0.0, 0.08, 0.97], 8), [1, 2, 3, 4, 5, 7, 8, 9]);
        assert_eq!(sel(&[0.5, 0.0, 0.0, 0.5, 1.0, 0.0, 0.5, 1.0, 0.0, 0.5, 0.0, 1.0, 0.5, 0.5], 5), [3, 4, 6, 7, 11]);
        assert_eq!(sel(&[0.0; 12], 4), [0, 1, 2, 3]);
        assert_eq!(sel(&[2.0, 1.0, 1.0, 1.0, 1.0, 3.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 4.0, 1.0], 6), [0, 1, 3, 4, 5, 15]);
        // Distinct scores: the true top k.
        let mut seed = 5;
        let s = rand_vec(&mut seed, 300, 1.0);
        let mut want = ops::top_k(&s, 37);
        want.sort_unstable();
        assert_eq!(sel(&s, 37), want);
    }

    fn max_diff(a: &[f32], b: &[f32]) -> f32 { a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max) }

    fn tiny(tag: &str, top_k: u32) -> (std::path::PathBuf, crate::gguf::Gguf) {
        let p = std::env::temp_dir().join(format!("strata-nemochonk-{tag}-{}.gguf", std::process::id()));
        crate::testutil::make_nemochonk(&p, top_k);
        let g = crate::gguf::Gguf::open(&p).unwrap();
        (p, g)
    }

    #[test]
    fn nemochonk_config_reads_the_per_layer_arrays() {
        let (p, g) = tiny("cfg", 4);
        let c = ModelConfig::from_gguf(&g).unwrap();
        std::fs::remove_file(&p).ok();
        assert_eq!(c.layers, [LayerKind::Delta, LayerKind::Attn, LayerKind::Delta, LayerKind::Delta]);
        assert_eq!(c.ffn_kinds, [FfnKind::Dense, FfnKind::Moe, FfnKind::None, FfnKind::Moe]);
        assert!(c.is_moe_layer(1) && !c.is_moe_layer(0) && !c.is_moe_layer(2));
        assert_eq!((c.n_head_kv, c.n_head_kv_at(0), c.n_head_kv_at(1)), (1, 0, 1));
        assert_eq!((c.n_ff, c.n_ff_exp, c.n_expert_used_at(3)), (64, 32, 2));
        assert!(c.hc_static && c.hc_n == 3 && c.ssm_steps == 3 && c.ssm_split_qkv && c.ssm_gate_first && c.idx_dsa && c.moe_shortcut);
        assert_eq!(c.ssm_channels(), 32 + 3 * (32 + 16));
        assert_eq!((c.router_bias, c.relu2_clamp, c.moe_latent, c.ln_eps), (RouterBias::Score, 16.0, 16, 1e-6));
        assert!(c.router_sigmoid && !c.attn_qk_norm && c.rope_layer.iter().all(|&r| !r));
        // The aliases give the DeltaNet names of the main path.
        let w = crate::weights::Weights::new(&g).unwrap();
        assert_eq!(w.layer(0, "ssm_out.weight").unwrap().rows, 64);
        assert_eq!(w.layer(0, "ssm_a").unwrap().cols, 2);
    }

    /// Prefill in chunks (the matrices once per chunk) gives the logits and state of stepping token by token, in the
    /// reference and in the fast CPU path, across the DSA top_k (4) so the sparse selection runs in both.
    #[test]
    fn nemochonk_prefill_matches_stepping() {
        let (p, g) = tiny("prefill", 4);
        let toks: Vec<u32> = (0..13).map(|i| (i * 7 + 3) % 32).collect();
        for fast in [false, true] {
            let m = Model::load_with_matvec(&g, None, &[], fast).unwrap();
            let mut st = State::new(&m.cfg);
            let stepped: Vec<Vec<f32>> = toks.iter().map(|&t| m.step(&mut st, t)).collect();
            assert!(stepped.iter().flatten().all(|v| v.is_finite()));
            let next = m.step(&mut st, 5);
            for chunk in [1usize, 5, 32] {
                let mut sp = State::new(&m.cfg);
                let last = m.prefill_hcs(&mut sp, &toks, chunk, &mut |_| {});
                let tol = if fast { 1e-4 } else { 1e-6 };
                assert!(max_diff(&last, stepped.last().unwrap()) <= tol, "fast {fast} chunk {chunk}: {}", max_diff(&last, stepped.last().unwrap()));
                assert_eq!(sp.pos, toks.len());
                assert!(max_diff(&m.step(&mut sp, 5), &next) <= tol, "fast {fast} chunk {chunk}: next step");
            }
        }
        std::fs::remove_file(&p).ok();
    }

    /// `cpu_moe::experts` (what the GPU path's CPU worker runs for experts not in VRAM) handles the non-gated
    /// latent-width experts: the same weighted sum as the forward's own expert loop.
    #[test]
    fn nemochonk_cpu_moe_runs_the_ungated_latent_experts() {
        let (p, g) = tiny("cpumoe", 4);
        let m = Model::load(&g).unwrap();
        assert!(crate::cpu_moe::experts_ungated(&m, 1) && crate::cpu_moe::expert_width(&m, 1) == 16);
        let z: Vec<f32> = (0..16).map(|i| (i as f32 * 0.37).sin()).collect();
        let sel = [(2usize, 0.7f32), (0, 0.3)];
        let y = crate::cpu_moe::experts(&m, 1, &z, &sel);
        let (up, down) = (m.t(1, "ffn_up_exps.weight"), m.t(1, "ffn_down_exps.weight"));
        let mut want = vec![0f32; 16];
        for &(e, w) in &sel {
            for (a, b) in want.iter_mut().zip(m.relu2_ffn(&up.expert(e, 4), &down.expert(e, 4), &z)) { *a += w * b; }
        }
        assert!(max_diff(&y, &want) < 1e-4, "{}", max_diff(&y, &want));
        let multi = crate::cpu_moe::experts_multi(&m, 1, &[z.clone(), z.clone()], &[sel.to_vec(), vec![(3, 1.0)]]);
        assert!(max_diff(&multi[0], &y) < 1e-6);
        assert_eq!(multi[1].len(), 16);
        std::fs::remove_file(&p).ok();
    }

    /// With top_k 4 the attention layer sees only the selected cells after position 3: the logits match a model
    /// whose indexer never selects (top_k 1000) up to there and differ after.
    #[test]
    fn nemochonk_dsa_selects_after_top_k() {
        let (p4, g4) = tiny("k4", 4);
        let (pk, gk) = tiny("k1000", 1000);
        let (m4, mk) = (Model::load(&g4).unwrap(), Model::load(&gk).unwrap());
        let (mut s4, mut sk) = (State::new(&m4.cfg), State::new(&mk.cfg));
        for (i, t) in (0..10u32).map(|i| (i * 11 + 1) % 32).enumerate() {
            let d = max_diff(&m4.step(&mut s4, t), &mk.step(&mut sk, t));
            if i < 4 { assert_eq!(d, 0.0, "position {i}"); } else if i >= 6 { assert!(d > 0.0, "position {i}"); }
        }
        std::fs::remove_file(&p4).ok();
        std::fs::remove_file(&pk).ok();
    }

    #[test]
    fn router_bias_spaces() {
        let logits = [0.0f32, 1.0, -1.0, 2.0];
        let probs: Vec<f32> = logits.iter().map(|&v| ops::sigmoid(v)).collect();
        let bias = [3.0f32, 0.0, 0.0, -10.0];
        let r = route_experts(&logits, &probs, Some(&bias), RouterBias::Score, 2, 3.16);
        assert_eq!(r.iter().map(|e| e.0).collect::<Vec<_>>(), [0, 1]);
        let sum = probs[0] + probs[1];
        assert!((r[0].1 - probs[0] / sum * 3.16).abs() < 1e-6 && (r[1].1 - probs[1] / sum * 3.16).abs() < 1e-6);
        // In logit space the bias is added to the raw logits: 0 + 0.5 beats -1 + 0 but not 1 + 0.
        let bias = [0.5f32, 0.0, 0.0, -10.0];
        let r = route_experts(&logits, &probs, Some(&bias), RouterBias::Logit, 2, 0.0);
        assert_eq!(r.iter().map(|e| e.0).collect::<Vec<_>>(), [1, 0]);
        assert!((r[0].1 + r[1].1 - 1.0).abs() < 1e-6);
        let r = route_experts(&logits, &probs, None, RouterBias::None, 1, 0.0);
        assert_eq!(r[0].0, 3);
    }
}
