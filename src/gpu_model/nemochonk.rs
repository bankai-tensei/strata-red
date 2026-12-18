//! NemoChonk (`ModelConfig::hc_static`, Mistral 5 NemoChonk Nano) on the GPU: the CPU reference is
//! `model::nemochonk`. A block reads its mixer input from the 3 static hyper-connection streams in `x` (rows of
//! hc * n_embd), runs a Gated DeltaProduct or a NoPE MQA with the DSA lightning indexer, writes the output back to
//! the streams, then the same for its FFN: none, an ungated clamped-relu^2 dense FFN, or the latent MoE (router and
//! `ffn_latent_down` on the pre-mixer shortcut read, experts at the latent width, `ffn_routed_norm`, `ffn_latent_up`,
//! plus a shared expert on the post-mixer read). The MoE's routing reads only the shortcut, so it runs before the
//! mixer: the CPU expert worker computes its experts while the GPU runs the mixer.
//!
//! Prompts run through `step_all` (TMAX tokens a forward); `step_rows` (`serve --parallel`) runs the batched row
//! kernels with the per-row state addresses in `row_tab` (the DSA key caches in its second section).

use super::*;
use crate::config::{FfnKind, RouterBias};

/// Offsets of the per-block hyper-connection coefficients in `NcLayer::hc` (floats; slots for up to 4 streams).
const HC_AR: usize = 0;
const HC_AM: usize = 4;
const HC_AW: usize = 20;
const HC_FR: usize = 24;
const HC_FM: usize = 28;
const HC_FW: usize = 44;
const HC_MR: usize = 48;
const HC_LEN: usize = 52;

/// The DSA lightning indexer of an attention block: key projection and its LayerNorm, query projection (on the
/// LayerNorm of the mixer input), head weights, and each slot's key cache (`idx_head_dim` floats a position).
pub(super) struct NcDsa {
    k: GpuTensor, kn_w: GpuTensor, kn_b: GpuTensor, qb: GpuTensor, qn_w: GpuTensor, qn_b: GpuTensor, proj: GpuTensor,
    pub(super) ik: Vec<Buf>,
}

pub(super) enum NcFfn {
    None,
    Dense { up: GpuTensor, down: GpuTensor },
    /// The router and its selection bias are `Ffn::Moe`'s; the experts are in the expert cache.
    Moe { pre: GpuTensor, latent_down: GpuTensor, latent_up: GpuTensor, routed_norm: GpuTensor, shared: Option<(GpuTensor, GpuTensor)> },
}

/// What a NemoChonk block has besides `Layer::mixer` (a DeltaProduct's q projection is `Mixer::Delta::qkv`; its k and
/// v projections are `delta_kv`) and `Layer::ffn`.
pub(super) struct NcLayer {
    hc: Buf,
    attn_norm: GpuTensor,
    ffn_norm: Option<GpuTensor>,
    delta_kv: Option<(GpuTensor, GpuTensor)>,
    /// Heads the DeltaProduct's `ssm_norm` covers (1: one weight shared by all heads).
    norm_heads: usize,
    pub(super) dsa: Option<NcDsa>,
    ffn: NcFfn,
}

/// What the GPU path takes; the rest stays on the CPU (`--gpu` left out).
pub(super) fn check(m: &Model, gpu: &dyn Backend, k: usize) -> anyhow::Result<()> {
    let c = &m.cfg;
    let what = |s: &str| format!("'{}' on the GPU: {s}; leave out --gpu", c.arch);
    ensure!((1..=4).contains(&c.hc_n), what("1 to 4 hyper-connection streams"));
    ensure!(gpu.name() != "vulkan", what("the Vulkan backend has no NemoChonk kernels"));
    ensure!(k == 0 && c.dflash.is_none(), what("no speculative decoding (MTP / draft models)"));
    ensure!(c.relu2_clamp > 0.0, what("the FFNs must be clamped relu^2"));
    ensure!(!c.attn_qk_norm && !c.q_gate && !c.attn_sinks, what("attention without Q/K norms, gates or sinks"));
    ensure!(c.layers.iter().enumerate().all(|(il, &kind)| kind != LayerKind::Attn || !c.rope_layer.get(il).copied().unwrap_or(true)),
        what("NoPE attention only"));
    ensure!(c.ssm_n_group == c.ssm_dt_rank && c.ssm_steps.max(1) <= 4 && matches!(c.ssm_d_state, 64 | 128 | 256),
        what("DeltaProduct with as many key as value heads, up to 4 steps, key heads of 64/128/256"));
    ensure!(!c.idx_dsa || c.idx_top_k == 0 || (c.idx_head_dim == 128 && c.idx_n_head <= 8), what("DSA indexer heads of 128, at most 8"));
    if (0..c.n_layer).any(|il| c.is_moe_layer(il)) {
        ensure!(c.moe_latent > 0 && c.moe_shortcut, what("latent shortcut MoE only"));
        ensure!((0..c.n_layer).all(|il| c.n_expert_used_at(il) == c.n_expert_used), what("one expert count for all layers"));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn load_layer(m: &Model, gpu: &dyn Backend, lt: &dyn Fn(usize, &str) -> anyhow::Result<GpuTensor>, il: usize, kind: LayerKind,
                         ns: usize, ctx: usize, kvb: &dyn Fn(bool) -> anyhow::Result<Buf>) -> anyhow::Result<Layer> {
    let c = &m.cfg;
    let t = |s: &str| lt(il, s);
    let fk = c.ffn_kind(il);
    let hcn = c.hc_n;
    let mut co = vec![0f32; HC_LEN];
    let mut put = |off: usize, name: &str, n: usize| -> anyhow::Result<()> {
        let v = m.w.layer(il, name)?.to_f32().to_vec();
        ensure!(v.len() == n, "blk.{il}.{name}: {} values, expected {n}", v.len());
        co[off..off + n].copy_from_slice(&v);
        Ok(())
    };
    put(HC_AR, "hc_attn_read.weight", hcn)?;
    put(HC_AM, "hc_attn_mix.weight", hcn * hcn)?;
    put(HC_AW, "hc_attn_write.weight", hcn)?;
    if fk != FfnKind::None {
        put(HC_FR, "hc_ffn_read.weight", hcn)?;
        put(HC_FM, "hc_ffn_mix.weight", hcn * hcn)?;
        put(HC_FW, "hc_ffn_write.weight", hcn)?;
    }
    if fk == FfnKind::Moe { put(HC_MR, "hc_moe_read.weight", hcn)?; }
    let hc = gpu.zeros::<f32>(HC_LEN)?;
    gpu.put(&co, &hc, 0)?;

    let (mixer, delta_kv, norm_heads, dsa) = if kind == LayerKind::Delta {
        let ch = c.ssm_channels();
        let (dk, nv, dv) = (c.ssm_d_state, c.ssm_dt_rank, c.ssm_dv());
        let norm_len = m.w.layer(il, "ssm_norm.weight")?.to_f32().len();
        ensure!(norm_len == dv || norm_len == nv * dv, "blk.{il}.ssm_norm.weight: {norm_len} values");
        let mixer = Mixer::Delta {
            qkv: t("attn_q.weight")?, gate: t("attn_gate.weight")?, beta: t("ssm_beta.weight")?, alpha: t("ssm_alpha.weight")?,
            dt_bias: t("ssm_dt.bias")?, a: t("ssm_a")?, conv_w: t("ssm_conv1d.weight")?, norm: t("ssm_norm.weight")?, out: t("ssm_out.weight")?,
            conv: (0..ns).map(|_| gpu.zeros::<f32>((c.ssm_conv - 1) * ch)).collect::<anyhow::Result<_>>()?,
            s: (0..ns).map(|_| gpu.zeros::<f32>(nv * dv * dk)).collect::<anyhow::Result<_>>()?,
            snap: None,
        };
        (mixer, Some((t("attn_k.weight")?, t("attn_v.weight")?)), norm_len / dv, None)
    } else {
        let mixer = Mixer::Attn {
            q: t("attn_q.weight")?, k: t("attn_k.weight")?, v: t("attn_v.weight")?, qn: None, kn: None, gate: None, o: t("attn_output.weight")?,
            kc: (0..ns).map(|_| kvb(false)).collect::<anyhow::Result<_>>()?,
            vc: (0..ns).map(|_| kvb(true)).collect::<anyhow::Result<_>>()?,
            qsa: None, sink: None,
        };
        // A context that never sees more than top_k cells never selects: no indexer at all.
        let dsa = if dsa_on(m, ctx) {
            Some(NcDsa {
                k: t("indexer.attn_k.weight")?, kn_w: t("indexer.k_norm.weight")?, kn_b: t("indexer.k_norm.bias")?,
                qb: t("indexer.attn_q_b.weight")?, qn_w: t("indexer.q_norm.weight")?, qn_b: t("indexer.q_norm.bias")?, proj: t("indexer.proj.weight")?,
                ik: (0..ns).map(|_| gpu.zeros::<f32>(ctx * c.idx_head_dim)).collect::<anyhow::Result<_>>()?,
            })
        } else { None };
        (mixer, None, 1, dsa)
    };
    let (ffn, nf, ffn_norm) = match fk {
        FfnKind::None => (Ffn::None, NcFfn::None, None),
        FfnKind::Dense => (Ffn::None, NcFfn::Dense { up: t("ffn_up.weight")?, down: t("ffn_down.weight")? }, Some(t("ffn_norm.weight")?)),
        FfnKind::Moe => {
            let bias = if c.router_bias != RouterBias::None { Some(t("exp_probs_b.bias")?) } else { None };
            let shared = if m.w.layer(il, "ffn_up_shexp.weight").is_ok() { Some((t("ffn_up_shexp.weight")?, t("ffn_down_shexp.weight")?)) } else { None };
            (Ffn::Moe { router: t("ffn_gate_inp.weight")?, shared: None, bias },
             NcFfn::Moe { pre: t("ffn_pre_exp_norm.weight")?, latent_down: t("ffn_latent_down.weight")?, latent_up: t("ffn_latent_up.weight")?,
                          routed_norm: t("ffn_routed_norm.weight")?, shared },
             Some(t("ffn_norm.weight")?))
        }
    };
    let nc = NcLayer { hc, attn_norm: t("attn_norm.weight")?, ffn_norm, delta_kv, norm_heads, dsa, ffn: nf };
    Ok(Layer { attn_norm: None, post_norm: None, hc: None, mhc: None, ple: None, mixer, ffn, nc: Some(Box::new(nc)) })
}

/// Whether the attention blocks run the DSA indexer: a row can see more than top_k cells.
fn dsa_on(m: &Model, ctx: usize) -> bool {
    let c = &m.cfg;
    c.idx_dsa && c.idx_top_k > 0 && ctx > c.idx_top_k
}

/// Largest row count of `name` over the layers that have it.
fn rows_max(m: &Model, name: &str) -> usize {
    (0..m.cfg.n_layer).filter_map(|il| m.w.layer(il, name).ok().map(|t| t.rows)).max().unwrap_or(0)
}

/// Scratch rows (floats a token, TMAX tokens) of the NemoChonk blocks, besides the common ones.
pub(super) fn scratch_sizes(m: &Model) -> Vec<(&'static str, usize)> {
    let c = &m.cfg;
    let ne = c.n_embd;
    let lat = c.moe_latent.max(1);
    let ffe = rows_max(m, "ffn_up_exps.weight") / c.n_expert.max(1);
    let ff = (c.n_expert_used.max(1) * ffe).max(rows_max(m, "ffn_up.weight")).max(rows_max(m, "ffn_up_shexp.weight"));
    let sh = rows_max(m, "ffn_up_shexp.weight").max(1);
    let (di, dn) = (c.idx_head_dim.max(1), c.idx_n_head.max(1));
    vec![
        ("ncr", ne), ("ncs", ne), ("ncsq", ne * 9 / 32), ("ncb", c.ssm_steps.max(1) * c.ssm_dt_rank.max(1)),
        ("hl", lat), ("hlq", lat * 9 / 32), ("ncu", ff), ("ncuq", ff * 9 / 32), ("ncyl", lat), ("ncyn", lat), ("ncynq", lat * 9 / 32),
        ("ncy1", ne), ("ncy2", ne), ("ncsh", sh), ("ncshq", sh * 9 / 32),
        ("nik", di), ("niq", dn * di), ("nqn", ne), ("niw", dn),
    ]
}

/// The buffers that are not TMAX rows of a token: the head's stream read weights, and with the DSA indexer the score
/// rows (ctx a row), the cell lists (1 + top_k a row) and the tie-replay heap (top_k a row).
pub(super) fn scratch_extra(m: &Model, gpu: &dyn Backend, ctx: usize, bufs: &mut HashMap<&'static str, Buf>) -> anyhow::Result<()> {
    let c = &m.cfg;
    if let Ok(t) = m.w.get("hc_head_read.weight") {
        let v = t.to_f32().to_vec();
        ensure!(v.len() == c.hc_n, "hc_head_read.weight: {} values, expected {}", v.len(), c.hc_n);
        let b = gpu.zeros::<f32>(v.len())?;
        gpu.put(&v, &b, 0)?;
        bufs.insert("nchead", b);
    }
    if dsa_on(m, ctx) {
        let top = c.idx_top_k;
        bufs.insert("ncsc", gpu.zeros::<f32>(TMAX * ctx)?);
        bufs.insert("ncsel", gpu.zeros::<i32>(TMAX * (1 + top))?);
        bufs.insert("ncheap", gpu.zeros::<i32>(TMAX * top)?);
    }
    Ok(())
}

impl GpuModel<'_> {
    /// The head of a static hyper-connection model: `rmsnorm(sum_s hc_head_read[s] r[s]; output_norm)` into "h" and
    /// its int8 copy "hq", for the output GEMV.
    pub(super) fn head_nc(&self, on: &GpuTensor, nt: usize) -> anyhow::Result<()> {
        let c = &self.m.cfg;
        let p = |n: &str| self.bufs[n].addr();
        self.gpu.nc_hc_read(self.x.addr(), p("nchead"), p("ncr"), c.n_embd, c.hc_n, nt)?;
        self.gpu.rms_norm_q(p("ncr"), c.n_embd, on.ptr, p("h"), c.n_embd, c.n_embd, nt, c.eps, p("hq"), 0)
    }

    /// The mailbox of block `il` (0 on the fast path: every expert in VRAM).
    fn nc_mailbox(&self, il: usize) -> u64 {
        let cache = self.cache.as_ref().unwrap();
        let w = self.worker.as_ref().unwrap();
        if cache.fully_resident() && self.gpu.moe_mailbox_optional() { 0 } else { w.dev + (4 * il * w.layout.stride) as u64 }
    }

    /// One NemoChonk block over `nt` tokens of the current slot, or one token of each `self.rows` slot. Returns 0 (the
    /// residual is in the streams).
    pub(super) fn layer_nc(&self, il: usize, l: &Layer, nc: &NcLayer, nt: usize, gq: i32) -> anyhow::Result<u64> {
        let c = &self.m.cfg;
        let (g, eps, ne, hcn) = (&self.gpu, c.eps, c.n_embd, c.hc_n);
        let p = |n: &str| self.bufs[n].addr();
        let (x, step, co) = (self.x.addr(), self.step_buf.addr(), nc.hc.addr());
        let at = |o: usize| co + 4 * o as u64;
        let rows = !self.rows.is_empty();
        ensure!(!rows || self.rows_batched(), "NemoChonk step_rows runs the batched row kernels only (STRATA_ROWS_BATCH=0 or a RoPE offset)");
        let li = il - self.first;
        let tab = self.row_tab.addr() + (li * 2 * TMAX * 8) as u64;
        let tab2 = self.row_tab.addr() + ((self.layers.len() + li) * 2 * TMAX * 8) as u64;
        let lat = c.moe_latent;
        let k = c.n_expert_used;

        g.nc_hc_read(x, at(HC_AR), p("ncr"), ne, hcn, nt)?;
        g.rms_norm_q(p("ncr"), ne, nc.attn_norm.ptr, p("h"), ne, ne, nt, eps, p("hq"), 0)?;

        // The MoE's shortcut read, router, latent down projection and route, before the mixer.
        if let (Ffn::Moe { router, bias, .. }, NcFfn::Moe { pre, latent_down, .. }) = (&l.ffn, &nc.ffn) {
            g.nc_hc_read(x, at(HC_MR), p("ncr"), ne, hcn, nt)?;
            g.rms_norm_q(p("ncr"), ne, pre.ptr, p("ncs"), ne, ne, nt, eps, p("ncsq"), 0)?;
            g.gemvq(router, p("ncs"), ne, p("ncsq"), p("rl"), c.n_expert, nt)?;
            g.gemvq(latent_down, p("ncs"), ne, p("ncsq"), p("hl"), lat, nt)?;
            g.quant_xq(p("hl"), lat, lat, nt, p("hlq"))?;
            let lx = self.cache.as_ref().unwrap().layer(il).context("NemoChonk: a MoE block without its expert cache")?;
            let w = self.worker.as_ref().unwrap();
            let mb = self.nc_mailbox(il);
            if mb != 0 { self.mailbox_writes.set(self.mailbox_writes.get() + 1); }
            let space = match c.router_bias { RouterBias::None => 0, RouterBias::Score => 1, RouterBias::Logit => 2 };
            g.nc_moe_route(p("rl"), c.n_expert, k, c.expert_weights_scale, lx.table_dev.addr(), self.ids.addr(), p("wts"), self.slots.addr(),
                           p("wh"), p("hl"), mb, lat, w.layout.h, step, nt, 0, 0, 0, bias.as_ref().map_or(0, |b| b.ptr), space)?;
        }

        match &l.mixer {
            Mixer::Delta { qkv, gate, beta, alpha, dt_bias, a, conv_w, norm, out, conv, s, .. } => {
                let (dk, nk, nv, dv, steps) = (c.ssm_d_state, c.ssm_n_group, c.ssm_dt_rank, c.ssm_dv(), c.ssm_steps.max(1));
                let ch = c.ssm_channels();
                let (kw, vw) = nc.delta_kv.as_ref().unwrap();
                let (h, hq) = (p("h"), p("hq"));
                g.gemvq(qkv, h, ne, hq, p("qkv"), ch, nt)?;
                g.gemvq(kw, h, ne, hq, p("qkv") + (4 * nk * dk) as u64, ch, nt)?;
                g.gemvq(vw, h, ne, hq, p("qkv") + (4 * (1 + steps) * nk * dk) as u64, ch, nt)?;
                g.gemvq(gate, h, ne, hq, p("z"), c.ssm_d_inner, nt)?;
                g.gemvq(beta, h, ne, hq, p("ncb"), steps * nv, nt)?;
                g.gemvq(alpha, h, ne, hq, p("g"), nv, nt)?;
                if rows {
                    let st: Vec<u64> = self.rows.iter().map(|&(sl, _)| conv[sl].addr()).collect();
                    g.conv_silu_rows_nn(p("qkv"), tab, &st, conv_w.ptr, p("y"), ch, c.ssm_conv, 0, eps)?;
                } else if nt == 1 {
                    g.conv_silu(p("qkv"), conv[self.cur].addr(), conv_w.ptr, p("y"), ch, c.ssm_conv, 0, eps)?;
                } else {
                    g.conv_seq(p("qkv"), conv[self.cur].addr(), conv_w.ptr, p("y"), ch, c.ssm_conv, nt, 0, 0)?;
                }
                let scale = 1.0 / (dk as f32).sqrt();
                if rows {
                    g.nc_deltaprod(p("y"), 0, p("ncb"), p("g"), dt_bias.ptr, a.ptr, p("o"), nk, nv, dk, dv, steps, scale, c.ssm_l2_eps, 1, ch, tab, nt)?;
                } else {
                    g.nc_deltaprod(p("y"), s[self.cur].addr(), p("ncb"), p("g"), dt_bias.ptr, a.ptr, p("o"), nk, nv, dk, dv, steps, scale, c.ssm_l2_eps, nt, ch, 0, 1)?;
                }
                let oq = g.nc_norm_gate(p("o"), norm.ptr, p("z"), dv, nt * nv, nc.norm_heads, eps, p("oq"))?;
                if oq != 0 { g.gemvq(out, p("o"), c.ssm_d_inner, oq, p("mix"), ne, nt)?; } else { self.mv(out, p("o"), c.ssm_d_inner, p("mix"), ne, nt)?; }
            }
            Mixer::Attn { q, k: wk, v: wv, o, kc, vc, .. } => {
                let (hd, nh, nkv) = (c.head_dim, c.n_head, c.n_head_kv_at(il).max(1));
                let kvn = nkv * hd;
                let (h, hq) = (p("h"), p("hq"));
                g.gemvq(q, h, ne, hq, p("q"), nh * hd, nt)?;
                g.gemvq(wk, h, ne, hq, p("k"), kvn, nt)?;
                g.gemvq(wv, h, ne, hq, p("v"), kvn, nt)?;
                if rows { g.nc_kv_store_rows(p("k"), p("v"), tab, kvn, step, hd, nt)?; }
                else { g.kv_store(p("k"), p("v"), kc[self.cur].addr(), vc[self.cur].addr(), kvn, nt, step, hd)?; }
                let (sel, sst) = match &nc.dsa {
                    Some(d) => {
                        let (di, dn, top) = (c.idx_head_dim, c.idx_n_head, c.idx_top_k);
                        let (ik, t2) = if rows { (0, tab2) } else { (d.ik[self.cur].addr(), 0) };
                        g.gemvq(&d.k, h, ne, hq, p("nik"), di, nt)?;
                        g.nc_dsa_key(p("nik"), d.kn_w.ptr, d.kn_b.ptr, ik, step, di, nt, c.ln_eps, t2)?;
                        g.nc_layer_norm(h, ne, d.qn_w.ptr, d.qn_b.ptr, p("nqn"), ne, ne, nt, c.ln_eps)?;
                        self.mv(&d.qb, p("nqn"), ne, p("niq"), dn * di, nt)?;
                        g.gemvq(&d.proj, h, ne, hq, p("niw"), dn, nt)?;
                        let wsc = 1.0 / ((di * dn) as f32).sqrt();
                        g.nc_dsa_score(p("niq"), p("niw"), ik, p("ncsc"), step, dn, wsc, self.ctx, top, nt, self.ctx, t2)?;
                        g.nc_dsa_select(p("ncsc"), p("ncsel"), p("ncheap"), step, self.ctx, top, 1 + top, nt, rows)?;
                        (p("ncsel"), 1 + top)
                    }
                    None => (0, 0),
                };
                let scale = 1.0 / (hd as f32).sqrt();
                if rows {
                    g.attn_rows_qsa(p("q"), 0, p("att"), p("attp"), step, nh, nkv, hd, scale, att_gqa_min(), nt, sel, sst, 0, 0, tab)?;
                    self.mv(o, p("att"), nh * hd, p("mix"), ne, nt)?;
                } else {
                    let aq = g.attn_decode_q(p("q"), kc[self.cur].addr(), vc[self.cur].addr(), 0, p("att"), p("attp"), step, nh, nkv, hd, scale, gq, nt,
                                             p("attq"), sel, sst, 0, 0)?;
                    if aq != 0 { g.gemvq(o, p("att"), nh * hd, aq, p("mix"), ne, nt)?; } else { self.mv(o, p("att"), nh * hd, p("mix"), ne, nt)?; }
                }
            }
        }
        g.nc_hc_write(x, at(HC_AM), at(HC_AW), p("mix"), 0, ne, hcn, nt)?;

        let Some(fnorm) = &nc.ffn_norm else { return Ok(0) };
        g.nc_hc_read(x, at(HC_FR), p("ncr"), ne, hcn, nt)?;
        g.rms_norm_q(p("ncr"), ne, fnorm.ptr, p("h"), ne, ne, nt, eps, p("hq"), 0)?;
        let clamp = c.relu2_clamp;
        // up -> clamped relu^2 -> down of n rows a token into `y`.
        let relu2 = |up: &GpuTensor, down: &GpuTensor, u: &str, uq: &str, y: &str| -> anyhow::Result<()> {
            let n = up.rows;
            g.gemvq(up, p("h"), ne, p("hq"), p(u), n, nt)?;
            let q = g.nc_relu2_q(p(u), n, nt, clamp, if down.ty.float_x() { 0 } else { p(uq) })?;
            if q != 0 { g.gemvq(down, p(u), n, q, p(y), ne, nt) } else { self.mv(down, p(u), n, p(y), ne, nt) }
        };
        match &nc.ffn {
            NcFfn::None => unreachable!(),
            NcFfn::Dense { up, down } => {
                relu2(up, down, "ncu", "ncuq", "ncy1")?;
                g.nc_hc_write(x, at(HC_FM), at(HC_FW), p("ncy1"), 0, ne, hcn, nt)?;
            }
            NcFfn::Moe { latent_up, routed_norm, shared, .. } => {
                if let Some((su, sd)) = shared { relu2(su, sd, "ncsh", "ncshq", "ncy1")?; }
                let cache = self.cache.as_ref().unwrap();
                let lx = cache.layer(il).unwrap();
                let [_, mu, md] = lx.mats;
                let [_, (wu, su), (wd, sd)] = cache.mat_addrs(lx);
                let (kt, slots) = (nt * k, self.slots.addr());
                let w = self.worker.as_ref().unwrap();
                let mb = self.nc_mailbox(il);
                g.moe_gemv(mu.ty, mu.rows, mu.cols, wu, su, slots, kt, p("hl"), lat, k, p("ncu"), None, p("hlq"))?;
                let dq = g.nc_relu2_q(p("ncu"), mu.rows, kt, clamp, if md.ty.float_x() { 0 } else { p("ncuq") })?;
                g.nc_zero(p("ncyl"), lat, nt)?;
                g.moe_down_combine(md.ty, md.rows, md.cols, wd, sd, slots, k, p("ncu"), p("ye"), dq, p("ncyl"), p("wh"), 0, 0, mb, w.layout.y, step, nt)?;
                g.rms_norm_q(p("ncyl"), lat, routed_norm.ptr, p("ncyn"), lat, lat, nt, eps, p("ncynq"), 0)?;
                g.gemvq(latent_up, p("ncyn"), lat, p("ncynq"), p("ncy2"), ne, nt)?;
                g.nc_hc_write(x, at(HC_FM), at(HC_FW), p("ncy2"), if shared.is_some() { p("ncy1") } else { 0 }, ne, hcn, nt)?;
            }
        }
        Ok(0)
    }
}
