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
use crate::backend::GEMM_BM;
use crate::config::{FfnKind, RouterBias};
use crate::expert_cache::MATS;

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
    /// gate, beta, alpha, q, k and v in runs of one type, each run's rows back to back in one tensor (empty: no run
    /// joins two). One GEMV a run fills `delta_in_offsets`' layout of "ncin".
    delta_in: Vec<GpuTensor>,
    /// Heads the DeltaProduct's `ssm_norm` covers (1: one weight shared by all heads).
    norm_heads: usize,
    pub(super) dsa: Option<NcDsa>,
    ffn: NcFfn,
}

/// `load_layer`'s concatenating upload (`arena::WeightArena::upload_cat` of a block's tensors by name).
pub(super) type CatUpload<'a> = dyn Fn(usize, &[&str]) -> anyhow::Result<Option<(GpuTensor, Vec<GpuTensor>)>> + 'a;

/// Float offsets in "ncin" of gate (z), beta, alpha and q k v: the joined Delta projections' rows in that order.
fn delta_in_offsets(c: &crate::config::ModelConfig) -> [usize; 4] {
    let (di, nv, steps) = (c.ssm_d_inner, c.ssm_dt_rank, c.ssm_steps.max(1));
    [0, di, di + steps * nv, di + (steps + 1) * nv]
}

fn delta_cat_on() -> bool { !std::env::var("STRATA_NC_DELTA_CAT").is_ok_and(|v| v == "0") }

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
pub(super) fn load_layer(m: &Model, gpu: &dyn Backend, lt: &dyn Fn(usize, &str) -> anyhow::Result<GpuTensor>, cat: &CatUpload, il: usize,
                         kind: LayerKind, ns: usize, ctx: usize, kvb: &dyn Fn(bool) -> anyhow::Result<Buf>) -> anyhow::Result<Layer> {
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

    let mut delta_in = Vec::new();
    let (mixer, delta_kv, norm_heads, dsa) = if kind == LayerKind::Delta {
        let ch = c.ssm_channels();
        let (dk, nv, dv) = (c.ssm_d_state, c.ssm_dt_rank, c.ssm_dv());
        let norm_len = m.w.layer(il, "ssm_norm.weight")?.to_f32().len();
        ensure!(norm_len == dv || norm_len == nv * dv, "blk.{il}.ssm_norm.weight: {norm_len} values");
        // The input projections in the order of their outputs in "ncin" (gate, beta, alpha, then q k v as the conv reads
        // them), each run of one type uploaded back to back as one tensor (`STRATA_NC_DELTA_CAT=0`: one tensor each).
        const IN: [&str; 6] = ["attn_gate.weight", "ssm_beta.weight", "ssm_alpha.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight"];
        let mut v = Vec::with_capacity(6);
        let mut runs = Vec::new();
        let mut i = 0;
        while i < IN.len() {
            let ty = m.w.layer(il, IN[i])?.ty;
            let mut j = i + 1;
            while j < IN.len() && m.w.layer(il, IN[j])?.ty == ty { j += 1; }
            match if delta_cat_on() && j - i > 1 { cat(il, &IN[i..j])? } else { None } {
                Some((all, views)) => { runs.push(all); v.extend(views); }
                None => for s in &IN[i..j] {
                    let one = t(s)?;
                    runs.push(one.clone());
                    v.push(one);
                },
            }
            i = j;
        }
        if runs.len() < IN.len() { delta_in = runs; }
        let (wv, wk, wq, alpha, beta, gate) = (v.pop().unwrap(), v.pop().unwrap(), v.pop().unwrap(), v.pop().unwrap(), v.pop().unwrap(), v.pop().unwrap());
        let mixer = Mixer::Delta {
            qkv: wq, gate, beta, alpha,
            dt_bias: t("ssm_dt.bias")?, a: t("ssm_a")?, conv_w: t("ssm_conv1d.weight")?, norm: t("ssm_norm.weight")?, out: t("ssm_out.weight")?,
            conv: (0..ns).map(|_| gpu.zeros::<f32>((c.ssm_conv - 1) * ch)).collect::<anyhow::Result<_>>()?,
            s: (0..ns).map(|_| gpu.zeros::<f32>(nv * dv * dk)).collect::<anyhow::Result<_>>()?,
            snap: None,
        };
        (mixer, Some((wk, wv)), norm_len / dv, None)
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
    let nc = NcLayer { hc, attn_norm: t("attn_norm.weight")?, ffn_norm, delta_kv, delta_in, norm_heads, dsa, ffn: nf };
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
        ("ncr", ne), ("ncin", c.ssm_channels() + delta_in_offsets(c)[3]), ("ncs", ne), ("ncsq", ne * 9 / 32), ("ncb", c.ssm_steps.max(1) * c.ssm_dt_rank.max(1)),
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
        // The last block's write already read and normed the streams for the head.
        if self.nc_pre.replace(usize::MAX - 1) == usize::MAX { return Ok(()) }
        if self.gpu.nc_hc_rwn(self.x.addr(), c.n_embd, c.hc_n, None, [p("nchead"), on.ptr, p("h"), p("hq")], [0; 4], (0, 0), nt, c.eps)? { return Ok(()) }
        self.gpu.nc_hc_read(self.x.addr(), p("nchead"), p("ncr"), c.n_embd, c.hc_n, nt)?;
        self.gpu.rms_norm_q(p("ncr"), c.n_embd, on.ptr, p("h"), c.n_embd, c.n_embd, nt, c.eps, p("hq"), 0)
    }

    /// The stream reads that open block `il`: the mixer's (attn_norm into h / hq) and, in a MoE block, the shortcut's
    /// (the pre-expert norm into ncs / ncsq) with its combine row to zero.
    fn nc_reads(&self, nc: &NcLayer) -> ([u64; 4], [u64; 4], (u64, usize)) {
        let p = |n: &str| self.bufs[n].addr();
        let at = |o: usize| nc.hc.addr() + 4 * o as u64;
        let set0 = [at(HC_AR), nc.attn_norm.ptr, p("h"), p("hq")];
        match &nc.ffn {
            NcFfn::Moe { pre, .. } => (set0, [at(HC_MR), pre.ptr, p("ncs"), p("ncsq")], (p("ncyl"), self.m.cfg.moe_latent)),
            _ => (set0, [0; 4], (0, 0)),
        }
    }

    /// Block `il`'s last stream write (`nc_hc_write`'s mix, w, u, u2) in one launch with whatever reads the streams
    /// next: the next block's opening reads (`nc_reads`) or the head's. The plain write where that is not available.
    fn nc_write_next(&self, il: usize, wr: [u64; 4], nt: usize) -> anyhow::Result<()> {
        let c = &self.m.cfg;
        let (g, x) = (&self.gpu, self.x.addr());
        let li = il - self.first;
        let next = match self.layers.get(li + 1) {
            Some(l) => l.nc.as_ref().map(|nc| (il + 1, self.nc_reads(nc))),
            None if self.output.is_some() => match (&self.output_norm, self.bufs.get("nchead")) {
                (Some(on), Some(hd)) => Some((usize::MAX, ([hd.addr(), on.ptr, self.bufs["h"].addr(), self.bufs["hq"].addr()], [0; 4], (0, 0)))),
                _ => None,
            },
            None => None,
        };
        if let Some((to, (s0, s1, z))) = next {
            if g.nc_hc_rwn(x, c.n_embd, c.hc_n, Some(wr), s0, s1, z, nt, c.eps)? { self.nc_pre.set(to); return Ok(()) }
        }
        g.nc_hc_write(x, wr[0], wr[1], wr[2], wr[3], c.n_embd, c.hc_n, nt)
    }

    /// The routed experts of MoE block `il` after its route: up, clamped relu^2, down and the weighted combine at the
    /// latent width (the CPU worker's rows joined there), the routed norm and the latent up projection into "ncy2".
    /// `zeroed`: the block's opening `nc_hc_rwn` cleared the combine row already.
    fn nc_routed(&self, il: usize, nc: &NcLayer, nt: usize, zeroed: bool) -> anyhow::Result<()> {
        let NcFfn::Moe { latent_up, routed_norm, .. } = &nc.ffn else { return Ok(()) };
        let c = &self.m.cfg;
        let (g, eps, ne, lat, k) = (&self.gpu, c.eps, c.n_embd, c.moe_latent, c.n_expert_used);
        let p = |n: &str| self.bufs[n].addr();
        let step = self.step_buf.addr();
        let cache = self.cache.as_ref().unwrap();
        let lx = cache.layer(il).unwrap();
        let [_, mu, md] = lx.mats;
        let [_, (wu, su), (wd, sd)] = cache.mat_addrs(lx);
        let (kt, slots) = (nt * k, self.slots.addr());
        let w = self.worker.as_ref().unwrap();
        let mb = self.nc_mailbox(il);
        g.moe_gemv(mu.ty, mu.rows, mu.cols, wu, su, slots, kt, p("hl"), lat, k, p("ncu"), None, p("hlq"))?;
        let dq = g.nc_relu2_q(p("ncu"), mu.rows, kt, c.relu2_clamp, if md.ty.float_x() { 0 } else { p("ncuq") })?;
        if !zeroed { g.nc_zero(p("ncyl"), lat, nt)?; }
        g.moe_down_combine(md.ty, md.rows, md.cols, wd, sd, slots, k, p("ncu"), p("ye"), dq, p("ncyl"), p("wh"), 0, 0, mb, w.layout.y, step, nt)?;
        g.rms_norm_q(p("ncyl"), lat, routed_norm.ptr, p("ncyn"), lat, lat, nt, eps, p("ncynq"), 0)?;
        g.gemvq(latent_up, p("ncyn"), lat, p("ncynq"), p("ncy2"), ne, nt)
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

        // The mixer's read and norm, and a MoE block's shortcut read and norm (and the zeroed combine row), in one launch
        // where the backend has it; the previous block's write may have run them already (`nc_write_next`).
        let fused = self.nc_pre.replace(usize::MAX - 1) == il || {
            let (set0, set1, z) = self.nc_reads(nc);
            g.nc_hc_rwn(x, ne, hcn, None, set0, set1, z, nt, eps)?
        };
        if !fused {
            g.nc_hc_read(x, at(HC_AR), p("ncr"), ne, hcn, nt)?;
            g.rms_norm_q(p("ncr"), ne, nc.attn_norm.ptr, p("h"), ne, ne, nt, eps, p("hq"), 0)?;
        }

        // The MoE's shortcut read, router, latent down projection and route, before the mixer.
        if let (Ffn::Moe { router, bias, .. }, NcFfn::Moe { pre, latent_down, .. }) = (&l.ffn, &nc.ffn) {
            if !fused {
                g.nc_hc_read(x, at(HC_MR), p("ncr"), ne, hcn, nt)?;
                g.rms_norm_q(p("ncr"), ne, pre.ptr, p("ncs"), ne, ne, nt, eps, p("ncsq"), 0)?;
            }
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
                // One token: the joined projections in one GEMV, their outputs back to back in "ncin" (q k v as the
                // conv reads them, then z, beta, alpha). More tokens keep the per-tensor outputs and strides.
                let (pqkv, pz, pb, pg) = match &nc.delta_in {
                    runs if nt == 1 && !runs.is_empty() => {
                        let o = p("ncin");
                        let mut at = o;
                        for r in runs {
                            g.gemvq(r, h, ne, hq, at, r.rows, 1)?;
                            at += 4 * r.rows as u64;
                        }
                        let [z, b, a, q] = delta_in_offsets(c).map(|f| o + 4 * f as u64);
                        ensure!(at == q + 4 * ch as u64, "NemoChonk: the joined Delta projections do not cover ncin");
                        (q, z, b, a)
                    }
                    _ => {
                        g.gemvq(qkv, h, ne, hq, p("qkv"), ch, nt)?;
                        g.gemvq(kw, h, ne, hq, p("qkv") + (4 * nk * dk) as u64, ch, nt)?;
                        g.gemvq(vw, h, ne, hq, p("qkv") + (4 * (1 + steps) * nk * dk) as u64, ch, nt)?;
                        g.gemvq(gate, h, ne, hq, p("z"), c.ssm_d_inner, nt)?;
                        g.gemvq(beta, h, ne, hq, p("ncb"), steps * nv, nt)?;
                        g.gemvq(alpha, h, ne, hq, p("g"), nv, nt)?;
                        (p("qkv"), p("z"), p("ncb"), p("g"))
                    }
                };
                if rows {
                    let st: Vec<u64> = self.rows.iter().map(|&(sl, _)| conv[sl].addr()).collect();
                    g.conv_silu_rows_nn(pqkv, tab, &st, conv_w.ptr, p("y"), ch, c.ssm_conv, 0, eps)?;
                } else if nt == 1 {
                    g.conv_silu(pqkv, conv[self.cur].addr(), conv_w.ptr, p("y"), ch, c.ssm_conv, 0, eps)?;
                } else {
                    g.conv_seq(pqkv, conv[self.cur].addr(), conv_w.ptr, p("y"), ch, c.ssm_conv, nt, 0, 0)?;
                }
                let scale = 1.0 / (dk as f32).sqrt();
                if rows {
                    g.nc_deltaprod(p("y"), 0, pb, pg, dt_bias.ptr, a.ptr, p("o"), nk, nv, dk, dv, steps, scale, c.ssm_l2_eps, 1, ch, tab, nt)?;
                } else {
                    g.nc_deltaprod(p("y"), s[self.cur].addr(), pb, pg, dt_bias.ptr, a.ptr, p("o"), nk, nv, dk, dv, steps, scale, c.ssm_l2_eps, nt, ch, 0, 1)?;
                }
                let oq = g.nc_norm_gate(p("o"), norm.ptr, pz, dv, nt * nv, nc.norm_heads, eps, p("oq"))?;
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
        let Some(fnorm) = &nc.ffn_norm else {
            self.nc_write_next(il, [at(HC_AM), at(HC_AW), p("mix"), 0], nt)?;
            return Ok(0)
        };
        if !g.nc_hc_rwn(x, ne, hcn, Some([at(HC_AM), at(HC_AW), p("mix"), 0]), [at(HC_FR), fnorm.ptr, p("h"), p("hq")], [0; 4], (0, 0), nt, eps)? {
            g.nc_hc_write(x, at(HC_AM), at(HC_AW), p("mix"), 0, ne, hcn, nt)?;
            g.nc_hc_read(x, at(HC_FR), p("ncr"), ne, hcn, nt)?;
            g.rms_norm_q(p("ncr"), ne, fnorm.ptr, p("h"), ne, ne, nt, eps, p("hq"), 0)?;
        }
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
                self.nc_write_next(il, [at(HC_FM), at(HC_FW), p("ncy1"), 0], nt)?;
            }
            NcFfn::Moe { shared, .. } => {
                if let Some((su, sd)) = shared { relu2(su, sd, "ncsh", "ncshq", "ncy1")?; }
                // After the mixer and the shared expert: the CPU worker computes its experts meanwhile (on a second
                // stream beside them the graph ran 2.4 ms a token slower on gfx1201).
                self.nc_routed(il, nc, nt, fused)?;
                self.nc_write_next(il, [at(HC_FM), at(HC_FW), p("ncy2"), if shared.is_some() { p("ncy1") } else { 0 }], nt)?;
            }
        }
        Ok(0)
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Chunked prefill. A prompt chunk of up to `Scratch::chunk` tokens runs block by block over all its rows:
// - projections are GEMMs over the chunk (`gemm_dense`);
// - the conv and the DeltaProduct scan run the chunk in one launch each (`conv_seq`, `nc_deltaprod` with t = rows);
// - attention: rows that see at most top_k cells (or every row when the indexer is off) take the causal prefill
//   kernel; the rest select their cells TMAX rows at a time and attend with the decode kernel, as `step_all` does;
// - the MoE is grouped by expert: resident experts first, then the missed ones staged into `Scratch::staging` a group
//   at a time, every expert's rows in one grouped GEMM (up, clamped relu^2, down at the latent width), then the
//   weighted combine, the routed norm and the latent up projection.
// No CPU expert worker: a chunk streams the missed experts over the link once, which pays off from a few hundred
// tokens up (`short` and the chunk come from `calibrate`).

/// Float offsets of the NemoChonk prefill slab (each region `chunk` rows). The mixer and FFN regions alias.
pub(super) struct PfLay {
    pub(super) xs: usize, r: usize, h: usize, s: usize, rl: usize, hl: usize, wts: usize, ids: usize, slots: usize, wh: usize,
    xrow: usize, inv: usize, steps: usize,
    mix: usize,
    // DeltaProduct
    qkv: usize, y: usize, z: usize, beta: usize, alpha: usize, o: usize,
    // attention and indexer
    q: usize, k: usize, v: usize, att: usize, nik: usize, nqn: usize, niq: usize, niw: usize,
    // FFN
    up: usize, y1: usize, ge: usize, ye: usize, yl: usize, yn: usize, y2: usize,
    /// Rows of `ge` (routed expert hidden rows, n_ff_exp floats each): the MoE runs its experts in parts of at most
    /// this many rows, so the region does not grow with chunk * k.
    ge_rows: usize,
    pub(super) total: usize,
}

/// The most routed expert rows the prefill holds at once (`PfLay::ge_rows`): 8192 rows of n_ff_exp 4096 = 134 MB.
const PF_GE_ROWS: usize = 8192;

/// Largest per-expert row count of the routed up projection (n_ff_exp), over the MoE layers.
fn ffe_max(m: &Model) -> usize { rows_max(m, "ffn_up_exps.weight") / m.cfg.n_expert.max(1) }

pub(super) fn pf_lay(m: &Model, chunk: usize) -> PfLay {
    let c = &m.cfg;
    let (ne, hcn, k, lat) = (c.n_embd, c.hc_n.max(1), c.n_expert_used.max(1), c.moe_latent.max(1));
    let ch = c.ssm_channels();
    let (nv, di_ssm, ns) = (c.ssm_dt_rank.max(1), c.ssm_d_inner, c.ssm_steps.max(1));
    let (nh, hd, kvn) = (c.n_head, c.head_dim, (0..c.n_layer).map(|il| c.n_head_kv_at(il)).max().unwrap_or(1).max(1) * c.head_dim);
    let (di, dn) = (c.idx_head_dim.max(1), c.idx_n_head.max(1));
    let ffd = rows_max(m, "ffn_up.weight").max(rows_max(m, "ffn_up_shexp.weight")).max(1);
    let ffe = ffe_max(m).max(1);
    let mut at = 0usize;
    // Each region rounded to 64 floats (256 B) so every row block starts aligned.
    let mut take = |w: usize| { let o = at; at += (w * chunk).next_multiple_of(64); o };
    let (xs, r, h, s) = (take(hcn * ne), take(ne), take(ne), take(ne));
    let (rl, hl, wts, ids, slots, wh, xrow, inv) = (take(c.n_expert.max(1)), take(lat), take(k), take(k), take(k), take(k), take(k), take(k));
    let steps = take(2);
    let mix = take(ne);
    let base = at;
    let mut at = base;
    let mut take = |w: usize| { let o = at; at += (w * chunk).next_multiple_of(64); o };
    let (qkv, y, z, beta, alpha, o) = (take(ch), take(ch), take(di_ssm), take(ns * nv), take(nv), take(di_ssm));
    let end_delta = at;
    let mut at = base;
    let mut take = |w: usize| { let o = at; at += (w * chunk).next_multiple_of(64); o };
    let (q, kk, v, att, nik, nqn, niq, niw) = (take(nh * hd), take(kvn), take(kvn), take(nh * hd), take(di), take(ne), take(dn * di), take(dn));
    let end_attn = at;
    let mut at = base;
    let mut take = |w: usize| { let o = at; at += (w * chunk).next_multiple_of(64); o };
    // STRATA_NC_GE_ROWS: a smaller part size, for the parity checks of the MoE split into parts.
    let ge_max = std::env::var("STRATA_NC_GE_ROWS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(PF_GE_ROWS);
    let ge_rows = (chunk * k).min(ge_max.max(chunk));
    let (up, y1, ye, yl, yn, y2) = (take(ffd), take(ne), take(k * lat), take(lat), take(lat), take(ne));
    let ge = at;
    at += (ge_rows * ffe).next_multiple_of(64);
    let total = at.max(end_delta).max(end_attn);
    PfLay { xs, r, h, s, rl, hl, wts, ids, slots, wh, xrow, inv, steps, mix, qkv, y, z, beta, alpha, o, q, k: kk, v, att, nik, nqn, niq, niw,
            up, y1, ge, ye, yl, yn, y2, ge_rows, total }
}

/// The chunk the NemoChonk prefill buffer is planned for: `STRATA_NC_CHUNK`, else the load's chunk capped at 4096. A
/// chunk stages about the same experts whatever its length, so longer chunks pay off: RX 9070 XT, Q3_K_M, 4096 against
/// 2048 tokens a chunk: 933 against 656 tok/s on a 4096-token prompt, 1015 against 822 on 8192, for a 1078 MB buffer
/// against 666 MB (about 170 fewer experts in VRAM; decode the same within noise).
pub(super) fn pf_chunk(chunk: usize) -> usize {
    std::env::var("STRATA_NC_CHUNK").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&v| v > 0).unwrap_or(chunk.min(4096))
}

/// `STRATA_NC_PF_EXACT=1` (or a list of `attn`, `proj`, `moe`): the prefill runs the decode path's fp32 kernels for
/// those parts (attention: the decode kernel for every row; projections: GEMVs 16 rows a launch; routed experts: the
/// expert GEMVs), so its logits match the token-by-token path to fp32 rounding. A parity check, not a speed path: the
/// GEMMs take f16 inputs (about 5e-3 on the synthetic logits).
/// `STRATA_NC_PF_PROF=1`: per chunk, the wall time of each phase (the stream synced between phases, so the chunk
/// runs slower) and the staged expert traffic, printed when the chunk ends.
struct PfProf { on: bool, at: std::cell::Cell<std::time::Instant>, ms: std::cell::RefCell<[f64; PF_PHASES]>, staged: std::cell::Cell<(usize, usize)>,
                restaged: std::cell::Cell<usize> }
/// The profiler's missed experts of each layer in the chunk before (to count what a chunk stages again).
static PF_PREV: std::sync::Mutex<Vec<Vec<usize>>> = std::sync::Mutex::new(Vec::new());
const PF_PHASES: usize = 13;
// "attn" is the projections, the dense rows and the output; "a-score", "a-select" and "a-rows" split the rows past top_k.
const PF_NAMES: [&str; PF_PHASES] = ["embed", "read+router", "delta", "attn", "dense-ffn", "route+plan", "resident", "staged", "combine+up",
                                     "a-score", "a-select", "a-rows", "st-copy"];
impl PfProf {
    fn new() -> Self {
        let on = std::env::var_os("STRATA_NC_PF_PROF").is_some_and(|v| v != "0");
        PfProf { on, at: std::cell::Cell::new(std::time::Instant::now()), ms: std::cell::RefCell::new([0.0; PF_PHASES]), staged: std::cell::Cell::new((0, 0)),
                 restaged: std::cell::Cell::new(0) }
    }
    /// Sync, then charge the time since the last lap to `phase`.
    fn lap(&self, g: &dyn Backend, phase: usize) -> anyhow::Result<()> {
        if !self.on { return Ok(()) }
        g.sync()?;
        let now = std::time::Instant::now();
        self.ms.borrow_mut()[phase] += (now - self.at.get()).as_secs_f64() * 1e3;
        self.at.set(now);
        Ok(())
    }
    fn report(&self, g: &dyn Backend, t: usize, pos: usize) {
        if !self.on { return }
        let [cp, wt, by] = g.wide_stats();
        let ms = self.ms.borrow();
        let total: f64 = ms.iter().sum();
        let parts: Vec<String> = PF_NAMES.iter().zip(ms.iter()).map(|(n, v)| format!("{n} {v:.0}")).collect();
        let (ne, bytes) = self.staged.get();
        crate::say!("nc prefill chunk of {t} at {pos}: {total:.0} ms ({:.0} tok/s); ms: {}; staged {ne} experts ({} staged in the chunk before \
                     too), {:.2} GB; host side: {:.2} GB copied into the ring in {:.0} ms ({:.1} GB/s), {:.0} ms waiting for ring pieces",
                    t as f64 / total * 1e3, parts.join(", "), self.restaged.get(), bytes as f64 / 1e9, by as f64 / 1e9, cp as f64 / 1e6,
                    by as f64 / cp.max(1) as f64, wt as f64 / 1e6);
    }
}

/// The prefill's page-cache prefetch thread (`moe_chunk_nc`); `STRATA_NC_PF_PREFETCH=0` turns it off.
static PF_PREFETCH: std::sync::OnceLock<std::sync::Mutex<crate::weights::Prefetch>> = std::sync::OnceLock::new();
fn pf_prefetch_on() -> bool { !std::env::var("STRATA_NC_PF_PREFETCH").is_ok_and(|v| v == "0") }

#[derive(Clone, Copy, Default)]
struct PfExact { attn: bool, proj: bool, moe: bool, noflash: bool }

/// Rows a selection block of the prefill attention scores, selects and gathers at once (`ncpfsc`: rows * ctx floats).
const PF_SEL_ROWS: usize = 128;
/// `STRATA_NC_PF_GATHER=0`: rows past top_k attend through the decode kernel TMAX rows at a time instead.
/// `STRATA_NC_PF_OVERLAP=0`: staged expert groups copy in order with the GEMMs, into one staging buffer.
fn pf_overlap_on() -> bool { !std::env::var("STRATA_NC_PF_OVERLAP").is_ok_and(|v| v == "0") }
fn pf_gather_on() -> bool { !std::env::var("STRATA_NC_PF_GATHER").is_ok_and(|v| v == "0") }
/// `STRATA_NC_PF_WMMA=0`: the gather rows take the scalar f32 `attn_prefill_gather` instead of `nc_attn_gather_wmma`.
fn pf_wmma_on() -> bool { !std::env::var("STRATA_NC_PF_WMMA").is_ok_and(|v| v == "0") }
fn pf_exact() -> PfExact {
    let Ok(v) = std::env::var("STRATA_NC_PF_EXACT") else { return PfExact::default() };
    let all = v == "1" || v == "all";
    let has = |p: &str| all || v.split(',').any(|x| x.trim() == p);
    // `noflash` is a test switch, not part of `all`.
    PfExact { attn: has("attn"), proj: has("proj"), moe: has("moe"), noflash: v.split(',').any(|x| x.trim() == "noflash") }
}

/// `STRATA_NC_PREFILL=0`: no prefill buffer, prompts run TMAX tokens a forward (`step_all`) as before.
/// `STRATA_NC_ARENA=1` (off by default): `--chunk dynamic` for NemoChonk, any number of slots (see
/// `GpuModel::arena_possible`). The experts a long prompt's buffer pushes out come back on the copy thread, so it
/// needs `STRATA_NC_ASYNC_SWAP` on.
pub(super) fn arena_on() -> bool {
    std::env::var("STRATA_NC_ARENA").is_ok_and(|v| v == "1") && std::env::var("STRATA_NC_ASYNC_SWAP").map_or(true, |v| v != "0")
}

pub(super) fn pf_on() -> bool { !std::env::var("STRATA_NC_PREFILL").is_ok_and(|v| v == "0") }

impl GpuModel<'_> {
    /// One prompt chunk of the current slot through every NemoChonk block (see above). Leaves the last row's streams in
    /// row 0 of `x` and moves the position.
    pub(super) fn prefill_chunk_nc(&mut self, toks: &[u32]) -> anyhow::Result<()> {
        // The selection block buffers of the gather attention, on first use (only with an indexer).
        if self.m.cfg.idx_top_k > 0 && pf_gather_on() && !self.bufs.contains_key("ncpfsel") {
            let (top, ctx) = (self.m.cfg.idx_top_k, self.ctx);
            let sc = self.gpu.zeros::<f32>(PF_SEL_ROWS * ctx)?;
            let sl = self.gpu.zeros::<i32>(PF_SEL_ROWS * (1 + top))?;
            let hp = self.gpu.zeros::<i32>(PF_SEL_ROWS * top)?;
            self.bufs.insert("ncpfsc", sc);
            self.bufs.insert("ncpfsel", sl);
            self.bufs.insert("ncpfheap", hp);
        }
        let c = &self.m.cfg;
        let t = toks.len();
        let pf = self.pf.as_ref().context("NemoChonk prefill without its buffer")?;
        ensure!(t > 0 && t <= pf.chunk, "NemoChonk prefill: {t} tokens into a buffer of {}", pf.chunk);
        ensure!(!self.windowed(self.cur) && self.rows.is_empty() && self.rope_offset == 0, "NemoChonk prefill: sliding K/V windows, row batches and offset positions are not supported");
        let (ne, hcn, eps, k, lat) = (c.n_embd, c.hc_n, c.eps, c.n_expert_used, c.moe_latent);
        let d = hcn * ne;
        let lay = pf_lay(self.m, pf.chunk);
        let base = pf.slab.addr();
        let at = |o: usize| base + 4 * o as u64;
        let g = &self.gpu;
        let pos0 = self.pos;

        // Embeddings, one copy a stream, and the rows' positions ([kv row, 0] a row: both the `step[0] + t` and the
        // `step[2 t]` kernels read them).
        {
            use rayon::prelude::*;
            let m = self.m;
            let mut e = vec![0f32; t * d];
            e.par_chunks_mut(d).zip(toks.par_iter()).for_each(|(o, &tk)| {
                let (first, rest) = o.split_at_mut(ne);
                m.embed_into(tk, first);
                for h in rest.chunks_mut(ne) { h.copy_from_slice(first); }
            });
            g.put(&e, &pf.slab, lay.xs)?;
            let steps: Vec<i32> = (0..t).flat_map(|r| [self.kv_row(pos0 + r) as i32, 0]).collect();
            g.put(&steps, &pf.slab, lay.steps)?;
        }
        let steps = at(lay.steps);
        let step_at = |r: usize| steps + 8 * r as u64;
        let x = at(lay.xs);
        let tm = self.tmax().min(TMAX).max(1);
        let prof = PfProf::new();
        if prof.on { g.wide_stats(); }
        prof.lap(g.as_ref(), 0)?;
        let exact = pf_exact();
        // A projection over the chunk's rows: the GEMM, or (exact) the decode GEMV 16 rows a launch.
        let dense = |w: &GpuTensor, x: u64, xs: usize, y: u64, ys: usize| -> anyhow::Result<()> {
            if !exact.proj { return g.gemm_dense(w, t, x, xs, y, ys, 0) }
            for r0 in (0..t).step_by(TMAX) {
                self.mv(w, x + (4 * r0 * xs) as u64, xs, y + (4 * r0 * ys) as u64, ys, (t - r0).min(TMAX))?;
            }
            Ok(())
        };
        let mut routed: Vec<(usize, Vec<i32>)> = Vec::new();

        for il in self.first..self.first + self.layers.len() {
            let l = &self.layers[il - self.first];
            let nc = l.nc.as_ref().context("NemoChonk prefill: a block without its NemoChonk part")?;
            let co = nc.hc.addr();
            let hc_at = |o: usize| co + 4 * o as u64;

            g.nc_hc_read(x, hc_at(HC_AR), at(lay.r), ne, hcn, t)?;
            g.rms_norm(at(lay.r), ne, nc.attn_norm.ptr, at(lay.h), ne, ne, t, eps)?;

            // The MoE's shortcut read, router and latent down projection, before the mixer changes the streams.
            if let (Ffn::Moe { router, .. }, NcFfn::Moe { pre, latent_down, .. }) = (&l.ffn, &nc.ffn) {
                g.nc_hc_read(x, hc_at(HC_MR), at(lay.r), ne, hcn, t)?;
                g.rms_norm(at(lay.r), ne, pre.ptr, at(lay.s), ne, ne, t, eps)?;
                dense(router, at(lay.s), ne, at(lay.rl), c.n_expert)?;
                dense(latent_down, at(lay.s), ne, at(lay.hl), lat)?;
            }

            let h = at(lay.h);
            prof.lap(g.as_ref(), 1)?;
            match &l.mixer {
                Mixer::Delta { qkv, gate, beta, alpha, dt_bias, a, conv_w, norm, out, conv, s, .. } => {
                    let (dk, nk, nv, dv, steps_n) = (c.ssm_d_state, c.ssm_n_group, c.ssm_dt_rank, c.ssm_dv(), c.ssm_steps.max(1));
                    let ch = c.ssm_channels();
                    let (kw, vw) = nc.delta_kv.as_ref().unwrap();
                    let qkvb = at(lay.qkv);
                    dense(qkv, h, ne, qkvb, ch)?;
                    dense(kw, h, ne, qkvb + (4 * nk * dk) as u64, ch)?;
                    dense(vw, h, ne, qkvb + (4 * (1 + steps_n) * nk * dk) as u64, ch)?;
                    dense(gate, h, ne, at(lay.z), c.ssm_d_inner)?;
                    dense(beta, h, ne, at(lay.beta), steps_n * nv)?;
                    dense(alpha, h, ne, at(lay.alpha), nv)?;
                    g.conv_seq(qkvb, conv[self.cur].addr(), conv_w.ptr, at(lay.y), ch, c.ssm_conv, t, 0, 0)?;
                    let scale = 1.0 / (dk as f32).sqrt();
                    g.nc_deltaprod(at(lay.y), s[self.cur].addr(), at(lay.beta), at(lay.alpha), dt_bias.ptr, a.ptr, at(lay.o),
                                   nk, nv, dk, dv, steps_n, scale, c.ssm_l2_eps, t, ch, 0, 1)?;
                    g.nc_norm_gate(at(lay.o), norm.ptr, at(lay.z), dv, t * nv, nc.norm_heads, eps, 0)?;
                    dense(out, at(lay.o), c.ssm_d_inner, at(lay.mix), ne)?;
                    prof.lap(g.as_ref(), 2)?;
                }
                Mixer::Attn { q, k: wk, v: wv, o, kc, vc, .. } => {
                    let (hd, nh, nkv) = (c.head_dim, c.n_head, c.n_head_kv_at(il).max(1));
                    let kvn = nkv * hd;
                    let (qb, kb, vb, att) = (at(lay.q), at(lay.k), at(lay.v), at(lay.att));
                    dense(q, h, ne, qb, nh * hd)?;
                    dense(wk, h, ne, kb, kvn)?;
                    dense(wv, h, ne, vb, kvn)?;
                    let (kca, vca) = (kc[self.cur].addr(), vc[self.cur].addr());
                    g.kv_store(kb, vb, kca, vca, kvn, t, steps, hd)?;
                    let scale = 1.0 / (hd as f32).sqrt();
                    // Rows whose position + 1 is at most top_k see every cell: no selection (the indexer keys are still
                    // stored for the rows after them).
                    let dense_rows = match &nc.dsa {
                        Some(dsa) => {
                            let (di, dn, top) = (c.idx_head_dim, c.idx_n_head, c.idx_top_k);
                            let ik = dsa.ik[self.cur].addr();
                            dense(&dsa.k, h, ne, at(lay.nik), di)?;
                            g.nc_dsa_key(at(lay.nik), dsa.kn_w.ptr, dsa.kn_b.ptr, ik, steps, di, t, c.ln_eps, 0)?;
                            let n_dense = top.saturating_sub(pos0).min(t);
                            // Rows the flash kernel does not take select their cells (the query side of the indexer).
                            let flash_rows = if exact.attn || exact.noflash { 0 } else { n_dense };
                            if flash_rows < t {
                                g.nc_layer_norm(h, ne, dsa.qn_w.ptr, dsa.qn_b.ptr, at(lay.nqn), ne, ne, t, c.ln_eps)?;
                                dense(&dsa.qb, at(lay.nqn), ne, at(lay.niq), dn * di)?;
                                dense(&dsa.proj, h, ne, at(lay.niw), dn)?;
                            }
                            n_dense
                        }
                        None => t,
                    };
                    // The dense rows take the causal prefill kernel (f16 tiles); the others select their cells and
                    // attend them with the gather kernel, PF_SEL_ROWS rows a launch. Exact (`attn`): every row runs the
                    // decode kernel TMAX rows at a time, as `step_all` does; `noflash`: the dense rows go through the
                    // selection too (all cells), for checking the gather alone.
                    let flash = if exact.attn || exact.noflash { 0 } else { dense_rows };
                    if flash > 0 {
                        g.attn_prefill_m_at(qb, kca, vca, 0, att, steps, flash, nh, nkv, hd, scale, 0, 0, 0, 0, pos0)?;
                    }
                    let p = |n: &str| self.bufs[n].addr();
                    let gather = !exact.attn && nc.dsa.is_some() && pf_gather_on() && self.bufs.contains_key("ncpfsel")
                        && g.has_qsa_gather() && crate::cuda::attn_prefill_gather_fits(nh, nkv, hd);
                    let wmma = gather && pf_wmma_on() && g.has_nc_gather_wmma() && hd == 256 && nh == 16 * nkv;
                    let mut r0 = flash;
                    while r0 < t {
                        let n = (t - r0).min(if gather { PF_SEL_ROWS } else { tm });
                        let st = step_at(r0);
                        let (sel, sst) = match &nc.dsa {
                            Some(dsa) if gather || r0 + n > dense_rows => {
                                let (di, dn, top) = (c.idx_head_dim, c.idx_n_head, c.idx_top_k);
                                let wsc = 1.0 / ((di * dn) as f32).sqrt();
                                let (sc, sl, hp) = if gather { (p("ncpfsc"), p("ncpfsel"), p("ncpfheap")) } else { (p("ncsc"), p("ncsel"), p("ncheap")) };
                                if r0 == flash { prof.lap(g.as_ref(), 3)?; }
                                g.nc_dsa_score(at(lay.niq) + (4 * r0 * dn * di) as u64, at(lay.niw) + (4 * r0 * dn) as u64, dsa.ik[self.cur].addr(),
                                               sc, st, dn, wsc, self.ctx, top, n, self.ctx, 0)?;
                                prof.lap(g.as_ref(), 9)?;
                                g.nc_dsa_select(sc, sl, hp, st, self.ctx, top, 1 + top, n, false)?;
                                prof.lap(g.as_ref(), 10)?;
                                (sl, 1 + top)
                            }
                            _ => (0, 0),
                        };
                        let (qr, ar) = (qb + (4 * r0 * nh * hd) as u64, att + (4 * r0 * nh * hd) as u64);
                        if gather && wmma {
                            g.nc_attn_gather_wmma(qr, kca, vca, ar, st, n, nh, nkv, hd, scale, sel, sst)?;
                        } else if gather {
                            g.attn_prefill_gather(qr, kca, vca, 0, ar, st, n, nh, nkv, hd, scale, sel, sst)?;
                        } else {
                            g.attn_decode_q(qr, kca, vca, 0, ar, p("attp"), st, nh, nkv, hd, scale, super::gq_min(pos0 + r0, n), n, 0, sel, sst, 0, 0)?;
                        }
                        prof.lap(g.as_ref(), 11)?;
                        r0 += n;
                    }
                    dense(o, att, nh * hd, at(lay.mix), ne)?;
                    prof.lap(g.as_ref(), 3)?;
                }
            }
            g.nc_hc_write(x, hc_at(HC_AM), hc_at(HC_AW), at(lay.mix), 0, ne, hcn, t)?;

            let Some(fnorm) = &nc.ffn_norm else { continue };
            g.nc_hc_read(x, hc_at(HC_FR), at(lay.r), ne, hcn, t)?;
            g.rms_norm(at(lay.r), ne, fnorm.ptr, h, ne, ne, t, eps)?;
            let clamp = c.relu2_clamp;
            // up -> clamped relu^2 -> down of every row into `y`.
            let relu2 = |up: &GpuTensor, down: &GpuTensor, y: u64| -> anyhow::Result<()> {
                dense(up, h, ne, at(lay.up), up.rows)?;
                g.nc_relu2(at(lay.up), t * up.rows, clamp)?;
                dense(down, at(lay.up), up.rows, y, ne)
            };
            match &nc.ffn {
                NcFfn::None => unreachable!(),
                NcFfn::Dense { up, down } => {
                    relu2(up, down, at(lay.y1))?;
                    g.nc_hc_write(x, hc_at(HC_FM), hc_at(HC_FW), at(lay.y1), 0, ne, hcn, t)?;
                    prof.lap(g.as_ref(), 4)?;
                }
                NcFfn::Moe { latent_up, routed_norm, shared, .. } => {
                    if let Some((su, sd)) = shared { relu2(su, sd, at(lay.y1))?; }
                    prof.lap(g.as_ref(), 4)?;
                    let bias = match &l.ffn { Ffn::Moe { bias, .. } => bias.as_ref().map_or(0, |b| b.ptr), _ => 0 };
                    let space = match c.router_bias { RouterBias::None => 0, RouterBias::Score => 1, RouterBias::Logit => 2 };
                    let table = self.cache.as_ref().unwrap().layer(il).context("NemoChonk: a MoE block without its expert cache")?.table_dev.addr();
                    g.nc_moe_route(at(lay.rl), c.n_expert, k, c.expert_weights_scale, table, at(lay.ids), at(lay.wts), at(lay.slots),
                                   at(lay.wh), at(lay.hl), 0, lat, 0, steps, t, 0, 0, 0, bias, space)?;
                    routed.push((il, self.moe_chunk_nc(il, t, &lay, exact.moe, &prof)?));
                    let g = &self.gpu;
                    g.rms_norm(at(lay.yl), lat, routed_norm.ptr, at(lay.yn), lat, lat, t, eps)?;
                    dense(latent_up, at(lay.yn), lat, at(lay.y2), ne)?;
                    g.nc_hc_write(x, hc_at(HC_FM), hc_at(HC_FW), at(lay.y2), if shared.is_some() { at(lay.y1) } else { 0 }, ne, hcn, t)?;
                    prof.lap(g.as_ref(), 8)?;
                }
            }
            self.gpu.kick()?;
        }
        let cache = self.cache.as_mut().unwrap();
        for (il, ids) in &routed { cache.record_prompt(*il, ids); }
        // Row 0 of `x` gets the last row's streams (the head and the next decode step read it).
        let pf = self.pf.as_ref().unwrap();
        self.gpu.dtod(&pf.slab, 4 * (lay.xs + (t - 1) * d), &self.x, 0, 4 * d)?;
        prof.report(self.gpu.as_ref(), t, self.pos);
        self.pos += t;
        Ok(())
    }

    /// The routed experts of block `il` over `t` rows: ids and weights from `nc_moe_route` (in the slab), the experts'
    /// rows grouped and run as grouped GEMMs, the weighted sum into `yl` (latent width).
    fn moe_chunk_nc(&self, il: usize, t: usize, lay: &PfLay, exact: bool, prof: &PfProf) -> anyhow::Result<Vec<i32>> {
        let c = &self.m.cfg;
        let (k, lat, ne_x) = (c.n_expert_used, c.moe_latent, c.n_expert);
        let pf = self.pf.as_ref().unwrap();
        let base = pf.slab.addr();
        let at = |o: usize| base + 4 * o as u64;
        let g = &self.gpu;
        let ids = g.get::<i32>(&pf.slab, lay.ids, t * k)?;
        if let Some(&bad) = ids.iter().find(|&&e| e < 0 || e as usize >= ne_x) {
            bail!("NemoChonk prefill: router gave expert id {bad} at layer {il}, chunk of {t} tokens from position {}", self.pos);
        }
        let cache = self.cache.as_ref().unwrap();
        let lx = cache.layer(il).unwrap();
        let [_, mu, md] = &lx.mats;
        let [_, (wu, su), (wd, sd)] = cache.mat_addrs(lx);
        let mut count = vec![0usize; ne_x];
        for &e in &ids { count[e as usize] += 1; }
        // Resident experts first (in id order), then the missed ones (in id order): each staged group's rows are one
        // contiguous range.
        let used: Vec<usize> = (0..ne_x).filter(|&e| count[e] > 0).collect();
        let (res, missed): (Vec<usize>, Vec<usize>) = used.iter().partition(|&&e| cache.slot(il, e) >= 0);
        let mut start = vec![0usize; ne_x];
        let mut acc = 0;
        for &e in res.iter().chain(&missed) { start[e] = acc; acc += count[e]; }
        let (mut xrow, mut inv) = (vec![0i32; t * k], vec![0i32; t * k]);
        let mut fill = start.clone();
        for (i, &e) in ids.iter().enumerate() {
            let p = &mut fill[e as usize];
            xrow[*p] = (i / k) as i32;
            inv[i] = *p as i32;
            *p += 1;
        }
        g.put(&xrow, &pf.slab, lay.xrow)?;
        g.put(&inv, &pf.slab, lay.inv)?;
        let ffe = mu.rows;
        let (ub, db) = (mu.bytes, md.bytes);
        // Overlapped staging (default): the staging buffer is two halves, group j in half j % 2, its copy on the
        // second queue beside the GEMMs of group j - 1. Else one group fills the whole buffer, copied in order with the
        // GEMMs. Each half (or the buffer) holds up matrices then down matrices.
        let ov = pf_overlap_on() && !exact;
        let sec = if ov { pf.staging.len() / 2 } else { pf.staging.len() };
        // STRATA_NC_STAGE_PER: a test cap on the experts a group holds (many groups from a tiny model's experts).
        let cap = std::env::var("STRATA_NC_STAGE_PER").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
        let per = (sec / (ub + db).max(1)).min(cap);
        ensure!(per > 0 || missed.is_empty(), "NemoChonk prefill: no staging room for one expert");
        let sp = pf.staging.addr();
        let half = |j: usize| if ov { j % 2 * sec } else { 0 };
        if prof.on {
            let mut prev = PF_PREV.lock().unwrap();
            if self.pos == 0 { prev.clear(); }
            if prev.len() <= il { prev.resize(il + 1, Vec::new()); }
            prof.restaged.set(prof.restaged.get() + missed.iter().filter(|e| prev[il].binary_search(e).is_ok()).count());
            prev[il] = missed.clone();
        }
        let w_up = self.m.w.layer(il, MATS[1])?;
        let w_dn = self.m.w.layer(il, MATS[2])?;
        // Ask the drive for every missed expert of the layer at once (a background `MADV_WILLNEED` thread, in group
        // order): a model larger than RAM keeps only part of them in the page cache, and the copies below would
        // otherwise read them a page fault at a time.
        if !missed.is_empty() && pf_prefetch_on() {
            let rs: Vec<(usize, usize)> = missed.iter()
                .flat_map(|&e| [(w_up.data[e * ub..].as_ptr() as usize, ub), (w_dn.data[e * db..].as_ptr() as usize, db)]).collect();
            PF_PREFETCH.get_or_init(|| std::sync::Mutex::new(crate::weights::Prefetch::start())).lock().unwrap().send(rs);
        }
        if prof.on {
            let (a, b) = prof.staged.get();
            prof.staged.set((a + missed.len(), b + missed.len() * (ub + db)));
        }
        prof.lap(g.as_ref(), 5)?;
        // Parts: experts with their up / down addresses, and the staged group to copy before the part (its first
        // part). Resident experts first, then the missed ones `per` at a time in the staging buffer. A part holds at
        // most `lay.ge_rows` rows (the `ge` region), so it is one contiguous row range lo..hi.
        let staged: Vec<&[usize]> = missed.chunks(per.max(1)).collect();
        let mut parts: Vec<(Vec<(usize, u64, u64)>, Option<usize>)> = Vec::new();
        let mut split = |v: Vec<(usize, u64, u64)>, copy: Option<usize>| {
            let (mut cur, mut rows, mut first) = (Vec::new(), 0, copy);
            for x in v {
                if rows + count[x.0] > lay.ge_rows && !cur.is_empty() {
                    parts.push((std::mem::take(&mut cur), first.take()));
                    rows = 0;
                }
                rows += count[x.0];
                cur.push(x);
            }
            if !cur.is_empty() { parts.push((cur, first.take())); }
        };
        split(res.iter().map(|&e| { let s = cache.slot(il, e) as usize; (e, wu + (s * su) as u64, wd + (s * sd) as u64) }).collect(), None);
        for (j, grp) in staged.iter().enumerate() {
            let h = sp + half(j) as u64;
            split(grp.iter().enumerate().map(|(i, &e)| (e, h + (i * ub) as u64, h + (per * ub + i * db) as u64)).collect(), Some(j));
        }
        let span = |v: &[(usize, u64, u64)]| (start[v[0].0], start[v[v.len() - 1].0] + count[v[v.len() - 1].0]);
        // Stage group j: runs of consecutive ids are contiguous in the weights. The copies queue on the stream after
        // the GEMMs of the part before, so one staging buffer serves every group.
        let nocopy = prof.on && std::env::var("STRATA_NC_PF_NOCOPY").is_ok_and(|v| v == "1");
        let copy = |j: usize| -> anyhow::Result<()> {
            if nocopy { return Ok(()); }  // profiling the GEMMs alone: the staged experts are left as they were
            let (mut i, h) = (0, half(j));
            for run in staged[j].chunk_by(|a, b| *b == *a + 1) {
                let (e0, n) = (run[0], run.len());
                let (us, ds) = (&w_up.data[e0 * ub..(e0 + n) * ub], &w_dn.data[e0 * db..(e0 + n) * db]);
                if ov {
                    g.htod_wide_side(us, &pf.staging, h + i * ub)?;
                    g.htod_wide_side(ds, &pf.staging, h + per * ub + i * db)?;
                } else {
                    g.htod_wide(us, &pf.staging, h + i * ub)?;
                    g.htod_wide(ds, &pf.staging, h + per * ub + i * db)?;
                }
                i += n;
            }
            Ok(())
        };
        // Run every part through `run` with its group's copy before it. Overlapped: the resident parts first, then
        // group 0's copy (after all the main queue has so far: the GEMMs of the layer before read both halves); per
        // group j the main queue waits for its copy, runs its parts, and group j + 1's copy follows on the second
        // queue once group j - 1's GEMMs (the last reader of its half) are done. The host side of that copy runs
        // while the GPU works through group j.
        let schedule = |run: &mut dyn FnMut(usize) -> anyhow::Result<()>| -> anyhow::Result<()> {
            if !ov || staged.is_empty() {
                for (p, (_, cp)) in parts.iter().enumerate() {
                    if let Some(j) = cp {
                        if prof.on { prof.lap(g.as_ref(), 7)?; }
                        copy(*j)?;
                        if prof.on { prof.lap(g.as_ref(), 12)?; }
                    }
                    run(p)?;
                }
                return Ok(());
            }
            let first = parts.iter().position(|(_, cp)| cp.is_some()).unwrap_or(parts.len());
            let before = g.main_mark()?;
            for p in 0..first { run(p)?; }
            let (mut sm, mut mm) = (vec![0usize; staged.len()], vec![0usize; staged.len()]);
            g.side_waits(before)?;
            copy(0)?;
            sm[0] = g.side_mark()?;
            let mut p = first;
            for j in 0..staged.len() {
                g.main_waits(sm[j])?;
                loop {
                    run(p)?;
                    p += 1;
                    if p >= parts.len() || parts[p].1.is_some() { break; }
                }
                mm[j] = g.main_mark()?;
                if j + 1 < staged.len() {
                    if j >= 1 { g.side_waits(mm[j - 1])?; }
                    copy(j + 1)?;
                    sm[j + 1] = g.side_mark()?;
                }
            }
            Ok(())
        };
        let (ge, ye, xr) = (at(lay.ge), at(lay.ye), at(lay.xrow));
        if exact {
            // The decode path's expert GEMVs, one output row per (token, expert) entry: the part's entries get their
            // slot (a cache slot, or the index in the staging buffer), the others -1 (skipped). Blocks of entries
            // (whole tokens, at most `ge_rows` and 8192: the grid's y) go up, relu^2 and down through `ge`.
            let n = t * k;
            let step = (lay.ge_rows.min(8192) / k).max(1) * k;
            schedule(&mut |pi: usize| {
                let v = &parts[pi].0;
                let staged_part = cache.slot(il, v[0].0) < 0;
                // A staged part's group: its experts' index among the missed ones, `per` a group.
                let h = if staged_part { sp + half(missed.iter().position(|&m| m == v[0].0).unwrap() / per) as u64 } else { 0 };
                let (ubase, ustride, dbase, dstride) = if staged_part { (h, ub, h + (per * ub) as u64, db) } else { (wu, su, wd, sd) };
                let mut sl = vec![-1i32; n];
                for &(e, _, _) in v {
                    // A staged expert's index in its group (groups are `per` consecutive missed experts).
                    let s = if staged_part { (missed.iter().position(|&m| m == e).unwrap() % per) as i32 } else { cache.slot(il, e) };
                    for (j, &id) in ids.iter().enumerate() { if id as usize == e { sl[j] = s; } }
                }
                g.put(&sl, &pf.slab, lay.slots)?;
                for e0 in (0..n).step_by(step) {
                    let m = (n - e0).min(step);
                    g.moe_gemv(mu.ty, mu.rows, mu.cols, ubase, ustride, at(lay.slots) + 4 * e0 as u64, m, at(lay.hl) + (4 * (e0 / k) * lat) as u64, lat, k, ge, None, 0)?;
                    g.nc_relu2(ge, m * ffe, c.relu2_clamp)?;
                    g.moe_gemv(md.ty, md.rows, md.cols, dbase, dstride, at(lay.slots) + 4 * e0 as u64, m, ge, ffe, 1, ye + (4 * e0 * lat) as u64, None, 0)?;
                }
                Ok(())
            })?;
            let id: Vec<i32> = (0..n as i32).collect();
            g.put(&id, &pf.slab, lay.inv)?;
        } else {
            // Tile lists: per part its up tiles and its down tiles, positions from the part's first row (the up GEMM
            // reads x rows through xrow from there, both write `ge` / `ye` from there).
            let mut tiles: Vec<u64> = Vec::new();
            let mut spans = Vec::new();
            for (v, _) in &parts {
                let lo = span(v).0;
                let mut push = |w_of: &dyn Fn(&(usize, u64, u64)) -> u64| {
                    let s0 = tiles.len() / 2;
                    for x in v {
                        let (a, b) = (start[x.0], start[x.0] + count[x.0]);
                        for m0 in (a..b).step_by(GEMM_BM) {
                            tiles.extend([w_of(x), (m0 - lo) as u64 | ((GEMM_BM.min(b - m0) as u64) << 32)]);
                        }
                    }
                    (s0, tiles.len() / 2 - s0)
                };
                let u = push(&|x| x.1);
                let d = push(&|x| x.2);
                spans.push((u, d));
            }
            ensure!(8 * tiles.len() <= pf.tiles.len(), "NemoChonk prefill: tile list overflow ({} tiles)", tiles.len() / 2);
            g.put(&tiles, &pf.tiles, 0)?;
            let tp = |s: usize| pf.tiles.addr() + 16 * s as u64;
            schedule(&mut |pi: usize| {
                let ((v, cp), &((us, un), (ds, dn))) = (&parts[pi], &spans[pi]);
                let (lo, hi) = span(v);
                let rows = hi - lo;
                g.gemm_grouped(mu.ty, mu.rows, mu.cols, tp(us), &tiles[2 * us..2 * (us + un)], at(lay.hl), lat, t, xr + 4 * lo as u64, ge, ffe, 0)?;
                g.nc_relu2(ge, rows * ffe, c.relu2_clamp)?;
                g.gemm_grouped(md.ty, md.rows, md.cols, tp(ds), &tiles[2 * ds..2 * (ds + dn)], ge, ffe, rows, 0, ye + (4 * lo * lat) as u64, lat, 0)?;
                if cp.is_none() && cache.slot(il, v[0].0) >= 0 { prof.lap(g.as_ref(), 6)?; }
                Ok(())
            })?;
        }
        prof.lap(g.as_ref(), 7)?;
        g.nc_zero(at(lay.yl), lat, t)?;
        g.moe_combine_seq(at(lay.yl), ye, at(lay.wts), at(lay.inv), k, 0, 0, lat, t)?;
        Ok(ids)
    }
}
