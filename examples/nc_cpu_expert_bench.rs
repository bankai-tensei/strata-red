//! NemoChonk CPU experts as the decode worker runs them, off the GPU: per token, every MoE layer computes `k` missed
//! experts (`cpu_moe::experts`, 1 row) or `rows` rows of about `k` experts each (`cpu_moe::experts_multi`, the
//! `serve --parallel` step). Experts are drawn from the first `pool` of each layer, touched first, so they come from the
//! page cache (a warm server) and not from the drive. Prints GB/s of expert weights read, and the read-only rate of
//! the same bytes for comparison.
//!     cargo run --release --example nc_cpu_expert_bench -- MODEL.gguf [k, default 2] [rows, default 1] [tokens, default 64] [pool, default 64]
//! STRATA_BENCH_GAP_US=N spins N us before each layer. RAYON_NUM_THREADS sets the threads (the worker's pool); BENCH_CHECK=1 compares against `experts` per row.
use rusting_strata::gguf::Gguf;
use rusting_strata::model::Model;
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let g = Gguf::open(std::path::Path::new(&a[1]))?;
    let m = Model::load(&g)?;
    let arg = |i: usize, d: usize| a.get(i).and_then(|s| s.parse().ok()).unwrap_or(d);
    let (k, rows, toks, pool) = (arg(2, 2), arg(3, 1), arg(4, 64), arg(5, 64));
    let (c, m) = (&m.cfg, &m);
    let layers: Vec<usize> = (0..c.n_layer).filter(|&il| rusting_strata::cpu_moe::experts_ungated(m, il)).collect();
    anyhow::ensure!(!layers.is_empty(), "no ungated expert layers");
    let width = rusting_strata::cpu_moe::expert_width(m, layers[0]);
    let mats = ["ffn_up_exps.weight", "ffn_down_exps.weight"];
    let bytes_of = |il: usize, e: usize| -> usize { mats.iter().map(|s| m.w.layer(il, s).unwrap().expert(e, c.n_expert).data.len()).sum() };
    let t = Instant::now();
    let mut sum = 0u64;
    for &il in &layers { for e in 0..pool { for s in mats {
        let d = m.w.layer(il, s).unwrap().expert(e, c.n_expert).data; let mut i = 0; while i < d.len() { sum += d[i] as u64; i += 4096; }
    } } }
    eprintln!("{} layers, width {width}, touched {pool} experts a layer in {:.1} s ({sum})", layers.len(), t.elapsed().as_secs_f64());
    if std::env::var_os("BENCH_KERNEL").is_some() {
        // One thread, the row dot kernels alone: up (and down) rows of `toks` experts in turn, hot (the same expert
        // again) and from RAM (a new expert each time).
        use rusting_strata::cpu_moe::{int_dot, quantize_q8k};
        let il = layers[0];
        for (s, xw) in [("ffn_up_exps.weight", width), ("ffn_down_exps.weight", c.n_ff_exp)] {
            let t = m.w.layer(il, s).unwrap();
            let dot = int_dot(t.ty).unwrap();
            let x: Vec<f32> = (0..xw).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.01).collect();
            let xq = quantize_q8k(&x);
            for hot in [true, false] {
                let (mut ns, mut by, mut acc) = (0u128, 0usize, 0f32);
                for i in 0..toks {
                    let e = if hot { 0 } else { i % pool };
                    let ex = t.expert(e, c.n_expert);
                    let rb = ex.data.len() / ex.rows;
                    let t0 = Instant::now();
                    for r in 0..ex.rows { acc += dot(&ex.data[r * rb..(r + 1) * rb], &xq); }
                    if i > 0 || !hot { ns += t0.elapsed().as_nanos(); by += ex.data.len(); }
                }
                println!("kernel {s} {:?} rows of {} bytes, {}: {:.2} GB/s on one thread ({acc:.1})", t.ty, t.data.len() / t.rows,
                         if hot { "hot" } else { "from RAM" }, by as f64 / ns as f64);
            }
        }
        return Ok(());
    }
    let mut rng = 0x9E3779B97F4A7C15u64;
    let mut next = move || { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; rng };
    let hs: Vec<Vec<f32>> = (0..rows).map(|r| (0..width).map(|i| (((i * 7919 + r * 31) % 1000) as f32 / 1000.0 - 0.5) * 0.3).collect()).collect();
    let check = std::env::var_os("BENCH_CHECK").is_some();
    // STRATA_BENCH_GAP_US=N: the calling thread spins N us before each layer (the GPU's part of a decode layer), so
    // the pool's other threads go idle between layers as in the server.
    let gap = std::env::var("STRATA_BENCH_GAP_US").ok().and_then(|v| v.parse().ok()).map(std::time::Duration::from_micros);
    let (mut ns, mut by, mut ns_read) = (0u128, 0usize, 0u128);
    for tk in 0..toks + 4 {
        for &il in &layers {
            // Each row picks k experts of the pool; rows share some, as four chats do.
            let sels: Vec<Vec<(usize, f32)>> = (0..rows).map(|_| {
                let mut s: Vec<(usize, f32)> = Vec::new();
                while s.len() < k { let e = (next() % pool as u64) as usize; if !s.iter().any(|x| x.0 == e) { s.push((e, 0.05 + 0.1 * s.len() as f32)); } }
                s
            }).collect();
            let mut distinct: Vec<usize> = sels.iter().flatten().map(|x| x.0).collect();
            distinct.sort_unstable(); distinct.dedup();
            let b: usize = distinct.iter().map(|&e| bytes_of(il, e)).sum();
            if let Some(gp) = gap { let t = Instant::now(); while t.elapsed() < gp { std::hint::spin_loop() } }
            let t0 = Instant::now();
            let ys = if rows == 1 { vec![rusting_strata::cpu_moe::experts(m, il, &hs[0], &sels[0])] }
                     else { rusting_strata::cpu_moe::experts_multi(m, il, &hs, &sels) };
            let dt = t0.elapsed().as_nanos();
            std::hint::black_box(&ys);
            if check {
                for (r, y) in ys.iter().enumerate() {
                    let want = rusting_strata::cpu_moe::experts_reference(m, il, &hs[r], &sels[r]);
                    let d = y.iter().zip(&want).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max);
                    assert!(d == 0.0, "layer {il} row {r}: differs from the reference by {d}");
                }
            }
            // The same bytes, read only (sum of words, in parallel over the experts' matrices).
            let t1 = Instant::now();
            let s: u64 = {
                use rayon::prelude::*;
                let parts: Vec<&[u8]> = distinct.iter().flat_map(|&e| mats.iter().map(move |s| m.w.layer(il, s).unwrap().expert(e, c.n_expert).data)).collect();
                parts.par_iter().flat_map(|d| d.par_chunks(64 << 10)).map(|ch| ch.chunks_exact(8).fold(0u64, |a, w| a ^ u64::from_le_bytes(w.try_into().unwrap()))).reduce(|| 0, |a, b| a ^ b)
            };
            std::hint::black_box(s);
            let dr = t1.elapsed().as_nanos();
            if tk >= 4 { ns += dt; by += b; ns_read += dr; }
        }
    }
    let n = toks as f64;
    let up = rusting_strata::cpu_moe::ungated_prof();
    if up.iter().any(|&v| v > 0) {
        println!("ungated_rows per token ms (incl. the 4 warm-up tokens): setup {:.2} up {:.2} act {:.2} down {:.2} lora {:.2}",
                 up[0] as f64 / 1e6 / (n + 4.0), up[1] as f64 / 1e6 / (n + 4.0), up[2] as f64 / 1e6 / (n + 4.0), up[3] as f64 / 1e6 / (n + 4.0), up[4] as f64 / 1e6 / (n + 4.0));
    }
    println!("k {k} rows {rows} threads {}: {:.2} ms a token over {} layers, {:.1} MB a token, {:.1} GB/s compute; read-only {:.1} GB/s{}",
             rayon::current_num_threads(), ns as f64 / 1e6 / n, layers.len(), by as f64 / 1e6 / n, by as f64 / ns as f64,
             by as f64 / ns_read as f64, if check { "; outputs equal the reference" } else { "" });
    Ok(())
}
