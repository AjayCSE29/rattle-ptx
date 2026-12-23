//! GPU-vs-CPU benchmark suite (statistical, N=20) for the verified PTX kernels.
//!
//! Usage: bench [GiB] [--kernel fma|reduce|gemm] [--n N]
//!
//! Every kernel is warmed up and then timed over 20 iterations; the report
//! gives mean ± std dev, effective bandwidth / GFLOPS, speedup and the
//! verification error. A separate CUDA C++ / cuBLAS baseline lives in
//! `baseline/baseline.cu` (run via `scripts/run_baseline.sh`).

use std::ffi::{c_void, CString};
use std::time::Instant;

use cuda_runtime::{Cuda, DeviceBuffer, Event, Function};

const BLOCK: u32 = 256;
const ALPHA: f32 = 2.0;
const ELEMS_PER_GIB: usize = 1 << 28;
const VERIFY_CHUNK_ELEMS: usize = 1 << 27;
const DISPATCH_ELEMS: usize = 1024;
const DISPATCH_ITERS: u32 = 1000;
const REDUCE_CHUNK: usize = 65536;
const TILE: usize = 16;
const ITERS: usize = 20;
const WARMUP: usize = 3;

const REDUCE_PTX: &str = include_str!("../../cuda-runtime/reduce.ptx");
const GEMM_PTX: &str = include_str!("../../cuda-runtime/gemm.ptx");

type Fallible<T> = Result<T, Box<dyn std::error::Error>>;

fn n_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

fn gib(bytes: usize) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}

fn stats(xs: &[f64]) -> (f64, f64) {
    if xs.is_empty() {
        return (0.0, 0.0);
    }
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let var = xs.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n;
    (mean, var.sqrt())
}

fn fill_par<F>(buf: &mut [f32], f: F)
where
    F: Fn(usize) -> f32 + Sync,
{
    let threads = n_threads();
    let chunk = buf.len().div_ceil(threads);
    std::thread::scope(|s| {
        for (ci, part) in buf.chunks_mut(chunk).enumerate() {
            let base = ci * chunk;
            let f = &f;
            s.spawn(move || {
                for (j, v) in part.iter_mut().enumerate() {
                    *v = f(base + j);
                }
            });
        }
    });
}

fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
    let threads = n_threads();
    let chunk = a.len().div_ceil(threads);
    let per_chunk: Vec<f32> = std::thread::scope(|s| {
        let mut hs = Vec::new();
        for (pa, pb) in a.chunks(chunk).zip(b.chunks(chunk)) {
            hs.push(s.spawn(move || {
                let mut m = 0.0f32;
                for (x, y) in pa.iter().zip(pb.iter()) {
                    let d = (x - y).abs();
                    if d > m {
                        m = d;
                    }
                }
                m
            }));
        }
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    per_chunk.into_iter().fold(0.0f32, f32::max)
}

fn timed_cpu<F: FnMut()>(iters: usize, warm: usize, mut f: F) -> Vec<f64> {
    for _ in 0..warm {
        f();
    }
    let mut v = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t = Instant::now();
        f();
        v.push(t.elapsed().as_secs_f64() * 1e3);
    }
    v
}

// ---------------------------------------------------------------------------
// Argument parsing
// ---------------------------------------------------------------------------

struct Args {
    kernel: String,
    size_gib: u64,
    n: usize,
}

fn parse_args() -> Fallible<Args> {
    let mut kernel = "fma".to_string();
    let mut size_gib = 16u64;
    let mut n = 4096usize;
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--kernel" => kernel = it.next().ok_or("--kernel needs a value")?,
            "--n" => n = it.next().ok_or("--n needs a value")?.parse()?,
            "--help" | "-h" => {
                println!("usage: bench [GiB] [--kernel fma|reduce|gemm] [--n N]");
                std::process::exit(0);
            }
            other if !other.starts_with("--") => size_gib = other.parse()?,
            other => return Err(format!("unknown option: {other}").into()),
        }
    }
    Ok(Args {
        kernel,
        size_gib,
        n,
    })
}

fn main() -> Fallible<()> {
    let args = parse_args()?;
    match args.kernel.as_str() {
        "fma" => run_fma(args.size_gib),
        "reduce" => run_reduce(args.size_gib),
        "gemm" => run_gemm(args.n),
        other => Err(format!("unknown kernel '{other}' (use fma|reduce|gemm)").into()),
    }
}

// ---------------------------------------------------------------------------
// fma
// ---------------------------------------------------------------------------

fn run_fma(size_gib: u64) -> Fallible<()> {
    let n = (size_gib as usize)
        .checked_mul(ELEMS_PER_GIB)
        .expect("size overflow");
    let nbytes = n * 4;
    let traffic = (n as f64) * 8.0;
    println!("================================================================");
    println!(" rattle-ptx : GPU vs CPU (fma, {ITERS} iterations)");
    println!("================================================================");
    println!(" size            : {size_gib} GiB = {n} f32 elements");
    println!(" CPU threads     : {}", n_threads());
    println!();

    let mut cpu = vec![0.0f32; n];
    fill_par(&mut cpu, |i| ((i & 63) as f32) * 0.5);

    let cuda = Cuda::new().map_err(|e| format!("CUDA init failed: {e}"))?;
    println!(
        "CUDA device     : {} ({} MiB)",
        cuda.name(),
        cuda.total_memory_bytes() / (1 << 20)
    );
    let dev = cuda.alloc(nbytes)?;
    let t_up = Instant::now();
    dev.upload_f32(&cpu)?;
    let h2d_ms = t_up.elapsed().as_secs_f64() * 1e3;

    let fma_ptx = ptx_emitter::compile_ir(&ptx_emitter::fma_kernel_ir())
        .map_err(|e| format!("ptx-emitter: {e}"))?;
    let digest = ptx_emitter::fnv1a64(fma_ptx.as_bytes());
    println!("PTX digest      : {digest:#018x} (FNV-1a 64, corresponds to the checked golden)");
    let fma_cstr = CString::new(fma_ptx)?;
    let module = cuda.load_module_checked(fma_cstr.as_c_str(), digest)?;
    let func = module.function("fma_kernel")?;

    let grid = n.div_ceil(BLOCK as usize) as u64;
    println!("Launch config   : grid={grid} blocks, block={BLOCK} threads");
    let args = [Arg::U64(dev.as_ptr()), Arg::U64(n as u64), Arg::F32(ALPHA)];
    let g = time_launch_n(
        &cuda,
        &func,
        (grid as u32, 1, 1),
        (BLOCK, 1, 1),
        &args,
        WARMUP,
        ITERS,
    )?;

    let cpu_times = timed_cpu(ITERS, WARMUP, || {
        let threads = n_threads();
        let chunk = n.div_ceil(threads);
        std::thread::scope(|s| {
            for part in cpu.chunks_mut(chunk) {
                s.spawn(move || {
                    for v in part.iter_mut() {
                        *v = v.mul_add(ALPHA, ALPHA);
                    }
                });
            }
        });
    });

    // one more GPU + CPU pass for verification
    time_launch(&cuda, &func, (grid as u32, 1, 1), (BLOCK, 1, 1), &args)?;
    {
        let threads = n_threads();
        let chunk = n.div_ceil(threads);
        std::thread::scope(|s| {
            for part in cpu.chunks_mut(chunk) {
                s.spawn(move || {
                    for v in part.iter_mut() {
                        *v = v.mul_add(ALPHA, ALPHA);
                    }
                });
            }
        });
    }
    let mut dl_s = 0.0f64;
    let mut chunk = vec![0.0f32; VERIFY_CHUNK_ELEMS.min(n)];
    let mut err = 0.0f32;
    let mut off = 0usize;
    while off < n {
        let cnt = VERIFY_CHUNK_ELEMS.min(n - off);
        let td = Instant::now();
        dev.download_f32_at(off, &mut chunk[..cnt])?;
        dl_s += td.elapsed().as_secs_f64();
        let e = max_abs_err(&chunk[..cnt], &cpu[off..off + cnt]);
        if e > err {
            err = e;
        }
        off += cnt;
    }
    let d2h_ms = dl_s * 1e3;
    let dispatch = measure_dispatch_us(&cuda, &func)?;

    let (gm, gs) = stats(&g);
    let (cm, cs) = stats(&cpu_times);
    let gbs = traffic / (gm / 1e3) / 1e9;
    let cbs = traffic / (cm / 1e3) / 1e9;
    let speedup = cm / gm;
    println!("RESULT kernel=fma gpu_ms_mean={gm:.4} gpu_ms_sd={gs:.4} cpu_ms_mean={cm:.4} cpu_ms_sd={cs:.4} gpu_metric={gbs:.3} cpu_metric={cbs:.3} metric_kind=gbs speedup={speedup:.3} max_abs_err={:.6e} h2d_ms={h2d_ms:.3} d2h_ms={d2h_ms:.3} dispatch_us={dispatch:.3}", err as f64);
    report(
        "fma",
        &[
            ("Time (ms)", ms(gm, gs), ms(cm, cs)),
            ("Effective BW (GB/s)", fmt2(gbs), fmt2(cbs)),
        ],
        cm / gm,
        err as f64,
        1e-5,
        Some(dispatch),
    );
    if !(err < 1e-5) {
        return Err("fma verification failed".into());
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// reduce
// ---------------------------------------------------------------------------

fn run_reduce(size_gib: u64) -> Fallible<()> {
    let n = (size_gib as usize)
        .checked_mul(ELEMS_PER_GIB)
        .expect("size overflow");
    let nbytes = n * 4;
    let ctas = n.div_ceil(REDUCE_CHUNK);
    if ctas > u32::MAX as usize {
        return Err("too many CTAs".into());
    }
    println!("================================================================");
    println!(" rattle-ptx : parallel block reduction ({ITERS} iterations)");
    println!("================================================================");
    println!(" size            : {size_gib} GiB = {n} f32 elements");
    println!(" CTAs            : {ctas} (256 threads, 1024 B .shared, 8 barriers)");

    let mut x = vec![0.0f32; n];
    fill_par(&mut x, |i| ((i & 63) as f32) - 31.5);

    let cuda = Cuda::new().map_err(|e| format!("CUDA init failed: {e}"))?;
    println!("CUDA device     : {}", cuda.name());
    let dev_x = cuda.alloc(nbytes)?;
    let dev_out = cuda.alloc(ctas * 4)?;
    let t_up = Instant::now();
    dev_x.upload_f32(&x)?;
    dev_out.memset_f32(0.0, ctas)?;
    let h2d_ms = t_up.elapsed().as_secs_f64() * 1e3;

    let module = cuda.load_module(CString::new(REDUCE_PTX)?.as_c_str())?;
    let func = module.function("reduce_kernel")?;
    let args = [
        Arg::U64(dev_x.as_ptr()),
        Arg::U64(dev_out.as_ptr()),
        Arg::U64(n as u64),
    ];
    let g = time_launch_n(
        &cuda,
        &func,
        (ctas as u32, 1, 1),
        (BLOCK, 1, 1),
        &args,
        WARMUP,
        ITERS,
    )?;

    let cpu_times = timed_cpu(ITERS, 1, || {
        let _ = cpu_reduce(&x);
    });

    time_launch(&cuda, &func, (ctas as u32, 1, 1), (BLOCK, 1, 1), &args)?;
    let t_dl = Instant::now();
    let mut partials = vec![0.0f32; ctas];
    dev_out.download_f32(&mut partials)?;
    let d2h_ms = t_dl.elapsed().as_secs_f64() * 1e3;
    let gpu_total: f64 = partials.iter().map(|&v| v as f64).sum();
    let cpu_total = cpu_reduce(&x);
    let err = (gpu_total - cpu_total).abs();

    let (gm, gs) = stats(&g);
    let (cm, cs) = stats(&cpu_times);
    let bytes_read = (n * 4) as f64;
    let gbs = bytes_read / (gm / 1e3) / 1e9;
    let cbs = bytes_read / (cm / 1e3) / 1e9;
    let speedup = cm / gm;
    println!("RESULT kernel=reduce gpu_ms_mean={gm:.4} gpu_ms_sd={gs:.4} cpu_ms_mean={cm:.4} cpu_ms_sd={cs:.4} gpu_metric={gbs:.3} cpu_metric={cbs:.3} metric_kind=gbs speedup={speedup:.3} max_abs_err={err:.6e} h2d_ms={h2d_ms:.3} d2h_ms={d2h_ms:.3}");
    report(
        "reduce",
        &[
            ("Time (ms)", ms(gm, gs), ms(cm, cs)),
            ("Read BW (GB/s)", fmt2(gbs), fmt2(cbs)),
        ],
        cm / gm,
        err,
        1e-2,
        None,
    );
    if !(err < 1e-2) {
        return Err("reduce verification failed".into());
    }
    Ok(())
}

fn cpu_reduce(buf: &[f32]) -> f64 {
    let threads = n_threads();
    let chunk = buf.len().div_ceil(threads);
    let parts: Vec<f64> = std::thread::scope(|s| {
        let mut hs = Vec::new();
        for p in buf.chunks(chunk) {
            hs.push(s.spawn(move || p.iter().map(|&v| v as f64).sum::<f64>()));
        }
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    parts.into_iter().sum()
}

// ---------------------------------------------------------------------------
// gemm
// ---------------------------------------------------------------------------

fn run_gemm(n: usize) -> Fallible<()> {
    if n == 0 || n % TILE != 0 {
        return Err(format!("--n must be a positive multiple of {TILE}").into());
    }
    let nn = n * n;
    let bytes = nn * 4;
    let tiles = n / TILE;
    println!("================================================================");
    println!(" rattle-ptx : 16x16 tiled f32 GEMM ({ITERS} iterations)");
    println!("================================================================");
    println!(
        " N               : {n} x {n}  ({:.1} MiB per matrix)",
        gib(bytes) * 1024.0
    );
    println!(" grid            : {tiles} x {tiles} CTAs, block 16x16");

    let mut a = vec![0.0f32; nn];
    let mut b = vec![0.0f32; nn];
    fill_par(&mut a, |i| (((i as u64 * 13 + 5) & 7) as f32) * 0.015625);
    fill_par(&mut b, |i| (((i as u64 * 7 + 3) & 7) as f32) * 0.015625);

    let cuda = Cuda::new().map_err(|e| format!("CUDA init failed: {e}"))?;
    println!("CUDA device     : {}", cuda.name());
    let dev_a = cuda.alloc(bytes)?;
    let dev_b = cuda.alloc(bytes)?;
    let dev_c = cuda.alloc(bytes)?;
    let t_up = Instant::now();
    dev_a.upload_f32(&a)?;
    dev_b.upload_f32(&b)?;
    dev_c.memset_f32(0.0, nn)?;
    let h2d_ms = t_up.elapsed().as_secs_f64() * 1e3;

    let module = cuda.load_module(CString::new(GEMM_PTX)?.as_c_str())?;
    let func = module.function("gemm_kernel")?;
    let args = [
        Arg::U64(dev_a.as_ptr()),
        Arg::U64(dev_b.as_ptr()),
        Arg::U64(dev_c.as_ptr()),
        Arg::U64(n as u64),
    ];
    let g = time_launch_n(
        &cuda,
        &func,
        (tiles as u32, tiles as u32, 1),
        (TILE as u32, TILE as u32, 1),
        &args,
        WARMUP,
        ITERS,
    )?;

    let mut c_cpu = vec![0.0f32; nn];
    let cpu_times = timed_cpu(ITERS, 1, || {
        cpu_gemm(&a, &b, &mut c_cpu, n);
    });

    time_launch(
        &cuda,
        &func,
        (tiles as u32, tiles as u32, 1),
        (TILE as u32, TILE as u32, 1),
        &args,
    )?;
    let t_dl = Instant::now();
    let mut c_gpu = vec![0.0f32; nn];
    dev_c.download_f32(&mut c_gpu)?;
    let d2h_ms = t_dl.elapsed().as_secs_f64() * 1e3;
    cpu_gemm(&a, &b, &mut c_cpu, n);
    let err = max_abs_err(&c_gpu, &c_cpu);

    let (gm, gs) = stats(&g);
    let (cm, cs) = stats(&cpu_times);
    let flops = 2.0 * (n as f64).powi(3);
    let gflops = flops / (gm / 1e3) / 1e9;
    let cflops = flops / (cm / 1e3) / 1e9;
    let speedup = cm / gm;
    println!("RESULT kernel=gemm n={n} gpu_ms_mean={gm:.4} gpu_ms_sd={gs:.4} cpu_ms_mean={cm:.4} cpu_ms_sd={cs:.4} gpu_metric={gflops:.3} cpu_metric={cflops:.3} metric_kind=gflops speedup={speedup:.3} max_abs_err={:.6e} h2d_ms={h2d_ms:.3} d2h_ms={d2h_ms:.3}", err as f64);
    report(
        "gemm",
        &[
            ("Time (ms)", ms(gm, gs), ms(cm, cs)),
            ("Throughput (GFLOPS)", fmt2(gflops), fmt2(cflops)),
        ],
        cm / gm,
        err as f64,
        1e-2,
        None,
    );
    if !(err < 1e-2) {
        return Err("gemm verification failed".into());
    }
    Ok(())
}

fn cpu_gemm(a: &[f32], b: &[f32], c: &mut [f32], n: usize) {
    let threads = n_threads();
    let rows = n.div_ceil(threads);
    std::thread::scope(|s| {
        for (bi, block) in c.chunks_mut(rows * n).enumerate() {
            let r0 = bi * rows;
            let nr = block.len() / n;
            s.spawn(move || {
                for local in 0..nr {
                    let i = r0 + local;
                    let crow = &mut block[local * n..(local + 1) * n];
                    for x in crow.iter_mut() {
                        *x = 0.0;
                    }
                    for k in 0..n {
                        let aik = a[i * n + k];
                        let brow = &b[k * n..(k + 1) * n];
                        for j in 0..n {
                            crow[j] += aik * brow[j];
                        }
                    }
                }
            });
        }
    });
}

// ---------------------------------------------------------------------------
// Launch / report helpers
// ---------------------------------------------------------------------------

enum Arg {
    U64(u64),
    F32(f32),
}

fn build_ptrs(args: &[Arg], vals: &mut Vec<u64>, fvals: &mut Vec<f32>) -> Vec<*mut c_void> {
    vals.clear();
    fvals.clear();
    for a in args {
        match *a {
            Arg::U64(v) => vals.push(v),
            Arg::F32(v) => fvals.push(v),
        }
    }
    let mut ptrs: Vec<*mut c_void> = Vec::with_capacity(args.len());
    let (mut vi, mut fi) = (0usize, 0usize);
    for a in args {
        match *a {
            Arg::U64(_) => {
                ptrs.push(&mut vals[vi] as *mut u64 as *mut c_void);
                vi += 1;
            }
            Arg::F32(_) => {
                ptrs.push(&mut fvals[fi] as *mut f32 as *mut c_void);
                fi += 1;
            }
        }
    }
    ptrs
}

fn time_launch(
    cuda: &Cuda,
    func: &Function,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    args: &[Arg],
) -> Fallible<f64> {
    let mut vals = Vec::new();
    let mut fvals = Vec::new();
    let mut ptrs = build_ptrs(args, &mut vals, &mut fvals);
    let start = Event::new()?;
    let stop = Event::new()?;
    start.record()?;
    func.launch(grid, block, 0, &mut ptrs)?;
    stop.record()?;
    cuda.synchronize()?;
    Ok(start.elapsed_ms(&stop)? as f64)
}

fn time_launch_n(
    cuda: &Cuda,
    func: &Function,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    args: &[Arg],
    warmup: usize,
    iters: usize,
) -> Fallible<Vec<f64>> {
    for _ in 0..warmup {
        time_launch(cuda, func, grid, block, args)?;
    }
    let mut v = Vec::with_capacity(iters);
    for _ in 0..iters {
        v.push(time_launch(cuda, func, grid, block, args)?);
    }
    Ok(v)
}

fn measure_dispatch_us(cuda: &Cuda, func: &Function) -> Fallible<f64> {
    let small: DeviceBuffer = cuda.alloc(DISPATCH_ELEMS * 4)?;
    small.memset_f32(1.0, DISPATCH_ELEMS)?;
    let grid = (DISPATCH_ELEMS as u32).div_ceil(BLOCK);
    let args = [
        Arg::U64(small.as_ptr()),
        Arg::U64(DISPATCH_ELEMS as u64),
        Arg::F32(ALPHA),
    ];
    for _ in 0..64 {
        time_launch(cuda, func, (grid, 1, 1), (BLOCK, 1, 1), &args)?;
    }
    let mut total = 0.0f64;
    for _ in 0..DISPATCH_ITERS {
        total += time_launch(cuda, func, (grid, 1, 1), (BLOCK, 1, 1), &args)?;
    }
    Ok(total / DISPATCH_ITERS as f64 * 1000.0)
}

fn ms(mean: f64, std: f64) -> String {
    format!("{mean:.2} ± {std:.2}")
}

fn fmt2(x: f64) -> String {
    format!("{x:.2}")
}

fn report(
    name: &str,
    rows: &[(&str, String, String)],
    speedup: f64,
    err: f64,
    tol: f64,
    dispatch_us: Option<f64>,
) {
    let ok = err < tol;
    println!();
    println!("----------------------------------------------------------------------");
    println!(
        " {:<24}{:>22}{:>22}",
        format!("{name} metric"),
        "GPU (mean ± sd)",
        "CPU 28c (mean ± sd)"
    );
    println!("----------------------------------------------------------------------");
    for (label, g, c) in rows {
        println!(" {label:<24}{g:>22}{c:>22}");
    }
    println!("----------------------------------------------------------------------");
    println!(" GPU speedup vs CPU    : {speedup:.2}x");
    println!(" Max abs error         : {err:.3e}");
    println!(
        " Verification          : {}",
        if ok { "PASS" } else { "FAIL" }
    );
    if let Some(us) = dispatch_us {
        println!(" Dispatch overhead     : {us:.3} us/launch (4 KiB, warm)");
    }
    println!(" iterations            : {ITERS} (after {WARMUP} warmup)");
    println!("================================================================");
}
