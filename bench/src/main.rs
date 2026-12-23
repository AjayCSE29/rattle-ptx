//! GPU-vs-CPU benchmark suite for the verified PTX kernels.
//!
//! Usage:
//!   bench [GiB] [--kernel fma|reduce|gemm] [--n N]
//!
//!   fma     x[i] = x[i]*alpha + alpha over GiB*2^28 f32 (default 16 GiB)
//!   reduce  parallel block reduction of the same-sized array (shared tree)
//!   gemm    16x16 tiled f32 GEMM C = A*B of N x N (default 4096)
//!
//! All buffers are allocated at runtime; nothing is read from or written to
//! disk. GPU kernels are JIT-loaded from PTX. Results are verified against a
//! multi-threaded CPU reference.

use std::ffi::{c_void, CString};
use std::time::Instant;

use cuda_runtime::{Cuda, DeviceBuffer, Event, Function};

const BLOCK: u32 = 256;
const ALPHA: f32 = 2.0;
const ELEMS_PER_GIB: usize = 1 << 28;
const VERIFY_CHUNK_ELEMS: usize = 1 << 27;
const DISPATCH_ELEMS: usize = 1024;
const DISPATCH_ITERS: u32 = 1000;

/// Elements reduced per CTA by `reduce.ptx` (256 threads * 256 strided loads).
const REDUCE_CHUNK: usize = 65536;
/// GEMM tile edge (16x16 tile, 256 threads).
const TILE: usize = 16;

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
            "--kernel" => {
                kernel = it.next().ok_or("--kernel needs a value")?;
            }
            "--n" => {
                n = it.next().ok_or("--n needs a value")?.parse()?;
            }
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
// fma: streaming transform (throughput + dispatch latency)
// ---------------------------------------------------------------------------

fn run_fma(size_gib: u64) -> Fallible<()> {
    let n = (size_gib as usize)
        .checked_mul(ELEMS_PER_GIB)
        .expect("size overflows usize");
    let nbytes = n * 4;
    let traffic = (n as f64) * 8.0;
    let threads = n_threads();

    println!("================================================================");
    println!(" rattle-ptx : GPU vs CPU memory-bandwidth benchmark (fma)");
    println!("================================================================");
    println!(" workload        : x[i] = x[i] * {ALPHA} + {ALPHA}   (f32 FMA)");
    println!(" size            : {size_gib} GiB = {n} f32 elements");
    println!(" footprint       : {:.3} GiB per buffer", gib(nbytes));
    println!(" CPU threads     : {threads}");
    println!();

    print!("Allocating and initializing {:.0} GiB host buffer ... ", gib(nbytes));
    let t_alloc = Instant::now();
    let mut cpu = vec![0.0f32; n];
    fill_par(&mut cpu, |i| ((i & 63) as f32) * 0.5);
    println!("done in {:.2}s", t_alloc.elapsed().as_secs_f64());

    let cuda = Cuda::new().map_err(|e| format!("initializing CUDA failed: {e}"))?;
    println!("CUDA device     : {} ({} MiB)", cuda.name(), cuda.total_memory_bytes() / (1 << 20));

    let dev = cuda.alloc(nbytes)?;
    print!("Uploading buffer to device ... ");
    let t_up = Instant::now();
    dev.upload_f32(&cpu)?;
    println!("done in {:.2}s", t_up.elapsed().as_secs_f64());

    // The fma kernel is emitted from the typed IR (ptx-emitter), mirroring
    // ptx-model/compiler.antt -- no hand-written PTX string here.
    let fma_ptx = ptx_emitter::compile_ir(&ptx_emitter::fma_kernel_ir())
        .map_err(|e| format!("ptx-emitter: {e}"))?;
    let module = cuda.load_module(CString::new(fma_ptx)?.as_c_str())?;
    let func = module.function("fma_kernel")?;
    let grid = n.div_ceil(BLOCK as usize) as u64;
    println!("Launch config   : grid={grid} blocks, block={BLOCK} threads");

    let gpu_ms = time_launch(&cuda, &func, (grid as u32, 1, 1), (BLOCK, 1, 1), &[
        Arg::U64(dev.as_ptr()),
        Arg::U64(n as u64),
        Arg::F32(ALPHA),
    ])?;

    let dispatch_us = measure_dispatch_us(&cuda, &func)?;

    let t_cpu = Instant::now();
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
    let cpu_ms = t_cpu.elapsed().as_secs_f64() * 1e3;

    print!("Verifying numerical equivalence ... ");
    let t_verify = Instant::now();
    let mut chunk = vec![0.0f32; VERIFY_CHUNK_ELEMS.min(n)];
    let mut err = 0.0f32;
    let mut off = 0usize;
    while off < n {
        let cnt = VERIFY_CHUNK_ELEMS.min(n - off);
        dev.download_f32_at(off, &mut chunk[..cnt])?;
        let e = max_abs_err(&chunk[..cnt], &cpu[off..off + cnt]);
        if e > err {
            err = e;
        }
        off += cnt;
    }
    let ok = err < 1e-5;
    println!(
        "{} (max_abs_err = {:.3e}, {:.2}s)",
        if ok { "PASS" } else { "FAIL" },
        err,
        t_verify.elapsed().as_secs_f64()
    );

    let gpu_gbs = traffic / (gpu_ms / 1e3) / 1e9;
    let cpu_gbs = traffic / (cpu_ms / 1e3) / 1e9;
    print_table(
        "fma",
        &[
            ("Time (ms)", gpu_ms, cpu_ms, ""),
            ("Effective BW (GB/s)", gpu_gbs, cpu_gbs, "GB/s"),
        ],
        cpu_ms / gpu_ms,
        err as f64,
        1e-5,
        Some(dispatch_us),
    );
    if !ok {
        return Err("numerical equivalence check failed".into());
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// reduce: 256-thread CTA tree reduction through .shared memory
// ---------------------------------------------------------------------------

fn run_reduce(size_gib: u64) -> Fallible<()> {
    let n = (size_gib as usize)
        .checked_mul(ELEMS_PER_GIB)
        .expect("size overflows usize");
    let nbytes = n * 4;
    let ctas = n.div_ceil(REDUCE_CHUNK);
    if ctas > u32::MAX as usize {
        return Err("too many CTAs".into());
    }
    println!("================================================================");
    println!(" rattle-ptx : parallel block reduction (shared tree + bar.sync)");
    println!("================================================================");
    println!(" size            : {size_gib} GiB = {n} f32 elements");
    println!(" CTAs            : {ctas} (256 threads, 1024 B .shared, 8 barriers)");

    print!("Allocating/initializing host buffer ... ");
    let t0 = Instant::now();
    let mut x = vec![0.0f32; n];
    // symmetric, block-zero-mean pattern -> exact partials, tiny aggregate error
    fill_par(&mut x, |i| ((i & 63) as f32) - 31.5);
    println!("done in {:.2}s", t0.elapsed().as_secs_f64());

    let cuda = Cuda::new().map_err(|e| format!("initializing CUDA failed: {e}"))?;
    println!("CUDA device     : {}", cuda.name());
    let dev_x = cuda.alloc(nbytes)?;
    let dev_out = cuda.alloc(ctas * 4)?;
    print!("Uploading buffer to device ... ");
    let t1 = Instant::now();
    dev_x.upload_f32(&x)?;
    dev_out.memset_f32(0.0, ctas)?;
    println!("done in {:.2}s", t1.elapsed().as_secs_f64());

    let module = cuda.load_module(CString::new(REDUCE_PTX)?.as_c_str())?;
    let func = module.function("reduce_kernel")?;

    let gpu_ms = time_launch(
        &cuda,
        &func,
        (ctas as u32, 1, 1),
        (BLOCK, 1, 1),
        &[Arg::U64(dev_x.as_ptr()), Arg::U64(dev_out.as_ptr()), Arg::U64(n as u64)],
    )?;

    let mut partials = vec![0.0f32; ctas];
    dev_out.download_f32(&mut partials)?;
    let gpu_total: f64 = partials.iter().map(|&v| v as f64).sum();

    let t_cpu = Instant::now();
    let cpu_total = cpu_reduce(&x);
    let cpu_ms = t_cpu.elapsed().as_secs_f64() * 1e3;

    let err = (gpu_total - cpu_total).abs();
    let ok = err < 1e-2;
    let bytes_read = (n * 4) as f64;
    let gpu_gbs = bytes_read / (gpu_ms / 1e3) / 1e9;
    let cpu_gbs = bytes_read / (cpu_ms / 1e3) / 1e9;

    println!();
    println!(" GPU total (f64) : {gpu_total:.6e}");
    println!(" CPU total (f64) : {cpu_total:.6e}");
    print_table(
        "reduce",
        &[
            ("Time (ms)", gpu_ms, cpu_ms, ""),
            ("Read BW (GB/s)", gpu_gbs, cpu_gbs, "GB/s"),
        ],
        cpu_ms / gpu_ms,
        err,
        1e-2,
        None,
    );
    if !ok {
        return Err("reduce numerical check failed".into());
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
// gemm: 16x16 tiled f32 matrix multiply
// ---------------------------------------------------------------------------

fn run_gemm(n: usize) -> Fallible<()> {
    if n == 0 || n % TILE != 0 {
        return Err(format!("--n must be a positive multiple of {TILE}").into());
    }
    let nn = n * n;
    let bytes = nn * 4;
    let tiles = n / TILE;
    println!("================================================================");
    println!(" rattle-ptx : 16x16 tiled f32 GEMM  C = A * B");
    println!("================================================================");
    println!(" N               : {n} x {n}  ({:.1} MiB per matrix)", gib(bytes) * 1024.0);
    println!(" grid            : {tiles} x {tiles} CTAs, block 16x16, 2 bar.sync / K-tile");

    print!("Allocating/filling A and B ... ");
    let t0 = Instant::now();
    let mut a = vec![0.0f32; nn];
    let mut b = vec![0.0f32; nn];
    fill_par(&mut a, |i| (((i as u64 * 13 + 5) & 7) as f32) * 0.015625);
    fill_par(&mut b, |i| (((i as u64 * 7 + 3) & 7) as f32) * 0.015625);
    println!("done in {:.2}s", t0.elapsed().as_secs_f64());

    let cuda = Cuda::new().map_err(|e| format!("initializing CUDA failed: {e}"))?;
    println!("CUDA device     : {}", cuda.name());
    let dev_a = cuda.alloc(bytes)?;
    let dev_b = cuda.alloc(bytes)?;
    let dev_c = cuda.alloc(bytes)?;
    print!("Uploading A and B ... ");
    let t1 = Instant::now();
    dev_a.upload_f32(&a)?;
    dev_b.upload_f32(&b)?;
    dev_c.memset_f32(0.0, nn)?;
    println!("done in {:.2}s", t1.elapsed().as_secs_f64());

    let module = cuda.load_module(CString::new(GEMM_PTX)?.as_c_str())?;
    let func = module.function("gemm_kernel")?;

    let gpu_ms = time_launch(
        &cuda,
        &func,
        (tiles as u32, tiles as u32, 1),
        (TILE as u32, TILE as u32, 1),
        &[
            Arg::U64(dev_a.as_ptr()),
            Arg::U64(dev_b.as_ptr()),
            Arg::U64(dev_c.as_ptr()),
            Arg::U64(n as u64),
        ],
    )?;

    let mut c_gpu = vec![0.0f32; nn];
    dev_c.download_f32(&mut c_gpu)?;

    let mut c_cpu = vec![0.0f32; nn];
    let t_cpu = Instant::now();
    cpu_gemm(&a, &b, &mut c_cpu, n);
    let cpu_ms = t_cpu.elapsed().as_secs_f64() * 1e3;

    let err = max_abs_err(&c_gpu, &c_cpu);
    let ok = err < 1e-2;
    let flops = 2.0 * (n as f64).powi(3);
    let gpu_gflops = flops / (gpu_ms / 1e3) / 1e9;
    let cpu_gflops = flops / (cpu_ms / 1e3) / 1e9;

    print_table(
        "gemm",
        &[
            ("Time (ms)", gpu_ms, cpu_ms, ""),
            ("Throughput (GFLOPS)", gpu_gflops, cpu_gflops, "GFLOPS"),
        ],
        cpu_ms / gpu_ms,
        err as f64,
        1e-2,
        None,
    );
    if !ok {
        let mut shown = 0;
        for idx in 0..nn {
            let d = (c_gpu[idx] - c_cpu[idx]).abs();
            if d > 1e-4 {
                println!("  mismatch idx={idx} (i={}, j={}) gpu={:.6} cpu={:.6}", idx / n, idx % n, c_gpu[idx], c_cpu[idx]);
                shown += 1;
                if shown >= 8 { break; }
            }
        }
        return Err("gemm numerical check failed".into());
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
// Launch helpers
// ---------------------------------------------------------------------------

enum Arg {
    U64(u64),
    F32(f32),
}

fn time_launch(
    cuda: &Cuda,
    func: &Function,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    args: &[Arg],
) -> Fallible<f64> {
    let mut vals: Vec<u64> = Vec::new();
    let mut fvals: Vec<f32> = Vec::new();
    let mut ptrs: Vec<*mut c_void> = Vec::new();
    // Keep storages alive; build pointers after filling.
    for a in args {
        match *a {
            Arg::U64(v) => vals.push(v),
            Arg::F32(v) => fvals.push(v),
        }
    }
    let mut vi = 0;
    let mut fi = 0;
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
    let start = Event::new()?;
    let stop = Event::new()?;
    start.record()?;
    func.launch(grid, block, 0, &mut ptrs)?;
    stop.record()?;
    cuda.synchronize()?;
    Ok(start.elapsed_ms(&stop)? as f64)
}

fn measure_dispatch_us(cuda: &Cuda, func: &Function) -> Fallible<f64> {
    let small: DeviceBuffer = cuda.alloc(DISPATCH_ELEMS * 4)?;
    small.memset_f32(1.0, DISPATCH_ELEMS)?;
    let grid = (DISPATCH_ELEMS as u32).div_ceil(BLOCK);
    let mut x = small.as_ptr();
    let mut nv = DISPATCH_ELEMS as u64;
    let mut alpha = ALPHA;
    let mut args: [*mut c_void; 3] = [
        &mut x as *mut u64 as *mut c_void,
        &mut nv as *mut u64 as *mut c_void,
        &mut alpha as *mut f32 as *mut c_void,
    ];
    for _ in 0..64 {
        func.launch((grid, 1, 1), (BLOCK, 1, 1), 0, &mut args)?;
    }
    cuda.synchronize()?;
    let start = Event::new()?;
    let stop = Event::new()?;
    let mut total = 0.0f64;
    for _ in 0..DISPATCH_ITERS {
        start.record()?;
        func.launch((grid, 1, 1), (BLOCK, 1, 1), 0, &mut args)?;
        stop.record()?;
        cuda.synchronize()?;
        total += start.elapsed_ms(&stop)? as f64;
    }
    Ok(total / DISPATCH_ITERS as f64 * 1000.0)
}

fn print_table(
    name: &str,
    rows: &[(&str, f64, f64, &str)],
    speedup: f64,
    err: f64,
    tol: f64,
    dispatch_us: Option<f64>,
) {
    let ok = err < tol;
    println!();
    println!("----------------------------------------------------------------");
    println!(" {:<22}{:>18}{:>18}", format!("{name} metric"), "GPU", "CPU (28c)");
    println!("----------------------------------------------------------------");
    for (label, g, c, _unit) in rows {
        println!(" {label:<22}{g:>18.3}{c:>18.3}");
    }
    println!("----------------------------------------------------------------");
    println!(" GPU speedup vs CPU    : {speedup:.2}x");
    println!(" Max abs error         : {err:.3e}");
    println!(
        " Verification          : {}",
        if ok { "PASS" } else { "FAIL" }
    );
    if let Some(us) = dispatch_us {
        println!(" Dispatch overhead     : {us:.3} us/launch (4 KiB, warm)");
    }
    println!("================================================================");
}
